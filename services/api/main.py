"""FastAPI application exposing market intelligence, recommendations, TFSA guardrails, and approval-gated orders."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hmac
import json
from pathlib import Path
import secrets
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from services.analytics.engine import PortfolioAnalyticsEngine
from services.api.orchestrator import InvestmentOrchestrator, ProposalError
from services.fund_managers.engine import FundManagerEngine
from services.fund_managers.paper_lab import PaperTradingLab
from services.notifications.notifier import NotificationService
from services.ops.backup_and_auth import PinAuthManager, create_backup_zip, restore_backup_zip
from services.recommender.model_sync import AIModelRegistry
from services.tfsa_tools.planner import TFSAPlannerService
from shared.config import Settings, get_settings
from shared.schemas import (
    AgentExecutionPolicy,
    AgentPersonality,
    AgentStatus,
    AssetType,
    AuditLogEntry,
    ChiefAgentConfig,
    ChiefSupervisionEvent,
    Currency,
    CustomTickerRequest,
    FundManagerAgent,
    InstitutionalDeskConfig,
    OrderSide,
    OrderType,
    PaperAutoStepConfig,
    PortfolioSettings,
    ProposalStatus,
    TargetAllocationItem,
    TFSATransaction,
    WatchlistItem,
    utc_now,
)
from shared.storage import InvestmentRepository

_DASHBOARD_PATH = Path(__file__).resolve().parents[2] / "dashboard" / "index.html"


class CreateProposalRequest(BaseModel):
    """Request body to create an approval-gated buy/sell proposal."""

    symbol: str
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(gt=0.0)
    limit_price: float | None = Field(default=None, gt=0.0)
    requires_new_contribution: bool = False
    user_note: str = ""


class ProposalDecisionRequest(BaseModel):
    """Human-in-the-loop approval or rejection decision."""

    decision: str = Field(description="APPROVE or REJECT")
    note: str = ""


class WatchlistRequest(BaseModel):
    """Optional note and target price for watchlist additions."""

    note: str = ""
    target_price: float | None = Field(default=None, gt=0.0)


class WealthsimpleConnectionRequest(BaseModel):
    """Encrypted credential payload for Wealthsimple / SnapTrade integration."""

    snaptrade_client_id: str = ""
    snaptrade_consumer_key: str = ""
    snaptrade_user_id: str = ""
    snaptrade_user_secret: str = ""
    wealthsimple_account_id: str = ""
    live_enabled: bool | None = None


class SnapTradeRegisterRequest(BaseModel):
    """Optional SnapTrade user_id override for registration."""

    user_id: str | None = None


class SnapTradePortalRequest(BaseModel):
    """Parameters to open SnapTrade Wealthsimple OAuth connection portal."""

    trade_enabled: bool = False
    custom_redirect: str | None = None


class SelectAccountRequest(BaseModel):
    """Account selection payload for binding a Wealthsimple TFSA account."""

    account_id: str


class CreateOrUpdateAgentRequest(BaseModel):
    """Configuration payload for creating or updating a subordinate fund manager agent."""

    name: str
    team_id: str = ""
    team_name: str = ""
    personality: AgentPersonality = AgentPersonality.BALANCED
    ai_provider: str = "gemini"
    ai_model: str = "gemini-4-hydrogen:high"
    budget_currency: Currency = Currency.CAD
    allocated_budget: float = Field(default=3000.0, gt=0.0)
    max_drawdown_pct: float = Field(default=10.0, gt=0.5, le=90.0)
    max_single_trade_pct: float = Field(default=35.0, gt=1.0, le=100.0)
    max_daily_trades: int = Field(default=3, ge=1, le=50)
    min_recommendation_score: float = Field(default=60.0, ge=0.0, le=100.0)
    allowed_asset_types: list[AssetType] = Field(
        default_factory=lambda: [AssetType.ETF, AssetType.STOCK, AssetType.FUND]
    )
    allowed_currencies: list[Currency] = Field(
        default_factory=lambda: [Currency.CAD, Currency.USD]
    )
    execution_policy: AgentExecutionPolicy = AgentExecutionPolicy.PAPER_AUTONOMOUS
    custom_instructions: str = ""


class AgentStatusUpdateRequest(BaseModel):
    """Manual status change for an agent (e.g., resume after Chief suspension)."""

    status: AgentStatus
    reason: str = ""


class RunCycleRequest(BaseModel):
    """Optional target agent_id or team_id for running a fund manager cycle."""

    agent_id: str | None = None
    team_id: str | None = None


class BacktestRequest(BaseModel):
    """Portfolio weights and benchmark parameters for backtest / Monte Carlo."""

    weights: dict[str, float] = Field(default_factory=lambda: {"XEQT.TO": 50.0, "VFV.TO": 30.0, "ZEB.TO": 20.0})
    initial_capital_cad: float = Field(default=10000.0, gt=0.0)
    benchmark: str = "XEQT.TO"
    range_str: str = "1y"
    horizon_days: int = Field(default=252, ge=20, le=756)


class RebalanceRequest(BaseModel):
    """Extra CAD cash to deploy during Passiv-style target rebalancing."""

    extra_cash_cad: float = Field(default=0.0, ge=0.0)


class NotificationUpdateRequest(BaseModel):
    """Encrypted notification channel keys and alert toggles."""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook_url: str = ""
    slack_webhook_url: str = ""
    notify_on_proposal: bool = True
    notify_on_suspension: bool = True
    notify_on_price_alert: bool = True
    daily_briefing_enabled: bool = True


class TelegramCallbackRequest(BaseModel):
    """Simulated or webhook callback from Telegram inline approval buttons."""

    callback_data: str
    secret: str = ""


class PinRequest(BaseModel):
    """Dashboard PIN setup or unlock payload."""

    pin: str = ""


class EmergencyStopRequest(BaseModel):
    """Payload to trigger global Emergency Kill Switch locally or remotely."""

    reason: str = "사용자 비상 종료 요청"
    source: str = "DASHBOARD"
    token: str = ""


class EmergencyResumeRequest(BaseModel):
    """Payload to disarm the Emergency Kill Switch safely (stays in DRY-RUN)."""

    note: str = "사용자 비상 종료 해제"
    reactivate_agents: bool = False


class PaperStartRequest(BaseModel):
    """Payload to start a sandboxed live-forward PM paper trading session."""

    name: str = "실시간 모의투자 테스트"
    initial_capital_cad: float = Field(default=10000.0, gt=100.0, le=5000000.0)
    benchmark_symbol: str = "XEQT.TO"
    team_id: str = ""
    team_preset_id: str = ""


class PaperStepRequest(BaseModel):
    """Payload to advance one specific live Paper Test session."""

    session_id: str = ""


class PaperFinishRequest(BaseModel):
    """Payload to finalize an active paper test session and generate report."""

    session_id: str = ""
    apply_learning: bool = True
    send_notification: bool = False


class PaperAllTeamsStartRequest(BaseModel):
    """Payload to start concurrent live-forward Paper Test sessions for all active or preset teams."""

    initial_capital_cad: float = Field(default=10000.0, gt=100.0, le=5000000.0)
    benchmark_symbol: str = "XEQT.TO"
    scope: str = "auto"


class PaperReplayRequest(BaseModel):
    """Payload to run a fast historical replay verification for the PM team."""

    name: str = "과거 데이터 고속 검증"
    initial_capital_cad: float = Field(default=10000.0, gt=100.0, le=5000000.0)
    days: int = Field(default=60, ge=5, le=365)
    benchmark_symbol: str = "XEQT.TO"
    apply_learning: bool = True
    send_notification: bool = False
    team_id: str = ""
    team_preset_id: str = ""


class PaperAllTeamsReplayRequest(BaseModel):
    """Payload to run fast historical replay across all active or preset teams for ranking."""

    initial_capital_cad: float = Field(default=10000.0, gt=100.0, le=5000000.0)
    days: int = Field(default=60, ge=5, le=365)
    benchmark_symbol: str = "XEQT.TO"
    scope: str = "auto"
    apply_learning: bool = True


class PaperYearlyStressRequest(BaseModel):
    """Payload to run multi-decade yearly historical stress test & time-decay learning."""

    start_year: int = Field(default=1996, ge=1990, le=2030)
    end_year: int = Field(default=2026, ge=1990, le=2030)
    initial_capital_cad: float = Field(default=10000.0, gt=100.0, le=5000000.0)
    benchmark_symbol: str = "XEQT.TO"
    team_id: str = ""
    team_preset_id: str = ""
    apply_learning: bool = True
    use_time_decay: bool = True


class LearningToggleRequest(BaseModel):
    """Toggle adaptive learning usage and configure periodic auto-learning schedule."""

    enabled: bool = True
    auto_learn_enabled: bool | None = None
    auto_learn_interval_days: int | None = Field(default=None, ge=1, le=90)
    auto_learn_window_days: int | None = Field(default=None, ge=15, le=250)
    auto_learn_benchmark: str | None = None


class AICredentialsRequest(BaseModel):
    """Encrypted AI provider API keys & Ollama endpoint settings from dashboard."""

    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = ""
    clear_gemini: bool = False
    clear_openai: bool = False
    clear_anthropic: bool = False


class ApplyTeamPresetRequest(BaseModel):
    """Apply a curated Fund Manager team preset scaled to a total CAD budget."""

    total_budget_cad: float = Field(default=10000.0, ge=500.0, le=10000000.0)
    mode: str = "replace"
    team_name: str = ""


def create_app(
    settings: Settings | None = None,
    repo: InvestmentRepository | None = None,
    model_registry: AIModelRegistry | None = None,
) -> FastAPI:
    """Create and configure the maple-folio FastAPI application."""
    app_settings = settings or get_settings()
    repository = repo or InvestmentRepository(settings=app_settings)
    orchestrator = InvestmentOrchestrator(repo=repository, settings=app_settings)
    ai_registry = model_registry or AIModelRegistry(settings=app_settings, repo=repository)
    if ai_registry.repo is None:
        ai_registry.repo = repository
    fm_engine = FundManagerEngine(
        repo=repository,
        orchestrator=orchestrator,
        model_registry=ai_registry,
    )
    paper_lab = PaperTradingLab(repo=repository, orchestrator=orchestrator, fm_engine=fm_engine)
    analytics = PortfolioAnalyticsEngine(repo=repository, market_provider=orchestrator.market_provider)
    tfsa_planner = TFSAPlannerService()
    notifier = NotificationService(repo=repository, settings=app_settings)
    pin_auth = PinAuthManager(repo=repository, settings=app_settings)

    subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
    sync_state: dict[str, str] = {"last_refreshed_at": ""}

    def _broadcast_event(payload: dict[str, Any]) -> None:
        for queue in list(subscribers):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _auto_launch_discovered_team_in_paper(disc_team: dict[str, Any] | None) -> bool:
        """Auto-enroll newly CIO-discovered team presets into live paper trading when sessions are running."""
        if not isinstance(disc_team, dict) or not disc_team.get("team_id"):
            return False
        active_sessions = paper_lab.list_active_sessions()
        if not active_sessions:
            return False
        target_tid = f"preset:{disc_team['team_id']}"
        if target_tid in {s.team_id for s in active_sessions}:
            return False
        try:
            paper_lab.start_session(
                name="실시간 병행 모의투자",
                initial_capital_cad=10000.0,
                benchmark_symbol="XEQT.TO",
                team_preset_id=str(disc_team["team_id"]),
            )
            return True
        except Exception:
            return False

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()
        refresh_task: asyncio.Task[None] | None = None

        async def _auto_refresh_loop() -> None:
            interval = max(10, int(app_settings.auto_refresh_seconds))
            while not stop_event.is_set():
                try:
                    overview, recs = await asyncio.to_thread(
                        orchestrator.refresh_market_and_recommendations,
                        True,
                    )
                    now_iso = utc_now().isoformat()
                    sync_state["last_refreshed_at"] = now_iso
                    _broadcast_event(
                        {
                            "type": "market_updated",
                            "updated_at": now_iso,
                            "data_source": overview.data_source,
                            "regime": overview.regime.value,
                            "recommendations_count": len(recs),
                        }
                    )
                    chief_cfg = repository.get_chief_config()
                    ps_live = repository.get_portfolio_settings()
                    if chief_cfg.fund_manager_mode_enabled and not ps_live.emergency_stop:
                        cycle_res = await asyncio.to_thread(fm_engine.evaluate_and_run_live_cycle)
                        if cycle_res.get("supervision_events_count", 0) > 0 and notifier.get_settings().notify_on_suspension:
                            for evt in cycle_res.get("supervision_events", []):
                                if "SUSPENDED" in str(evt.get("event_type", "")):
                                    await asyncio.to_thread(
                                        notifier.send_alert,
                                        "대장 에이전트 활동 중지 알림",
                                        f"{evt.get('agent_name')}: {evt.get('reason')}",
                                    )
                        if cycle_res.get("ran") or cycle_res.get("supervision_events_count", 0) > 0 or cycle_res.get("mtm_updated"):
                            _broadcast_event(
                                {
                                    "type": "fund_managers_updated",
                                    "updated_at": utc_now().isoformat(),
                                    "consultations_count": cycle_res.get("consultations_count", 0),
                                    "supervision_events_count": cycle_res.get("supervision_events_count", 0),
                                }
                            )
                    else:
                        await asyncio.to_thread(fm_engine.supervise_all_agents)

                    if not ps_live.emergency_stop:
                        review_res = await asyncio.to_thread(fm_engine.run_talent_review, False)
                        if review_res.get("ran"):
                            paper_rep = await asyncio.to_thread(paper_lab.run_paper_talent_review, True)
                            auto_launched = await asyncio.to_thread(
                                _auto_launch_discovered_team_in_paper,
                                review_res.get("discovered_team_preset"),
                            )
                            _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
                            if paper_rep.get("replaced_count", 0) > 0 or auto_launched:
                                _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
                            if (
                                review_res.get("fired_count", 0) > 0
                                or review_res.get("hired_count", 0) > 0
                                or review_res.get("discovered_preset")
                                or review_res.get("discovered_team_preset")
                            ):
                                disc_name = (review_res.get("discovered_preset") or {}).get("name", "-")
                                disc_team_name = (review_res.get("discovered_team_preset") or {}).get("name", "-")
                                await asyncio.to_thread(
                                    notifier.send_alert,
                                    "대장 CIO 정기 인사평가 완료",
                                    f"해고 {review_res.get('fired_count', 0)}명 · 자동채용 {review_res.get('hired_count', 0)}명 | "
                                    f"신규 PM: {disc_name} | 신규 팀: {disc_team_name}",
                                )

                    if not ps_live.emergency_stop:
                        learn_res = await asyncio.to_thread(paper_lab.run_scheduled_learning, False)
                        if learn_res.get("ran"):
                            _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})

                    if not ps_live.emergency_stop and paper_lab.list_active_sessions():
                        auto_step_res = await asyncio.to_thread(paper_lab.evaluate_and_step_auto)
                        if auto_step_res.get("stepped") or auto_step_res.get("mtm_updated"):
                            _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})

                    wl = repository.list_watchlist()
                    if wl:
                        umap = {q.symbol: q for q in orchestrator.market_provider.list_universe()}
                        await asyncio.to_thread(notifier.check_watchlist_alerts, wl, umap)
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    continue

        if app_settings.live_market_data and app_settings.auto_refresh_seconds > 0:
            refresh_task = asyncio.create_task(_auto_refresh_loop())
        try:
            yield
        finally:
            stop_event.set()
            if refresh_task is not None:
                refresh_task.cancel()
                try:
                    await refresh_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title="MapleFolio — Wealthsimple TFSA Investment Manager",
        version="0.1.0",
        description="Market digest, 0~100% TFSA recommendations, guardrails, and human-approved order execution.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def pin_lock_middleware(request: Request, call_next: Any) -> Response:
        path = request.url.path
        if (
            pin_auth.is_enabled()
            and path.startswith("/api/")
            and not path.startswith("/api/auth/")
            and path not in {"/api/notifications/telegram/callback", "/api/ops/emergency-stop/remote"}
        ):
            token = request.cookies.get(pin_auth.COOKIE_NAME) or request.headers.get("X-Maple-Session")
            if not pin_auth.verify_session_token(token):
                return JSONResponse(status_code=401, content={"detail": "PIN 잠금이 활성화되어 있습니다. 잠금을 해제하세요."})
        return await call_next(request)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        """Liveness & SQLite database connectivity check."""
        db_ok = repository.ping()
        summary = orchestrator.status_summary()
        return {
            "status": "ok" if db_ok else "degraded",
            "db": db_ok,
            "auto_refresh_seconds": app_settings.auto_refresh_seconds,
            "last_refreshed_at": sync_state["last_refreshed_at"],
            **summary,
        }

    @app.get("/api/stream")
    async def stream_updates() -> StreamingResponse:
        """Server-Sent Events stream pushing live market, news, and recommendation updates."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
        subscribers.add(queue)

        async def _event_generator():
            try:
                initial = {
                    "type": "status",
                    "auto_refresh_seconds": app_settings.auto_refresh_seconds,
                    "last_refreshed_at": sync_state["last_refreshed_at"],
                }
                yield f"event: status\ndata: {json.dumps(initial)}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=25.0)
                        evt_type = event.get("type", "market_updated")
                        yield f"event: {evt_type}\ndata: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                subscribers.discard(queue)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> Any:
        """Serve the single-file investment manager dashboard."""
        if _DASHBOARD_PATH.exists():
            return FileResponse(_DASHBOARD_PATH)
        return HTMLResponse("<h1>MapleFolio</h1><p>Dashboard file missing.</p>")

    # --- Market Overview & News ---

    @app.get("/api/market/overview")
    def get_market_overview() -> dict[str, Any]:
        """Return latest market regime, indices, sector trends, and major news digest."""
        overview, _ = orchestrator.ensure_seeded_intelligence()
        return overview.model_dump(mode="json")

    @app.post("/api/market/refresh")
    def refresh_market() -> dict[str, Any]:
        """Refresh live market overview and re-score all recommendations."""
        overview, recs = orchestrator.refresh_market_and_recommendations(force_live=True)
        return {
            "overview": overview.model_dump(mode="json"),
            "recommendations_count": len(recs),
        }

    # --- Recommendations (0~100%) ---

    @app.get("/api/recommendations")
    def list_recommendations(
        asset_type: AssetType | None = Query(default=None),
        currency: Currency | None = Query(default=None),
        min_score: float = Query(default=0.0, ge=0.0, le=100.0),
    ) -> dict[str, Any]:
        """List scored TFSA recommendations ordered by descending 0~100% score."""
        orchestrator.ensure_seeded_intelligence()
        items = repository.list_recommendations(
            asset_type=asset_type.value if asset_type else None,
            currency=currency.value if currency else None,
            min_score=min_score,
        )
        return {
            "count": len(items),
            "items": [item.model_dump(mode="json") for item in items],
        }

    @app.post("/api/recommendations/refresh")
    def refresh_recommendations() -> dict[str, Any]:
        """Re-run multi-factor scoring across the Wealthsimple TFSA universe."""
        _, recs = orchestrator.refresh_market_and_recommendations(force_live=True)
        return {
            "count": len(recs),
            "items": [r.model_dump(mode="json") for r in recs],
        }

    @app.get("/api/recommendations/{symbol}")
    def get_recommendation(symbol: str) -> dict[str, Any]:
        """Fetch recommendation detail for a single ticker."""
        orchestrator.ensure_seeded_intelligence()
        rec = repository.get_recommendation(symbol.upper())
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Recommendation not found: {symbol}")
        return rec.model_dump(mode="json")

    # --- Portfolio & Watchlist ---

    @app.get("/api/portfolio")
    def get_portfolio() -> dict[str, Any]:
        """Return current Wealthsimple TFSA account balances, holdings, and TFSA room."""
        snapshot = orchestrator.get_portfolio_snapshot()
        return snapshot.model_dump(mode="json")

    @app.get("/api/watchlist")
    def list_watchlist() -> dict[str, Any]:
        """List tracked watchlist symbols."""
        items = repository.list_watchlist()
        return {"count": len(items), "items": [i.model_dump(mode="json") for i in items]}

    @app.post("/api/watchlist/{symbol}")
    def add_watchlist(symbol: str, req: WatchlistRequest | None = None) -> dict[str, Any]:
        """Add or update a symbol in the user's watchlist."""
        clean = symbol.strip().upper()
        if not orchestrator.market_provider.get_quote(clean):
            raise HTTPException(status_code=404, detail=f"Unknown symbol: {clean}")
        body = req or WatchlistRequest()
        item = repository.upsert_watchlist(
            WatchlistItem(symbol=clean, note=body.note, target_price=body.target_price)
        )
        return item.model_dump(mode="json")

    @app.delete("/api/watchlist/{symbol}")
    def remove_watchlist(symbol: str) -> dict[str, Any]:
        """Remove a symbol from the watchlist."""
        removed = repository.remove_watchlist(symbol.strip().upper())
        return {"removed": removed, "symbol": symbol.strip().upper()}

    # --- Approval-Gated Order Proposals ---

    @app.get("/api/orders/proposals")
    def list_proposals(status: str | None = Query(default=None)) -> dict[str, Any]:
        """List order proposals newest first."""
        items = repository.list_proposals(status=status)
        return {"count": len(items), "items": [p.model_dump(mode="json") for p in items]}

    @app.post("/api/orders/proposals")
    def create_proposal(req: CreateProposalRequest) -> dict[str, Any]:
        """Create a PENDING_APPROVAL buy/sell proposal evaluated by TFSA guardrails."""
        try:
            proposal = orchestrator.create_order_proposal(
                symbol=req.symbol,
                side=req.side,
                quantity=req.quantity,
                order_type=req.order_type,
                limit_price=req.limit_price,
                requires_new_contribution=req.requires_new_contribution,
                user_note=req.user_note,
            )
        except ProposalError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        if notifier.get_settings().notify_on_proposal:
            notifier.send_alert(
                "새 주문 승인 요청",
                f"{proposal.symbol} {proposal.side.value} {proposal.quantity:g}주 "
                f"(예상 ${proposal.estimated_total_cad:,.2f} CAD, 가드레일 {proposal.guardrail.status.value})",
                proposal_id=proposal.proposal_id,
            )
        return proposal.model_dump(mode="json")

    @app.post("/api/orders/proposals/{proposal_id}/decision")
    def decide_proposal(proposal_id: str, req: ProposalDecisionRequest) -> dict[str, Any]:
        """Explicitly APPROVE or REJECT an order proposal."""
        try:
            proposal = orchestrator.decide_proposal(
                proposal_id=proposal_id,
                decision=req.decision,
                note=req.note,
            )
        except ProposalError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return proposal.model_dump(mode="json")

    @app.post("/api/orders/proposals/{proposal_id}/execute")
    def execute_proposal(proposal_id: str) -> dict[str, Any]:
        """Execute an explicitly APPROVED order after verifying its immutable fingerprint."""
        try:
            proposal = orchestrator.execute_proposal(proposal_id=proposal_id)
        except ProposalError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return proposal.model_dump(mode="json")

    # --- Audit, Settings & Broker Connections ---

    @app.get("/api/audit")
    def list_audit_logs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        """Return immutable audit log and approval events."""
        logs = repository.list_audit_logs(limit=limit)
        approvals = repository.list_approval_events()
        return {
            "logs": [l.model_dump(mode="json") for l in logs],
            "approval_events": [a.model_dump(mode="json") for a in approvals],
        }

    @app.get("/api/settings")
    def get_portfolio_settings() -> dict[str, Any]:
        """Return runtime TFSA guardrails and execution settings."""
        return repository.get_portfolio_settings().model_dump(mode="json")

    @app.put("/api/settings")
    def update_portfolio_settings(req: PortfolioSettings) -> dict[str, Any]:
        """Update runtime TFSA guardrails and re-score recommendations."""
        saved = orchestrator.update_settings(req)
        return saved.model_dump(mode="json")

    @app.get("/api/connections")
    def list_connections() -> dict[str, Any]:
        """List sanitized broker connection status."""
        return {
            "wealthsimple": orchestrator.broker.connection_status(),
            "stored": orchestrator.connections.list_connections(),
        }

    @app.post("/api/connections/wealthsimple")
    def save_wealthsimple_connection(req: WealthsimpleConnectionRequest) -> dict[str, Any]:
        """Save encrypted SnapTrade/Wealthsimple credentials."""
        saved = orchestrator.connections.save_wealthsimple_connection(
            snaptrade_client_id=req.snaptrade_client_id,
            snaptrade_consumer_key=req.snaptrade_consumer_key,
            snaptrade_user_id=req.snaptrade_user_id,
            snaptrade_user_secret=req.snaptrade_user_secret,
            wealthsimple_account_id=req.wealthsimple_account_id,
            live_enabled=req.live_enabled,
        )
        return saved

    @app.post("/api/connections/wealthsimple/register")
    def register_snaptrade_user(req: SnapTradeRegisterRequest | None = None) -> dict[str, Any]:
        """Register SnapTrade user and persist encrypted user_secret."""
        try:
            body = req or SnapTradeRegisterRequest()
            return orchestrator.connections.register_snaptrade_user(user_id=body.user_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/connections/wealthsimple/portal")
    def get_wealthsimple_portal(req: SnapTradePortalRequest | None = None) -> dict[str, str]:
        """Generate a SnapTrade Connection Portal URL for Wealthsimple OAuth login."""
        try:
            body = req or SnapTradePortalRequest()
            return orchestrator.connections.get_wealthsimple_portal_url(
                trade_enabled=body.trade_enabled,
                custom_redirect=body.custom_redirect,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/connections/wealthsimple/accounts")
    def list_wealthsimple_accounts() -> dict[str, Any]:
        """List connected Wealthsimple accounts from SnapTrade."""
        try:
            accounts = orchestrator.connections.list_wealthsimple_accounts()
            return {"count": len(accounts), "accounts": accounts}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/connections/wealthsimple/select-account")
    def select_wealthsimple_account(req: SelectAccountRequest) -> dict[str, Any]:
        """Bind a specific Wealthsimple TFSA account_id."""
        try:
            return orchestrator.connections.select_wealthsimple_account(req.account_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Live AI Model Sync & Hierarchical Fund Manager Mode ---

    @app.get("/api/ai/models")
    def list_live_ai_models(force: bool = Query(default=False)) -> dict[str, Any]:
        """Dynamically query live available AI models across configured providers."""
        providers = ai_registry.sync_all(force=force)
        return {
            "providers": [p.model_dump(mode="json") for p in providers],
        }

    @app.get("/api/ai/credentials")
    def get_ai_credentials() -> dict[str, Any]:
        """Return sanitized AI provider API key connection status."""
        return ai_registry.get_credentials_status()

    @app.put("/api/ai/credentials")
    def save_ai_credentials(req: AICredentialsRequest) -> dict[str, Any]:
        """Encrypt & store AI API keys and immediately resync live available models."""
        cred_status = ai_registry.save_credentials(
            gemini_api_key=req.gemini_api_key,
            openai_api_key=req.openai_api_key,
            anthropic_api_key=req.anthropic_api_key,
            ollama_base_url=req.ollama_base_url,
            clear_gemini=req.clear_gemini,
            clear_openai=req.clear_openai,
            clear_anthropic=req.clear_anthropic,
        )
        providers = ai_registry.sync_all(force=True)
        return {
            "credentials": cred_status,
            "providers": [p.model_dump(mode="json") for p in providers],
        }

    @app.get("/api/fund-managers")
    def get_fund_managers_state() -> dict[str, Any]:
        """Return Chief CIO config, subordinate agents, consultations, and supervision events."""
        return fm_engine.get_state()

    @app.get("/api/fund-managers/teams")
    def list_active_fund_manager_teams() -> dict[str, Any]:
        """List active concurrent teams with live aggregated equity & drawdown metrics."""
        return {"teams": fm_engine.list_active_teams()}

    @app.post("/api/fund-managers/teams/{team_instance_id}/run-cycle")
    def run_team_cycle(team_instance_id: str) -> dict[str, Any]:
        """Run 6-stage consultation and execution cycle scoped to a single team."""
        try:
            res = fm_engine.run_cycle(team_id=team_instance_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/teams/{team_instance_id}/status")
    def update_team_status(team_instance_id: str, req: AgentStatusUpdateRequest) -> dict[str, Any]:
        """Pause or resume an entire concurrent team and all its member agents."""
        try:
            res = fm_engine.set_team_status(team_instance_id, req.status)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.delete("/api/fund-managers/teams/{team_instance_id}")
    def delete_fund_manager_team(team_instance_id: str) -> dict[str, Any]:
        """Disband a concurrent team and remove all agents belonging to it."""
        if not fm_engine.delete_team(team_instance_id):
            raise HTTPException(status_code=404, detail=f"Team not found: {team_instance_id}")
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return {"deleted": True, "team_instance_id": team_instance_id}

    @app.get("/api/fund-managers/team-presets")
    def list_fund_manager_team_presets() -> dict[str, Any]:
        """Return curated multi-manager team presets for one-click portfolio team setup."""
        return {"team_presets": fm_engine.list_team_presets()}

    @app.post("/api/fund-managers/team-presets/{team_id}/apply")
    def apply_fund_manager_team_preset(
        team_id: str,
        req: ApplyTeamPresetRequest | None = None,
    ) -> dict[str, Any]:
        """Apply a curated team preset (replace desk or add concurrently) keeping AI models."""
        body = req or ApplyTeamPresetRequest()
        try:
            res = fm_engine.apply_team_preset(
                team_id,
                total_budget_cad=body.total_budget_cad,
                mode=body.mode,
                custom_name=body.team_name,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.get("/api/fund-managers/presets")
    def list_fund_manager_presets() -> dict[str, Any]:
        """Return curated TFSA Fund Manager presets for one-click hiring."""
        return {"presets": fm_engine.list_presets()}

    @app.post("/api/fund-managers/presets/add-all-missing")
    def add_all_missing_preset_managers() -> dict[str, Any]:
        """Add every curated preset manager not yet present in the active roster."""
        added = fm_engine.add_missing_presets()
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return {
            "added_count": len(added),
            "added": [a.model_dump(mode="json") for a in added],
        }

    @app.post("/api/fund-managers/presets/{preset_id}/add")
    def add_preset_manager(preset_id: str) -> dict[str, Any]:
        """Create and add a subordinate fund manager from a curated preset."""
        try:
            agent = fm_engine.add_preset_agent(preset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return agent.model_dump(mode="json")

    @app.delete("/api/fund-managers/presets/{preset_id}")
    def delete_discovered_preset_route(preset_id: str) -> dict[str, Any]:
        """Delete a Chief-discovered preset from the recommended library."""
        if not fm_engine.delete_discovered_preset(preset_id):
            raise HTTPException(status_code=404, detail=f"Discovered preset not found: {preset_id}")
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return {"deleted": True, "preset_id": preset_id}

    @app.delete("/api/fund-managers/team-presets/{team_id}")
    def delete_discovered_team_preset_route(team_id: str) -> dict[str, Any]:
        """Delete a Chief-discovered team preset from the team catalog."""
        if not fm_engine.delete_discovered_team_preset(team_id):
            raise HTTPException(status_code=404, detail=f"Discovered team preset not found: {team_id}")
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return {"deleted": True, "team_id": team_id}

    @app.post("/api/fund-managers/chief/talent-review")
    def run_chief_talent_review() -> dict[str, Any]:
        """Trigger Chief CIO performance evaluation, underperformer firing, auto-hiring, and preset/team discovery now."""
        res = fm_engine.run_talent_review(force=True)
        paper_rep = paper_lab.run_paper_talent_review()
        auto_launched = _auto_launch_discovered_team_in_paper(res.get("discovered_team_preset"))
        res["paper_replacements"] = paper_rep
        res["paper_auto_launched"] = auto_launched
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        if paper_rep.get("replaced_count", 0) > 0 or auto_launched:
            _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.put("/api/fund-managers/chief")
    def update_chief_config(req: ChiefAgentConfig) -> dict[str, Any]:
        """Update Chief CIO supervision configuration."""
        saved = repository.save_chief_config(req)
        return saved.model_dump(mode="json")

    @app.put("/api/fund-managers/desk")
    def update_desk_config(req: InstitutionalDeskConfig) -> dict[str, Any]:
        """Update institutional Risk, Compliance, Research Analyst, and Execution Trader desk config."""
        saved = repository.save_desk_config(req)
        return saved.model_dump(mode="json")

    @app.post("/api/fund-managers/agents")
    def create_fund_manager_agent(req: CreateOrUpdateAgentRequest) -> dict[str, Any]:
        """Create a new subordinate fund manager agent with an allocated CAD/USD budget."""
        team_obj = repository.get_team(req.team_id) if req.team_id else None
        resolved_team_name = team_obj.name if team_obj else req.team_name.strip()
        agent = FundManagerAgent(
            name=req.name.strip(),
            team_id=req.team_id.strip(),
            team_name=resolved_team_name,
            personality=req.personality,
            ai_provider=req.ai_provider.strip() or "deterministic",
            ai_model=req.ai_model.strip(),
            budget_currency=req.budget_currency,
            allocated_budget=req.allocated_budget,
            cash_balance=req.allocated_budget,
            total_value=req.allocated_budget,
            peak_value=req.allocated_budget,
            max_drawdown_pct=req.max_drawdown_pct,
            max_single_trade_pct=req.max_single_trade_pct,
            max_daily_trades=req.max_daily_trades,
            min_recommendation_score=req.min_recommendation_score,
            allowed_asset_types=req.allowed_asset_types,
            allowed_currencies=req.allowed_currencies,
            execution_policy=req.execution_policy,
            custom_instructions=req.custom_instructions.strip(),
        )
        repository.save_agent(agent)
        return agent.model_dump(mode="json")

    @app.put("/api/fund-managers/agents/{agent_id}")
    def update_fund_manager_agent(agent_id: str, req: CreateOrUpdateAgentRequest) -> dict[str, Any]:
        """Update an existing subordinate fund manager agent's settings and budget."""
        agent = repository.get_agent(agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
        budget_delta = req.allocated_budget - agent.allocated_budget
        team_obj = repository.get_team(req.team_id) if req.team_id else None
        agent.name = req.name.strip()
        agent.team_id = req.team_id.strip()
        agent.team_name = team_obj.name if team_obj else req.team_name.strip()
        agent.personality = req.personality
        agent.ai_provider = req.ai_provider.strip() or "deterministic"
        agent.ai_model = req.ai_model.strip()
        agent.budget_currency = req.budget_currency
        agent.allocated_budget = req.allocated_budget
        agent.cash_balance = round(max(0.0, agent.cash_balance + budget_delta), 2)
        agent.max_drawdown_pct = req.max_drawdown_pct
        agent.max_single_trade_pct = req.max_single_trade_pct
        agent.max_daily_trades = req.max_daily_trades
        agent.min_recommendation_score = req.min_recommendation_score
        agent.allowed_asset_types = req.allowed_asset_types
        agent.allowed_currencies = req.allowed_currencies
        agent.execution_policy = req.execution_policy
        agent.custom_instructions = req.custom_instructions.strip()
        usd_cad = orchestrator.market_provider.get_usd_cad_rate()
        fm_engine.mark_to_market(agent, usd_cad)
        repository.save_agent(agent)
        return agent.model_dump(mode="json")

    @app.delete("/api/fund-managers/agents/{agent_id}")
    def delete_fund_manager_agent(agent_id: str) -> dict[str, Any]:
        """Delete a subordinate fund manager agent."""
        deleted = repository.delete_agent(agent_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
        return {"deleted": True, "agent_id": agent_id}

    @app.post("/api/fund-managers/agents/{agent_id}/status")
    def set_agent_status(agent_id: str, req: AgentStatusUpdateRequest) -> dict[str, Any]:
        """Pause, resume, or suspend a subordinate agent."""
        agent = repository.get_agent(agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Agent not found: {agent_id}")
        agent.status = req.status
        if req.status == AgentStatus.ACTIVE:
            agent.suspended_reason = ""
            agent.consecutive_rejections = 0
            agent.trades_today = 0
            agent.peak_value = max(agent.total_value, agent.allocated_budget)
        elif req.reason:
            agent.suspended_reason = req.reason
        repository.save_agent(agent)
        repository.save_supervision_event(
            ChiefSupervisionEvent(
                agent_id=agent.agent_id,
                agent_name=agent.name,
                event_type=f"MANUAL_STATUS_{req.status.value}",
                reason=req.reason or f"운영자/대장에 의한 상태 변경: {req.status.value}",
            )
        )
        return agent.model_dump(mode="json")

    @app.post("/api/fund-managers/run-cycle")
    def run_fund_manager_cycle(req: RunCycleRequest | None = None) -> dict[str, Any]:
        """Run Chief supervision + subordinate consultation + execution cycle immediately."""
        body = req or RunCycleRequest()
        try:
            result = fm_engine.run_cycle(agent_id=body.agent_id, team_id=body.team_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event(
            {
                "type": "fund_managers_updated",
                "updated_at": utc_now().isoformat(),
                "consultations_count": result["consultations_count"],
                "supervision_events_count": result["supervision_events_count"],
            }
        )
        return result

    @app.post("/api/fund-managers/reallocate")
    def reallocate_fund_manager_capital() -> dict[str, Any]:
        """Chief CIO reallocates up to 10% free cash from laggards to top-performing PM."""
        res = fm_engine.reallocate_capital()
        _broadcast_event({"type": "fund_managers_updated", "updated_at": utc_now().isoformat()})
        return res

    # --- Fund Manager Paper Testing Lab & Adaptive Learning ---

    @app.get("/api/fund-managers/paper-test")
    def get_paper_lab_state() -> dict[str, Any]:
        """Return active sandbox paper session, archived test reports, and learned memory."""
        return paper_lab.get_overview_state()

    @app.post("/api/fund-managers/paper-test/start")
    def start_paper_test(req: PaperStartRequest | None = Body(default=None)) -> dict[str, Any]:
        """Start a sandboxed live-forward paper trading test across the current or selected PM team."""
        body = req or PaperStartRequest()
        try:
            sess = paper_lab.start_session(
                name=body.name,
                initial_capital_cad=body.initial_capital_cad,
                benchmark_symbol=body.benchmark_symbol,
                team_id=body.team_id,
                team_preset_id=body.team_preset_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return sess.model_dump(mode="json")

    @app.post("/api/fund-managers/paper-test/start-all-teams")
    def start_all_teams_paper_test(
        req: PaperAllTeamsStartRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        """Start concurrent live-forward paper test sessions across all active or preset teams."""
        body = req or PaperAllTeamsStartRequest()
        sessions = paper_lab.start_all_teams_sessions(
            initial_capital_cad=body.initial_capital_cad,
            benchmark_symbol=body.benchmark_symbol,
            scope=body.scope,
        )
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return {
            "count": len(sessions),
            "sessions": [s.model_dump(mode="json") for s in sessions],
        }

    @app.post("/api/fund-managers/paper-test/step")
    def step_paper_test(req: PaperStepRequest | None = Body(default=None)) -> dict[str, Any]:
        """Advance an active forward paper trading session by one evaluation cycle."""
        body = req or PaperStepRequest()
        sess = paper_lab.step_forward_session(session_id=body.session_id or None)
        if sess is None:
            raise HTTPException(status_code=404, detail="진행 중인 모의투자 테스트가 없습니다.")
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return sess.model_dump(mode="json")

    @app.post("/api/fund-managers/paper-test/step-all")
    def step_all_paper_tests() -> dict[str, Any]:
        """Advance all running concurrent live-forward paper test sessions by one cycle."""
        sessions = paper_lab.step_all_forward_sessions()
        if not sessions:
            raise HTTPException(status_code=404, detail="진행 중인 모의투자 테스트가 없습니다.")
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return {
            "count": len(sessions),
            "sessions": [s.model_dump(mode="json") for s in sessions],
        }

    @app.post("/api/fund-managers/paper-test/finish")
    def finish_paper_test(req: PaperFinishRequest | None = Body(default=None)) -> dict[str, Any]:
        """Finalize an active paper test, learn outcomes, build evaluation report, and archive it."""
        body = req or PaperFinishRequest()
        try:
            res = paper_lab.finish_session(
                apply_learning=body.apply_learning,
                session_id=body.session_id or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if body.send_notification:
            rep = res["report"]
            notifier.send_alert(
                "MapleFolio 모의투자 종료 리포트",
                f"적합도: {rep['readiness_verdict']} ({rep['readiness_score']}점) | 수익률: {rep['total_return_pct']:+.2f}% (알파 {rep['alpha_pct']:+.2f}%)",
            )
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/paper-test/finish-all")
    def finish_all_paper_tests(req: PaperFinishRequest | None = Body(default=None)) -> dict[str, Any]:
        """Finalize all running live paper test sessions and generate a ranked comparison table."""
        body = req or PaperFinishRequest()
        try:
            res = paper_lab.finish_all_sessions(apply_learning=body.apply_learning)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/paper-test/replay")
    def run_paper_historical_replay(req: PaperReplayRequest | None = Body(default=None)) -> dict[str, Any]:
        """Run an instant multi-day historical replay test of a selected or full PM team."""
        body = req or PaperReplayRequest()
        try:
            res = paper_lab.run_historical_replay(
                name=body.name,
                initial_capital_cad=body.initial_capital_cad,
                days=body.days,
                benchmark_symbol=body.benchmark_symbol,
                apply_learning=body.apply_learning,
                team_id=body.team_id,
                team_preset_id=body.team_preset_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if body.send_notification:
            rep = res["report"]
            notifier.send_alert(
                "MapleFolio 고속 모의검증 리포트",
                f"적합도: {rep['readiness_verdict']} ({rep['readiness_score']}점) | 수익률: {rep['total_return_pct']:+.2f}%",
            )
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/paper-test/replay-all-teams")
    def run_all_teams_paper_replay(
        req: PaperAllTeamsReplayRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        """Run historical replay across every active team or all 5 team presets and rank results."""
        body = req or PaperAllTeamsReplayRequest()
        res = paper_lab.run_all_teams_replay(
            initial_capital_cad=body.initial_capital_cad,
            days=body.days,
            benchmark_symbol=body.benchmark_symbol,
            scope=body.scope,
            apply_learning=body.apply_learning,
        )
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/paper-test/yearly-stress-test")
    def run_yearly_stress_test_route(
        req: PaperYearlyStressRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        """Run year-by-year historical stress test (e.g. 1996-2026) with optional time-decay learning."""
        body = req or PaperYearlyStressRequest()
        try:
            res = paper_lab.run_yearly_stress_test(
                start_year=body.start_year,
                end_year=body.end_year,
                initial_capital_cad=body.initial_capital_cad,
                benchmark_symbol=body.benchmark_symbol,
                team_id=body.team_id,
                team_preset_id=body.team_preset_id,
                apply_learning=body.apply_learning,
                use_time_decay=body.use_time_decay,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.get("/api/fund-managers/paper-test/reports/{session_id}/markdown")
    def download_paper_report_markdown(session_id: str) -> Response:
        """Download completed paper test summary report as Markdown."""
        sess = paper_lab.get_session_by_id(session_id)
        if sess is None or sess.report is None:
            raise HTTPException(status_code=404, detail="모의투자 리포트를 찾을 수 없습니다.")
        return Response(
            content=sess.report.markdown_report,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename=maple-paper-report-{session_id}.md"},
        )

    @app.put("/api/fund-managers/paper-test/learning")
    def toggle_paper_learning(req: LearningToggleRequest) -> dict[str, Any]:
        """Update adaptive learning toggle and periodic auto-learning schedule."""
        return paper_lab.update_learning_settings(
            enabled=req.enabled,
            auto_learn_enabled=req.auto_learn_enabled,
            auto_learn_interval_days=req.auto_learn_interval_days,
            auto_learn_window_days=req.auto_learn_window_days,
            auto_learn_benchmark=req.auto_learn_benchmark,
        ).model_dump(mode="json")

    @app.post("/api/fund-managers/paper-test/learning/run-now")
    def run_scheduled_learning_now() -> dict[str, Any]:
        """Immediately execute the scheduled recent-market replay learning cycle."""
        res = paper_lab.run_scheduled_learning(force=True)
        _broadcast_event({"type": "paper_lab_updated", "updated_at": utc_now().isoformat()})
        return res

    @app.post("/api/fund-managers/paper-test/learning/reset")
    def reset_paper_learning() -> dict[str, Any]:
        """Clear accumulated adaptive learning memory."""
        return paper_lab.reset_learning_memory().model_dump(mode="json")

    @app.put("/api/fund-managers/paper-test/auto-step")
    def update_paper_auto_step(req: PaperAutoStepConfig) -> dict[str, Any]:
        """Configure hybrid 2-tier auto-step schedule (regular interval + urgent market trigger)."""
        return paper_lab.save_auto_step_config(req).model_dump(mode="json")

    # --- Market Search, Custom Universe & Economic Calendar ---

    @app.get("/api/market/search")
    def search_market_tickers(q: str = Query(default="", min_length=1)) -> dict[str, Any]:
        """Search TSX / US tickers via Yahoo Finance or local fallback."""
        results = orchestrator.market_provider.search_tickers(q)
        return {"count": len(results), "items": results}

    @app.post("/api/market/universe")
    def add_custom_universe_ticker(req: CustomTickerRequest) -> dict[str, Any]:
        """Add a custom ticker into the TFSA scoring universe and refresh recommendations."""
        quote = orchestrator.market_provider.add_custom_ticker(
            symbol=req.symbol,
            name=req.name,
            exchange=req.exchange,
            asset_type=req.asset_type,
            currency=req.currency,
            sector=req.sector,
            dividend_yield_pct=req.dividend_yield_pct,
            mer_pct=req.mer_pct,
        )
        orchestrator.refresh_market_and_recommendations(force_live=False)
        return quote.model_dump(mode="json")

    @app.delete("/api/market/universe/{symbol}")
    def delete_custom_universe_ticker(symbol: str) -> dict[str, Any]:
        """Remove a user-added custom ticker."""
        deleted = repository.delete_custom_quote(symbol)
        return {"deleted": deleted, "symbol": symbol.strip().upper()}

    @app.get("/api/market/calendar")
    def get_market_calendar() -> dict[str, Any]:
        """Return upcoming macro (BoC, Fed, CPI) and earnings/dividend calendar events."""
        snap = orchestrator.get_portfolio_snapshot()
        tracked = [p.symbol for p in snap.positions] + ["NVDA", "RY.TO", "XEI.TO", "CASH.TO"]
        events = tfsa_planner.get_event_calendar(tracked)
        return {"count": len(events), "events": [e.model_dump(mode="json") for e in events]}

    # --- Analytics, Backtest & Monte Carlo ---

    @app.get("/api/analytics/portfolio")
    def get_portfolio_analytics() -> dict[str, Any]:
        """Return portfolio currency/sector/asset breakdowns and equity curve history."""
        snap = orchestrator.get_portfolio_snapshot()
        repository.save_equity_snapshot(snap.total_equity_cad, snap.total_equity_cad)
        return analytics.get_portfolio_breakdown(snap)

    @app.post("/api/analytics/backtest")
    def run_backtest(req: BacktestRequest) -> dict[str, Any]:
        """Run historical portfolio backtest vs benchmark (e.g. XEQT.TO)."""
        return analytics.run_backtest(
            weights=req.weights,
            initial_capital_cad=req.initial_capital_cad,
            benchmark=req.benchmark,
            range_str=req.range_str,
        )

    @app.post("/api/analytics/monte-carlo")
    def run_monte_carlo(req: BacktestRequest) -> dict[str, Any]:
        """Run Monte Carlo future wealth distribution simulation."""
        return analytics.run_monte_carlo(
            weights=req.weights,
            initial_capital_cad=req.initial_capital_cad,
            days=req.horizon_days,
        )

    # --- TFSA Rebalancer, Dividend/DRIP & Contribution Ledger ---

    @app.get("/api/tfsa/targets")
    def get_tfsa_targets() -> dict[str, Any]:
        """Return saved target allocation weights."""
        items = repository.get_target_allocations()
        return {"items": [i.model_dump(mode="json") for i in items]}

    @app.put("/api/tfsa/targets")
    def save_tfsa_targets(items: list[TargetAllocationItem]) -> dict[str, Any]:
        """Save target allocation weights."""
        saved = repository.save_target_allocations(items)
        return {"items": [i.model_dump(mode="json") for i in saved]}

    @app.post("/api/tfsa/rebalance")
    def preview_tfsa_rebalance(req: RebalanceRequest | None = None) -> dict[str, Any]:
        """Calculate exact BUY/SELL shares needed to reach target portfolio allocation."""
        body = req or RebalanceRequest()
        snap = orchestrator.get_portfolio_snapshot()
        targets = repository.get_target_allocations()
        universe_map = {q.symbol: q for q in orchestrator.market_provider.list_universe()}
        return tfsa_planner.compute_rebalance_plan(
            snap, targets, universe_map, extra_cash_cad=body.extra_cash_cad
        )

    @app.post("/api/tfsa/rebalance/propose")
    def queue_tfsa_rebalance_proposals(req: RebalanceRequest | None = None) -> dict[str, Any]:
        """Create human-approval order proposals for actionable rebalance trades."""
        plan = preview_tfsa_rebalance(req)
        created: list[dict[str, Any]] = []
        for act in plan["actions"]:
            if act["side"] in {"BUY", "SELL"} and act["shares"] >= 1.0:
                try:
                    prop = orchestrator.create_order_proposal(
                        symbol=act["symbol"],
                        side=OrderSide(act["side"]),
                        quantity=act["shares"],
                        user_note=f"목표 비중 리밸런싱 ({act['current_pct']}% → {act['target_pct']}%)",
                    )
                    created.append(prop.model_dump(mode="json"))
                except ProposalError:
                    continue
        return {"created_count": len(created), "proposals": created}

    @app.get("/api/tfsa/dividends")
    def get_tfsa_dividends() -> dict[str, Any]:
        """Return projected annual/monthly TFSA dividends, US 15% withholding drag, and 5yr DRIP."""
        snap = orchestrator.get_portfolio_snapshot()
        universe_map = {q.symbol: q for q in orchestrator.market_provider.list_universe()}
        return tfsa_planner.compute_dividend_projection(snap, universe_map)

    @app.get("/api/tfsa/ledger")
    def get_tfsa_ledger() -> dict[str, Any]:
        """List TFSA contribution/withdrawal transactions and CRA room/penalty projections."""
        txs = repository.list_tfsa_txs()
        ps = repository.get_portfolio_settings()
        summary = tfsa_planner.compute_tfsa_room_summary(ps, txs)
        return {
            "summary": summary,
            "transactions": [t.model_dump(mode="json") for t in txs],
        }

    @app.post("/api/tfsa/ledger")
    def add_tfsa_ledger_tx(tx: TFSATransaction) -> dict[str, Any]:
        """Record a TFSA contribution or withdrawal."""
        tx.tx_type = tx.tx_type.strip().upper()
        if tx.tx_type not in {"CONTRIBUTION", "WITHDRAWAL"}:
            raise HTTPException(status_code=400, detail="tx_type must be CONTRIBUTION or WITHDRAWAL")
        saved = repository.save_tfsa_tx(tx)
        return saved.model_dump(mode="json")

    @app.delete("/api/tfsa/ledger/{tx_id}")
    def delete_tfsa_ledger_tx(tx_id: str) -> dict[str, Any]:
        """Delete a TFSA ledger entry."""
        return {"deleted": repository.delete_tfsa_tx(tx_id), "tx_id": tx_id}

    # --- Multi-Channel Notifications, Briefing & Remote Telegram Approval ---

    @app.get("/api/notifications/settings")
    def get_notification_settings() -> dict[str, Any]:
        """Return sanitized notification channel settings."""
        return notifier.get_settings().model_dump(mode="json")

    @app.put("/api/notifications/settings")
    def save_notification_settings(req: NotificationUpdateRequest) -> dict[str, Any]:
        """Persist encrypted Telegram/Discord/Slack notification settings."""
        saved = notifier.save_settings(
            telegram_bot_token=req.telegram_bot_token,
            telegram_chat_id=req.telegram_chat_id,
            discord_webhook_url=req.discord_webhook_url,
            slack_webhook_url=req.slack_webhook_url,
            notify_on_proposal=req.notify_on_proposal,
            notify_on_suspension=req.notify_on_suspension,
            notify_on_price_alert=req.notify_on_price_alert,
            daily_briefing_enabled=req.daily_briefing_enabled,
        )
        return saved.model_dump(mode="json")

    @app.post("/api/notifications/test")
    def send_test_notification() -> dict[str, Any]:
        """Send a test alert across configured channels."""
        return notifier.send_alert(
            "MapleFolio 연결 테스트",
            "Telegram/Discord/Slack 알림 연동이 정상 작동 중입니다.",
        )

    @app.post("/api/notifications/briefing")
    def generate_and_send_daily_briefing() -> dict[str, Any]:
        """Build Korean daily briefing and deliver to configured channels."""
        overview, recs = orchestrator.ensure_seeded_intelligence()
        snap = orchestrator.get_portfolio_snapshot()
        fm_state = fm_engine.get_state()
        briefing = notifier.build_daily_briefing(overview, snap, recs, fm_state)
        delivery = notifier.send_alert("MapleFolio 데일리 브리핑", briefing)
        return {"briefing": briefing, "delivery": delivery}

    def _get_remote_emergency_token() -> str:
        stored = repository.get_broker_connection("emergency_remote", include_secrets=True) or {}
        return str((stored.get("credentials") or {}).get("token") or "").strip()

    def _rotate_remote_emergency_token() -> str:
        new_tok = secrets.token_urlsafe(24)
        repository.upsert_broker_connection(
            broker="emergency_remote",
            auth_mode="TOKEN",
            status="CONFIGURED",
            credentials={"token": new_tok},
            metadata={"rotated_at": utc_now().isoformat()},
        )
        return new_tok

    def _emergency_status_payload(ps: PortfolioSettings | None = None) -> dict[str, Any]:
        cur = ps or repository.get_portfolio_settings()
        return {
            "active": cur.emergency_stop,
            "reason": cur.emergency_stop_reason,
            "source": cur.emergency_stop_source,
            "activated_at": cur.emergency_stop_at.isoformat() if cur.emergency_stop_at else None,
            "remote_token_configured": bool(_get_remote_emergency_token()),
            "dry_run": cur.dry_run,
            "live_trading_enabled": cur.live_trading_enabled,
        }

    def _activate_emergency_stop(reason: str, source: str) -> dict[str, Any]:
        clean_reason = reason.strip() or "사용자 비상 종료 요청"
        clean_source = source.strip().upper() or "DASHBOARD"
        ps = repository.get_portfolio_settings()
        ps.emergency_stop = True
        ps.emergency_stop_reason = clean_reason
        ps.emergency_stop_source = clean_source
        ps.emergency_stop_at = utc_now()
        ps.dry_run = True
        ps.live_trading_enabled = False
        repository.save_portfolio_settings(ps)

        chief = repository.get_chief_config()
        if chief.fund_manager_mode_enabled:
            chief.fund_manager_mode_enabled = False
            repository.save_chief_config(chief)

        paused_agents = 0
        for ag in repository.list_agents():
            if ag.status == AgentStatus.ACTIVE:
                ag.status = AgentStatus.PAUSED
                ag.suspended_reason = f"비상 종료 발동 ({clean_source}): {clean_reason}"
                repository.save_agent(ag)
                paused_agents += 1

        cancelled_proposals = 0
        for prop in repository.list_proposals():
            if prop.status in {ProposalStatus.PENDING_APPROVAL, ProposalStatus.APPROVED}:
                prop.status = ProposalStatus.REJECTED
                prop.execution_message = f"비상 종료로 자동 취소 ({clean_source})"
                repository.save_proposal(prop)
                cancelled_proposals += 1

        repository.append_audit_log(
            AuditLogEntry(
                event_type="EMERGENCY_STOP_ACTIVATED",
                summary=(
                    f"비상 종료 발동 ({clean_source}): {clean_reason} · "
                    f"에이전트 {paused_agents}개 중지, 대기/승인 주문 {cancelled_proposals}건 취소, DRY-RUN 강제 전환"
                ),
                details={
                    "source": clean_source,
                    "reason": clean_reason,
                    "paused_agents": paused_agents,
                    "cancelled_proposals": cancelled_proposals,
                },
            )
        )
        _broadcast_event(
            {
                "type": "emergency_stop_updated",
                "active": True,
                "source": clean_source,
                "reason": clean_reason,
                "updated_at": utc_now().isoformat(),
            }
        )
        notifier.send_alert(
            "🚨 MapleFolio 비상 종료 발동",
            f"경로: {clean_source}\n사유: {clean_reason}\n중지된 PM: {paused_agents}개 / 취소된 주문: {cancelled_proposals}건\n모든 실거래 및 자동 운용이 즉시 차단되었습니다.",
        )
        return {
            **_emergency_status_payload(ps),
            "paused_agents": paused_agents,
            "cancelled_proposals": cancelled_proposals,
        }

    def _resume_emergency_stop(note: str, reactivate_agents: bool) -> dict[str, Any]:
        ps = repository.get_portfolio_settings()
        ps.emergency_stop = False
        ps.emergency_stop_reason = ""
        ps.emergency_stop_source = ""
        ps.emergency_stop_at = None
        ps.dry_run = True
        ps.live_trading_enabled = False
        repository.save_portfolio_settings(ps)

        reactivated = 0
        if reactivate_agents:
            for ag in repository.list_agents():
                if ag.status == AgentStatus.PAUSED and "비상 종료 발동" in (ag.suspended_reason or ""):
                    ag.status = AgentStatus.ACTIVE
                    ag.suspended_reason = ""
                    repository.save_agent(ag)
                    reactivated += 1

        clean_note = note.strip() or "사용자 비상 종료 해제"
        repository.append_audit_log(
            AuditLogEntry(
                event_type="EMERGENCY_STOP_RESUMED",
                summary=f"비상 종료 해제 ({clean_note}) · 안전을 위해 DRY-RUN 모드 유지, 재개 PM {reactivated}개",
            )
        )
        _broadcast_event(
            {
                "type": "emergency_stop_updated",
                "active": False,
                "updated_at": utc_now().isoformat(),
            }
        )
        notifier.send_alert(
            "MapleFolio 비상 종료 해제",
            f"사유: {clean_note}\n안전을 위해 DRY-RUN 상태로 복귀했으며, 재개된 PM: {reactivated}개입니다.",
        )
        return {**_emergency_status_payload(ps), "reactivated_agents": reactivated}

    @app.post("/api/notifications/telegram/callback")
    def handle_telegram_callback(req: TelegramCallbackRequest) -> dict[str, Any]:
        """Process Telegram inline button callback (`APPROVE:<id>`, `REJECT:<id>`, or `EMERGENCY_STOP:ALL`)."""
        expected_secret = app_settings.telegram_webhook_secret.strip()
        if expected_secret and req.secret != expected_secret:
            raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret")
        raw_cb = req.callback_data.strip()
        if raw_cb.upper().startswith("EMERGENCY_STOP"):
            return _activate_emergency_stop("Telegram 원격 비상 종료 버튼", source="TELEGRAM")
        if ":" not in raw_cb:
            raise HTTPException(status_code=400, detail="Invalid callback_data format")
        action, prop_id = raw_cb.split(":", 1)
        try:
            prop = orchestrator.decide_proposal(
                proposal_id=prop_id.strip(),
                decision=action.strip().upper(),
                note="Telegram 원격 승인/반려",
            )
        except ProposalError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return prop.model_dump(mode="json")

    @app.get("/api/ops/emergency-stop")
    def get_emergency_stop_status() -> dict[str, Any]:
        """Return current Emergency Kill Switch status and remote token readiness."""
        return _emergency_status_payload()

    @app.post("/api/ops/emergency-stop/activate")
    def activate_emergency_stop(req: EmergencyStopRequest | None = Body(default=None)) -> dict[str, Any]:
        """Activate global Emergency Kill Switch from dashboard or authenticated API client."""
        body = req or EmergencyStopRequest()
        return _activate_emergency_stop(body.reason, body.source or "DASHBOARD")

    @app.post("/api/ops/emergency-stop/resume")
    def resume_emergency_stop(req: EmergencyResumeRequest | None = Body(default=None)) -> dict[str, Any]:
        """Disarm global Emergency Kill Switch safely (stays in DRY-RUN)."""
        body = req or EmergencyResumeRequest()
        return _resume_emergency_stop(body.note, body.reactivate_agents)

    @app.post("/api/ops/emergency-stop/token/rotate")
    def rotate_emergency_remote_token() -> dict[str, Any]:
        """Generate and encrypt a new remote Kill Switch webhook token."""
        tok = _rotate_remote_emergency_token()
        return {"token": tok, "remote_endpoint": "/api/ops/emergency-stop/remote"}

    @app.post("/api/ops/emergency-stop/remote")
    def trigger_remote_emergency_stop(
        request: Request,
        token: str = Query(default=""),
        req: EmergencyStopRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        """Remote Kill Switch endpoint usable with X-Emergency-Token even when PIN lock is enabled."""
        expected = _get_remote_emergency_token()
        provided = (
            request.headers.get("X-Emergency-Token")
            or token
            or (req.token if req else "")
            or ""
        ).strip()
        if not expected or not provided or not hmac.compare_digest(expected, provided):
            raise HTTPException(status_code=403, detail="Invalid or unconfigured remote emergency token")
        reason = (req.reason if req else "") or "원격 토큰 비상 종료 요청"
        return _activate_emergency_stop(reason, source="REMOTE_TOKEN")

    # --- Ops: SQLite ZIP Backup/Restore & Optional PIN Lock ---

    @app.get("/api/ops/backup")
    def download_backup_zip() -> Response:
        """Download a SQLite online backup ZIP (excludes credentials & secrets)."""
        data = create_backup_zip(repository.db_path)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=maple-folio-backup.zip"},
        )

    @app.post("/api/ops/restore")
    async def upload_restore_zip(file: UploadFile = File(...)) -> dict[str, Any]:
        """Validate and restore SQLite database from an uploaded backup ZIP."""
        raw = await file.read()
        try:
            return restore_backup_zip(repository.db_path, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/auth/status")
    def get_auth_status(request: Request) -> dict[str, Any]:
        """Return whether PIN lock is enabled and whether the current session is unlocked."""
        enabled = pin_auth.is_enabled()
        token = request.cookies.get(pin_auth.COOKIE_NAME) or request.headers.get("X-Maple-Session")
        return {"pin_enabled": enabled, "unlocked": pin_auth.verify_session_token(token)}

    @app.post("/api/auth/pin")
    def configure_pin(req: PinRequest, response: Response, request: Request) -> dict[str, Any]:
        """Set or clear (empty pin) the dashboard PIN lock."""
        if pin_auth.is_enabled():
            token = request.cookies.get(pin_auth.COOKIE_NAME) or request.headers.get("X-Maple-Session")
            if not pin_auth.verify_session_token(token):
                raise HTTPException(status_code=401, detail="먼저 현재 PIN으로 잠금을 해제하세요.")
        try:
            enabled = pin_auth.set_pin(req.pin)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if enabled:
            tok = pin_auth.create_session_token()
            response.set_cookie(pin_auth.COOKIE_NAME, tok, httponly=True, samesite="lax")
        else:
            response.delete_cookie(pin_auth.COOKIE_NAME)
        return {"pin_enabled": enabled}

    @app.post("/api/auth/unlock")
    def unlock_dashboard(req: PinRequest, response: Response) -> dict[str, Any]:
        """Verify PIN and issue an HMAC-signed session cookie."""
        if not pin_auth.verify_pin(req.pin):
            raise HTTPException(status_code=401, detail="PIN이 올바르지 않습니다.")
        tok = pin_auth.create_session_token()
        response.set_cookie(pin_auth.COOKIE_NAME, tok, httponly=True, samesite="lax")
        return {"unlocked": True, "session_token": tok}

    @app.post("/api/auth/logout")
    def lock_dashboard(response: Response) -> dict[str, Any]:
        """Clear session cookie to lock the dashboard."""
        response.delete_cookie(pin_auth.COOKIE_NAME)
        return {"unlocked": False}

    return app


app = create_app()
