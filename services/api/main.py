"""FastAPI application exposing market intelligence, recommendations, TFSA guardrails, and approval-gated orders."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from services.api.orchestrator import InvestmentOrchestrator, ProposalError
from services.fund_managers.engine import FundManagerEngine
from services.recommender.model_sync import AIModelRegistry
from shared.config import Settings, get_settings
from shared.schemas import (
    AgentExecutionPolicy,
    AgentPersonality,
    AgentStatus,
    AssetType,
    ChiefAgentConfig,
    ChiefSupervisionEvent,
    Currency,
    FundManagerAgent,
    InstitutionalDeskConfig,
    OrderSide,
    OrderType,
    PortfolioSettings,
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
    personality: AgentPersonality = AgentPersonality.BALANCED
    ai_provider: str = "deterministic"
    ai_model: str = ""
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
    """Optional target agent_id for running a fund manager cycle."""

    agent_id: str | None = None


def create_app(
    settings: Settings | None = None,
    repo: InvestmentRepository | None = None,
    model_registry: AIModelRegistry | None = None,
) -> FastAPI:
    """Create and configure the maple-folio FastAPI application."""
    app_settings = settings or get_settings()
    repository = repo or InvestmentRepository(settings=app_settings)
    orchestrator = InvestmentOrchestrator(repo=repository, settings=app_settings)
    ai_registry = model_registry or AIModelRegistry(settings=app_settings)
    fm_engine = FundManagerEngine(
        repo=repository,
        orchestrator=orchestrator,
        model_registry=ai_registry,
    )

    subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
    sync_state: dict[str, str] = {"last_refreshed_at": ""}

    def _broadcast_event(payload: dict[str, Any]) -> None:
        for queue in list(subscribers):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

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
                    if chief_cfg.fund_manager_mode_enabled:
                        cycle_res = await asyncio.to_thread(fm_engine.run_cycle)
                        _broadcast_event(
                            {
                                "type": "fund_managers_updated",
                                "updated_at": utc_now().isoformat(),
                                "consultations_count": cycle_res["consultations_count"],
                                "supervision_events_count": cycle_res["supervision_events_count"],
                            }
                        )
                    else:
                        await asyncio.to_thread(fm_engine.supervise_all_agents)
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

    @app.get("/api/fund-managers")
    def get_fund_managers_state() -> dict[str, Any]:
        """Return Chief CIO config, subordinate agents, consultations, and supervision events."""
        return fm_engine.get_state()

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
        agent = FundManagerAgent(
            name=req.name.strip(),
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
        agent.name = req.name.strip()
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
        result = fm_engine.run_cycle(agent_id=body.agent_id)
        _broadcast_event(
            {
                "type": "fund_managers_updated",
                "updated_at": utc_now().isoformat(),
                "consultations_count": result["consultations_count"],
                "supervision_events_count": result["supervision_events_count"],
            }
        )
        return result

    return app


app = create_app()
