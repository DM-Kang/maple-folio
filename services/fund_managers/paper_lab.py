"""Sandboxed Fund Manager Paper Trading Lab with historical replay, live forward testing, adaptive learning, and reports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any

from services.api.orchestrator import InvestmentOrchestrator
from services.fund_managers.engine import (
    FundManagerEngine,
    TEAM_PRESET_CATALOG,
    collect_hybrid_urgent_reasons,
    evaluate_hybrid_trigger,
    is_north_american_market_open,
)
from services.market_data.cycle import evaluate_market_cycle
from shared.schemas import (
    SAFE_CASH_SYMBOLS,
    AgentExecutionPolicy,
    AgentLearningMemory,
    AgentPosition,
    AgentStatus,
    AssetQuote,
    AssetType,
    AuditLogEntry,
    ChiefAgentConfig,
    ChiefDecision,
    Currency,
    DeskVerdict,
    FundManagerAgent,
    InstitutionalDeskConfig,
    MarketCyclePhase,
    MarketIndex,
    us_dividend_withholding_ratio,
    MarketOverview,
    MarketRegime,
    NewsItem,
    OrderSide,
    PaperAgentSummary,
    PaperAutoStepConfig,
    PaperEquityPoint,
    PaperSymbolSummary,
    PaperTestModeType,
    PaperTestReport,
    PaperTestSession,
    PaperTestStatus,
    PaperTradeRecord,
    Recommendation,
    SectorTrend,
    Sentiment,
    utc_now,
)
from shared.storage import InvestmentRepository

_ACTIVE_KEY = "fm_paper_active_session"
_ACTIVE_SESSIONS_KEY = "fm_paper_active_sessions"
_HISTORY_KEY = "fm_paper_history"
_LEARNING_KEY = "fm_learning_memory"
_TEAM_COMPARE_KEY = "fm_paper_team_comparison"
_YEARLY_STRESS_KEY = "fm_paper_yearly_stress"
_AUTO_STEP_KEY = "fm_paper_auto_step_config"

_HISTORICAL_PROXIES: dict[str, list[str]] = {
    "VFV.TO": ["SPY"],
    "VOO": ["SPY"],
    "XEQT.TO": ["SPY", "XIU.TO"],
    "QQQM": ["QQQ", "^IXIC"],
    "XEI.TO": ["XIU.TO", "^GSPTSE"],
    "VDY.TO": ["XIU.TO", "^GSPTSE"],
    "ZEB.TO": ["RY.TO", "XIU.TO"],
}

_CRISIS_YEAR_LABELS: dict[int, str] = {
    2000: "닷컴버블 정점·하락",
    2001: "닷컴 침체·9.11",
    2002: "IT버블 저점",
    2003: "침체 반등장",
    2007: "서브프라임 전조",
    2008: "글로벌 금융위기",
    2009: "금융위기 대반등",
    2011: "유럽 재정위기",
    2015: "유가급락·중국쇼크",
    2018: "미중 무역갈등",
    2020: "코로나 폭락·반등",
    2022: "고금리·인플레 하락",
    2023: "AI 반등장",
    2024: "AI 강세장",
    2025: "관세·변동성 장세",
}


class PaperTradingLab:
    """Runs sandboxed live-forward and historical-replay PM tests, learns patterns, and builds reports."""

    def __init__(
        self,
        repo: InvestmentRepository,
        orchestrator: InvestmentOrchestrator,
        fm_engine: FundManagerEngine,
    ) -> None:
        self.repo = repo
        self.orchestrator = orchestrator
        self.fm_engine = fm_engine

    # === Persistence Helpers ===

    def get_learning_memory(self) -> AgentLearningMemory:
        raw = self.repo.get_runtime_setting(_LEARNING_KEY)
        if not raw:
            return AgentLearningMemory()
        try:
            return AgentLearningMemory.model_validate_json(raw)
        except Exception:
            return AgentLearningMemory()

    def save_learning_memory(self, mem: AgentLearningMemory) -> AgentLearningMemory:
        mem.updated_at = utc_now()
        self.repo.set_runtime_setting(_LEARNING_KEY, mem.model_dump_json())
        return mem

    def set_learning_enabled(self, enabled: bool) -> AgentLearningMemory:
        mem = self.get_learning_memory()
        mem.enabled = enabled
        return self.save_learning_memory(mem)

    def update_learning_settings(
        self,
        *,
        enabled: bool | None = None,
        auto_learn_enabled: bool | None = None,
        auto_learn_interval_days: int | None = None,
        auto_learn_window_days: int | None = None,
        auto_learn_benchmark: str | None = None,
    ) -> AgentLearningMemory:
        """Update adaptive learning toggle and periodic auto-learning schedule parameters."""
        mem = self.get_learning_memory()
        if enabled is not None:
            mem.enabled = enabled
        if auto_learn_enabled is not None:
            mem.auto_learn_enabled = auto_learn_enabled
        if auto_learn_interval_days is not None:
            mem.auto_learn_interval_days = max(1, min(90, int(auto_learn_interval_days)))
        if auto_learn_window_days is not None:
            mem.auto_learn_window_days = max(15, min(250, int(auto_learn_window_days)))
        if auto_learn_benchmark is not None and auto_learn_benchmark.strip():
            mem.auto_learn_benchmark = auto_learn_benchmark.strip().upper()
        return self.save_learning_memory(mem)

    def reset_learning_memory(self) -> AgentLearningMemory:
        prev = self.get_learning_memory()
        fresh = AgentLearningMemory(
            enabled=prev.enabled,
            auto_learn_enabled=prev.auto_learn_enabled,
            auto_learn_interval_days=prev.auto_learn_interval_days,
            auto_learn_window_days=prev.auto_learn_window_days,
            auto_learn_benchmark=prev.auto_learn_benchmark,
        )
        return self.save_learning_memory(fresh)

    def run_scheduled_learning(self, force: bool = False) -> dict[str, Any]:
        """Periodically run a zero-cost recent-window replay across teams to learn latest market shifts."""
        mem = self.get_learning_memory()
        if not force:
            if not mem.enabled or not mem.auto_learn_enabled:
                return {"ran": False, "reason": "disabled"}
            if mem.last_auto_learned_at is not None:
                elapsed = utc_now() - mem.last_auto_learned_at
                if elapsed < timedelta(days=mem.auto_learn_interval_days):
                    return {"ran": False, "reason": "interval_not_elapsed"}

        cmp = self.run_all_teams_replay(
            initial_capital_cad=10000.0,
            days=mem.auto_learn_window_days,
            benchmark_symbol=mem.auto_learn_benchmark,
            scope="auto",
            apply_learning=True,
        )
        updated_mem = self.get_learning_memory()
        updated_mem.last_auto_learned_at = utc_now()
        self.save_learning_memory(updated_mem)

        top = (cmp.get("results") or [None])[0]
        top_desc = (
            f"1위: {top['team_name']} ({top['total_return_pct']:+.2f}%)"
            if top
            else "결과 없음"
        )
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_SCHEDULED_AUTO_LEARN",
                summary=(
                    f"정기 최신 장세 자동 학습 완료 (최근 {mem.auto_learn_window_days}일 · "
                    f"기준 {mem.auto_learn_benchmark} · {top_desc})"
                ),
            )
        )
        return {
            "ran": True,
            "learned_at": updated_mem.last_auto_learned_at.isoformat(),
            "days": mem.auto_learn_window_days,
            "benchmark": mem.auto_learn_benchmark,
            "top_team": top,
            "learning_memory": updated_mem.model_dump(mode="json"),
        }

    def list_active_sessions(self) -> list[PaperTestSession]:
        """List all concurrently running live-forward Paper Test sessions."""
        raw_list = self.repo.get_runtime_setting(_ACTIVE_SESSIONS_KEY)
        sessions: list[PaperTestSession] = []
        if raw_list:
            try:
                for item in json.loads(raw_list):
                    sessions.append(PaperTestSession.model_validate(item))
            except Exception:
                sessions = []
        if not sessions:
            raw_single = self.repo.get_runtime_setting(_ACTIVE_KEY)
            if raw_single:
                try:
                    sessions = [PaperTestSession.model_validate_json(raw_single)]
                except Exception:
                    sessions = []
        return sessions

    def _save_active_sessions(self, sessions: list[PaperTestSession]) -> None:
        self.repo.set_runtime_setting(
            _ACTIVE_SESSIONS_KEY,
            json.dumps([s.model_dump(mode="json") for s in sessions]),
        )
        self.repo.set_runtime_setting(
            _ACTIVE_KEY,
            sessions[0].model_dump_json() if sessions else "",
        )

    def get_active_session(self, session_id: str | None = None) -> PaperTestSession | None:
        sessions = self.list_active_sessions()
        if not sessions:
            return None
        if session_id:
            return next((s for s in sessions if s.session_id == session_id), None)
        return sessions[0]

    def _save_active_session(self, session: PaperTestSession | None) -> None:
        if session is None:
            self._save_active_sessions([])
            return
        sessions = self.list_active_sessions()
        updated = [s for s in sessions if s.session_id != session.session_id]
        updated.append(session)
        self._save_active_sessions(updated)

    def list_history(self) -> list[PaperTestSession]:
        raw = self.repo.get_runtime_setting(_HISTORY_KEY)
        if not raw:
            return []
        try:
            arr = json.loads(raw)
            return [PaperTestSession.model_validate(item) for item in arr]
        except Exception:
            return []

    def _archive_session(self, session: PaperTestSession) -> None:
        hist = self.list_history()
        hist = [s for s in hist if s.session_id != session.session_id]
        hist.insert(0, session)
        hist = hist[:25]
        self.repo.set_runtime_setting(
            _HISTORY_KEY,
            json.dumps([s.model_dump(mode="json") for s in hist]),
        )

    def get_session_by_id(self, session_id: str) -> PaperTestSession | None:
        active = self.get_active_session(session_id)
        if active is not None:
            return active
        return next((s for s in self.list_history() if s.session_id == session_id), None)

    def get_last_team_comparison(self) -> dict[str, Any] | None:
        raw = self.repo.get_runtime_setting(_TEAM_COMPARE_KEY)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    def get_last_yearly_stress(self) -> dict[str, Any] | None:
        raw = self.repo.get_runtime_setting(_YEARLY_STRESS_KEY)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    def get_auto_step_config(self) -> PaperAutoStepConfig:
        raw = self.repo.get_runtime_setting(_AUTO_STEP_KEY)
        if not raw:
            return PaperAutoStepConfig()
        try:
            return PaperAutoStepConfig.model_validate_json(raw)
        except Exception:
            return PaperAutoStepConfig()

    def save_auto_step_config(self, cfg: PaperAutoStepConfig) -> PaperAutoStepConfig:
        self.repo.set_runtime_setting(_AUTO_STEP_KEY, cfg.model_dump_json())
        return cfg

    def get_overview_state(self) -> dict[str, Any]:
        active_sessions = self.list_active_sessions()
        active = active_sessions[0] if active_sessions else None
        history = self.list_history()
        learning = self.get_learning_memory()
        return {
            "usd_cad_rate": self.orchestrator.market_provider.get_usd_cad_rate(),
            "active_session": active.model_dump(mode="json") if active else None,
            "active_sessions": [s.model_dump(mode="json") for s in active_sessions],
            "history": [s.model_dump(mode="json") for s in history],
            "learning_memory": learning.model_dump(mode="json"),
            "last_team_comparison": self.get_last_team_comparison(),
            "last_yearly_stress": self.get_last_yearly_stress(),
            "auto_step_config": self.get_auto_step_config().model_dump(mode="json"),
        }

    # === Team Cloning & Virtual Execution Helpers ===

    def _resolve_team_for_paper(
        self,
        initial_capital_cad: float,
        team_id: str = "",
        team_preset_id: str = "",
    ) -> tuple[list[FundManagerAgent], str, str, dict[str, Any]]:
        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        resolved_team_id = ""
        resolved_team_name = "전체 활성 매니저"
        overrides: dict[str, Any] = {}

        if team_id.strip():
            tid = team_id.strip()
            team = self.repo.get_team(tid)
            if team is None:
                raise KeyError(f"Unknown team: {tid}")
            members = [a for a in self.repo.list_agents() if a.team_id == tid]
            active = [a for a in members if a.status == AgentStatus.ACTIVE] or members
            if not active:
                raise KeyError(f"Team has no agents: {tid}")
            weights = [
                max(
                    100.0,
                    self.fm_engine._quote_price_in_currency(
                        ag.allocated_budget, ag.budget_currency, Currency.CAD, usd_cad
                    ),
                )
                for ag in active
            ]
            resolved_team_id = team.team_instance_id
            resolved_team_name = team.name
            overrides = {
                "risk_profile": team.risk_profile,
                "trailing_stop_pct": team.trailing_stop_pct,
                "max_firm_trades_per_day": team.max_trades_per_day,
                "strictness": team.strictness,
                "global_max_drawdown_pct": team.max_drawdown_pct,
                "ai_min_conviction": team.ai_min_conviction,
            }
        elif team_preset_id.strip():
            pid = team_preset_id.strip()
            preset_team = next((t for t in self.fm_engine._all_team_presets() if t["team_id"] == pid), None)
            if preset_team is None:
                raise KeyError(f"Unknown team preset: {pid}")
            preset_map = {str(p["preset_id"]): p for p in self.fm_engine._all_presets()}
            active = []
            weights = []
            for m in preset_team["members"]:
                p = preset_map.get(m["preset_id"])
                if p is None:
                    continue
                active.append(self.fm_engine._build_agent_from_preset(p))
                weights.append(max(0.01, float(m["weight"])))
            resolved_team_id = f"preset:{pid}"
            resolved_team_name = str(preset_team["name"])
            overrides = {
                "risk_profile": preset_team["risk_profile"],
                **preset_team["desk_overrides"],
                **preset_team["chief_overrides"],
            }
        else:
            real_agents = self.fm_engine.ensure_default_team()
            active = [a for a in real_agents if a.status == AgentStatus.ACTIVE] or real_agents
            weights = [
                max(
                    100.0,
                    self.fm_engine._quote_price_in_currency(
                        ag.allocated_budget, ag.budget_currency, Currency.CAD, usd_cad
                    ),
                )
                for ag in active
            ]

        total_w = sum(weights) or 1.0
        clones: list[FundManagerAgent] = []
        allocated_sum = 0.0
        for idx, ag in enumerate(active):
            if idx == len(active) - 1:
                alloc = round(max(100.0, initial_capital_cad - allocated_sum), 2)
            else:
                alloc = round(initial_capital_cad * (weights[idx] / total_w), 2)
                allocated_sum += alloc
            clones.append(
                FundManagerAgent(
                    agent_id=ag.agent_id,
                    name=ag.name,
                    team_id=resolved_team_id,
                    team_name=resolved_team_name,
                    personality=ag.personality,
                    status=AgentStatus.ACTIVE,
                    ai_provider=ag.ai_provider,
                    ai_model=ag.ai_model,
                    budget_currency=Currency.CAD,
                    allocated_budget=alloc,
                    cash_balance=alloc,
                    total_value=alloc,
                    peak_value=alloc,
                    max_drawdown_pct=ag.max_drawdown_pct,
                    max_single_trade_pct=ag.max_single_trade_pct,
                    max_daily_trades=ag.max_daily_trades,
                    min_recommendation_score=ag.min_recommendation_score,
                    allowed_asset_types=list(ag.allowed_asset_types),
                    allowed_currencies=list(ag.allowed_currencies),
                    execution_policy=AgentExecutionPolicy.PAPER_AUTONOMOUS,
                    custom_instructions=ag.custom_instructions,
                )
            )
        return clones, resolved_team_id, resolved_team_name, overrides

    def _clone_team_for_paper(self, initial_capital_cad: float) -> list[FundManagerAgent]:
        return self._resolve_team_for_paper(initial_capital_cad)[0]

    def _compute_paper_firm_metrics(self, agents: list[FundManagerAgent], usd_cad_rate: float) -> dict[str, Any]:
        total_alloc = sum(
            self.fm_engine._quote_price_in_currency(ag.allocated_budget, ag.budget_currency, Currency.CAD, usd_cad_rate)
            for ag in agents
        )
        total_eq = sum(
            self.fm_engine._quote_price_in_currency(ag.total_value, ag.budget_currency, Currency.CAD, usd_cad_rate)
            for ag in agents
        )
        trades_today = sum(ag.trades_today for ag in agents)
        symbol_val_cad: dict[str, float] = {}
        for ag in agents:
            for pos in ag.positions:
                v_cad = self.fm_engine._quote_price_in_currency(
                    pos.market_value, pos.currency, Currency.CAD, usd_cad_rate
                )
                symbol_val_cad[pos.symbol] = symbol_val_cad.get(pos.symbol, 0.0) + v_cad
        exposure_pct = (
            {sym: round((v / total_eq) * 100.0, 2) for sym, v in symbol_val_cad.items()}
            if total_eq > 0
            else {}
        )
        top_symbol = max(exposure_pct, key=lambda k: exposure_pct[k]) if exposure_pct else ""
        xray = self.fm_engine.compute_overlap_xray(usd_cad_rate, agents=agents)
        return {
            "total_allocated_cad": round(total_alloc, 2),
            "total_equity_cad": round(total_eq, 2),
            "firm_return_pct": round(((total_eq - total_alloc) / total_alloc) * 100.0, 2) if total_alloc > 0 else 0.0,
            "firm_trades_today": trades_today,
            "firm_trades_30d": trades_today,
            "symbol_exposure_pct": exposure_pct,
            "symbol_values_cad": {k: round(v, 2) for k, v in symbol_val_cad.items()},
            "factor_exposure_pct": xray["factor_exposure_pct"],
            "top_symbol": top_symbol,
            "top_symbol_pct": exposure_pct.get(top_symbol, 0.0),
        }

    def _sanitize_live_price_map(
        self,
        session: PaperTestSession,
        raw_price_map: dict[str, float],
    ) -> dict[str, float]:
        """Protect held positions from stale BASELINE_UNIVERSE prices or abnormal single-tick quote glitches."""
        safe = dict(raw_price_map)
        mp = self.orchestrator.market_provider
        live_mode = bool(getattr(getattr(mp, "settings", None), "live_market_data", False))
        fallback_syms: set[str] = set(getattr(mp, "last_fallback_symbols", set()) or set())
        for ag in session.paper_agents:
            for pos in ag.positions:
                ref_px = float(pos.market_price or pos.avg_cost or 0.0)
                if ref_px <= 0.0:
                    continue
                px = float(safe.get(pos.symbol, 0.0) or 0.0)
                if px <= 0.0 or (live_mode and pos.symbol in fallback_syms):
                    safe[pos.symbol] = ref_px
                elif live_mode:
                    if pos.asset_type == AssetType.ETF and (px < ref_px * 0.80 or px > ref_px * 1.25):
                        safe[pos.symbol] = ref_px
                    elif pos.asset_type != AssetType.ETF and (px < ref_px * 0.60 or px > ref_px * 1.50):
                        safe[pos.symbol] = ref_px
        return safe

    def _recalc_agent_equity(
        self,
        agent: FundManagerAgent,
        price_map: dict[str, float],
        usd_cad_rate: float,
    ) -> None:
        pos_val_cad = 0.0
        unrealized_cad = 0.0
        for pos in agent.positions:
            if pos.symbol in price_map:
                pos.market_price = round(price_map[pos.symbol], 4)
            pos.peak_price = round(max(pos.peak_price or 0.0, pos.avg_cost, pos.market_price), 4)
            pos.market_value = round(pos.quantity * pos.market_price, 2)
            pos.unrealized_pnl = round((pos.market_price - pos.avg_cost) * pos.quantity, 2)
            pos_val_cad += self.fm_engine._quote_price_in_currency(
                pos.market_value, pos.currency, agent.budget_currency, usd_cad_rate
            )
            unrealized_cad += self.fm_engine._quote_price_in_currency(
                pos.unrealized_pnl, pos.currency, agent.budget_currency, usd_cad_rate
            )
        agent.unrealized_pnl = round(unrealized_cad, 2)
        agent.total_value = round(agent.cash_balance + pos_val_cad, 2)
        agent.peak_value = round(max(agent.peak_value, agent.total_value, agent.allocated_budget), 2)
        agent.return_pct = (
            round(((agent.total_value - agent.allocated_budget) / agent.allocated_budget) * 100.0, 2)
            if agent.allocated_budget > 0
            else 0.0
        )
        agent.drawdown_pct = (
            round(max(0.0, (agent.peak_value - agent.total_value) / agent.peak_value * 100.0), 2)
            if agent.peak_value > 0
            else 0.0
        )

    def _accrue_dividends(
        self,
        session: PaperTestSession,
        quote_map: dict[str, AssetQuote],
        usd_cad_rate: float,
        elapsed_years: float,
    ) -> float:
        """Accrue pro-rata net TFSA dividends (after 15% US withholding drag) into agent cash."""
        if elapsed_years <= 0.0:
            return 0.0
        total_div = 0.0
        for ag in session.paper_agents:
            for pos in ag.positions:
                if pos.quantity <= 0:
                    continue
                q = quote_map.get(pos.symbol)
                yield_pct = float(q.dividend_yield_pct) if q else 0.0
                if yield_pct <= 0.0:
                    continue
                gross_native = pos.quantity * pos.market_price * (yield_pct / 100.0) * elapsed_years
                gross_cad = self.fm_engine._quote_price_in_currency(
                    gross_native, pos.currency, ag.budget_currency, usd_cad_rate
                )
                wh_ratio = us_dividend_withholding_ratio(pos.symbol, pos.currency)
                net_cad = gross_cad * (1.0 - 0.15 * wh_ratio)
                if net_cad > 0.0:
                    ag.cash_balance = round(ag.cash_balance + net_cad, 2)
                    total_div += net_cad
        if total_div > 0.0:
            session.total_dividends_cad = round(session.total_dividends_cad + total_div, 2)
        return round(total_div, 2)

    def _accrue_usd_plan_fee(
        self,
        session: PaperTestSession,
        elapsed_years: float,
        active_team_count: int = 1,
    ) -> float:
        """Deduct pro-rata share of the single account-level $10/mo Wealthsimple USD plan fee across running teams."""
        ps = self.repo.get_portfolio_settings()
        monthly_fee = float(getattr(ps, "ws_usd_account_monthly_fee_cad", 10.0) or 0.0)
        if not ps.ws_has_usd_account or monthly_fee <= 0.0 or elapsed_years <= 0.0 or not session.paper_agents:
            return 0.0
        team_count = max(1, int(active_team_count))
        team_fee_cad = (monthly_fee * 12.0 * elapsed_years) / team_count
        if team_fee_cad <= 0.0:
            return 0.0

        total_budget = sum(max(0.0, float(ag.allocated_budget)) for ag in session.paper_agents)
        total_deducted = 0.0
        n_agents = len(session.paper_agents)
        for ag in session.paper_agents:
            weight = (max(0.0, float(ag.allocated_budget)) / total_budget) if total_budget > 0.0 else (1.0 / n_agents)
            share = team_fee_cad * weight
            deducted = min(float(ag.cash_balance), share)
            if deducted > 0.0:
                ag.cash_balance = round(float(ag.cash_balance) - deducted, 4)
                total_deducted += deducted
        if total_deducted > 0.0:
            session.total_fees_cad = round(float(session.total_fees_cad) + total_deducted, 4)
        return round(total_deducted, 4)

    def _execute_virtual_trade(
        self,
        session: PaperTestSession,
        agent: FundManagerAgent,
        symbol: str,
        name: str,
        asset_type: AssetType,
        currency: Currency,
        side: OrderSide,
        qty: float,
        price: float,
        usd_cad_rate: float,
        market_phase: str,
        rationale: str,
        sim_dt: datetime,
        sim_label: str,
    ) -> PaperTradeRecord:
        ps = self.repo.get_portfolio_settings()
        desk = self.repo.get_desk_config()
        base_bps = 2.0 if symbol in SAFE_CASH_SYMBOLS else (5.0 if asset_type == AssetType.ETF else 12.0)
        slip_bps = min(base_bps, float(desk.max_slippage_bps))
        exec_price = round(
            price * (1.0 + slip_bps / 10000.0 if side == OrderSide.BUY else 1.0 - slip_bps / 10000.0),
            4,
        )
        fx_rate_pct = float(ps.ws_fx_fee_pct) if (currency == Currency.USD and not ps.ws_has_usd_account) else 0.0

        if side == OrderSide.BUY:
            unit_gross_cad = self.fm_engine._quote_price_in_currency(
                exec_price, currency, Currency.CAD, usd_cad_rate
            )
            unit_all_in_cad = unit_gross_cad * (1.0 + fx_rate_pct / 100.0)
            if unit_all_in_cad > 0 and (qty * unit_all_in_cad) > agent.cash_balance:
                affordable = float(math.floor(agent.cash_balance / unit_all_in_cad))
                if affordable >= 1.0:
                    qty = affordable

        gross_cad = round(
            self.fm_engine._quote_price_in_currency(qty * exec_price, currency, Currency.CAD, usd_cad_rate),
            2,
        )
        ref_cad = self.fm_engine._quote_price_in_currency(qty * price, currency, Currency.CAD, usd_cad_rate)
        slippage_cad = round(abs(gross_cad - ref_cad), 2)
        fx_fee_cad = round(gross_cad * (fx_rate_pct / 100.0), 2) if fx_rate_pct > 0.0 else 0.0
        value_cad = gross_cad
        realized_pnl_cad = 0.0
        holding_days = 0

        if side == OrderSide.BUY:
            agent.cash_balance = round(max(0.0, agent.cash_balance - gross_cad - fx_fee_cad), 2)
            existing = next((p for p in agent.positions if p.symbol == symbol), None)
            if existing:
                tot = existing.quantity + qty
                existing.avg_cost = round(((existing.quantity * existing.avg_cost) + (qty * exec_price)) / tot, 4)
                existing.quantity = round(tot, 4)
                existing.market_price = exec_price
                existing.peak_price = round(max(existing.peak_price or 0.0, exec_price), 4)
                existing.market_value = round(existing.quantity * exec_price, 2)
            else:
                agent.positions.append(
                    AgentPosition(
                        symbol=symbol,
                        name=name,
                        asset_type=asset_type,
                        currency=currency,
                        quantity=qty,
                        avg_cost=exec_price,
                        market_price=exec_price,
                        market_value=round(qty * exec_price, 2),
                        peak_price=exec_price,
                        acquired_at=sim_dt,
                    )
                )
        else:
            existing = next((p for p in agent.positions if p.symbol == symbol), None)
            if existing:
                holding_days = max(
                    0,
                    (sim_dt.replace(tzinfo=None) - existing.acquired_at.replace(tzinfo=None)).days,
                )
                realized_native = (exec_price - existing.avg_cost) * qty
                gross_realized_cad = self.fm_engine._quote_price_in_currency(
                    realized_native, currency, Currency.CAD, usd_cad_rate
                )
                realized_pnl_cad = round(gross_realized_cad - fx_fee_cad, 2)
                agent.realized_pnl = round(agent.realized_pnl + realized_pnl_cad, 2)
                rem = round(existing.quantity - qty, 4)
                if rem <= 0:
                    agent.positions = [p for p in agent.positions if p.symbol != symbol]
                else:
                    existing.quantity = rem
                    existing.market_price = exec_price
                    existing.market_value = round(rem * exec_price, 2)
                    existing.last_partial_trim_at = sim_dt
                    existing.last_partial_trim_price = round(exec_price, 4)
            agent.cash_balance = round(agent.cash_balance + max(0.0, gross_cad - fx_fee_cad), 2)

        session.total_fees_cad = round(session.total_fees_cad + fx_fee_cad + slippage_cad, 2)
        agent.trades_today += 1
        agent.last_action_at = sim_dt
        rec = PaperTradeRecord(
            timestamp=sim_dt,
            sim_label=sim_label,
            agent_id=agent.agent_id,
            agent_name=agent.name,
            personality=agent.personality.value,
            symbol=symbol,
            side=side,
            quantity=qty,
            price=round(exec_price, 4),
            currency=currency,
            value_cad=value_cad,
            realized_pnl_cad=realized_pnl_cad,
            fx_fee_cad=fx_fee_cad,
            slippage_cad=slippage_cad,
            holding_days=holding_days,
            market_phase=market_phase,
            rationale=rationale,
        )
        session.trades.append(rec)
        return rec

    # === Live Forward Paper Test ===

    def _resolve_team_overrides_for_session(
        self, session: PaperTestSession
    ) -> tuple[ChiefAgentConfig, InstitutionalDeskConfig]:
        """Build per-team Chief CIO and Desk overrides for a concurrent live paper session."""
        chief = self.repo.get_chief_config()
        desk = self.repo.get_desk_config()
        tid = (session.team_id or "").strip()
        if not tid:
            return chief, desk
        if tid.startswith("preset:"):
            pid = tid[len("preset:") :]
            preset_team = next((t for t in self.fm_engine._all_team_presets() if t["team_id"] == pid), None)
            if preset_team is None:
                return chief, desk
            co = preset_team["chief_overrides"]
            do = preset_team["desk_overrides"]
            eff_chief = chief.model_copy(update=dict(co))
            eff_desk = desk.model_copy(
                update={
                    **{k: v for k, v in do.items() if k != "max_firm_trades_per_day"},
                    "max_firm_trades_per_day": max(desk.max_firm_trades_per_day, int(do.get("max_firm_trades_per_day", desk.max_firm_trades_per_day))),
                }
            )
            return eff_chief, eff_desk
        team = self.repo.get_team(tid)
        if team is None:
            return chief, desk
        eff_chief = chief.model_copy(
            update={
                "strictness": team.strictness,
                "global_max_drawdown_pct": team.max_drawdown_pct,
                "ai_min_conviction": team.ai_min_conviction,
            }
        )
        eff_desk = desk.model_copy(
            update={
                "trailing_stop_pct": team.trailing_stop_pct,
                "max_firm_trades_per_day": max(desk.max_firm_trades_per_day, team.max_trades_per_day),
            }
        )
        return eff_chief, eff_desk

    def start_session(
        self,
        name: str = "실시간 모의투자 테스트",
        initial_capital_cad: float = 10000.0,
        benchmark_symbol: str = "XEQT.TO",
        team_id: str = "",
        team_preset_id: str = "",
    ) -> PaperTestSession:
        overview, _ = self.orchestrator.ensure_seeded_intelligence()
        bench_sym = benchmark_symbol.strip().upper() or "XEQT.TO"
        bench_q = self.orchestrator.market_provider.get_quote(bench_sym)
        bench_price = bench_q.price if bench_q else 34.25
        clones, r_team_id, r_team_name, _ = self._resolve_team_for_paper(
            initial_capital_cad, team_id=team_id, team_preset_id=team_preset_id
        )
        base_name = name.strip() or "실시간 모의투자 테스트"
        full_name = f"[{r_team_name}] {base_name}" if r_team_id and r_team_name not in base_name else base_name

        session = PaperTestSession(
            name=full_name,
            team_id=r_team_id,
            team_name=r_team_name,
            mode=PaperTestModeType.FORWARD_LIVE,
            status=PaperTestStatus.RUNNING,
            benchmark_symbol=bench_sym,
            benchmark_start_price=bench_price,
            initial_capital_cad=round(initial_capital_cad, 2),
            current_equity_cad=round(initial_capital_cad, 2),
            peak_equity_cad=round(initial_capital_cad, 2),
            paper_agents=clones,
            equity_curve=[
                PaperEquityPoint(
                    label="시작",
                    equity_cad=round(initial_capital_cad, 2),
                    benchmark_cad=round(initial_capital_cad, 2),
                    phase=overview.cycle_signal.phase.value,
                )
            ],
        )
        self._save_active_session(session)
        return session

    def start_all_teams_sessions(
        self,
        initial_capital_cad: float = 10000.0,
        benchmark_symbol: str = "XEQT.TO",
        scope: str = "auto",
    ) -> list[PaperTestSession]:
        """Launch concurrent live-forward Paper Test sessions for all active teams or all presets."""
        active_teams = self.repo.list_teams()
        use_active = (scope == "active" or (scope == "auto" and len(active_teams) > 0)) and len(active_teams) > 0
        existing_running_team_ids = {s.team_id for s in self.list_active_sessions() if s.team_id}

        if use_active:
            for tm in active_teams:
                if tm.team_instance_id in existing_running_team_ids:
                    continue
                try:
                    self.start_session(
                        name="실시간 병행 모의투자",
                        initial_capital_cad=initial_capital_cad,
                        benchmark_symbol=benchmark_symbol,
                        team_id=tm.team_instance_id,
                    )
                except KeyError:
                    continue
        else:
            for preset in self.fm_engine._all_team_presets():
                pkey = f"preset:{preset['team_id']}"
                if pkey in existing_running_team_ids:
                    continue
                self.start_session(
                    name="실시간 병행 모의투자",
                    initial_capital_cad=initial_capital_cad,
                    benchmark_symbol=benchmark_symbol,
                    team_preset_id=str(preset["team_id"]),
                )
        return self.list_active_sessions()

    def step_forward_session(self, session_id: str | None = None) -> PaperTestSession | None:
        session = self.get_active_session(session_id)
        if session is None or session.status != PaperTestStatus.RUNNING:
            return None

        overview, recs = self.orchestrator.ensure_seeded_intelligence()
        usd_cad = overview.usd_cad_rate
        chief, desk = self._resolve_team_overrides_for_session(session)
        quotes = self.orchestrator.market_provider.list_universe()
        quote_map = {q.symbol: q for q in quotes}
        price_map = self._sanitize_live_price_map(session, {q.symbol: q.price for q in quotes})
        recs = [
            r.model_copy(update={"current_price": price_map[r.symbol]})
            if r.symbol in price_map and price_map[r.symbol] != r.current_price
            else r
            for r in recs
        ]
        today = utc_now().date()
        phase = overview.cycle_signal.phase.value

        now_dt = utc_now()
        if session.cycles_run >= 1:
            div_ref = session.last_dividend_at or session.started_at
            div_days = max(
                0.0,
                min(31.0, (now_dt.replace(tzinfo=None) - div_ref.replace(tzinfo=None)).total_seconds() / 86400.0),
            )
            if div_days > 0.0:
                self._accrue_dividends(session, quote_map, usd_cad, div_days / 365.0)
        session.last_dividend_at = now_dt

        fee_ref = session.last_usd_fee_at or session.started_at
        fee_days = max(
            0.0,
            min(31.0, (now_dt.replace(tzinfo=None) - fee_ref.replace(tzinfo=None)).total_seconds() / 86400.0),
        )
        running_count = max(1, sum(1 for s in self.list_active_sessions() if s.status == PaperTestStatus.RUNNING))
        if fee_days > 0.0:
            self._accrue_usd_plan_fee(session, fee_days / 365.0, active_team_count=running_count)
        session.last_usd_fee_at = now_dt

        for ag in session.paper_agents:
            ag.trades_today = 0
            self._recalc_agent_equity(ag, price_map, usd_cad)
            self.fm_engine.supervise_agent(ag, chief, usd_cad, persist=False)

        for ag in session.paper_agents:
            if ag.status != AgentStatus.ACTIVE:
                continue
            firm_metrics = self._compute_paper_firm_metrics(session.paper_agents, usd_cad)
            proposal = self.fm_engine.decide_for_agent(
                ag, overview, recs, usd_cad, firm_metrics=firm_metrics, desk_override=desk
            )
            if proposal is None:
                continue

            # Ensure sandboxed same-day opposite-trade isolation against paper session trades
            if desk.cra_anti_daytrading_enabled and desk.block_same_day_roundtrip:
                opp = any(
                    t.symbol == proposal["symbol"]
                    and t.side != proposal["side"]
                    and t.timestamp.date() == today
                    for t in session.trades
                )
                if opp:
                    continue

            rec = proposal.get("rec")
            decision, _ = self.fm_engine.chief_consult(
                ag, chief, proposal, overview, desk_override=desk
            )
            risk_v, _ = self.fm_engine.risk_manager_review(
                desk, ag, proposal, firm_metrics, usd_cad, rec, overview
            )
            comp_v, _ = self.fm_engine.compliance_officer_review(desk, ag, proposal, firm_metrics, rec)
            if decision == ChiefDecision.APPROVED and risk_v != DeskVerdict.VETO and comp_v != DeskVerdict.VETO:
                ag.consecutive_rejections = 0
                self._execute_virtual_trade(
                    session=session,
                    agent=ag,
                    symbol=proposal["symbol"],
                    name=proposal["name"],
                    asset_type=proposal["asset_type"],
                    currency=proposal["currency"],
                    side=proposal["side"],
                    qty=proposal["quantity"],
                    price=proposal["estimated_price"],
                    usd_cad_rate=usd_cad,
                    market_phase=phase,
                    rationale=proposal["rationale"],
                    sim_dt=utc_now(),
                    sim_label=f"Cycle #{session.cycles_run + 1}",
                )
            else:
                ag.consecutive_rejections += 1
            self.fm_engine.supervise_agent(ag, chief, usd_cad, persist=False)

        total_eq = round(sum(a.total_value for a in session.paper_agents), 2)
        session.current_equity_cad = total_eq
        session.peak_equity_cad = round(max(session.peak_equity_cad, total_eq), 2)
        dd = (
            round(max(0.0, (session.peak_equity_cad - total_eq) / session.peak_equity_cad * 100.0), 2)
            if session.peak_equity_cad > 0
            else 0.0
        )
        session.max_drawdown_pct = round(max(session.max_drawdown_pct, dd), 2)
        session.cycles_run += 1

        mp = self.orchestrator.market_provider
        stale_live = bool(
            getattr(getattr(mp, "settings", None), "live_market_data", False)
            and getattr(mp, "last_data_source", "") == "BASELINE_FALLBACK"
        )
        if chief.talent_review_enabled and chief.auto_hire_replacements and session.cycles_run >= 2 and not stale_live:
            self._replace_paper_session_underperformers(session, chief, price_map, usd_cad, phase)
            total_eq = round(sum(a.total_value for a in session.paper_agents), 2)
            session.current_equity_cad = total_eq

        bench_q = self.orchestrator.market_provider.get_quote(session.benchmark_symbol)
        bench_now = bench_q.price if bench_q else session.benchmark_start_price
        bench_eq = (
            round(session.initial_capital_cad * (bench_now / max(session.benchmark_start_price, 0.01)), 2)
            if session.benchmark_start_price > 0
            else session.initial_capital_cad
        )
        session.equity_curve.append(
            PaperEquityPoint(
                label=f"C{session.cycles_run}",
                equity_cad=total_eq,
                benchmark_cad=bench_eq,
                phase=phase,
            )
        )
        if len(session.equity_curve) > 60:
            session.equity_curve = session.equity_curve[-60:]

        self._save_active_session(session)
        return session

    def _replace_paper_session_underperformers(
        self,
        session: PaperTestSession,
        chief: Any,
        price_map: dict[str, float],
        usd_cad: float,
        phase: str,
    ) -> list[dict[str, Any]]:
        """Apply Smart Handover when replacing severely underperforming or suspended PMs inside a paper session."""
        if len(session.paper_agents) <= 1 or not chief.talent_review_enabled:
            return []

        replacements: list[dict[str, Any]] = []
        all_presets = self.fm_engine._all_presets()
        used_names = {a.name for a in session.paper_agents}

        for idx, ag in enumerate(list(session.paper_agents)):
            suspended_loser = ag.status == AgentStatus.SUSPENDED_BY_CHIEF and ag.return_pct < 0.0
            poor_return = session.cycles_run >= 6 and ag.return_pct <= chief.fire_return_threshold_pct
            if not (suspended_loser or poor_return):
                continue

            fired_name = ag.name
            fired_ret = ag.return_pct
            chosen = self.fm_engine.select_compatible_replacement_preset(
                candidates=all_presets,
                used_names=used_names,
                fired_name=fired_name,
                held_positions=list(ag.positions),
                fired_allowed_currencies=list(ag.allowed_currencies),
                fired_allowed_asset_types=list(ag.allowed_asset_types),
            )
            if chosen is None:
                continue

            new_ag = self.fm_engine._build_agent_from_preset(chosen)
            new_ag.budget_currency = Currency.CAD
            new_ag.team_id = ag.team_id
            new_ag.team_name = ag.team_name
            if ag.ai_provider and ag.ai_provider != "deterministic":
                new_ag.ai_provider = ag.ai_provider
                new_ag.ai_model = ag.ai_model

            handed_over_symbols: list[str] = []
            liquidated_symbols: list[str] = []
            for pos in list(ag.positions):
                if pos.quantity <= 0:
                    continue
                px = float(price_map.get(pos.symbol, pos.market_price) or pos.market_price)
                liq_reason = self.fm_engine._smart_handover_liquidation_reason(pos, px, new_ag)
                if liq_reason:
                    reason_tag = (
                        f"모의투자 대장 자동 해고 선별 정리 ({liq_reason} · '{fired_name}' {fired_ret:+.2f}%, 상태 {ag.status.value})"
                    )
                    self._execute_virtual_trade(
                        session=session,
                        agent=ag,
                        symbol=pos.symbol,
                        name=pos.name,
                        asset_type=pos.asset_type,
                        currency=pos.currency,
                        side=OrderSide.SELL,
                        qty=pos.quantity,
                        price=px,
                        usd_cad_rate=usd_cad,
                        market_phase=phase,
                        rationale=reason_tag,
                        sim_dt=utc_now(),
                        sim_label=f"Talent Replace C#{session.cycles_run}",
                    )
                    liquidated_symbols.append(pos.symbol)
                else:
                    handed_over_symbols.append(pos.symbol)
            self._recalc_agent_equity(ag, price_map, usd_cad)

            new_ag.positions = [p.model_copy(deep=True) for p in ag.positions if p.quantity > 0]
            new_ag.cash_balance = round(max(0.0, float(ag.cash_balance)), 2)
            self._recalc_agent_equity(new_ag, price_map, usd_cad)
            transfer_cad = round(max(100.0, float(new_ag.total_value or ag.total_value or ag.allocated_budget)), 2)
            new_ag.allocated_budget = transfer_cad
            new_ag.peak_value = transfer_cad
            new_ag.return_pct = 0.0
            new_ag.drawdown_pct = 0.0
            session.paper_agents[idx] = new_ag
            used_names.add(new_ag.name)
            replacements.append(
                {
                    "session_id": session.session_id,
                    "team_name": session.team_name or session.name,
                    "fired_agent": fired_name,
                    "fired_return_pct": fired_ret,
                    "hired_agent": new_ag.name,
                    "transfer_budget_cad": transfer_cad,
                    "handed_over_symbols": handed_over_symbols,
                    "liquidated_symbols": liquidated_symbols,
                }
            )
            handover_desc = (
                f", 현물 인계: {', '.join(handed_over_symbols)}" if handed_over_symbols else ""
            ) + (
                f", 선별 정리: {', '.join(liquidated_symbols)}" if liquidated_symbols else ""
            )
            self.repo.append_audit_log(
                AuditLogEntry(
                    event_type="PAPER_PM_REPLACED",
                    symbol=new_ag.name,
                    summary=f"[모의투자 조건부 현물 인계] {session.team_name or session.name}: '{fired_name}'({fired_ret:+.2f}%) 해고 → '{new_ag.name}' (${transfer_cad:,.2f} CAD{handover_desc})",
                )
            )
        return replacements

    def run_paper_talent_review(self, respect_market_hours: bool = False) -> dict[str, Any]:
        """Evaluate all running Paper Test sessions and replace suspended/underperforming PMs."""
        active = [s for s in self.list_active_sessions() if s.status == PaperTestStatus.RUNNING]
        if not active:
            return {"ran": False, "replaced_count": 0, "replacements": []}

        chief = self.repo.get_chief_config()
        if not chief.talent_review_enabled:
            return {"ran": False, "replaced_count": 0, "replacements": []}

        cfg = self.get_auto_step_config()
        if respect_market_hours and cfg.market_hours_only:
            is_open, _, market_msg = is_north_american_market_open(utc_now())
            if not is_open:
                return {"ran": False, "reason": "market_closed", "market_status": market_msg, "replaced_count": 0, "replacements": []}

        overview, _ = self.orchestrator.ensure_seeded_intelligence()
        usd_cad = overview.usd_cad_rate
        mp = self.orchestrator.market_provider
        quotes = mp.list_universe()
        if getattr(getattr(mp, "settings", None), "live_market_data", False) and getattr(mp, "last_data_source", "") == "BASELINE_FALLBACK":
            return {"ran": False, "reason": "stale_market_data", "replaced_count": 0, "replacements": []}
        price_map = {q.symbol: q.price for q in quotes}
        phase = overview.cycle_signal.phase.value
        all_replacements: list[dict[str, Any]] = []

        for sess in active:
            sess_price_map = self._sanitize_live_price_map(sess, price_map)
            for ag in sess.paper_agents:
                self._recalc_agent_equity(ag, sess_price_map, usd_cad)
            rep = self._replace_paper_session_underperformers(sess, chief, sess_price_map, usd_cad, phase)
            if rep:
                sess.current_equity_cad = round(sum(a.total_value for a in sess.paper_agents), 2)
                self._save_active_session(sess)
                all_replacements.extend(rep)
        return {
            "ran": True,
            "replaced_count": len(all_replacements),
            "replacements": all_replacements,
        }

    def step_all_forward_sessions(self) -> list[PaperTestSession]:
        """Advance every currently running concurrent live Paper Test session by one cycle."""
        session_ids = [s.session_id for s in self.list_active_sessions() if s.status == PaperTestStatus.RUNNING]
        updated: list[PaperTestSession] = []
        for sid in session_ids:
            sess = self.step_forward_session(sid)
            if sess is not None:
                updated.append(sess)
        return updated

    def evaluate_and_step_auto(self, now_override: datetime | None = None) -> dict[str, Any]:
        """Hybrid 2-tier live auto-step: market-hours gating + 60s zero-cost MTM + regular/urgent AI execution."""
        active = [s for s in self.list_active_sessions() if s.status == PaperTestStatus.RUNNING]
        if not active:
            return {"stepped": False, "reason": "no_active_sessions"}

        cfg = self.get_auto_step_config()
        if not cfg.enabled:
            return {"stepped": False, "reason": "disabled"}

        now = now_override or utc_now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        else:
            now = now.astimezone(timezone.utc)

        open_today_utc = now
        market_msg = "24시간 상시"
        if cfg.market_hours_only:
            is_open, open_today_utc, market_msg = is_north_american_market_open(now)
            if not is_open:
                return {"stepped": False, "reason": "market_closed", "market_status": market_msg}

        today_str = open_today_utc.strftime("%Y-%m-%d")
        if cfg.urgent_steps_date != today_str:
            cfg.urgent_steps_date = today_str
            cfg.urgent_steps_today = 0

        overview, _ = self.orchestrator.ensure_seeded_intelligence()
        usd_cad = overview.usd_cad_rate
        mp = self.orchestrator.market_provider
        quotes = mp.list_universe()
        if getattr(getattr(mp, "settings", None), "live_market_data", False) and getattr(mp, "last_data_source", "") == "BASELINE_FALLBACK":
            return {"stepped": False, "reason": "stale_market_data", "market_status": market_msg}
        quote_map = {q.symbol: q for q in quotes}
        price_map = {q.symbol: q.price for q in quotes}
        phase = overview.cycle_signal.phase.value

        # Tier 1: Zero-cost live MTM & position-level urgent trigger check (identical algorithm to live)
        for sess in active:
            sess_price_map = self._sanitize_live_price_map(sess, price_map)
            for ag in sess.paper_agents:
                self._recalc_agent_equity(ag, sess_price_map, usd_cad)
            tot_eq = round(sum(a.total_value for a in sess.paper_agents), 2)
            sess.current_equity_cad = tot_eq
            sess.peak_equity_cad = round(max(sess.peak_equity_cad, tot_eq), 2)
            dd = (
                round(max(0.0, (sess.peak_equity_cad - tot_eq) / sess.peak_equity_cad * 100.0), 2)
                if sess.peak_equity_cad > 0
                else 0.0
            )
            sess.max_drawdown_pct = round(max(sess.max_drawdown_pct, dd), 2)
        self._save_active_sessions(active)

        fallback_syms = getattr(mp, "last_fallback_symbols", set())
        regime_reasons = collect_hybrid_urgent_reasons(
            agents=[],
            overview=overview,
            quote_map=quote_map,
            last_market_phase=cfg.last_market_phase,
            price_move_trigger_pct=cfg.price_move_trigger_pct,
            last_step_prices=cfg.last_step_prices,
            fallback_symbols=fallback_syms,
        )
        affected_sessions: list[PaperTestSession] = []
        pos_reasons: list[str] = []
        for sess in active:
            s_reasons = collect_hybrid_urgent_reasons(
                agents=sess.paper_agents,
                overview=overview,
                quote_map=quote_map,
                last_market_phase=phase,
                price_move_trigger_pct=cfg.price_move_trigger_pct,
                last_step_prices=cfg.last_step_prices,
                fallback_symbols=fallback_syms,
            )
            if s_reasons:
                affected_sessions.append(sess)
                pos_reasons.extend(s_reasons)

        urgent_reasons = list(dict.fromkeys(regime_reasons + pos_reasons))
        should_step, trigger, next_min = evaluate_hybrid_trigger(
            now_utc=now,
            market_hours_only=cfg.market_hours_only,
            open_today_utc=open_today_utc,
            market_msg=market_msg,
            last_step_at=cfg.last_step_at,
            regular_interval_minutes=cfg.regular_interval_minutes,
            urgent_cooldown_minutes=cfg.urgent_cooldown_minutes,
            urgent_reasons=urgent_reasons,
            urgent_steps_today=cfg.urgent_steps_today,
            max_urgent_steps_per_day=cfg.max_urgent_steps_per_day,
        )
        if not should_step:
            cfg.last_market_phase = phase
            self.save_auto_step_config(cfg)
            return {
                "stepped": False,
                "reason": "interval_not_elapsed",
                "mtm_updated": True,
                "market_status": market_msg,
                "next_regular_in_min": next_min,
            }

        if trigger.startswith("긴급 대응") and not regime_reasons and affected_sessions:
            updated = [
                s
                for s in (self.step_forward_session(sess.session_id) for sess in affected_sessions)
                if s is not None
            ]
        else:
            updated = self.step_all_forward_sessions()

        cfg.last_step_at = now
        cfg.last_trigger_reason = trigger
        cfg.last_market_phase = phase
        if trigger.startswith("긴급 대응"):
            cfg.urgent_steps_today += 1

        stepped_prices = dict(cfg.last_step_prices or {})
        for sess in updated:
            for ag in sess.paper_agents:
                for pos in ag.positions:
                    stepped_prices[pos.symbol] = float(
                        price_map.get(pos.symbol, pos.market_price) or pos.market_price or 0.0
                    )
        active_syms = {
            pos.symbol
            for s in self.list_active_sessions()
            if s.status == PaperTestStatus.RUNNING
            for ag in s.paper_agents
            for pos in ag.positions
        }
        cfg.last_step_prices = {k: v for k, v in stepped_prices.items() if k in active_syms}
        self.save_auto_step_config(cfg)
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_HYBRID_AUTO_STEP",
                summary=f"하이브리드 모의투자 스텝 실행 ({len(updated)}개 팀) — 사유: {trigger}",
            )
        )
        return {
            "stepped": True,
            "count": len(updated),
            "trigger": trigger,
            "stepped_at": now.isoformat(),
        }

    def finish_session(self, apply_learning: bool = True, session_id: str | None = None) -> dict[str, Any]:
        session = self.get_active_session(session_id)
        if session is None:
            raise ValueError("진행 중인 모의투자 테스트 세션이 없습니다.")

        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        quotes = self.orchestrator.market_provider.list_universe()
        price_map = {q.symbol: q.price for q in quotes}
        for ag in session.paper_agents:
            self._recalc_agent_equity(ag, price_map, usd_cad)

        total_eq = round(sum(a.total_value for a in session.paper_agents), 2)
        session.current_equity_cad = total_eq
        session.ended_at = utc_now()
        session.status = PaperTestStatus.COMPLETED

        learned_mem, new_lessons = (
            self.learn_from_session(session) if apply_learning else (self.get_learning_memory(), [])
        )
        session.report = self._build_report(session, new_lessons)
        self._archive_session(session)
        remaining = [s for s in self.list_active_sessions() if s.session_id != session.session_id]
        self._save_active_sessions(remaining)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_TEST_COMPLETED",
                summary=(
                    f"모의투자 종료 ({session.mode.value} · {session.team_name or '통합'}): 수익률 {session.report.total_return_pct:+.2f}%, "
                    f"적합도 {session.report.readiness_verdict} ({session.report.readiness_score:.0f}점)"
                ),
            )
        )
        return {
            "session": session.model_dump(mode="json"),
            "report": session.report.model_dump(mode="json"),
            "learning_memory": learned_mem.model_dump(mode="json"),
        }

    def finish_all_sessions(self, apply_learning: bool = True) -> dict[str, Any]:
        """Finalize every running concurrent live Paper Test session and rank their results."""
        active = self.list_active_sessions()
        if not active:
            raise ValueError("진행 중인 모의투자 테스트 세션이 없습니다.")

        rows: list[dict[str, Any]] = []
        completed_objs: dict[str, PaperTestSession] = {}
        preset_risk_map = {f"preset:{p['team_id']}": str(p["risk_profile"]) for p in self.fm_engine._all_team_presets()}

        for s in list(active):
            res = self.finish_session(apply_learning=False, session_id=s.session_id)
            sess_dict = res["session"]
            rep = res["report"]
            sess_obj = self.get_session_by_id(sess_dict["session_id"])
            if sess_obj is not None:
                completed_objs[sess_dict["session_id"]] = sess_obj
            tid = str(sess_dict.get("team_id") or "")
            team_rec = self.repo.get_team(tid) if (tid and not tid.startswith("preset:")) else None
            r_prof = team_rec.risk_profile if team_rec else preset_risk_map.get(tid, "CUSTOM")
            rows.append(
                {
                    "session_id": sess_dict["session_id"],
                    "team_id": tid,
                    "team_name": sess_dict.get("team_name") or sess_dict["name"],
                    "risk_profile": r_prof,
                    "total_return_pct": rep["total_return_pct"],
                    "benchmark_return_pct": rep["benchmark_return_pct"],
                    "alpha_pct": rep["alpha_pct"],
                    "max_drawdown_pct": rep["max_drawdown_pct"],
                    "sharpe_ratio": rep["sharpe_ratio"],
                    "win_rate_pct": rep["win_rate_pct"],
                    "total_trades": rep["total_trades"],
                    "readiness_verdict": rep["readiness_verdict"],
                    "readiness_score": rep["readiness_score"],
                }
            )

        rows.sort(key=lambda r: (r["readiness_score"], r["total_return_pct"]), reverse=True)
        for idx, row in enumerate(rows, start=1):
            row["rank"] = idx

        learned_mem = self.get_learning_memory()
        if apply_learning and rows:
            best_sess = completed_objs.get(rows[0]["session_id"])
            if best_sess is not None:
                learned_mem, _ = self.learn_from_session(best_sess)

        max_cycles = max((s.cycles_run for s in active), default=0)
        comparison = {
            "scope": "live",
            "days": max_cycles,
            "initial_capital_cad": active[0].initial_capital_cad,
            "benchmark_symbol": active[0].benchmark_symbol,
            "generated_at": utc_now().isoformat(),
            "results": rows,
            "learning_memory": learned_mem.model_dump(mode="json"),
        }
        self.repo.set_runtime_setting(_TEAM_COMPARE_KEY, json.dumps(comparison, ensure_ascii=False))
        return comparison

    # === Fast Historical Replay Simulation ===

    def run_historical_replay(
        self,
        name: str = "과거 데이터 고속 모의투자 검증",
        initial_capital_cad: float = 10000.0,
        days: int = 60,
        benchmark_symbol: str = "XEQT.TO",
        apply_learning: bool = True,
        team_id: str = "",
        team_preset_id: str = "",
    ) -> dict[str, Any]:
        quotes = self.orchestrator.market_provider.list_universe()
        tradable = [q for q in quotes if q.tfsa_eligible and q.wealthsimple_tradable][:20]
        if not tradable:
            tradable = quotes[:20]
        quote_map = {q.symbol: q for q in tradable}

        bench_sym = benchmark_symbol.strip().upper() or "XEQT.TO"
        symbols = list({q.symbol for q in tradable[:12]} | {bench_sym, "CASH.TO"})
        range_str = "2y" if days > 220 else ("1y" if days > 100 else "6mo")
        history_map: dict[str, list[tuple[str, float]]] = {}
        for sym in symbols:
            if sym in quote_map or sym == bench_sym:
                history_map[sym] = self.orchestrator.market_provider.fetch_history_closes(sym, range_str=range_str)

        min_len = min((len(s) for s in history_map.values() if s), default=0)
        n_days = min(max(days, 5), max(min_len, 5))
        if min_len < 5:
            # Minimal fallback curve if history completely empty
            bench_series = [("D01", 34.0), ("D02", 34.1), ("D03", 34.25), ("D04", 34.4), ("D05", 34.6)]
            n_days = len(bench_series)
            dates = [d for d, _ in bench_series]
            aligned = {sym: [q.price for _ in range(n_days)] for sym, q in quote_map.items()}
            aligned[bench_sym] = [p for _, p in bench_series]
        else:
            bench_slice = history_map[bench_sym][-n_days:]
            dates = [pt[0] for pt in bench_slice]
            aligned = {
                sym: [pt[1] for pt in pts[-n_days:]]
                for sym, pts in history_map.items()
                if len(pts) >= n_days
            }

        session, rep, learned_mem = self._simulate_replay_window(
            session_name=name.strip() or f"{n_days}일 고속 검증",
            dates=dates,
            aligned=aligned,
            quote_map=quote_map,
            bench_sym=bench_sym,
            initial_capital_cad=initial_capital_cad,
            team_id=team_id,
            team_preset_id=team_preset_id,
            apply_learning=apply_learning,
            learning_weight=1.0,
        )
        self._archive_session(session)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_REPLAY_COMPLETED",
                summary=(
                    f"{n_days}일 고속 모의투자 완료: 수익률 {rep.total_return_pct:+.2f}% "
                    f"(알파 {rep.alpha_pct:+.2f}%), 적합도 {rep.readiness_verdict}"
                ),
            )
        )
        return {
            "session": session.model_dump(mode="json"),
            "report": rep.model_dump(mode="json"),
            "learning_memory": learned_mem.model_dump(mode="json"),
        }

    def _simulate_replay_window(
        self,
        *,
        session_name: str,
        dates: list[str],
        aligned: dict[str, list[float]],
        quote_map: dict[str, AssetQuote],
        bench_sym: str,
        initial_capital_cad: float,
        team_id: str = "",
        team_preset_id: str = "",
        apply_learning: bool = False,
        learning_weight: float = 1.0,
    ) -> tuple[PaperTestSession, PaperTestReport, AgentLearningMemory]:
        """Simulate one historical window over aligned daily prices for a team."""
        n_days = len(dates)
        clones, r_team_id, r_team_name, overrides = self._resolve_team_for_paper(
            initial_capital_cad, team_id=team_id, team_preset_id=team_preset_id
        )
        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        desk = self.repo.get_desk_config()
        desk_override_keys = {
            "trailing_stop_pct",
            "max_firm_trades_per_day",
            "crash_buy_freeze_threshold",
            "crash_liquidation_threshold",
            "firm_max_single_symbol_pct",
            "firm_max_factor_pct",
            "firm_max_volatility_pct",
            "min_holding_days",
        }
        desk_updates = {k: v for k, v in overrides.items() if k in desk_override_keys}
        if desk_updates:
            desk = desk.model_copy(update=desk_updates)
        ps = self.repo.get_portfolio_settings()
        fallback_start = utc_now() - timedelta(days=n_days)
        bench_start = aligned[bench_sym][0] if aligned.get(bench_sym) else 34.0
        full_name = f"[{r_team_name}] {session_name}" if r_team_id and r_team_name not in session_name else session_name

        try:
            started_dt = datetime.strptime(dates[0][:10], "%Y-%m-%d") if dates and len(dates[0]) >= 10 else fallback_start
        except ValueError:
            started_dt = fallback_start

        session = PaperTestSession(
            name=full_name,
            team_id=r_team_id,
            team_name=r_team_name,
            mode=PaperTestModeType.HISTORICAL_REPLAY,
            status=PaperTestStatus.RUNNING,
            benchmark_symbol=bench_sym,
            benchmark_start_price=bench_start,
            initial_capital_cad=round(initial_capital_cad, 2),
            current_equity_cad=round(initial_capital_cad, 2),
            peak_equity_cad=round(initial_capital_cad, 2),
            started_at=started_dt,
            paper_agents=clones,
        )

        raw_curve: list[PaperEquityPoint] = []
        recent_trade_days: list[int] = []

        for idx in range(n_days):
            date_lbl = dates[idx]
            try:
                sim_dt = datetime.strptime(date_lbl[:10], "%Y-%m-%d") if len(date_lbl) >= 10 else (fallback_start + timedelta(days=idx))
            except ValueError:
                sim_dt = fallback_start + timedelta(days=idx)
            day_prices = {sym: series[idx] for sym, series in aligned.items()}

            b_now = day_prices.get(bench_sym, bench_start)
            b_prev = aligned[bench_sym][idx - 1] if idx > 0 and aligned.get(bench_sym) else b_now
            b_20 = aligned[bench_sym][max(0, idx - 20)] if aligned.get(bench_sym) else b_now
            chg_1d = ((b_now - b_prev) / max(b_prev, 0.01)) * 100.0
            chg_20d = ((b_now - b_20) / max(b_20, 0.01)) * 100.0
            est_vix = max(11.0, min(42.0, 15.5 - chg_1d * 2.4 - min(0.0, chg_20d) * 0.9))

            syn_indices = [
                MarketIndex(symbol="^GSPC", name="Index Proxy", value=b_now, change_pct=round(chg_1d, 2), currency="CAD"),
                MarketIndex(symbol="^VIX", name="Vol Proxy", value=round(est_vix, 2), change_pct=round(-chg_1d * 2.0, 2), currency="PTS"),
            ]
            syn_sectors = [
                SectorTrend(
                    sector="Broad Equity",
                    change_pct=round(chg_1d, 2),
                    sentiment=Sentiment.BULLISH if chg_1d > 0 else Sentiment.BEARISH if chg_1d < -0.5 else Sentiment.NEUTRAL,
                    driver="Replay",
                )
            ]
            syn_news = [
                NewsItem(
                    title="Replay pulse",
                    source="Replay",
                    sentiment=Sentiment.BEARISH if chg_1d <= -1.5 else Sentiment.BULLISH if chg_1d >= 0.6 else Sentiment.NEUTRAL,
                    summary="Replay",
                )
            ]
            day_quotes: list[AssetQuote] = []
            for sym, q in quote_map.items():
                if sym not in day_prices:
                    continue
                p_now = day_prices[sym]
                p_prev = aligned[sym][idx - 1] if idx > 0 else p_now
                lookback_idx = max(0, idx - 60)
                p_ref = aligned[sym][lookback_idx]
                r1 = ((p_now - p_prev) / max(p_prev, 0.01)) * 100.0
                bars = max(1, idx - lookback_idx)
                raw_3m = ((p_now - p_ref) / max(p_ref, 0.01)) * 100.0
                r3m = raw_3m * (60.0 / bars) if idx > 0 and bars < 60 else raw_3m
                day_quotes.append(
                    q.model_copy(
                        update={
                            "price": p_now,
                            "change_pct_1d": round(r1, 2),
                            "change_pct_3m": round(max(-35.0, min(45.0, r3m)), 2),
                            "week52_low": min(q.week52_low, p_now * 0.92),
                            "week52_high": max(q.week52_high, p_now * 1.02),
                        }
                    )
                )

            sig = evaluate_market_cycle(syn_indices, syn_sectors, syn_news, day_quotes)
            overview = MarketOverview(
                regime=MarketRegime.RISK_OFF if sig.phase in {MarketCyclePhase.CRASH, MarketCyclePhase.DEFENSIVE} else MarketRegime.RISK_ON if sig.phase == MarketCyclePhase.BREAKOUT else MarketRegime.NEUTRAL,
                cycle_signal=sig,
                macro_summary="Historical Replay",
                usd_cad_rate=usd_cad,
                indices=syn_indices,
                sector_trends=syn_sectors,
                news=syn_news,
            )
            recs = self.orchestrator.scorer.score_universe(day_quotes, overview, ps)
            rec_map = {r.symbol: r for r in recs}

            if idx > 0:
                self._accrue_dividends(session, quote_map, usd_cad, 1.0 / 252.0)
                self._accrue_usd_plan_fee(session, 1.0 / 252.0, active_team_count=1)

            for ag in session.paper_agents:
                ag.trades_today = 0
                self._recalc_agent_equity(ag, day_prices, usd_cad)

            trades_30d = sum(1 for d in recent_trade_days if (idx - d) <= 30)
            day_quote_map = {q.symbol: q for q in day_quotes}
            for ag in session.paper_agents:
                if trades_30d >= desk.max_firm_trades_per_30d or ag.trades_today >= ag.max_daily_trades:
                    break
                sold = False
                for pos in list(ag.positions):
                    rec = rec_map.get(pos.symbol)
                    day_q = day_quote_map.get(pos.symbol)
                    day_chg_pct = float(day_q.change_pct_1d) if day_q is not None else 0.0
                    pnl_pct = ((pos.market_price - pos.avg_cost) / pos.avg_cost * 100.0) if pos.avg_cost > 0 else 0.0
                    held_days = max(0, (sim_dt.replace(tzinfo=None) - pos.acquired_at.replace(tzinfo=None)).days)
                    held_val = self.fm_engine._quote_price_in_currency(
                        pos.market_value, pos.currency, ag.budget_currency, usd_cad
                    )
                    pos_weight_pct = ((held_val / ag.total_value) * 100.0) if ag.total_value > 0 else 0.0

                    stop_hit = pnl_pct <= -max(6.0, ag.max_drawdown_pct * 0.8)
                    crash_hit = desk.crash_guard_enabled and sig.crash_risk_score >= desk.crash_liquidation_threshold and pos.symbol not in SAFE_CASH_SYMBOLS
                    flash_crash_hit = (
                        desk.early_exit_exceptions_enabled
                        and day_q is not None
                        and day_chg_pct <= desk.early_flash_crash_1d_pct
                        and pnl_pct <= -3.0
                        and pos.symbol not in SAFE_CASH_SYMBOLS
                    )
                    peak_drop_hit = (
                        desk.early_exit_exceptions_enabled
                        and pos.peak_price >= pos.avg_cost * 1.12
                        and pos.market_price <= pos.peak_price * (1.0 - desk.early_peak_drop_protect_pct / 100.0)
                        and pos.symbol not in SAFE_CASH_SYMBOLS
                    )
                    can_surge_retrim = self.fm_engine._can_partial_retrim(
                        pos, sim_dt, desk.early_surge_retrim_step_pct
                    )
                    early_surge_hit = (
                        desk.early_exit_exceptions_enabled
                        and can_surge_retrim
                        and pnl_pct >= desk.early_surge_take_profit_pct
                        and pos.symbol not in SAFE_CASH_SYMBOLS
                        and (pos.quantity >= 2.0 or pnl_pct >= desk.early_surge_take_profit_pct + 10.0)
                    )
                    conc_trim_hit = (
                        desk.early_exit_exceptions_enabled
                        and can_surge_retrim
                        and pos_weight_pct >= desk.early_concentration_trim_pct
                        and pnl_pct >= 15.0
                        and pos.symbol not in SAFE_CASH_SYMBOLS
                    )
                    trail_hit = (
                        sig.phase == MarketCyclePhase.BREAKOUT
                        and pos.peak_price > pos.avg_cost * 1.05
                        and pos.market_price <= pos.peak_price * (1.0 - desk.trailing_stop_pct / 100.0)
                    )
                    profit_hit = sig.phase != MarketCyclePhase.BREAKOUT and pnl_pct >= 18.0 and ag.personality.value != "AGGRESSIVE"

                    should_sell = (
                        stop_hit
                        or crash_hit
                        or flash_crash_hit
                        or peak_drop_hit
                        or early_surge_hit
                        or conc_trim_hit
                        or trail_hit
                        or profit_hit
                    )
                    is_emerg = stop_hit or crash_hit or flash_crash_hit
                    is_exc = peak_drop_hit or early_surge_hit or conc_trim_hit
                    if should_sell and pos.quantity >= 1.0:
                        allow_early = is_emerg or (is_exc and (not desk.block_same_day_roundtrip or held_days >= 1))
                        if desk.cra_anti_daytrading_enabled and not allow_early and held_days < desk.min_holding_days:
                            continue
                        if crash_hit or (stop_hit and pnl_pct <= -10.0):
                            ratio = 0.75
                        elif early_surge_hit and not (stop_hit or crash_hit or flash_crash_hit or peak_drop_hit):
                            ratio = desk.early_surge_trim_ratio
                        elif conc_trim_hit and not (stop_hit or crash_hit or flash_crash_hit or peak_drop_hit):
                            ratio = 0.30
                        else:
                            ratio = 0.5
                        sell_qty = min(pos.quantity, max(1.0, float(math.floor(pos.quantity * ratio))))
                        reason = (
                            "폭락 CRASH 현금화"
                            if crash_hit
                            else "손절 리스크 관리"
                            if stop_hit
                            else "급하락 서킷브레이커 예외"
                            if flash_crash_hit
                            else "고점 대비 급락 수익보호 예외"
                            if peak_drop_hit
                            else "급등 부분 익절 예외"
                            if early_surge_hit
                            else "단일종목 편중 급팽창 리밸런싱 예외"
                            if conc_trim_hit
                            else "트레일링 스탑"
                            if trail_hit
                            else "목표수익 실현"
                        )
                        self._execute_virtual_trade(
                            session=session,
                            agent=ag,
                            symbol=pos.symbol,
                            name=pos.name,
                            asset_type=pos.asset_type,
                            currency=pos.currency,
                            side=OrderSide.SELL,
                            qty=sell_qty,
                            price=pos.market_price,
                            usd_cad_rate=usd_cad,
                            market_phase=sig.phase.value,
                            rationale=reason,
                            sim_dt=sim_dt,
                            sim_label=date_lbl,
                        )
                        self._recalc_agent_equity(ag, day_prices, usd_cad)
                        recent_trade_days.append(idx)
                        trades_30d += 1
                        sold = True
                        break

                if sold or (idx % 5 != 0) or trades_30d >= desk.max_firm_trades_per_30d:
                    continue

                freeze = desk.crash_guard_enabled and sig.crash_risk_score >= desk.crash_buy_freeze_threshold
                overheat = sig.overheat_score >= desk.overheat_fomo_threshold
                candidates: list[tuple[float, Recommendation]] = []
                for r in recs:
                    if r.asset_type not in ag.allowed_asset_types or r.currency not in ag.allowed_currencies:
                        continue
                    if freeze and r.symbol not in SAFE_CASH_SYMBOLS:
                        continue
                    adj = self.fm_engine._personality_adjusted_score(ag, r)
                    if adj >= ag.min_recommendation_score:
                        candidates.append((adj, r))
                candidates.sort(key=lambda x: x[0], reverse=True)
                if not candidates:
                    continue

                max_bud = min(ag.cash_balance, ag.total_value * (ag.max_single_trade_pct / 100.0))
                if max_bud <= 50.0:
                    continue
                for adj_s, r in candidates:
                    vol_scale = (
                        max(0.35, min(1.0, 18.0 / float(r_q.volatility_pct)))
                        if (
                            r.symbol not in SAFE_CASH_SYMBOLS
                            and (r_q := quote_map.get(r.symbol)) is not None
                            and r_q.volatility_pct > 18.0
                        )
                        else 1.0
                    )
                    eff_bud = max_bud * vol_scale * (0.5 if (overheat and r.symbol not in SAFE_CASH_SYMBOLS) else 1.0)
                    unit_cad = self.fm_engine._quote_price_in_currency(r.current_price, r.currency, Currency.CAD, usd_cad)
                    if unit_cad <= 0:
                        continue
                    qty = float(math.floor(eff_bud / unit_cad))
                    if qty < 1.0:
                        continue
                    self._execute_virtual_trade(
                        session=session,
                        agent=ag,
                        symbol=r.symbol,
                        name=r.name,
                        asset_type=r.asset_type,
                        currency=r.currency,
                        side=OrderSide.BUY,
                        qty=qty,
                        price=r.current_price,
                        usd_cad_rate=usd_cad,
                        market_phase=sig.phase.value,
                        rationale=f"스윙 분할매수(추천 {adj_s:.1f}%, 국면 {sig.phase.value})",
                        sim_dt=sim_dt,
                        sim_label=date_lbl,
                    )
                    self._recalc_agent_equity(ag, day_prices, usd_cad)
                    recent_trade_days.append(idx)
                    trades_30d += 1
                    break

            tot_eq = round(sum(a.total_value for a in session.paper_agents), 2)
            session.current_equity_cad = tot_eq
            session.peak_equity_cad = round(max(session.peak_equity_cad, tot_eq), 2)
            dd = round(max(0.0, (session.peak_equity_cad - tot_eq) / session.peak_equity_cad * 100.0), 2) if session.peak_equity_cad > 0 else 0.0
            session.max_drawdown_pct = round(max(session.max_drawdown_pct, dd), 2)
            bench_eq = round(initial_capital_cad * (b_now / max(bench_start, 0.01)), 2)
            raw_curve.append(PaperEquityPoint(label=date_lbl, equity_cad=tot_eq, benchmark_cad=bench_eq, phase=sig.phase.value))

        step = max(1, len(raw_curve) // 45)
        idxs = list(range(0, len(raw_curve), step))
        if raw_curve and idxs[-1] != len(raw_curve) - 1:
            idxs.append(len(raw_curve) - 1)
        session.equity_curve = [raw_curve[i] for i in idxs]
        session.cycles_run = n_days
        session.ended_at = utc_now()
        session.status = PaperTestStatus.COMPLETED

        learned_mem, new_lessons = (
            self.learn_from_session(session, weight=learning_weight) if apply_learning else (self.get_learning_memory(), [])
        )
        report = self._build_report(session, new_lessons)
        session.report = report
        return session, report, learned_mem

    def run_yearly_stress_test(
        self,
        start_year: int = 1996,
        end_year: int = 2026,
        initial_capital_cad: float = 10000.0,
        benchmark_symbol: str = "XEQT.TO",
        team_id: str = "",
        team_preset_id: str = "",
        apply_learning: bool = True,
        use_time_decay: bool = True,
    ) -> dict[str, Any]:
        """Run year-by-year historical stress test (e.g., 1996-2026) with ETF proxy mapping & time-decay learning."""
        s_yr = min(start_year, end_year)
        e_yr = max(start_year, end_year)
        quotes = self.orchestrator.market_provider.list_universe()
        tradable = ([q for q in quotes if q.tfsa_eligible and q.wealthsimple_tradable] or quotes)[:20]
        quote_map = {q.symbol: q for q in tradable}

        bench_sym = benchmark_symbol.strip().upper() or "XEQT.TO"
        base_syms = list({q.symbol for q in tradable[:12]} | {bench_sym, "CASH.TO"})
        proxy_syms = {p for sym in base_syms for p in _HISTORICAL_PROXIES.get(sym, [])}
        fetch_syms = sorted((set(base_syms) | proxy_syms | {"SPY", "QQQ", "XIU.TO", "^GSPTSE"}))

        max_histories: dict[str, list[tuple[str, float]]] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {
                sym: pool.submit(self.orchestrator.market_provider.fetch_history_closes, sym, "max")
                for sym in fetch_syms
            }
            for sym, fut in futs.items():
                try:
                    pts = fut.result(timeout=15.0)
                    if pts:
                        max_histories[sym] = pts
                except Exception:
                    continue

        by_sym_year: dict[str, dict[int, list[tuple[str, float]]]] = {}
        for sym, pts in max_histories.items():
            yr_map: dict[int, list[tuple[str, float]]] = {}
            for d_str, px in pts:
                if len(d_str) >= 4 and d_str[:4].isdigit():
                    yr_map.setdefault(int(d_str[:4]), []).append((d_str, px))
            by_sym_year[sym] = yr_map

        def _align_series(target_dates: list[str], raw_pts: list[tuple[str, float]]) -> list[float]:
            lookup = dict(raw_pts)
            out: list[float] = []
            last_px = raw_pts[0][1]
            idx_ptr = 0
            for dt in target_dates:
                if dt in lookup:
                    last_px = lookup[dt]
                else:
                    while idx_ptr < len(raw_pts) and raw_pts[idx_ptr][0] <= dt:
                        last_px = raw_pts[idx_ptr][1]
                        idx_ptr += 1
                out.append(last_px)
            return out

        yearly_rows: list[dict[str, Any]] = []
        compounded = 1.0
        learned_mem = self.get_learning_memory()

        for yr in range(s_yr, e_yr + 1):
            bench_pts = by_sym_year.get(bench_sym, {}).get(yr, [])
            bench_proxy = ""
            if len(bench_pts) < 40:
                for p_sym in [*_HISTORICAL_PROXIES.get(bench_sym, []), "SPY", "^GSPTSE"]:
                    cand_pts = by_sym_year.get(p_sym, {}).get(yr, [])
                    if len(cand_pts) >= 40:
                        bench_pts = cand_pts
                        bench_proxy = p_sym
                        break
            if len(bench_pts) < 20:
                continue

            yr_dates = [pt[0] for pt in bench_pts]
            aligned_yr: dict[str, list[float]] = {bench_sym: [pt[1] for pt in bench_pts]}
            proxies_used = 1 if bench_proxy else 0

            for sym in base_syms:
                if sym == bench_sym:
                    continue
                real_pts = by_sym_year.get(sym, {}).get(yr, [])
                if len(real_pts) >= max(20, int(len(yr_dates) * 0.5)):
                    aligned_yr[sym] = _align_series(yr_dates, real_pts)
                    continue
                matched_proxy = False
                for p_sym in _HISTORICAL_PROXIES.get(sym, []):
                    p_pts = by_sym_year.get(p_sym, {}).get(yr, [])
                    if len(p_pts) >= max(20, int(len(yr_dates) * 0.5)):
                        aligned_yr[sym] = _align_series(yr_dates, p_pts)
                        proxies_used += 1
                        matched_proxy = True
                        break
                if not matched_proxy and sym == "CASH.TO":
                    aligned_yr[sym] = [round(50.0 * (1.0 + 0.03 * (i / max(len(yr_dates), 1))), 4) for i in range(len(yr_dates))]

            decay_w = round(max(0.10, 0.85 ** (e_yr - yr)), 3) if use_time_decay else 1.0
            session, rep, learned_mem = self._simulate_replay_window(
                session_name=f"{yr}년 스트레스 검증",
                dates=yr_dates,
                aligned=aligned_yr,
                quote_map=quote_map,
                bench_sym=bench_sym,
                initial_capital_cad=initial_capital_cad,
                team_id=team_id,
                team_preset_id=team_preset_id,
                apply_learning=apply_learning,
                learning_weight=decay_w,
            )
            compounded *= 1.0 + (rep.total_return_pct / 100.0)
            top_syms = [s.symbol for s in (rep.symbol_summaries or [])[:3]]
            yearly_rows.append(
                {
                    "year": yr,
                    "event_label": _CRISIS_YEAR_LABELS.get(yr, "정상 장세"),
                    "trading_days": len(yr_dates),
                    "total_return_pct": rep.total_return_pct,
                    "benchmark_return_pct": rep.benchmark_return_pct,
                    "alpha_pct": rep.alpha_pct,
                    "max_drawdown_pct": rep.max_drawdown_pct,
                    "sharpe_ratio": rep.sharpe_ratio,
                    "win_rate_pct": rep.win_rate_pct,
                    "total_trades": rep.total_trades,
                    "readiness_verdict": rep.readiness_verdict,
                    "readiness_score": rep.readiness_score,
                    "learning_weight": decay_w,
                    "top_symbols": top_syms,
                    "proxies_used": proxies_used,
                    "bench_proxy": bench_proxy,
                    "team_name": session.team_name,
                }
            )

        years_tested = len(yearly_rows)
        pos_years = sum(1 for r in yearly_rows if r["total_return_pct"] > 0)
        beat_years = sum(1 for r in yearly_rows if r["alpha_pct"] > 0)
        avg_ret = round(sum(r["total_return_pct"] for r in yearly_rows) / years_tested, 2) if years_tested else 0.0
        avg_alpha = round(sum(r["alpha_pct"] for r in yearly_rows) / years_tested, 2) if years_tested else 0.0
        worst_dd = round(max((r["max_drawdown_pct"] for r in yearly_rows), default=0.0), 2)
        best_yr = max(yearly_rows, key=lambda r: r["total_return_pct"], default=None)
        worst_yr = min(yearly_rows, key=lambda r: r["total_return_pct"], default=None)

        stress_result = {
            "start_year": s_yr,
            "end_year": e_yr,
            "years_tested": years_tested,
            "initial_capital_cad": round(initial_capital_cad, 2),
            "benchmark_symbol": bench_sym,
            "team_name": yearly_rows[0]["team_name"] if yearly_rows else "전체 활성 매니저",
            "use_time_decay": use_time_decay,
            "positive_years": pos_years,
            "positive_year_rate_pct": round((pos_years / years_tested) * 100.0, 1) if years_tested else 0.0,
            "beat_benchmark_years": beat_years,
            "avg_annual_return_pct": avg_ret,
            "avg_alpha_pct": avg_alpha,
            "max_drawdown_overall_pct": worst_dd,
            "compounded_multiple": round(compounded, 2),
            "best_year": {"year": best_yr["year"], "return_pct": best_yr["total_return_pct"]} if best_yr else None,
            "worst_year": {"year": worst_yr["year"], "return_pct": worst_yr["total_return_pct"]} if worst_yr else None,
            "results": yearly_rows,
            "learning_memory": learned_mem.model_dump(mode="json"),
            "generated_at": utc_now().isoformat(),
        }
        self.repo.set_runtime_setting(_YEARLY_STRESS_KEY, json.dumps(stress_result, ensure_ascii=False))
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_YEARLY_STRESS_TEST",
                summary=(
                    f"{s_yr}~{e_yr} ({years_tested}년) 연도별 스트레스 테스트 완료 — "
                    f"연평균 {avg_ret:+.2f}%, 플러스 연도 {pos_years}/{years_tested}년, 복리 {compounded:.2f}배"
                ),
            )
        )
        return stress_result

    def run_all_teams_replay(
        self,
        initial_capital_cad: float = 10000.0,
        days: int = 60,
        benchmark_symbol: str = "XEQT.TO",
        scope: str = "auto",
        apply_learning: bool = True,
    ) -> dict[str, Any]:
        """Run historical replay across every active team or all curated team presets and rank results."""
        active_teams = self.repo.list_teams()
        use_active = (scope == "active" or (scope == "auto" and len(active_teams) > 0)) and len(active_teams) > 0

        targets: list[dict[str, str]] = []
        if use_active:
            for tm in active_teams:
                targets.append(
                    {
                        "team_id": tm.team_instance_id,
                        "team_preset_id": "",
                        "risk_profile": tm.risk_profile,
                        "team_name": tm.name,
                    }
                )
        else:
            for preset in self.fm_engine._all_team_presets():
                targets.append(
                    {
                        "team_id": "",
                        "team_preset_id": str(preset["team_id"]),
                        "risk_profile": str(preset["risk_profile"]),
                        "team_name": str(preset["name"]),
                    }
                )

        rows: list[dict[str, Any]] = []
        sessions_by_id: dict[str, PaperTestSession] = {}
        for tgt in targets:
            try:
                res = self.run_historical_replay(
                    name=f"{days}일 팀 비교검증",
                    initial_capital_cad=initial_capital_cad,
                    days=days,
                    benchmark_symbol=benchmark_symbol,
                    apply_learning=False,
                    team_id=tgt["team_id"],
                    team_preset_id=tgt["team_preset_id"],
                )
            except KeyError:
                continue
            sess_dict = res["session"]
            rep = res["report"]
            sess_obj = self.get_session_by_id(sess_dict["session_id"])
            if sess_obj is not None:
                sessions_by_id[sess_dict["session_id"]] = sess_obj
            rows.append(
                {
                    "session_id": sess_dict["session_id"],
                    "team_id": sess_dict.get("team_id") or tgt["team_id"] or f"preset:{tgt['team_preset_id']}",
                    "team_name": sess_dict.get("team_name") or tgt["team_name"],
                    "risk_profile": tgt["risk_profile"],
                    "total_return_pct": rep["total_return_pct"],
                    "benchmark_return_pct": rep["benchmark_return_pct"],
                    "alpha_pct": rep["alpha_pct"],
                    "max_drawdown_pct": rep["max_drawdown_pct"],
                    "sharpe_ratio": rep["sharpe_ratio"],
                    "win_rate_pct": rep["win_rate_pct"],
                    "total_trades": rep["total_trades"],
                    "readiness_verdict": rep["readiness_verdict"],
                    "readiness_score": rep["readiness_score"],
                }
            )

        rows.sort(key=lambda r: (r["readiness_score"], r["total_return_pct"]), reverse=True)
        for idx, row in enumerate(rows, start=1):
            row["rank"] = idx

        learned_mem = self.get_learning_memory()
        if apply_learning and rows:
            best_sess = sessions_by_id.get(rows[0]["session_id"])
            if best_sess is not None:
                learned_mem, _ = self.learn_from_session(best_sess)

        comparison = {
            "scope": "active" if use_active else "presets",
            "days": days,
            "initial_capital_cad": round(initial_capital_cad, 2),
            "benchmark_symbol": benchmark_symbol.strip().upper() or "XEQT.TO",
            "generated_at": utc_now().isoformat(),
            "results": rows,
            "learning_memory": learned_mem.model_dump(mode="json"),
        }
        self.repo.set_runtime_setting(_TEAM_COMPARE_KEY, json.dumps(comparison, ensure_ascii=False))
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PAPER_ALL_TEAMS_REPLAY",
                summary=(
                    f"전체 {len(rows)}개 팀 {days}일 일괄 모의투자 비교 완료 — "
                    + (f"1위: {rows[0]['team_name']} ({rows[0]['total_return_pct']:+.2f}%)" if rows else "결과 없음")
                ),
            )
        )
        return comparison

    # === Adaptive Learning & Report Generation ===

    def learn_from_session(
        self,
        session: PaperTestSession,
        weight: float = 1.0,
    ) -> tuple[AgentLearningMemory, list[str]]:
        """Analyze executed trades and open positions from a completed paper session and persist lessons."""
        mem = self.get_learning_memory()
        w = max(0.05, min(1.0, float(weight)))
        sym_pnls: dict[str, list[float]] = {}
        pers_pnls: dict[str, list[float]] = {}
        phase_pnls: dict[str, list[float]] = {}

        # Realized SELL outcomes
        for t in session.trades:
            if t.side == OrderSide.SELL and t.value_cad > 0:
                pct = (t.realized_pnl_cad / max(t.value_cad - t.realized_pnl_cad, 1.0)) * 100.0
                sym_pnls.setdefault(t.symbol, []).append(pct)
                pers_pnls.setdefault(t.personality, []).append(pct)
                phase_pnls.setdefault(t.market_phase, []).append(pct)

        # End-of-session open position MTM performance
        for ag in session.paper_agents:
            pers_pnls.setdefault(ag.personality.value, []).append(ag.return_pct)
            for pos in ag.positions:
                if pos.avg_cost > 0:
                    u_pct = ((pos.market_price - pos.avg_cost) / pos.avg_cost) * 100.0
                    sym_pnls.setdefault(pos.symbol, []).append(u_pct)

        def _merge(bucket: dict[str, dict[str, float]], samples: dict[str, list[float]]) -> None:
            for key, vals in samples.items():
                cur = bucket.get(key, {"count": 0.0, "wins": 0.0, "avg_pnl_pct": 0.0})
                prev_n = float(cur["count"])
                add_n = len(vals) * w
                new_n = prev_n + add_n
                wins = float(cur["wins"]) + sum(w for v in vals if v > 0)
                total_sum = float(cur["avg_pnl_pct"]) * prev_n + sum(vals) * w
                avg_v = total_sum / max(new_n, 1e-6)
                bucket[key] = {
                    "count": round(new_n, 2),
                    "wins": round(wins, 2),
                    "avg_pnl_pct": round(avg_v, 2),
                }

        _merge(mem.symbol_stats, sym_pnls)
        _merge(mem.personality_stats, pers_pnls)
        _merge(mem.phase_stats, phase_pnls)

        for sym, st in mem.symbol_stats.items():
            n_obs = max(0.0, float(st.get("count", 0.0)))
            shrink = n_obs / (n_obs + 5.0)
            adj = max(-3.0, min(3.0, round(st["avg_pnl_pct"] * 0.15 * shrink, 2)))
            mem.symbol_score_adjustments[sym] = adj

        new_lessons: list[str] = []
        if sym_pnls:
            best_sym = max(sym_pnls.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
            worst_sym = min(sym_pnls.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
            b_avg = sum(best_sym[1]) / len(best_sym[1])
            w_avg = sum(worst_sym[1]) / len(worst_sym[1])
            new_lessons.append(f"최우수 성과 티커: {best_sym[0]} (평균 {b_avg:+.1f}% → 스코어 {mem.symbol_score_adjustments.get(best_sym[0], 0):+.1f}점 학습)")
            if w_avg < 0:
                new_lessons.append(f"부진 유의 티커: {worst_sym[0]} (평균 {w_avg:+.1f}% → 선별 기준 강화)")

        if session.paper_agents:
            top_ag = max(session.paper_agents, key=lambda a: a.return_pct)
            new_lessons.append(f"최고 성과 PM 성향: {top_ag.personality.value} ({top_ag.name}, {top_ag.return_pct:+.2f}%)")

        if session.max_drawdown_pct > 10.0:
            new_lessons.append(f"세션 최대낙폭 -{session.max_drawdown_pct:.1f}% 기록 → DEFENSIVE 현금 비중 상향 권장")
        else:
            new_lessons.append(f"낙폭 통제 우수 (최대낙폭 -{session.max_drawdown_pct:.1f}%)")

        mem.sessions_learned += 1
        mem.total_trades_analyzed += len(session.trades)
        combined = new_lessons + [x for x in mem.lessons if x not in new_lessons]
        mem.lessons = combined[:12]
        self.save_learning_memory(mem)
        return mem, new_lessons

    def _build_report(self, session: PaperTestSession, learned_lessons: list[str]) -> PaperTestReport:
        init_c = max(session.initial_capital_cad, 1.0)
        final_eq = session.current_equity_cad
        tot_ret = round(((final_eq - init_c) / init_c) * 100.0, 2)
        bench_final = session.equity_curve[-1].benchmark_cad if session.equity_curve else init_c
        bench_ret = round(((bench_final - init_c) / init_c) * 100.0, 2)
        alpha = round(tot_ret - bench_ret, 2)

        # Approximate Sharpe from equity curve steps
        rets: list[float] = []
        for i in range(1, len(session.equity_curve)):
            prev_e = max(session.equity_curve[i - 1].equity_cad, 1.0)
            rets.append((session.equity_curve[i].equity_cad - prev_e) / prev_e)
        if len(rets) >= 3:
            mean_r = sum(rets) / len(rets)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1))
            if session.mode == PaperTestModeType.HISTORICAL_REPLAY:
                periods_per_year = 252.0
            else:
                elapsed_days = max(
                    (utc_now().replace(tzinfo=None) - session.started_at.replace(tzinfo=None)).total_seconds()
                    / 86400.0,
                    1.0,
                )
                obs_per_day = max(0.25, len(rets) / elapsed_days)
                periods_per_year = min(252.0 * 4.0, 252.0 * obs_per_day)
            rf_period = 0.035 / periods_per_year
            sharpe = (
                round(((mean_r - rf_period) / std_r) * math.sqrt(periods_per_year), 2)
                if std_r > 1e-8
                else 0.0
            )
        else:
            sharpe = 0.0

        sell_trades = [t for t in session.trades if t.side == OrderSide.SELL]
        if sell_trades:
            wins = sum(1 for t in sell_trades if t.realized_pnl_cad > 0)
            win_rate = round((wins / len(sell_trades)) * 100.0, 1)
            avg_hold = round(sum(t.holding_days for t in sell_trades) / len(sell_trades), 1)
        else:
            profitable_pms = sum(1 for a in session.paper_agents if a.return_pct > 0)
            win_rate = round((profitable_pms / max(len(session.paper_agents), 1)) * 100.0, 1)
            avg_hold = float(max(session.cycles_run, 1))

        # CRA TFSA Compliance verification across simulated trades
        desk = self.repo.get_desk_config()
        allowed_early_keywords = ("손절", "CRASH", "예외", "급락", "급등", "수익보호", "편중", "해고")
        non_emerg_early = [
            t
            for t in sell_trades
            if t.holding_days < desk.min_holding_days and not any(kw in t.rationale for kw in allowed_early_keywords)
        ]
        cra_compliant = len(non_emerg_early) == 0
        cra_note = (
            f"CRA TFSA 비데이트레이딩 준수 (총 {len(session.trades)}건 거래, 조기 단타 매도 0건)"
            if cra_compliant
            else f"주의: 최소 보유일({desk.min_holding_days}일) 미만 비긴급 매도 {len(non_emerg_early)}건 발생"
        )

        # Go-Live Readiness Score (0..100) with strict hard gates
        score = 50.0
        if tot_ret >= 3.0:
            score += 15.0
        elif tot_ret > 0.0:
            score += 10.0
        elif tot_ret <= -5.0:
            score -= 20.0
        else:
            score -= 10.0

        if alpha >= 1.0:
            score += 10.0
        elif alpha >= 0.0:
            score += 5.0
        elif alpha <= -3.0:
            score -= 10.0

        if session.max_drawdown_pct <= 8.0:
            score += 10.0
        elif session.max_drawdown_pct <= 12.0:
            score += 5.0
        elif session.max_drawdown_pct > 18.0:
            score -= 15.0

        if sharpe >= 0.8:
            score += 10.0
        elif sharpe < 0.0:
            score -= 10.0

        if session.trades:
            if win_rate >= 55.0:
                score += 10.0
            elif win_rate < 40.0:
                score -= 10.0

        score += 10.0 if cra_compliant else -20.0
        score = round(max(0.0, min(100.0, score)), 1)
        ready_gate = (
            score >= 75.0
            and tot_ret > 0.0
            and sharpe >= 0.0
            and win_rate >= 40.0
            and cra_compliant
        )
        verdict = "READY" if ready_gate else ("CAUTION" if score >= 45.0 else "NOT_READY")

        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        sym_buckets: dict[str, dict[str, Any]] = {}

        def _get_bucket(sym: str) -> dict[str, Any]:
            return sym_buckets.setdefault(
                sym,
                {
                    "symbol": sym,
                    "buy_count": 0,
                    "sell_count": 0,
                    "total_buy_cad": 0.0,
                    "total_sell_cad": 0.0,
                    "ending_qty": 0.0,
                    "ending_value_cad": 0.0,
                    "realized_pnl_cad": 0.0,
                    "unrealized_pnl_cad": 0.0,
                    "managers": set(),
                },
            )

        for t in session.trades:
            b = _get_bucket(t.symbol)
            b["managers"].add(t.agent_name)
            if t.side == OrderSide.BUY:
                b["buy_count"] += 1
                b["total_buy_cad"] += float(t.value_cad)
            else:
                b["sell_count"] += 1
                b["total_sell_cad"] += float(t.value_cad)
                b["realized_pnl_cad"] += float(t.realized_pnl_cad)

        summaries: list[PaperAgentSummary] = []
        for ag in sorted(session.paper_agents, key=lambda x: x.return_pct, reverse=True):
            ag_trades = [t for t in session.trades if t.agent_id == ag.agent_id]
            ag_sells = [t for t in ag_trades if t.side == OrderSide.SELL]
            ag_win = (
                round(sum(1 for t in ag_sells if t.realized_pnl_cad > 0) / len(ag_sells) * 100.0, 1)
                if ag_sells
                else (100.0 if ag.return_pct >= 0 else 0.0)
            )
            grade = "A" if (ag.return_pct >= 2.0 and ag.drawdown_pct <= 8.0) else "B" if ag.return_pct >= 0 else "C"
            ending_holdings: list[dict[str, Any]] = []
            ordered_syms: list[str] = []
            for pos in ag.positions:
                if pos.symbol not in ordered_syms:
                    ordered_syms.append(pos.symbol)
                val_cad = self.fm_engine._quote_price_in_currency(
                    pos.market_value, pos.currency, Currency.CAD, usd_cad
                )
                raw_upnl = (pos.market_price - pos.avg_cost) * pos.quantity if pos.avg_cost > 0 else 0.0
                upnl_cad = self.fm_engine._quote_price_in_currency(
                    raw_upnl, pos.currency, Currency.CAD, usd_cad
                )
                ending_holdings.append(
                    {
                        "symbol": pos.symbol,
                        "quantity": round(float(pos.quantity), 4),
                        "avg_cost": round(float(pos.avg_cost), 4),
                        "market_price": round(float(pos.market_price), 4),
                        "market_value_cad": round(float(val_cad), 2),
                        "unrealized_pnl_cad": round(float(upnl_cad), 2),
                    }
                )
                b = _get_bucket(pos.symbol)
                b["managers"].add(ag.name)
                b["ending_qty"] += float(pos.quantity)
                b["ending_value_cad"] += float(val_cad)
                b["unrealized_pnl_cad"] += float(upnl_cad)

            for t in ag_trades:
                if t.symbol not in ordered_syms:
                    ordered_syms.append(t.symbol)

            summaries.append(
                PaperAgentSummary(
                    agent_id=ag.agent_id,
                    agent_name=ag.name,
                    personality=ag.personality.value,
                    allocated_cad=ag.allocated_budget,
                    final_equity_cad=ag.total_value,
                    return_pct=ag.return_pct,
                    max_drawdown_pct=ag.drawdown_pct,
                    trades_count=len(ag_trades),
                    win_rate_pct=ag_win,
                    realized_pnl_cad=ag.realized_pnl,
                    grade=grade,
                    traded_symbols=ordered_syms,
                    ending_holdings=ending_holdings,
                )
            )

        symbol_summaries = [
            PaperSymbolSummary(
                symbol=b["symbol"],
                buy_count=b["buy_count"],
                sell_count=b["sell_count"],
                total_buy_cad=round(b["total_buy_cad"], 2),
                total_sell_cad=round(b["total_sell_cad"], 2),
                ending_qty=round(b["ending_qty"], 4),
                ending_value_cad=round(b["ending_value_cad"], 2),
                realized_pnl_cad=round(b["realized_pnl_cad"], 2),
                unrealized_pnl_cad=round(b["unrealized_pnl_cad"], 2),
                total_pnl_cad=round(b["realized_pnl_cad"] + b["unrealized_pnl_cad"], 2),
                managers=sorted(b["managers"]),
            )
            for b in sym_buckets.values()
        ]
        symbol_summaries.sort(key=lambda x: (x.ending_value_cad, x.total_buy_cad), reverse=True)

        recs_advice: list[str] = []
        if verdict == "READY":
            recs_advice.append("모의투자 검증 지표가 실전 투입 기준(75점+ · 플러스 수익률 · 승률 40%+)을 모두 충족합니다. 초기엔 HUMAN_FINAL_GATE(사용자 최종 승인)로 소액 투입을 권장합니다.")
        elif verdict == "CAUTION":
            if tot_ret <= 0.0 and alpha > 0.0:
                recs_advice.append(
                    f"하락장 방어(벤치마크 대비 알파 {alpha:+.2f}%)는 우수했으나 누적 수익률({tot_ret:+.2f}%)이 마이너스입니다. 180~250거래일(상승장 포함) 추가 검증 후 투입하세요."
                )
            else:
                recs_advice.append("수익률/샤프/승률 지표가 실전 투입 기준에 미달해 추가 검증·파라미터 조정을 권장합니다.")
        else:
            recs_advice.append("실전 자금 투입 보류 권고: 리스크 파라미터(손절 한도, 최소 추천도, 하락장 방어 기준)를 보수적으로 재조정하세요.")
        if alpha < 0:
            recs_advice.append(f"벤치마크({session.benchmark_symbol} {bench_ret:+.2f}%) 대비 알파가 {alpha:+.2f}%입니다. XEQT/VFV 코어 ETF 비중 확대를 고려하세요.")

        ended_at = session.ended_at or utc_now()
        md_lines = [
            f"# MapleFolio 펀드매니저 모의투자 종료 리포트 ({session.name})",
            "",
            f"- **테스트 모드**: `{session.mode.value}` · **벤치마크**: `{session.benchmark_symbol}`",
            f"- **실전 투입 적합도**: **{verdict}** (`{score:.0f} / 100점`)",
            f"- **초기 자본 → 최종 평가자산**: `${init_c:,.2f} CAD` → `${final_eq:,.2f} CAD` (**{tot_ret:+.2f}%**)",
            f"- **벤치마크 수익률 / 알파**: `{bench_ret:+.2f}%` / **{alpha:+.2f}%**",
            f"- **최대 낙폭(MDD) / 샤프 지수**: `-{session.max_drawdown_pct:.2f}%` / `{sharpe:.2f}`",
            f"- **총 가상 거래 / 승률 / 평균 보유일**: `{len(session.trades)}회` / `{win_rate:.1f}%` / `{avg_hold:.1f}일`",
            f"- **CRA TFSA 준수 여부**: {'PASS' if cra_compliant else 'WARN'} — {cra_note}",
            "",
            "## 에이전트별 성과 리더보드",
            "| PM 이름 | 성향 | 배정(CAD) | 최종(CAD) | 수익률 | 낙폭 | 거래 | 등급 | 투자 종목 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
        for s in summaries:
            syms_str = ", ".join(s.traded_symbols) if s.traded_symbols else "-"
            md_lines.append(
                f"| {s.agent_name} | `{s.personality}` | ${s.allocated_cad:,.0f} | ${s.final_equity_cad:,.0f} | "
                f"{s.return_pct:+.2f}% | -{s.max_drawdown_pct:.2f}% | {s.trades_count}회 | **{s.grade}** | {syms_str} |"
            )
        if symbol_summaries:
            md_lines.extend(
                [
                    "",
                    "## 팀 투자 종목별 요약",
                    "| 종목 | 매수/매도 | 누적 매수(CAD) | 최종 보유 | 평가금액(CAD) | 총 손익(CAD) | 투자 매니저 |",
                    "| :--- | :---: | ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for ss in symbol_summaries:
                md_lines.append(
                    f"| {ss.symbol} | {ss.buy_count}/{ss.sell_count} | ${ss.total_buy_cad:,.0f} | "
                    f"{ss.ending_qty:g}주 | ${ss.ending_value_cad:,.0f} | {ss.total_pnl_cad:+,.0f} | {', '.join(ss.managers) or '-'} |"
                )
        md_lines.extend(["", "## 자동 학습된 교훈", *[f"- {l}" for l in learned_lessons], "", "## 운영 권고사항", *[f"- {r}" for r in recs_advice]])

        return PaperTestReport(
            session_id=session.session_id,
            mode=session.mode,
            benchmark_symbol=session.benchmark_symbol,
            started_at=session.started_at,
            ended_at=ended_at,
            initial_capital_cad=round(init_c, 2),
            final_equity_cad=round(final_eq, 2),
            total_return_pct=tot_ret,
            benchmark_return_pct=bench_ret,
            alpha_pct=alpha,
            max_drawdown_pct=session.max_drawdown_pct,
            sharpe_ratio=sharpe,
            win_rate_pct=win_rate,
            total_trades=len(session.trades),
            avg_holding_days=avg_hold,
            cra_compliant=cra_compliant,
            cra_note=cra_note,
            readiness_verdict=verdict,
            readiness_score=score,
            agent_summaries=summaries,
            symbol_summaries=symbol_summaries,
            learned_lessons=learned_lessons,
            recommendations=recs_advice,
            markdown_report="\n".join(md_lines),
        )
