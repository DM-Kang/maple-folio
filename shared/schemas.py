"""Pydantic v2 domain models for Wealthsimple TFSA management, recommendations, and approvals."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


def default_proposal_expiry() -> datetime:
    """Default expiration window (24 hours) for unexecuted order proposals."""
    return utc_now() + timedelta(hours=24)


SAFE_CASH_SYMBOLS: frozenset[str] = frozenset(
    {"CASH.TO", "CBIL.TO", "PSA.TO", "CSAV.TO", "CMR.TO", "ZMMK.TO", "MNY.TO"}
)

# Approximate US equity weight for Canadian-listed ETFs holding US stocks directly
# (15% US Level-1 dividend withholding applies internally inside TFSA)
US_EQUITY_EXPOSURE_BY_CAD_ETF: dict[str, float] = {
    "VFV.TO": 1.0,
    "VSP.TO": 1.0,
    "ZSP.TO": 1.0,
    "XUS.TO": 1.0,
    "XQQ.TO": 1.0,
    "ZQQ.TO": 1.0,
    "QQC.TO": 1.0,
    "TEC.TO": 0.90,
    "XEQT.TO": 0.45,
    "VEQT.TO": 0.45,
    "ZEQT.TO": 0.45,
    "XGRO.TO": 0.36,
    "VGRO.TO": 0.36,
    "XBAL.TO": 0.27,
    "VBAL.TO": 0.27,
    "XAW.TO": 0.62,
    "VXC.TO": 0.62,
}


def us_dividend_withholding_ratio(symbol: str, currency: Currency | str) -> float:
    """Return fraction of dividends subject to 15% US withholding tax inside a TFSA."""
    cur_val = currency.value if isinstance(currency, Currency) else str(currency).upper()
    sym = symbol.strip().upper()
    if cur_val == Currency.USD.value or sym.endswith(".NE"):
        return 1.0
    return US_EQUITY_EXPOSURE_BY_CAD_ETF.get(sym, 0.0)


class AssetType(str, Enum):
    STOCK = "STOCK"
    ETF = "ETF"
    FUND = "FUND"


class Currency(str, Enum):
    CAD = "CAD"
    USD = "USD"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class RecommendationAction(str, Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    WATCH = "WATCH"
    AVOID = "AVOID"


class MarketRegime(str, Enum):
    RISK_ON = "RISK_ON"
    NEUTRAL = "NEUTRAL"
    RISK_OFF = "RISK_OFF"


class MarketCyclePhase(str, Enum):
    CRASH = "CRASH"
    DEFENSIVE = "DEFENSIVE"
    NEUTRAL = "NEUTRAL"
    BREAKOUT = "BREAKOUT"
    OVERHEAT = "OVERHEAT"


class MarketSignalAssessment(BaseModel):
    """5-stage market cycle assessment for crash protection and surge/FOMO discipline."""

    phase: MarketCyclePhase = MarketCyclePhase.NEUTRAL
    crash_risk_score: float = Field(default=0.0, ge=0.0, le=100.0)
    surge_score: float = Field(default=0.0, ge=0.0, le=100.0)
    overheat_score: float = Field(default=0.0, ge=0.0, le=100.0)
    buy_freeze_active: bool = False
    fomo_brake_active: bool = False
    recommended_cash_target_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    recommended_action: str = ""
    signals: list[str] = Field(default_factory=list)


class Sentiment(str, Enum):
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"


class GuardrailStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


class ProposalStatus(str, Enum):
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class MarketIndex(BaseModel):
    """Benchmark index or FX quote."""

    symbol: str
    name: str
    value: float
    change_pct: float
    currency: str = ""


class SectorTrend(BaseModel):
    """Sector performance and brief driver summary."""

    sector: str
    change_pct: float
    sentiment: Sentiment
    driver: str


class NewsItem(BaseModel):
    """Curated financial news headline with sentiment and affected tickers."""

    news_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    title: str
    source: str
    published_at: datetime = Field(default_factory=utc_now)
    sentiment: Sentiment = Sentiment.NEUTRAL
    summary: str
    related_symbols: list[str] = Field(default_factory=list)
    url: str = ""


class MarketOverview(BaseModel):
    """Snapshot of overall market regime, indices, sector trends, and news digest."""

    snapshot_id: str = Field(default_factory=lambda: f"mkt_{uuid4().hex[:10]}")
    regime: MarketRegime
    cycle_signal: MarketSignalAssessment = Field(default_factory=MarketSignalAssessment)
    macro_summary: str
    usd_cad_rate: float = 1.395
    data_source: str = "BASELINE"
    indices: list[MarketIndex] = Field(default_factory=list)
    sector_trends: list[SectorTrend] = Field(default_factory=list)
    news: list[NewsItem] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utc_now)


class ScoreBreakdown(BaseModel):
    """0-100 sub-scores contributing to the final recommendation percentage."""

    technical: float = Field(ge=0.0, le=100.0)
    fundamental: float = Field(ge=0.0, le=100.0)
    sentiment: float = Field(ge=0.0, le=100.0)
    tfsa_efficiency: float = Field(ge=0.0, le=100.0)
    risk_quality: float = Field(ge=0.0, le=100.0)


class AssetQuote(BaseModel):
    """Underlying security fundamentals and market quote in the Wealthsimple universe."""

    symbol: str
    name: str
    exchange: str
    asset_type: AssetType
    currency: Currency
    sector: str
    price: float = Field(gt=0)
    change_pct_1d: float = 0.0
    change_pct_3m: float = 0.0
    week52_low: float = Field(gt=0)
    week52_high: float = Field(gt=0)
    pe_ratio: float | None = None
    mer_pct: float | None = None
    dividend_yield_pct: float = 0.0
    beta: float = 1.0
    volatility_pct: float = 15.0
    avg_volume_m: float = 1.0
    tfsa_eligible: bool = True
    wealthsimple_tradable: bool = True
    bullish_catalysts: list[str] = Field(default_factory=list)
    bearish_catalysts: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """Scored investment recommendation (0~100%) with catalysts and TFSA tax/FX notes."""

    symbol: str
    name: str
    exchange: str
    asset_type: AssetType
    currency: Currency
    sector: str
    current_price: float
    change_pct_1d: float
    dividend_yield_pct: float = 0.0
    mer_pct: float | None = None
    score: float = Field(ge=0.0, le=100.0)
    action: RecommendationAction
    breakdown: ScoreBreakdown
    rationale: str
    bullish_factors: list[str] = Field(default_factory=list)
    bearish_factors: list[str] = Field(default_factory=list)
    tfsa_eligible: bool = True
    wealthsimple_tradable: bool = True
    estimated_fx_fee_pct: float = 0.0
    us_withholding_tax_applies: bool = False
    llm_enriched: bool = False
    cad_alternative: str = ""
    cad_alternative_note: str = ""
    data_source: str = "BASELINE"
    generated_at: datetime = Field(default_factory=utc_now)


class Position(BaseModel):
    """Current holding inside the user's Wealthsimple TFSA account."""

    symbol: str
    name: str
    asset_type: AssetType
    currency: Currency
    quantity: float = Field(ge=0.0)
    avg_cost: float = Field(ge=0.0)
    market_price: float = Field(ge=0.0)
    market_value_cad: float = Field(ge=0.0)
    unrealized_pnl_cad: float = 0.0
    unrealized_pnl_pct: float = 0.0
    weight_pct: float = 0.0


class TFSAAccountSnapshot(BaseModel):
    """Snapshot of the Wealthsimple TFSA cash, holdings, and CRA contribution room."""

    account_id: str = "ws-tfsa-demo"
    broker: str = "wealthsimple"
    connection_mode: str = "DRY_RUN_SIMULATED"
    data_source: str = "DRY_RUN_SIMULATED"
    sync_error: str = ""
    cash_cad: float = 5400.0
    cash_usd: float = 450.0
    usd_cad_rate: float = 1.395
    total_equity_cad: float = 0.0
    tfsa_annual_limit_cad: float = 7000.0
    tfsa_available_room_cad: float = 7000.0
    ytd_contributions_cad: float = 0.0
    recent_30d_trades: int = 2
    positions: list[Position] = Field(default_factory=list)
    synced_at: datetime = Field(default_factory=utc_now)


class GuardrailIssue(BaseModel):
    """Single TFSA or Wealthsimple safety check finding."""

    code: str
    severity: GuardrailStatus
    message: str


class GuardrailResult(BaseModel):
    """Aggregated guardrail outcome for an OrderProposal."""

    status: GuardrailStatus
    issues: list[GuardrailIssue] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=utc_now)


class OrderProposal(BaseModel):
    """Approval-gated buy/sell order proposal for Wealthsimple TFSA."""

    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid4().hex[:12]}")
    symbol: str
    name: str
    asset_type: AssetType
    side: OrderSide
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(gt=0.0)
    limit_price: float | None = Field(default=None, gt=0.0)
    estimated_price: float = Field(gt=0.0)
    currency: Currency
    usd_cad_rate: float = 1.395
    estimated_total_cad: float = Field(gt=0.0)
    estimated_fx_fee_cad: float = 0.0
    recommendation_score: float = Field(ge=0.0, le=100.0)
    rationale: str = ""
    user_note: str = ""
    requires_new_contribution: bool = False
    guardrail: GuardrailResult
    status: ProposalStatus = ProposalStatus.PENDING_APPROVAL
    fingerprint: str = ""
    approved_fingerprint: str = ""
    broker_order_id: str = ""
    execution_mode: str = ""
    execution_message: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime = Field(default_factory=default_proposal_expiry)
    decided_at: datetime | None = None
    executed_at: datetime | None = None


class ApprovalEvent(BaseModel):
    """Immutable human approval or rejection event bound to a proposal fingerprint."""

    event_id: str = Field(default_factory=lambda: f"appr_{uuid4().hex[:12]}")
    proposal_id: str
    symbol: str
    side: OrderSide
    decision: str
    note: str = ""
    fingerprint: str
    decided_at: datetime = Field(default_factory=utc_now)


class AuditLogEntry(BaseModel):
    """Append-only audit trail entry for proposals, approvals, and executions."""

    log_id: str = Field(default_factory=lambda: f"aud_{uuid4().hex[:12]}")
    event_type: str
    proposal_id: str = ""
    symbol: str = ""
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class WatchlistItem(BaseModel):
    """User-tracked symbol on the TFSA watchlist."""

    symbol: str
    note: str = ""
    target_price: float | None = None
    added_at: datetime = Field(default_factory=utc_now)


class PortfolioSettings(BaseModel):
    """Mutable runtime settings controlling TFSA guardrails and execution mode."""

    dry_run: bool = True
    live_trading_enabled: bool = False
    tfsa_annual_limit_cad: float = Field(default=7000.0, ge=0.0)
    tfsa_available_room_cad: float = Field(default=7000.0, ge=0.0)
    max_single_order_cad: float = Field(default=2500.0, gt=0.0)
    max_single_position_pct: float = Field(default=25.0, gt=1.0, le=100.0)
    ws_fx_fee_pct: float = Field(default=1.5, ge=0.0, le=5.0)
    ws_has_usd_account: bool = False
    ws_usd_account_monthly_fee_cad: float = Field(default=10.0, ge=0.0, le=100.0)
    risk_profile: str = "BALANCED"
    require_cash_check: bool = True
    cra_safe_tfsa_mode: bool = True
    max_30d_trades: int = Field(default=12, ge=1, le=200)
    min_holding_days: int = Field(default=14, ge=0, le=365)
    crash_buy_freeze_enabled: bool = True
    emergency_stop: bool = False
    emergency_stop_reason: str = ""
    emergency_stop_source: str = ""
    emergency_stop_at: datetime | None = None


# === Hierarchical Fund Manager Mode ===


class AgentPersonality(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    BALANCED = "BALANCED"
    AGGRESSIVE = "AGGRESSIVE"
    INCOME_DIVIDEND = "INCOME_DIVIDEND"
    VALUE_CONTRARIAN = "VALUE_CONTRARIAN"
    MOMENTUM_TREND = "MOMENTUM_TREND"
    DEFENSIVE_HEDGE = "DEFENSIVE_HEDGE"
    CAD_TFSA_OPTIMIZER = "CAD_TFSA_OPTIMIZER"


class AgentStatus(str, Enum):
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    SUSPENDED_BY_CHIEF = "SUSPENDED_BY_CHIEF"


class AgentExecutionPolicy(str, Enum):
    PAPER_AUTONOMOUS = "PAPER_AUTONOMOUS"
    HUMAN_FINAL_GATE = "HUMAN_FINAL_GATE"
    LIVE_AUTONOMOUS = "LIVE_AUTONOMOUS"


class ChiefDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ChiefStrictness(str, Enum):
    STRICT = "STRICT"
    BALANCED = "BALANCED"
    FLEXIBLE = "FLEXIBLE"


class DeskVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    VETO = "VETO"


class SpecialistDeskRoleConfig(BaseModel):
    """Configuration for an institutional specialist desk role (Analyst, Risk, Compliance, Trader)."""

    enabled: bool = True
    ai_provider: str = "deterministic"
    ai_model: str = ""
    veto_power: bool = True
    custom_instructions: str = ""


class InstitutionalDeskConfig(BaseModel):
    """Configuration for independent Risk, Compliance, Research Analyst, and Execution Trader desks."""

    research_analyst: SpecialistDeskRoleConfig = Field(
        default_factory=lambda: SpecialistDeskRoleConfig(
            veto_power=False,
            ai_provider="gemini",
            ai_model="gemini-4-neon:medium",
        )
    )
    risk_manager: SpecialistDeskRoleConfig = Field(
        default_factory=lambda: SpecialistDeskRoleConfig(veto_power=True)
    )
    compliance_officer: SpecialistDeskRoleConfig = Field(
        default_factory=lambda: SpecialistDeskRoleConfig(veto_power=True)
    )
    execution_trader: SpecialistDeskRoleConfig = Field(
        default_factory=lambda: SpecialistDeskRoleConfig(veto_power=False)
    )
    firm_max_single_symbol_pct: float = Field(default=35.0, gt=5.0, le=100.0)
    firm_max_volatility_pct: float = Field(default=32.0, gt=5.0, le=100.0)
    firm_max_factor_pct: float = Field(default=55.0, gt=10.0, le=100.0)
    max_firm_trades_per_day: int = Field(default=3, ge=1, le=200)
    max_firm_trades_per_30d: int = Field(default=12, ge=1, le=200)
    min_holding_days: int = Field(default=14, ge=0, le=365)
    block_same_day_roundtrip: bool = True
    cra_anti_daytrading_enabled: bool = True
    early_exit_exceptions_enabled: bool = True
    early_surge_take_profit_pct: float = Field(default=25.0, ge=10.0, le=200.0)
    early_surge_trim_ratio: float = Field(default=0.35, ge=0.10, le=0.75)
    early_surge_retrim_step_pct: float = Field(default=5.0, ge=1.0, le=50.0)
    early_peak_drop_protect_pct: float = Field(default=10.0, ge=3.0, le=30.0)
    early_flash_crash_1d_pct: float = Field(default=-7.0, ge=-30.0, le=-3.0)
    early_concentration_trim_pct: float = Field(default=40.0, ge=20.0, le=80.0)
    crash_guard_enabled: bool = True
    crash_buy_freeze_threshold: float = Field(default=65.0, ge=20.0, le=95.0)
    crash_liquidation_threshold: float = Field(default=80.0, ge=40.0, le=100.0)
    surge_breakout_threshold: float = Field(default=65.0, ge=20.0, le=95.0)
    overheat_fomo_threshold: float = Field(default=75.0, ge=40.0, le=100.0)
    trailing_stop_pct: float = Field(default=8.0, ge=2.0, le=30.0)
    prefer_limit_above_cad: float = Field(default=1000.0, gt=0.0)
    max_slippage_bps: float = Field(default=25.0, ge=1.0, le=200.0)


class AIProviderModelList(BaseModel):
    """Live synced model catalog for a single AI provider."""

    provider: str
    status: str
    models: list[str] = Field(default_factory=list)
    error: str = ""
    synced_at: datetime = Field(default_factory=utc_now)


class ChiefAgentConfig(BaseModel):
    """Top-level Chief Investment Officer (대장 에이전트) supervision configuration."""

    name: str = "Chief CIO (대장 에이전트)"
    ai_provider: str = "gemini"
    ai_model: str = "gemini-4-neon:medium"
    strictness: ChiefStrictness = ChiefStrictness.BALANCED
    global_max_drawdown_pct: float = Field(default=12.0, gt=0.5, le=90.0)
    anomaly_max_trades_per_day: int = Field(default=6, ge=1, le=100)
    anomaly_max_rejections_streak: int = Field(default=3, ge=1, le=20)
    auto_suspend_enabled: bool = True
    fund_manager_mode_enabled: bool = False
    ai_conviction_gate_enabled: bool = True
    ai_min_conviction: float = Field(default=60.0, ge=0.0, le=100.0)
    talent_review_enabled: bool = True
    talent_review_interval_hours: int = Field(default=24, ge=1, le=720)
    fire_return_threshold_pct: float = Field(default=-5.0, ge=-50.0, le=0.0)
    fire_min_age_days: int = Field(default=7, ge=0, le=365)
    min_active_agents: int = Field(default=2, ge=1, le=20)
    auto_discover_presets: bool = True
    auto_hire_replacements: bool = True
    auto_discover_team_presets: bool = True
    last_talent_review_at: datetime | None = None
    cycle_interval_seconds: int = Field(default=120, ge=15, le=3600)
    custom_instructions: str = ""


class AgentPosition(BaseModel):
    """Position held inside a subordinate fund manager agent's budget sub-ledger."""

    symbol: str
    name: str
    asset_type: AssetType
    currency: Currency
    quantity: float = Field(ge=0.0)
    avg_cost: float = Field(ge=0.0)
    market_price: float = Field(ge=0.0)
    market_value: float = Field(ge=0.0)
    unrealized_pnl: float = 0.0
    peak_price: float = Field(default=0.0, ge=0.0)
    acquired_at: datetime = Field(default_factory=utc_now)
    last_partial_trim_at: datetime | None = None
    last_partial_trim_price: float = Field(default=0.0, ge=0.0)


class FundManagerTeam(BaseModel):
    """Independent concurrent Fund Manager team with its own risk controls and budget."""

    team_instance_id: str = Field(default_factory=lambda: f"team_{uuid4().hex[:8]}")
    preset_id: str = "custom"
    name: str
    risk_profile: str = "MEDIUM"
    description: str = ""
    status: AgentStatus = AgentStatus.ACTIVE
    allocated_budget_cad: float = Field(default=10000.0, ge=500.0)
    strictness: ChiefStrictness = ChiefStrictness.BALANCED
    max_drawdown_pct: float = Field(default=10.0, gt=0.5, le=90.0)
    ai_min_conviction: float = Field(default=65.0, ge=0.0, le=100.0)
    trailing_stop_pct: float = Field(default=8.0, ge=2.0, le=30.0)
    max_trades_per_day: int = Field(default=4, ge=1, le=200)
    created_at: datetime = Field(default_factory=utc_now)


class FundManagerAgent(BaseModel):
    """Subordinate Fund Manager Agent operating within its own allocated CAD/USD budget."""

    agent_id: str = Field(default_factory=lambda: f"agt_{uuid4().hex[:10]}")
    name: str
    team_id: str = ""
    team_name: str = ""
    personality: AgentPersonality = AgentPersonality.BALANCED
    status: AgentStatus = AgentStatus.ACTIVE
    ai_provider: str = "gemini"
    ai_model: str = "gemini-4-hydrogen:high"
    budget_currency: Currency = Currency.CAD
    allocated_budget: float = Field(default=3000.0, gt=0.0)
    cash_balance: float = Field(default=3000.0, ge=0.0)
    positions: list[AgentPosition] = Field(default_factory=list)
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    total_value: float = 3000.0
    return_pct: float = 0.0
    drawdown_pct: float = 0.0
    peak_value: float = 3000.0
    twr_factor: float = 1.0
    twr_base_value: float = 0.0
    max_drawdown_pct: float = Field(default=10.0, gt=0.5, le=90.0)
    max_single_trade_pct: float = Field(default=35.0, gt=1.0, le=100.0)
    max_daily_trades: int = Field(default=3, ge=1, le=50)
    min_recommendation_score: float = Field(default=62.0, ge=0.0, le=100.0)
    allowed_asset_types: list[AssetType] = Field(
        default_factory=lambda: [AssetType.ETF, AssetType.STOCK, AssetType.FUND]
    )
    allowed_currencies: list[Currency] = Field(
        default_factory=lambda: [Currency.CAD, Currency.USD]
    )
    execution_policy: AgentExecutionPolicy = AgentExecutionPolicy.PAPER_AUTONOMOUS
    custom_instructions: str = ""
    trades_today: int = 0
    consecutive_rejections: int = 0
    suspended_reason: str = ""
    last_action_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AgentConsultationRecord(BaseModel):
    """Subordinate-to-Chief consultation and approval record before trade execution."""

    consultation_id: str = Field(default_factory=lambda: f"cns_{uuid4().hex[:10]}")
    agent_id: str
    agent_name: str
    team_id: str = ""
    team_name: str = ""
    symbol: str
    side: OrderSide
    quantity: float = Field(gt=0.0)
    estimated_price: float = Field(gt=0.0)
    currency: Currency
    estimated_cost: float = Field(gt=0.0)
    agent_rationale: str
    analyst_pitch: str = ""
    bull_case: str = ""
    bear_case: str = ""
    chief_decision: ChiefDecision
    chief_opinion: str
    risk_verdict: DeskVerdict = DeskVerdict.PASS
    risk_opinion: str = ""
    compliance_verdict: DeskVerdict = DeskVerdict.PASS
    compliance_opinion: str = ""
    trader_execution_plan: str = ""
    executed: bool = False
    execution_note: str = ""
    linked_proposal_id: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class ChiefSupervisionEvent(BaseModel):
    """Chief agent monitoring event (suspension, anomaly alert, resume)."""

    event_id: str = Field(default_factory=lambda: f"sup_{uuid4().hex[:10]}")
    agent_id: str
    agent_name: str
    event_type: str
    reason: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


# === Extended TFSA, Universe, Calendar & Notification Models ===


class CustomTickerRequest(BaseModel):
    """User-added custom ticker for the Wealthsimple TFSA universe."""

    symbol: str
    name: str = ""
    exchange: str = "TSX"
    asset_type: AssetType = AssetType.STOCK
    currency: Currency = Currency.CAD
    sector: str = "Custom Equity"
    dividend_yield_pct: float = Field(default=0.0, ge=0.0, le=30.0)
    mer_pct: float | None = Field(default=None, ge=0.0, le=5.0)


class TFSATransaction(BaseModel):
    """TFSA deposit (contribution) or withdrawal ledger entry."""

    tx_id: str = Field(default_factory=lambda: f"tfsa_{uuid4().hex[:10]}")
    tx_type: str = Field(description="CONTRIBUTION or WITHDRAWAL")
    amount_cad: float = Field(gt=0.0)
    tx_date: str
    note: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class TargetAllocationItem(BaseModel):
    """Target portfolio percentage weight for Passiv-style rebalancing."""

    symbol: str
    target_weight_pct: float = Field(ge=0.0, le=100.0)


class NotificationSettings(BaseModel):
    """Notification preferences and non-secret channel status."""

    telegram_bot_token_set: bool = False
    telegram_chat_id: str = ""
    discord_webhook_set: bool = False
    slack_webhook_set: bool = False
    notify_on_proposal: bool = True
    notify_on_suspension: bool = True
    notify_on_price_alert: bool = True
    daily_briefing_enabled: bool = True


class EconomicEvent(BaseModel):
    """Upcoming macro, central bank, earnings, or dividend calendar event."""

    event_id: str
    date: str
    title: str
    category: str
    related_symbols: list[str] = Field(default_factory=list)
    impact: str = "MEDIUM"
    note: str = ""


# === Fund Manager Paper Testing & Adaptive Learning ===


class PaperTestModeType(str, Enum):
    FORWARD_LIVE = "FORWARD_LIVE"
    HISTORICAL_REPLAY = "HISTORICAL_REPLAY"


class PaperTestStatus(str, Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"


class PaperTradeRecord(BaseModel):
    """Simulated trade executed inside a sandboxed paper test session."""

    trade_id: str = Field(default_factory=lambda: f"pt_{uuid4().hex[:10]}")
    timestamp: datetime = Field(default_factory=utc_now)
    sim_label: str = ""
    agent_id: str
    agent_name: str
    personality: str
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    currency: Currency = Currency.CAD
    value_cad: float = 0.0
    realized_pnl_cad: float = 0.0
    fx_fee_cad: float = 0.0
    slippage_cad: float = 0.0
    holding_days: int = 0
    market_phase: str = "NEUTRAL"
    rationale: str = ""


class PaperEquityPoint(BaseModel):
    """Single equity vs benchmark snapshot along a paper test timeline."""

    label: str
    equity_cad: float
    benchmark_cad: float
    phase: str = "NEUTRAL"


class PaperSymbolSummary(BaseModel):
    """Per-symbol investment and performance breakdown across a paper test team."""

    symbol: str
    buy_count: int = 0
    sell_count: int = 0
    total_buy_cad: float = 0.0
    total_sell_cad: float = 0.0
    ending_qty: float = 0.0
    ending_value_cad: float = 0.0
    realized_pnl_cad: float = 0.0
    unrealized_pnl_cad: float = 0.0
    total_pnl_cad: float = 0.0
    managers: list[str] = Field(default_factory=list)


class PaperAgentSummary(BaseModel):
    """End-of-test performance summary for one subordinate PM agent."""

    agent_id: str
    agent_name: str
    personality: str
    allocated_cad: float
    final_equity_cad: float
    return_pct: float
    max_drawdown_pct: float
    trades_count: int
    win_rate_pct: float
    realized_pnl_cad: float
    grade: str
    traded_symbols: list[str] = Field(default_factory=list)
    ending_holdings: list[dict[str, Any]] = Field(default_factory=list)


class PaperTestReport(BaseModel):
    """Comprehensive post-test evaluation report and Go-Live readiness verdict."""

    session_id: str
    mode: PaperTestModeType
    benchmark_symbol: str
    started_at: datetime
    ended_at: datetime
    initial_capital_cad: float
    final_equity_cad: float
    total_return_pct: float
    benchmark_return_pct: float
    alpha_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    win_rate_pct: float
    total_trades: int
    avg_holding_days: float
    cra_compliant: bool
    cra_note: str
    readiness_verdict: str
    readiness_score: float = Field(ge=0.0, le=100.0)
    agent_summaries: list[PaperAgentSummary] = Field(default_factory=list)
    symbol_summaries: list[PaperSymbolSummary] = Field(default_factory=list)
    learned_lessons: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    markdown_report: str = ""


class PaperTestSession(BaseModel):
    """Sandboxed Fund Manager Paper Trading session (live forward or historical replay)."""

    session_id: str = Field(default_factory=lambda: f"paper_{uuid4().hex[:10]}")
    name: str = "펀드매니저 모의투자 테스트"
    team_id: str = ""
    team_name: str = ""
    mode: PaperTestModeType = PaperTestModeType.FORWARD_LIVE
    status: PaperTestStatus = PaperTestStatus.RUNNING
    benchmark_symbol: str = "XEQT.TO"
    benchmark_start_price: float = 0.0
    initial_capital_cad: float = Field(default=10000.0, gt=0.0)
    current_equity_cad: float = 10000.0
    peak_equity_cad: float = 10000.0
    max_drawdown_pct: float = 0.0
    total_dividends_cad: float = 0.0
    total_fees_cad: float = 0.0
    last_usd_fee_at: datetime | None = None
    last_dividend_at: datetime | None = None
    cycles_run: int = 0
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    paper_agents: list[FundManagerAgent] = Field(default_factory=list)
    trades: list[PaperTradeRecord] = Field(default_factory=list)
    equity_curve: list[PaperEquityPoint] = Field(default_factory=list)
    report: PaperTestReport | None = None


class AgentLearningMemory(BaseModel):
    """Persistent adaptive learning state accumulated from paper test sessions."""

    enabled: bool = True
    auto_learn_enabled: bool = True
    auto_learn_interval_days: int = Field(default=7, ge=1, le=90)
    auto_learn_window_days: int = Field(default=60, ge=15, le=250)
    auto_learn_benchmark: str = "XEQT.TO"
    last_auto_learned_at: datetime | None = None
    sessions_learned: int = 0
    total_trades_analyzed: int = 0
    symbol_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    personality_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    phase_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    symbol_score_adjustments: dict[str, float] = Field(default_factory=dict)
    lessons: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)


class PaperAutoStepConfig(BaseModel):
    """Shared hybrid 2-tier auto-step schedule for both live Paper Test and live Fund Manager Mode."""

    enabled: bool = True
    market_hours_only: bool = True
    regular_interval_minutes: int = Field(default=240, ge=15, le=1440)
    urgent_cooldown_minutes: int = Field(default=60, ge=5, le=240)
    max_urgent_steps_per_day: int = Field(default=2, ge=0, le=10)
    price_move_trigger_pct: float = Field(default=3.0, ge=1.0, le=20.0)
    last_step_at: datetime | None = None
    last_trigger_reason: str = ""
    last_market_phase: str = ""
    urgent_steps_today: int = 0
    urgent_steps_date: str = ""
    last_step_prices: dict[str, float] = Field(default_factory=dict)
    live_last_step_at: datetime | None = None
    live_last_trigger_reason: str = ""
    live_last_market_phase: str = ""
    live_urgent_steps_today: int = 0
    live_urgent_steps_date: str = ""
    live_last_step_prices: dict[str, float] = Field(default_factory=dict)
