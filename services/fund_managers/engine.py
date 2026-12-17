"""Hierarchical Fund Manager Engine with Chief supervision, consultation, and budget execution."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any
from zoneinfo import ZoneInfo

from services.api.orchestrator import InvestmentOrchestrator, ProposalError
from services.recommender.model_sync import AIModelRegistry
from shared.schemas import (
    SAFE_CASH_SYMBOLS,
    AgentConsultationRecord,
    AgentExecutionPolicy,
    AgentPersonality,
    AgentPosition,
    AgentStatus,
    AssetType,
    AuditLogEntry,
    ChiefAgentConfig,
    ChiefDecision,
    ChiefStrictness,
    ChiefSupervisionEvent,
    Currency,
    DeskVerdict,
    FundManagerAgent,
    FundManagerTeam,
    InstitutionalDeskConfig,
    MarketCyclePhase,
    MarketOverview,
    MarketRegime,
    OrderSide,
    PaperAutoStepConfig,
    Recommendation,
    utc_now,
)
from shared.storage import InvestmentRepository


def is_north_american_market_open(now_utc: datetime | None = None) -> tuple[bool, datetime, str]:
    """Return (is_open, open_today_utc, reason) for TSX/NYSE regular hours (Mon-Fri 09:30-16:00 ET)."""
    current = now_utc or utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    try:
        et_tz: Any = ZoneInfo("America/Toronto")
    except Exception:
        et_tz = timezone(timedelta(hours=-5))
    local_now = current.astimezone(et_tz)
    open_local = local_now.replace(hour=9, minute=30, second=0, microsecond=0)
    close_local = local_now.replace(hour=16, minute=0, second=0, microsecond=0)
    open_today_utc = open_local.astimezone(timezone.utc)
    if local_now.weekday() >= 5:
        return False, open_today_utc, f"주말 휴장 ({local_now.strftime('%a %H:%M ET')})"
    if local_now < open_local or local_now >= close_local:
        return False, open_today_utc, f"정규장 외 시간 ({local_now.strftime('%H:%M ET')}, 개장 09:30~16:00 ET)"
    return True, open_today_utc, f"정규장 중 ({local_now.strftime('%H:%M ET')})"


def collect_hybrid_urgent_reasons(
    agents: list[FundManagerAgent],
    overview: MarketOverview,
    quote_map: dict[str, Any],
    last_market_phase: str,
    price_move_trigger_pct: float,
    last_step_prices: dict[str, float] | None = None,
    fallback_symbols: set[str] | None = None,
) -> list[str]:
    """Collect regime/incremental-move/stop-loss urgent triggers identically for live and paper."""
    phase = overview.cycle_signal.phase.value
    urgent_reasons: list[str] = []
    if phase in {"CRASH", "BREAKOUT"} and (
        (last_market_phase and last_market_phase != phase)
        or (overview.cycle_signal.crash_risk_score >= 70.0 and last_market_phase != phase)
    ):
        urgent_reasons.append(f"국면 {phase} 진입(위험 {overview.cycle_signal.crash_risk_score:.0f})")

    ref_prices = last_step_prices or {}
    for ag in agents:
        if ag.status != AgentStatus.ACTIVE:
            continue
        for pos in ag.positions:
            if fallback_symbols and pos.symbol in fallback_symbols:
                continue
            q = quote_map.get(pos.symbol)
            cur_px = float(q.price if q else pos.market_price or 0.0)
            ref_px = float(ref_prices.get(pos.symbol) or pos.avg_cost or 0.0)
            delta_pct = ((cur_px - ref_px) / ref_px * 100.0) if (ref_px > 0 and cur_px > 0) else 0.0
            if ref_px > 0 and abs(delta_pct) >= price_move_trigger_pct:
                urgent_reasons.append(f"{pos.symbol} 직전 대비 {delta_pct:+.1f}% 급변")
            if pos.avg_cost > 0:
                pnl_pct = ((cur_px - pos.avg_cost) / pos.avg_cost) * 100.0 if cur_px > 0 else 0.0
                if pnl_pct <= -max(5.0, ag.max_drawdown_pct * 0.75) and (ref_px <= 0 or delta_pct <= -1.0):
                    urgent_reasons.append(f"{pos.symbol} 손절선 근접({pnl_pct:.1f}%)")
    return urgent_reasons


def evaluate_hybrid_trigger(
    now_utc: datetime,
    market_hours_only: bool,
    open_today_utc: datetime,
    market_msg: str,
    last_step_at: datetime | None,
    regular_interval_minutes: int,
    urgent_cooldown_minutes: int,
    urgent_reasons: list[str],
    urgent_steps_today: int = 0,
    max_urgent_steps_per_day: int = 2,
) -> tuple[bool, str, float]:
    """Evaluate hybrid 2-tier trigger priority: urgent(daily-capped) -> opening bell -> regular interval."""
    normalized_last = last_step_at
    if normalized_last is not None:
        normalized_last = (
            normalized_last.replace(tzinfo=timezone.utc)
            if normalized_last.tzinfo is None
            else normalized_last.astimezone(timezone.utc)
        )
    elapsed_min = (now_utc - normalized_last).total_seconds() / 60.0 if normalized_last is not None else 1e9
    if urgent_reasons and elapsed_min >= urgent_cooldown_minutes and urgent_steps_today < max_urgent_steps_per_day:
        return True, f"긴급 대응: {', '.join(list(dict.fromkeys(urgent_reasons))[:2])}", 0.0
    if market_hours_only and (normalized_last is None or normalized_last < open_today_utc):
        return True, f"정규장 시작 자동 스텝 ({market_msg})", 0.0
    if elapsed_min >= regular_interval_minutes:
        return True, f"정기 주기 ({regular_interval_minutes}분)", 0.0
    return False, "", round(max(0.0, regular_interval_minutes - elapsed_min), 1)


PERSONALITY_CATALOG: list[dict[str, str]] = [
    {
        "code": AgentPersonality.CONSERVATIVE.value,
        "label": "안정형 (Conservative)",
        "description": "원금 방어와 저변동성 ETF·현금성 펀드 우선, 하락장 비중 축소",
    },
    {
        "code": AgentPersonality.BALANCED.value,
        "label": "균형형 (Balanced)",
        "description": "글로벌 인덱스 ETF 코어 + 우량 배당/성장주 균형 배분",
    },
    {
        "code": AgentPersonality.AGGRESSIVE.value,
        "label": "공격적 성장형 (Aggressive)",
        "description": "고모멘텀·AI/테크 성장주 중심의 적극적 수익 추구",
    },
    {
        "code": AgentPersonality.INCOME_DIVIDEND.value,
        "label": "배당·인컴 추구형 (Income & Dividend)",
        "description": "고배당 CAD ETF·은행주 중심 현금흐름 극대화(원천징수 최소화)",
    },
    {
        "code": AgentPersonality.VALUE_CONTRARIAN.value,
        "label": "가치·역발상형 (Value Contrarian)",
        "description": "펀더멘털 대비 저평가·과매도 우량주 분할 매집",
    },
    {
        "code": AgentPersonality.MOMENTUM_TREND.value,
        "label": "모멘텀 추세추종형 (Momentum Trend)",
        "description": "강세 섹터·기술적 추세 상위 종목 집중 추적",
    },
    {
        "code": AgentPersonality.DEFENSIVE_HEDGE.value,
        "label": "방어·헤지형 (Defensive Hedge)",
        "description": "RISK-OFF 시 CASH.TO·저베타 방어 자산 비중 자동 확대",
    },
    {
        "code": AgentPersonality.CAD_TFSA_OPTIMIZER.value,
        "label": "CAD TFSA 절세최적화형 (CAD Optimizer)",
        "description": "환전수수료 0% 및 미국 배당 원천징수 없는 CAD 상장 티커 집중",
    },
]

PRESET_MANAGER_CATALOG: list[dict[str, Any]] = [
    {
        "preset_id": "core_conservative",
        "name": "코어 안정 매니저",
        "tagline": "XEQT.TO · VFV.TO · CASH.TO 저비용 글로벌 코어 분산 운용",
        "personality": AgentPersonality.CONSERVATIVE,
        "budget_currency": Currency.CAD,
        "allocated_budget": 3000.0,
        "max_drawdown_pct": 8.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 64.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.FUND],
        "allowed_currencies": [Currency.CAD],
        "custom_instructions": "XEQT.TO, VFV.TO, CASH.TO 중심의 저비용 CAD 분산 운용",
    },
    {
        "preset_id": "ca_dividend",
        "name": "캐나다 배당 인컴 매니저",
        "tagline": "ZEB.TO · XEI.TO · RY.TO 비과세 캐나다 배당 현금흐름 특화",
        "personality": AgentPersonality.INCOME_DIVIDEND,
        "budget_currency": Currency.CAD,
        "allocated_budget": 2500.0,
        "max_drawdown_pct": 10.0,
        "max_single_trade_pct": 40.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        "allowed_currencies": [Currency.CAD],
        "custom_instructions": "ZEB.TO, XEI.TO, RY.TO 등 비과세 CAD 배당 자산 선호",
    },
    {
        "preset_id": "na_growth",
        "name": "북미 성장 추구 매니저",
        "tagline": "NVDA · QQQM · MSFT · SHOP.TO AI·빅테크 고성장 수익 추구",
        "personality": AgentPersonality.AGGRESSIVE,
        "budget_currency": Currency.USD,
        "allocated_budget": 1500.0,
        "max_drawdown_pct": 15.0,
        "max_single_trade_pct": 40.0,
        "min_recommendation_score": 58.0,
        "allowed_asset_types": [AssetType.STOCK, AssetType.ETF],
        "allowed_currencies": [Currency.USD, Currency.CAD],
        "custom_instructions": "NVDA, QQQM, MSFT, SHOP.TO 등 고성장 모멘텀 종목 집중",
    },
    {
        "preset_id": "cad_tfsa_optimizer",
        "name": "CAD TFSA 절세최적화 매니저",
        "tagline": "환전수수료 1.5%·미국 배당 원천징수 15% 완전 회피 CAD 전용 전략",
        "personality": AgentPersonality.CAD_TFSA_OPTIMIZER,
        "budget_currency": Currency.CAD,
        "allocated_budget": 3000.0,
        "max_drawdown_pct": 10.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        "allowed_currencies": [Currency.CAD],
        "custom_instructions": "VFV.TO, XEQT.TO, ZEB.TO 등 환전수수료 0% CAD 상장 자산만 편입",
    },
    {
        "preset_id": "value_contrarian",
        "name": "가치·역발상 저평가 매니저",
        "tagline": "낮은 PER · 견고한 펀더멘털 대비 저평가 우량주 조정 시 분할 매집",
        "personality": AgentPersonality.VALUE_CONTRARIAN,
        "budget_currency": Currency.CAD,
        "allocated_budget": 2000.0,
        "max_drawdown_pct": 11.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        "allowed_currencies": [Currency.CAD, Currency.USD],
        "custom_instructions": "과매도 우량 배당/금융주 및 저밸류 자산 중심의 역발상 분할 매집",
    },
    {
        "preset_id": "momentum_trend",
        "name": "모멘텀·추세 돌파 매니저",
        "tagline": "상승 돌파(Breakout) 추세 상위 종목 추적 및 트레일링 스탑 수익 관리",
        "personality": AgentPersonality.MOMENTUM_TREND,
        "budget_currency": Currency.CAD,
        "allocated_budget": 2000.0,
        "max_drawdown_pct": 13.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 61.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        "allowed_currencies": [Currency.CAD, Currency.USD],
        "custom_instructions": "강세 섹터와 기술적 모멘텀 상위 종목을 추적하되 CRA 최소 보유기간 준수",
    },
    {
        "preset_id": "defensive_hedge",
        "name": "폭락 방어·현금헤지 매니저",
        "tagline": "하락·변동성 장세에서 CASH.TO 이자수익과 저베타 방어 자산 비중 확대",
        "personality": AgentPersonality.DEFENSIVE_HEDGE,
        "budget_currency": Currency.CAD,
        "allocated_budget": 2500.0,
        "max_drawdown_pct": 6.0,
        "max_single_trade_pct": 45.0,
        "min_recommendation_score": 55.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.FUND],
        "allowed_currencies": [Currency.CAD],
        "custom_instructions": "CASH.TO 및 저변동 배당 ETF 위주로 포트폴리오 하방 변동성 완충",
    },
    {
        "preset_id": "global_all_weather",
        "name": "글로벌 올웨더 균형 매니저",
        "tagline": "글로벌 인덱스 ETF + 북미 우량 배당/성장주 사계절 분산 포트폴리오",
        "personality": AgentPersonality.BALANCED,
        "budget_currency": Currency.CAD,
        "allocated_budget": 3000.0,
        "max_drawdown_pct": 10.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        "allowed_currencies": [Currency.CAD, Currency.USD],
        "custom_instructions": "시장 국면(BREAKOUT/DEFENSIVE)에 맞춰 성장과 방어 비중을 균형 조정",
    },
]

_DISCOVERED_PRESETS_KEY = "fm_discovered_presets"
_MAX_DISCOVERED_PRESETS = 16
_MAX_DISCOVERED_TEAM_PRESETS = 12

_DISCOVERY_ARCHETYPES: list[dict[str, Any]] = [
    {
        "base_id": "tfsa_swing_shield",
        "name": "변동성 방패·국채현금 매니저",
        "tagline": "급락·고변동 국면에서 CASH.TO와 초우량 배당주로 원금을 수성",
        "personality": "DEFENSIVE_HEDGE",
        "budget_currency": "CAD",
        "allocated_budget": 2500.0,
        "max_drawdown_pct": 6.0,
        "max_single_trade_pct": 40.0,
        "min_recommendation_score": 56.0,
        "allowed_asset_types": ["ETF", "FUND"],
        "allowed_currencies": ["CAD"],
        "custom_instructions": "VIX 급등 및 DEFENSIVE/CRASH 국면에서 CASH.TO 대피 우선",
        "regimes": ["CRASH", "DEFENSIVE"],
    },
    {
        "base_id": "cdr_hedged_giant",
        "name": "CAD 헤지·미국빅테크 CDR 매니저",
        "tagline": "환전수수료 1.5% 없이 TSX/Cboe Canada 상장 미국 빅테크 성장주 공략",
        "personality": "CAD_TFSA_OPTIMIZER",
        "budget_currency": "CAD",
        "allocated_budget": 2500.0,
        "max_drawdown_pct": 12.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": ["ETF", "STOCK"],
        "allowed_currencies": ["CAD"],
        "custom_instructions": "VFV.TO, CAD CDR 티커 중심으로 환전 비용 없이 북미 대형주 모멘텀 추종",
        "regimes": ["BREAKOUT", "NEUTRAL"],
    },
    {
        "base_id": "tfsa_aristocrat_comp",
        "name": "캐나다 배당귀족 복리 매니저",
        "tagline": "연 4%+ 캐나다 은행·에너지·인프라 배당으로 비과세 월현금흐름 복리화",
        "personality": "INCOME_DIVIDEND",
        "budget_currency": "CAD",
        "allocated_budget": 2500.0,
        "max_drawdown_pct": 9.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 59.0,
        "allowed_asset_types": ["ETF", "STOCK"],
        "allowed_currencies": ["CAD"],
        "custom_instructions": "ZEB.TO, XEI.TO, RY.TO 중심의 장기 배당 재투자 전략",
        "regimes": ["NEUTRAL", "DEFENSIVE", "OVERHEAT"],
    },
    {
        "base_id": "alpha_breakout_rider",
        "name": "알파 돌파·트레일링 매니저",
        "tagline": "상승 돌파 초입에 분할 진입해 트레일링 스탑으로 추세 수익 극대화",
        "personality": "MOMENTUM_TREND",
        "budget_currency": "CAD",
        "allocated_budget": 2000.0,
        "max_drawdown_pct": 13.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 62.0,
        "allowed_asset_types": ["ETF", "STOCK"],
        "allowed_currencies": ["CAD", "USD"],
        "custom_instructions": "BREAKOUT 장세에서 조기 익절을 자제하고 고점 대비 트레일링 스탑 적용",
        "regimes": ["BREAKOUT"],
    },
    {
        "base_id": "overheat_mean_reversion",
        "name": "과열 차익·저평가 순환 매니저",
        "tagline": "단기 과열(OVERHEAT) 국면에서 펀더멘털 대비 저평가 섹터로 순환 매수",
        "personality": "VALUE_CONTRARIAN",
        "budget_currency": "CAD",
        "allocated_budget": 2000.0,
        "max_drawdown_pct": 10.0,
        "max_single_trade_pct": 30.0,
        "min_recommendation_score": 61.0,
        "allowed_asset_types": ["ETF", "STOCK"],
        "allowed_currencies": ["CAD", "USD"],
        "custom_instructions": "고밸류 과열주 추격 매수 금지, 저PER 우량 가치주 분할 적립",
        "regimes": ["OVERHEAT", "NEUTRAL"],
    },
    {
        "base_id": "core_barbell_architect",
        "name": "코어 바벨·위험조정 매니저",
        "tagline": "초저비용 인덱스(70%) + 현금성/배당 방어(30%) 바벨 포트폴리오",
        "personality": "BALANCED",
        "budget_currency": "CAD",
        "allocated_budget": 3000.0,
        "max_drawdown_pct": 9.0,
        "max_single_trade_pct": 35.0,
        "min_recommendation_score": 60.0,
        "allowed_asset_types": ["ETF", "FUND"],
        "allowed_currencies": ["CAD"],
        "custom_instructions": "XEQT.TO, VFV.TO 코어에 CASH.TO, ZEB.TO로 변동성 억제",
        "regimes": ["NEUTRAL", "BREAKOUT", "DEFENSIVE", "OVERHEAT", "CRASH"],
    },
]


_DISCOVERED_TEAM_PRESETS_KEY = "fm_discovered_team_presets"

_TEAM_DISCOVERY_ARCHETYPES: list[dict[str, Any]] = [
    {
        "base_id": "ai_semiconductor_alpha",
        "name": "AI·반도체 집중 알파 팀",
        "subtitle": "글로벌 AI/반도체 돌파 추세 + 빅테크 모멘텀 편대",
        "risk_profile": "HIGH",
        "description": "공격 성장·모멘텀 추세·미국/글로벌 균형 매니저 조합으로 AI/반도체 및 고성장 주도주 초과수익을 노립니다.",
        "regimes": ["BREAKOUT", "NEUTRAL"],
        "members": [
            {"preset_id": "na_growth", "weight": 0.45},
            {"preset_id": "momentum_trend", "weight": 0.35},
            {"preset_id": "global_all_weather", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.FLEXIBLE,
            "global_max_drawdown_pct": 20.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 58.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -10.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 28.0,
            "firm_max_factor_pct": 62.0,
            "firm_max_volatility_pct": 85.0,
            "crash_buy_freeze_threshold": 74.0,
            "crash_liquidation_threshold": 86.0,
            "trailing_stop_pct": 12.0,
            "max_firm_trades_per_day": 6,
            "min_holding_days": 7,
        },
    },
    {
        "base_id": "cdr_zero_fx_tech",
        "name": "캐나다 CDR 환율제로 빅테크 팀",
        "subtitle": "CAD 직거래 CDR + 저비용 US 인덱스 성장",
        "risk_profile": "MEDIUM",
        "description": "CAD로 거래되는 미국 빅테크 CDR과 캐나다 절세 코어를 결합해 Wealthsimple 1.5% 환전수수료 없이 성장주를 편입합니다.",
        "regimes": ["NEUTRAL", "BREAKOUT"],
        "members": [
            {"preset_id": "cad_tfsa_optimizer", "weight": 0.40},
            {"preset_id": "na_growth", "weight": 0.35},
            {"preset_id": "core_conservative", "weight": 0.25},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.BALANCED,
            "global_max_drawdown_pct": 11.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 63.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -7.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 26.0,
            "firm_max_factor_pct": 55.0,
            "firm_max_volatility_pct": 42.0,
            "crash_buy_freeze_threshold": 62.0,
            "crash_liquidation_threshold": 76.0,
            "trailing_stop_pct": 8.0,
            "max_firm_trades_per_day": 5,
            "min_holding_days": 14,
        },
    },
    {
        "base_id": "dividend_aristocrats_income",
        "name": "북미 배당귀족 인컴 팀",
        "subtitle": "캐나다 고배당 + 저평가 가치 + 코어 방어 현금흐름",
        "risk_profile": "LOW_MED",
        "description": "연 4~5%대 캐나다 배당 ETF와 우량 가치주를 결합해 TFSA 비과세 복리 현금흐름을 극대화합니다.",
        "regimes": ["NEUTRAL", "DEFENSIVE", "OVERHEAT"],
        "members": [
            {"preset_id": "ca_dividend", "weight": 0.45},
            {"preset_id": "value_contrarian", "weight": 0.30},
            {"preset_id": "core_conservative", "weight": 0.25},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.BALANCED,
            "global_max_drawdown_pct": 8.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 65.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -5.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 25.0,
            "firm_max_factor_pct": 45.0,
            "firm_max_volatility_pct": 24.0,
            "crash_buy_freeze_threshold": 56.0,
            "crash_liquidation_threshold": 70.0,
            "trailing_stop_pct": 6.0,
            "max_firm_trades_per_day": 3,
            "min_holding_days": 21,
        },
    },
    {
        "base_id": "rate_cut_bond_defensive",
        "name": "금리인하·채권·현금 방어 팀",
        "subtitle": "변동성·하락장 방어 + 금리 인하 채권 수혜",
        "risk_profile": "LOW",
        "description": "초안정 현금성 ETF·채권·글로벌 올웨더 조합으로 급락장과 고금리 피크아웃 구간에서 자산을 방어합니다.",
        "regimes": ["DEFENSIVE", "CRASH"],
        "members": [
            {"preset_id": "defensive_hedge", "weight": 0.45},
            {"preset_id": "core_conservative", "weight": 0.35},
            {"preset_id": "global_all_weather", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.STRICT,
            "global_max_drawdown_pct": 5.5,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 70.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -4.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 24.0,
            "firm_max_factor_pct": 40.0,
            "firm_max_volatility_pct": 18.0,
            "crash_buy_freeze_threshold": 50.0,
            "crash_liquidation_threshold": 65.0,
            "trailing_stop_pct": 4.5,
            "max_firm_trades_per_day": 2,
            "min_holding_days": 21,
        },
    },
    {
        "base_id": "volatility_breakout_swing",
        "name": "변동성 돌파·트레일링 스윙 팀",
        "subtitle": "추세 매매 + 역발상 저점 포착 2원 스윙 편대",
        "risk_profile": "HIGH",
        "description": "추세 돌파 시 집중 진입하고 고점 대비 트레일링 스탑으로 이익을 잠그는 능동형 알파 팀입니다.",
        "regimes": ["BREAKOUT", "OVERHEAT"],
        "members": [
            {"preset_id": "momentum_trend", "weight": 0.45},
            {"preset_id": "na_growth", "weight": 0.30},
            {"preset_id": "value_contrarian", "weight": 0.25},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.FLEXIBLE,
            "global_max_drawdown_pct": 18.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 57.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -9.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 28.0,
            "firm_max_factor_pct": 58.0,
            "firm_max_volatility_pct": 75.0,
            "crash_buy_freeze_threshold": 72.0,
            "crash_liquidation_threshold": 84.0,
            "trailing_stop_pct": 11.0,
            "max_firm_trades_per_day": 6,
            "min_holding_days": 7,
        },
    },
]


TEAM_PRESET_CATALOG: list[dict[str, Any]] = [
    {
        "team_id": "capital_shield",
        "name": "원금보장 안정형 팀",
        "subtitle": "초보수 원금 보존 & 하락장 자동 방어",
        "risk_profile": "LOW",
        "description": (
            "안전자산 코어·캐나다 배당·디펜시브 헷지 3인 체제 + 대장 CIO 엄격(STRICT) 통제. "
            "원금 보장이 최우선이며 급락 시 자동 현금화 및 최소 드로우다운 한도를 적용합니다."
        ),
        "members": [
            {"preset_id": "core_conservative", "weight": 0.45},
            {"preset_id": "ca_dividend", "weight": 0.30},
            {"preset_id": "defensive_hedge", "weight": 0.25},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.STRICT,
            "global_max_drawdown_pct": 5.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 72.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -3.5,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 22.0,
            "firm_max_factor_pct": 38.0,
            "firm_max_volatility_pct": 18.0,
            "crash_buy_freeze_threshold": 48.0,
            "crash_liquidation_threshold": 62.0,
            "trailing_stop_pct": 4.0,
            "max_firm_trades_per_day": 2,
            "min_holding_days": 21,
        },
    },
    {
        "team_id": "balanced_core",
        "name": "밸런스형 팀",
        "subtitle": "원금 방어선 유지 + 글로벌 분산 성장",
        "risk_profile": "MEDIUM",
        "description": (
            "전천후 코어·캐나다 배당·글로벌 올웨더·가치 역발상 4인 균형 체제. "
            "원금을 크게 잃지 않는 선에서 배당과 인덱스 성장 수익을 안정적으로 누적합니다."
        ),
        "members": [
            {"preset_id": "core_conservative", "weight": 0.30},
            {"preset_id": "ca_dividend", "weight": 0.25},
            {"preset_id": "global_all_weather", "weight": 0.25},
            {"preset_id": "value_contrarian", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.BALANCED,
            "global_max_drawdown_pct": 9.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 65.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -6.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 26.0,
            "firm_max_factor_pct": 50.0,
            "firm_max_volatility_pct": 26.0,
            "crash_buy_freeze_threshold": 60.0,
            "crash_liquidation_threshold": 75.0,
            "trailing_stop_pct": 7.0,
            "max_firm_trades_per_day": 4,
            "min_holding_days": 14,
        },
    },
    {
        "team_id": "high_alpha_growth",
        "name": "고수익 추구형 팀",
        "subtitle": "원금 변동성 각오 · AI/모멘텀 집중 알파",
        "risk_profile": "HIGH",
        "description": (
            "북미 공격 성장·모멘텀 추세·역발상 가치 3인 공격 편대 + 대장 유연(FLEXIBLE) 승인. "
            "높은 변동성과 원금 손실 가능성을 감수하고 최대 초과수익(Alpha)을 추구합니다."
        ),
        "members": [
            {"preset_id": "na_growth", "weight": 0.45},
            {"preset_id": "momentum_trend", "weight": 0.35},
            {"preset_id": "value_contrarian", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.FLEXIBLE,
            "global_max_drawdown_pct": 22.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 55.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -12.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 30.0,
            "firm_max_factor_pct": 60.0,
            "firm_max_volatility_pct": 95.0,
            "crash_buy_freeze_threshold": 78.0,
            "crash_liquidation_threshold": 88.0,
            "trailing_stop_pct": 14.0,
            "max_firm_trades_per_day": 8,
            "min_holding_days": 7,
        },
    },
    {
        "team_id": "tfsa_tax_free_income",
        "name": "TFSA 비과세 배당·절세 팀",
        "subtitle": "미국 원천징수 15% 회피 & 캐나다 현금흐름 극대화",
        "risk_profile": "LOW_MED",
        "description": (
            "TFSA 절세 최적화·캐나다 고배당·안정 코어 3인 구성. "
            "CAD 상장 ETF와 CDR을 우선 편입해 비과세 복리 및 월배당 현금흐름을 극대화합니다."
        ),
        "members": [
            {"preset_id": "cad_tfsa_optimizer", "weight": 0.40},
            {"preset_id": "ca_dividend", "weight": 0.40},
            {"preset_id": "core_conservative", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.BALANCED,
            "global_max_drawdown_pct": 7.5,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 66.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -5.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 25.0,
            "firm_max_factor_pct": 45.0,
            "firm_max_volatility_pct": 22.0,
            "crash_buy_freeze_threshold": 55.0,
            "crash_liquidation_threshold": 70.0,
            "trailing_stop_pct": 6.0,
            "max_firm_trades_per_day": 3,
            "min_holding_days": 21,
        },
    },
    {
        "team_id": "all_weather_barbell",
        "name": "사계절 바벨·전천후 팀",
        "subtitle": "초보수 헷지 + 고성장 바벨(Barbell) 분산",
        "risk_profile": "MEDIUM",
        "description": (
            "안전자산 헷지와 초성장·모멘텀을 양극단으로 배치하고 글로벌 올웨더가 중심을 잡는 4인 바벨 전략 팀. "
            "어떤 시장 국면에서도 생존과 수익 기회를 동시에 추구합니다."
        ),
        "members": [
            {"preset_id": "defensive_hedge", "weight": 0.25},
            {"preset_id": "global_all_weather", "weight": 0.30},
            {"preset_id": "na_growth", "weight": 0.25},
            {"preset_id": "momentum_trend", "weight": 0.20},
        ],
        "chief_overrides": {
            "strictness": ChiefStrictness.BALANCED,
            "global_max_drawdown_pct": 11.0,
            "ai_conviction_gate_enabled": True,
            "ai_min_conviction": 64.0,
            "auto_suspend_enabled": True,
            "fire_return_threshold_pct": -8.0,
        },
        "desk_overrides": {
            "firm_max_single_symbol_pct": 32.0,
            "firm_max_factor_pct": 52.0,
            "firm_max_volatility_pct": 30.0,
            "crash_buy_freeze_threshold": 62.0,
            "crash_liquidation_threshold": 78.0,
            "trailing_stop_pct": 8.5,
            "max_firm_trades_per_day": 5,
            "min_holding_days": 14,
        },
    },
]


class FundManagerEngine:
    """Coordinates Chief CIO supervision, subordinate consultations, and budget execution."""

    def __init__(
        self,
        repo: InvestmentRepository,
        orchestrator: InvestmentOrchestrator,
        model_registry: AIModelRegistry | None = None,
    ) -> None:
        self.repo = repo
        self.orchestrator = orchestrator
        self.model_registry = model_registry or AIModelRegistry(settings=orchestrator.settings)

    @staticmethod
    def select_compatible_replacement_preset(
        candidates: list[dict[str, Any]],
        used_names: set[str],
        fired_name: str,
        held_positions: list[AgentPosition] | None = None,
        fired_allowed_currencies: list[Currency] | None = None,
        fired_allowed_asset_types: list[AssetType] | None = None,
    ) -> dict[str, Any] | None:
        """Pick replacement preset matching held positions and mandate first, then CIO-discovered priority."""
        if not candidates:
            return None

        def _norm(val: Any) -> str:
            return str(val.value if hasattr(val, "value") else val)

        fired_ccys = {_norm(c) for c in (fired_allowed_currencies or [])}
        fired_assets = {_norm(a) for a in (fired_allowed_asset_types or [])}
        active_positions = [p for p in (held_positions or []) if float(p.quantity or 0.0) > 0.0]

        def _score(p: dict[str, Any]) -> tuple[int, int, int]:
            p_ccys = {_norm(c) for c in (p.get("allowed_currencies") or [])}
            p_assets = {_norm(a) for a in (p.get("allowed_asset_types") or [])}
            incompat = sum(
                1
                for pos in active_positions
                if (p_ccys and _norm(pos.currency) not in p_ccys)
                or (p_assets and _norm(pos.asset_type) not in p_assets)
            )
            missing_ccys = len(fired_ccys - p_ccys) if p_ccys else 0
            missing_assets = len(fired_assets - p_assets) if p_assets else 0
            disc_rank = 0 if p.get("discovered_by_chief") else 1
            return (incompat, missing_ccys + missing_assets, disc_rank)

        pool = [p for p in candidates if str(p["name"]) not in used_names and str(p["name"]) != fired_name]
        if not pool:
            pool = [p for p in candidates if str(p["name"]) != fired_name] or list(candidates)
        return min(pool, key=_score)

    @staticmethod
    def _build_agent_from_preset(preset: dict[str, Any]) -> FundManagerAgent:
        budget = float(preset["allocated_budget"])
        pers = preset["personality"]
        b_cur = preset["budget_currency"]
        return FundManagerAgent(
            name=str(preset["name"]),
            personality=pers if isinstance(pers, AgentPersonality) else AgentPersonality(str(pers)),
            ai_provider="gemini",
            ai_model="gemini-4-hydrogen:high",
            budget_currency=b_cur if isinstance(b_cur, Currency) else Currency(str(b_cur)),
            allocated_budget=budget,
            cash_balance=budget,
            total_value=budget,
            peak_value=budget,
            max_drawdown_pct=float(preset["max_drawdown_pct"]),
            max_single_trade_pct=float(preset["max_single_trade_pct"]),
            min_recommendation_score=float(preset["min_recommendation_score"]),
            allowed_asset_types=[
                a if isinstance(a, AssetType) else AssetType(str(a))
                for a in preset["allowed_asset_types"]
            ],
            allowed_currencies=[
                c if isinstance(c, Currency) else Currency(str(c))
                for c in preset["allowed_currencies"]
            ],
            execution_policy=AgentExecutionPolicy.PAPER_AUTONOMOUS,
            custom_instructions=str(preset["custom_instructions"]),
        )

    def _list_discovered_presets(self) -> list[dict[str, Any]]:
        raw = self.repo.get_runtime_setting(_DISCOVERED_PRESETS_KEY)
        if not raw:
            return []
        try:
            items = json.loads(raw)
            return [x for x in items if isinstance(x, dict) and x.get("preset_id")]
        except Exception:
            return []

    def _save_discovered_presets(self, items: list[dict[str, Any]]) -> None:
        self.repo.set_runtime_setting(
            _DISCOVERED_PRESETS_KEY, json.dumps(items[:_MAX_DISCOVERED_PRESETS], ensure_ascii=False)
        )

    def delete_discovered_preset(self, preset_id: str) -> bool:
        """Delete a Chief-discovered preset from the recommended preset library."""
        cur = self._list_discovered_presets()
        kept = [p for p in cur if p.get("preset_id") != preset_id]
        if len(kept) == len(cur):
            return False
        self._save_discovered_presets(kept)
        return True

    def ensure_default_team(self) -> list[FundManagerAgent]:
        """Seed 3 starter subordinate agents when none exist yet."""
        existing = self.repo.list_agents()
        if existing:
            return existing
        starter_ids = {"core_conservative", "ca_dividend", "na_growth"}
        for preset in PRESET_MANAGER_CATALOG:
            if preset["preset_id"] in starter_ids:
                self.repo.save_agent(self._build_agent_from_preset(preset))
        return self.repo.list_agents()

    def _all_presets(self) -> list[dict[str, Any]]:
        return list(PRESET_MANAGER_CATALOG) + self._list_discovered_presets()

    def _list_discovered_team_presets(self) -> list[dict[str, Any]]:
        raw = self.repo.get_runtime_setting(_DISCOVERED_TEAM_PRESETS_KEY)
        if not raw:
            return []
        try:
            items = json.loads(raw)
            return [x for x in items if isinstance(x, dict) and x.get("team_id")]
        except Exception:
            return []

    def _save_discovered_team_presets(self, items: list[dict[str, Any]]) -> None:
        self.repo.set_runtime_setting(
            _DISCOVERED_TEAM_PRESETS_KEY, json.dumps(items[:_MAX_DISCOVERED_TEAM_PRESETS], ensure_ascii=False)
        )

    def delete_discovered_team_preset(self, team_id: str) -> bool:
        """Delete a Chief-discovered team preset from the team catalog."""
        cur = self._list_discovered_team_presets()
        kept = [t for t in cur if t.get("team_id") != team_id]
        if len(kept) == len(cur):
            return False
        self._save_discovered_team_presets(kept)
        return True

    def _all_team_presets(self) -> list[dict[str, Any]]:
        return list(TEAM_PRESET_CATALOG) + self._list_discovered_team_presets()

    def list_presets(self) -> list[dict[str, Any]]:
        """Return built-in and Chief-discovered presets annotated with team membership."""
        existing_names = {a.name for a in self.repo.list_agents()}
        items: list[dict[str, Any]] = []
        for p in self._all_presets():
            pers = p["personality"].value if hasattr(p["personality"], "value") else str(p["personality"])
            b_cur = p["budget_currency"].value if hasattr(p["budget_currency"], "value") else str(p["budget_currency"])
            items.append(
                {
                    "preset_id": p["preset_id"],
                    "name": p["name"],
                    "tagline": p["tagline"],
                    "personality": pers,
                    "budget_currency": b_cur,
                    "allocated_budget": p["allocated_budget"],
                    "max_drawdown_pct": p["max_drawdown_pct"],
                    "already_added": p["name"] in existing_names,
                    "discovered_by_chief": bool(p.get("discovered_by_chief", False)),
                    "discovery_rationale": str(p.get("discovery_rationale", "")),
                }
            )
        return items

    def add_preset_agent(self, preset_id: str) -> FundManagerAgent:
        """Instantiate and save a subordinate fund manager from any built-in or discovered preset."""
        preset = next((p for p in self._all_presets() if p["preset_id"] == preset_id), None)
        if preset is None:
            raise KeyError(f"Unknown preset_id: {preset_id}")
        agent = self._build_agent_from_preset(preset)
        return self.repo.save_agent(agent)

    def add_missing_presets(self) -> list[FundManagerAgent]:
        """Add all preset managers that are not yet present in the team."""
        existing_names = {a.name for a in self.repo.list_agents()}
        added: list[FundManagerAgent] = []
        for preset in self._all_presets():
            if preset["name"] not in existing_names:
                added.append(self.repo.save_agent(self._build_agent_from_preset(preset)))
        return added

    def _quote_price_in_currency(
        self,
        price: float,
        asset_currency: Currency,
        target_currency: Currency,
        usd_cad_rate: float,
    ) -> float:
        if asset_currency == target_currency:
            return price
        if asset_currency == Currency.USD and target_currency == Currency.CAD:
            return price * usd_cad_rate
        return price / max(usd_cad_rate, 0.01)

    def mark_to_market(self, agent: FundManagerAgent, usd_cad_rate: float) -> FundManagerAgent:
        """Recalculate live market values, total equity, return %, and drawdown %."""
        mp = self.orchestrator.market_provider
        live_mode = bool(getattr(getattr(mp, "settings", None), "live_market_data", False))
        fallback_syms: set[str] = set(getattr(mp, "last_fallback_symbols", set()) or set())
        positions_val_in_budget = 0.0
        unrealized_in_budget = 0.0
        for pos in agent.positions:
            quote = mp.get_quote(pos.symbol)
            if quote:
                ref_px = float(pos.market_price or pos.avg_cost or 0.0)
                new_px = float(quote.price or 0.0)
                is_fallback = live_mode and (pos.symbol in fallback_syms)
                is_outlier = False
                if live_mode and ref_px > 0.0 and new_px > 0.0:
                    if pos.asset_type == AssetType.ETF:
                        is_outlier = new_px < ref_px * 0.80 or new_px > ref_px * 1.25
                    else:
                        is_outlier = new_px < ref_px * 0.60 or new_px > ref_px * 1.50
                if new_px > 0.0 and not is_fallback and not is_outlier:
                    pos.market_price = new_px
            pos.peak_price = round(max(pos.peak_price or 0.0, pos.avg_cost, pos.market_price), 4)
            pos.market_value = round(pos.quantity * pos.market_price, 2)
            pos.unrealized_pnl = round((pos.market_price - pos.avg_cost) * pos.quantity, 2)

            positions_val_in_budget += self._quote_price_in_currency(
                pos.market_value, pos.currency, agent.budget_currency, usd_cad_rate
            )
            unrealized_in_budget += self._quote_price_in_currency(
                pos.unrealized_pnl, pos.currency, agent.budget_currency, usd_cad_rate
            )

        total_val = round(agent.cash_balance + positions_val_in_budget, 2)
        agent.unrealized_pnl = round(unrealized_in_budget, 2)
        agent.total_value = total_val
        agent.peak_value = round(max(agent.peak_value, total_val, agent.allocated_budget), 2)
        if agent.twr_base_value > 0.0:
            agent.return_pct = round(
                ((agent.twr_factor * (total_val / agent.twr_base_value)) - 1.0) * 100.0,
                2,
            )
        else:
            agent.return_pct = (
                round(((total_val - agent.allocated_budget) / agent.allocated_budget) * 100.0, 2)
                if agent.allocated_budget > 0
                else 0.0
            )
        agent.drawdown_pct = (
            round(max(0.0, (agent.peak_value - total_val) / agent.peak_value * 100.0), 2)
            if agent.peak_value > 0
            else 0.0
        )
        return agent

    def supervise_agent(
        self,
        agent: FundManagerAgent,
        chief: ChiefAgentConfig,
        usd_cad_rate: float,
        persist: bool = True,
    ) -> list[ChiefSupervisionEvent]:
        """Mark-to-market agent and suspend immediately if drawdown or anomaly rules trigger."""
        events: list[ChiefSupervisionEvent] = []
        self.mark_to_market(agent, usd_cad_rate)

        if chief.auto_suspend_enabled and agent.status == AgentStatus.ACTIVE:
            team = self.repo.get_team(agent.team_id) if (persist and agent.team_id) else None
            dd_limit = min(
                agent.max_drawdown_pct,
                team.max_drawdown_pct if team is not None else chief.global_max_drawdown_pct,
            )
            suspend_type = ""
            reason = ""

            if agent.drawdown_pct >= dd_limit:
                suspend_type = "SUSPENDED_DRAWDOWN"
                reason = (
                    f"최대 허용 손실폭 초과: 현재 낙폭 {agent.drawdown_pct:.1f}% "
                    f"(한도 {dd_limit:.1f}%, 평가액 {agent.total_value:,.2f} {agent.budget_currency.value})"
                )
            elif agent.trades_today > chief.anomaly_max_trades_per_day:
                suspend_type = "SUSPENDED_ANOMALY"
                reason = (
                    f"이상 고빈도 매매 감지: 금일 거래 {agent.trades_today}회 "
                    f"(대장 상한 {chief.anomaly_max_trades_per_day}회)"
                )
            elif agent.consecutive_rejections >= chief.anomaly_max_rejections_streak:
                suspend_type = "SUSPENDED_ANOMALY"
                reason = (
                    f"연속 반려 이상 행동 감지: 대장 반려 {agent.consecutive_rejections}회 누적 "
                    f"(한도 {chief.anomaly_max_rejections_streak}회)"
                )
            elif agent.cash_balance < -0.01:
                suspend_type = "SUSPENDED_BUDGET_BREACH"
                reason = f"할당 예산 초과(현금 잔고 {agent.cash_balance:,.2f} {agent.budget_currency.value})"

            if suspend_type:
                agent.status = AgentStatus.SUSPENDED_BY_CHIEF
                agent.suspended_reason = reason
                evt = ChiefSupervisionEvent(
                    agent_id=agent.agent_id,
                    agent_name=agent.name,
                    event_type=suspend_type,
                    reason=reason,
                    metrics={
                        "drawdown_pct": agent.drawdown_pct,
                        "return_pct": agent.return_pct,
                        "trades_today": agent.trades_today,
                        "consecutive_rejections": agent.consecutive_rejections,
                    },
                )
                if persist:
                    self.repo.save_supervision_event(evt)
                    self.repo.append_audit_log(
                        AuditLogEntry(
                            event_type=suspend_type,
                            symbol=agent.name,
                            summary=f"[대장 감시 중지] {agent.name}: {reason}",
                            details=evt.metrics,
                        )
                    )
                events.append(evt)

        if persist:
            self.repo.save_agent(agent)
        return events

    def supervise_all_agents(self) -> list[ChiefSupervisionEvent]:
        """Supervise every subordinate fund manager agent."""
        self.ensure_default_team()
        chief = self.repo.get_chief_config()
        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        all_events: list[ChiefSupervisionEvent] = []
        for agent in self.repo.list_agents():
            all_events.extend(self.supervise_agent(agent, chief, usd_cad))
        return all_events

    def _personality_adjusted_score(self, agent: FundManagerAgent, rec: Recommendation) -> float:
        """Tilt recommendation score according to the agent's investment personality."""
        s = rec.score
        p = agent.personality
        growth_leaders = {
            "QQQM", "XQQ.TO", "VFV.TO", "XEQT.TO", "SMH", "SOXX", "SOXL", "TQQQ", "QLD",
            "NVDA", "NVDA.NE", "MSFT", "MSFT.NE", "AAPL", "AAPL.NE", "AMZN", "AMZN.NE",
            "GOOGL", "GOOG.NE", "META", "META.NE", "TSLA", "TSLA.NE", "AMD", "AVGO", "PLTR", "SHOP.TO",
        }
        defensive_non_growth = {
            "XEI.TO", "ZAG.TO", "XBB.TO", "XDIV.TO", "VDY.TO", "XRE.TO", "FTS.TO", "ENB.TO", "SU.TO",
        }
        if p == AgentPersonality.CONSERVATIVE:
            s += (rec.breakdown.risk_quality - 60.0) * 0.35
            if rec.asset_type in {AssetType.ETF, AssetType.FUND}:
                s += 6.0
            if rec.symbol in {"XEQT.TO", "VFV.TO"}:
                s += 4.0
        elif p == AgentPersonality.BALANCED:
            if rec.symbol in {"XEQT.TO", "VFV.TO"}:
                s += 4.0
        elif p == AgentPersonality.AGGRESSIVE:
            s += (rec.breakdown.technical - 60.0) * 0.50
            if rec.breakdown.risk_quality < 60.0:
                s += (60.0 - rec.breakdown.risk_quality) * 0.20
            if rec.symbol in growth_leaders:
                s += 12.0
                if rec.change_pct_1d >= 2.0:
                    s += 4.0
            elif rec.asset_type == AssetType.STOCK:
                s += 3.0 if rec.sector == "Market Screener Equity" else 6.0
            if rec.breakdown.technical >= 65.0 and rec.breakdown.risk_quality < 55.0:
                s += 6.0
            if rec.symbol in SAFE_CASH_SYMBOLS:
                s -= 15.0
            elif rec.symbol in defensive_non_growth:
                s -= 10.0
            elif rec.symbol == "ZEB.TO":
                s -= 6.0
        elif p == AgentPersonality.INCOME_DIVIDEND:
            s += rec.dividend_yield_pct * 3.0
            if rec.us_withholding_tax_applies:
                s -= 8.0
        elif p == AgentPersonality.VALUE_CONTRARIAN:
            s += (rec.breakdown.fundamental - 60.0) * 0.50
            if rec.symbol in {"RY.TO", "ZEB.TO", "XEQT.TO", "VFV.TO", "TD.TO", "BNS.TO", "BMO.TO", "BRK-B", "JPM"}:
                s += 4.5
        elif p == AgentPersonality.MOMENTUM_TREND:
            s += (rec.breakdown.technical - 60.0) * 0.55
            if rec.breakdown.risk_quality < 60.0:
                s += (60.0 - rec.breakdown.risk_quality) * 0.18
            if rec.symbol in growth_leaders:
                s += 11.0
                if rec.change_pct_1d >= 2.0:
                    s += 4.0
            if rec.breakdown.technical >= 65.0 and rec.breakdown.risk_quality < 55.0:
                s += 5.0
            if rec.symbol in SAFE_CASH_SYMBOLS:
                s -= 12.0
            elif rec.symbol in defensive_non_growth:
                s -= 8.0
        elif p == AgentPersonality.DEFENSIVE_HEDGE:
            if rec.symbol in SAFE_CASH_SYMBOLS or rec.breakdown.risk_quality >= 75.0:
                s += 14.0
        elif p == AgentPersonality.CAD_TFSA_OPTIMIZER:
            if rec.currency == Currency.CAD:
                s += 12.0
            else:
                s -= 15.0
            team_ctx = f"{agent.team_name or ''} {agent.custom_instructions or ''}"
            if ("CDR" in team_ctx or "빅테크" in team_ctx) and rec.symbol in {
                "NVDA.NE", "MSFT.NE", "AAPL.NE", "AMZN.NE", "GOOG.NE", "META.NE", "XQQ.TO", "VFV.TO",
            }:
                s += 8.0

        # Apply adaptive learning memory adjustments accumulated from Paper Test sessions
        raw_mem = self.repo.get_runtime_setting("fm_learning_memory")
        if raw_mem:
            try:
                mem = json.loads(raw_mem)
                if mem.get("enabled", True):
                    adj = float((mem.get("symbol_score_adjustments") or {}).get(rec.symbol, 0.0))
                    s += max(-6.0, min(6.0, adj))
            except Exception:
                pass
        return round(max(0.0, min(100.0, s)), 1)

    @staticmethod
    def _parse_ai_decision(raw: str | None) -> dict[str, Any] | None:
        """Safely extract structured JSON decision {decision, confidence, reason} from LLM text."""
        if not raw or not raw.strip():
            return None
        cleaned = raw.strip()
        if "```" in cleaned:
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            obj = json.loads(cleaned[start : end + 1])
        except Exception:
            return None
        if not isinstance(obj, dict) or "decision" not in obj:
            return None
        decision = str(obj.get("decision", "")).strip().upper()
        try:
            confidence = max(0.0, min(100.0, float(obj.get("confidence", 70.0))))
        except (TypeError, ValueError):
            confidence = 70.0
        reason = str(obj.get("reason", "")).strip()
        return {"decision": decision, "confidence": confidence, "reason": reason}

    @staticmethod
    def _smart_handover_liquidation_reason(
        pos: AgentPosition,
        current_price: float,
        successor: FundManagerAgent,
    ) -> str | None:
        """Return liquidation reason during PM handover if stop-loss breached or outside successor mandate; else None."""
        pnl_pct = ((current_price - pos.avg_cost) / pos.avg_cost * 100.0) if pos.avg_cost > 0 else 0.0
        if pnl_pct <= -6.0:
            return f"손절 기준 도달({pnl_pct:.1f}%)"
        if pos.currency not in successor.allowed_currencies:
            return f"후임 매니저 비허용 통화({pos.currency.value})"
        if pos.asset_type not in successor.allowed_asset_types:
            return f"후임 매니저 비허용 자산군({pos.asset_type.value})"
        return None

    @staticmethod
    def _can_partial_retrim(pos: AgentPosition, ref_dt: datetime, step_pct: float) -> bool:
        """Prevent repeated partial trims on the same day or without further price appreciation."""
        if pos.last_partial_trim_at is not None:
            if pos.last_partial_trim_at.replace(tzinfo=None).date() == ref_dt.replace(tzinfo=None).date():
                return False
        if pos.last_partial_trim_price > 0.0:
            if pos.market_price < pos.last_partial_trim_price * (1.0 + step_pct / 100.0):
                return False
        return True

    def decide_for_agent(
        self,
        agent: FundManagerAgent,
        overview: MarketOverview,
        recs: list[Recommendation],
        usd_cad_rate: float,
        firm_metrics: dict[str, Any] | None = None,
        desk_override: InstitutionalDeskConfig | None = None,
    ) -> dict[str, Any] | None:
        """Let a subordinate agent autonomously pick a BUY or SELL candidate within its budget."""
        rec_map = {r.symbol: r for r in recs}
        desk = desk_override or self.repo.get_desk_config()
        chief = self.repo.get_chief_config()
        sig = overview.cycle_signal
        now_naive = utc_now().replace(tzinfo=None)

        # 1. Check existing holdings for SELL / stop-loss / crash liquidation / early-exit exceptions / trailing stop / trim
        for pos in agent.positions:
            rec = rec_map.get(pos.symbol)
            pos_quote = self.orchestrator.market_provider.get_quote(pos.symbol)
            pnl_pct = ((pos.market_price - pos.avg_cost) / pos.avg_cost * 100.0) if pos.avg_cost > 0 else 0.0
            should_sell = False
            is_emergency_stop_loss = False
            is_holding_exception = False
            sell_ratio = 0.5
            reason_tag = ""
            held_val = self._quote_price_in_currency(
                pos.market_value, pos.currency, agent.budget_currency, usd_cad_rate
            )
            pos_weight = (held_val / agent.total_value) if agent.total_value > 0 else 0.0
            can_surge_retrim = self._can_partial_retrim(pos, now_naive, desk.early_surge_retrim_step_pct)

            if pnl_pct <= -max(6.0, agent.max_drawdown_pct * 0.8):
                should_sell = True
                is_emergency_stop_loss = True
                sell_ratio = 0.75 if pnl_pct <= -10.0 else 0.5
                reason_tag = f"손절 리스크 관리(평가손익 {pnl_pct:.1f}%)"
            elif (
                desk.crash_guard_enabled
                and sig.crash_risk_score >= desk.crash_liquidation_threshold
                and pos.symbol not in SAFE_CASH_SYMBOLS
            ):
                should_sell = True
                is_emergency_stop_loss = True
                sell_ratio = 0.75
                reason_tag = f"시장 폭락 경보(CRASH {sig.crash_risk_score:.0f}점) 방어적 현금화"
            elif (
                desk.early_exit_exceptions_enabled
                and pos_quote is not None
                and pos_quote.change_pct_1d <= desk.early_flash_crash_1d_pct
                and pnl_pct <= -3.0
                and pos.symbol not in SAFE_CASH_SYMBOLS
            ):
                should_sell = True
                is_emergency_stop_loss = True
                is_holding_exception = True
                sell_ratio = 0.50
                reason_tag = f"급하락 서킷브레이커 예외(일간 {pos_quote.change_pct_1d:.1f}%, 평가손익 {pnl_pct:.1f}%)"
            elif (
                sig.phase == MarketCyclePhase.BREAKOUT
                and pos.peak_price > pos.avg_cost * 1.05
                and pos.market_price <= pos.peak_price * (1.0 - desk.trailing_stop_pct / 100.0)
            ):
                should_sell = True
                drop_pct = (1.0 - pos.market_price / max(pos.peak_price, 0.01)) * 100.0
                if desk.early_exit_exceptions_enabled and drop_pct >= desk.early_peak_drop_protect_pct:
                    is_holding_exception = True
                    reason_tag = f"트레일링 스탑 수익보호 예외(고점 대비 -{drop_pct:.1f}%)"
                else:
                    reason_tag = f"트레일링 스탑 수익 잠금(고점 대비 -{drop_pct:.1f}%)"
            elif (
                desk.early_exit_exceptions_enabled
                and pos.peak_price >= pos.avg_cost * 1.12
                and pos.market_price <= pos.peak_price * (1.0 - desk.early_peak_drop_protect_pct / 100.0)
                and pos.symbol not in SAFE_CASH_SYMBOLS
            ):
                drop_pct = (1.0 - pos.market_price / max(pos.peak_price, 0.01)) * 100.0
                should_sell = True
                is_holding_exception = True
                sell_ratio = 0.50
                reason_tag = f"급등 후 고점 대비 급락 수익보호 예외(고점 대비 -{drop_pct:.1f}%)"
            elif (
                desk.early_exit_exceptions_enabled
                and can_surge_retrim
                and pnl_pct >= desk.early_surge_take_profit_pct
                and pos.symbol not in SAFE_CASH_SYMBOLS
                and (pos.quantity >= 2.0 or pnl_pct >= desk.early_surge_take_profit_pct + 10.0)
            ):
                should_sell = True
                is_holding_exception = True
                sell_ratio = desk.early_surge_trim_ratio
                reason_tag = f"급등 부분 익절 예외(평가수익 +{pnl_pct:.1f}%, {int(desk.early_surge_trim_ratio * 100)}% 분할 매도)"
            elif (
                desk.early_exit_exceptions_enabled
                and can_surge_retrim
                and pos_weight * 100.0 >= desk.early_concentration_trim_pct
                and pnl_pct >= 15.0
                and pos.symbol not in SAFE_CASH_SYMBOLS
            ):
                should_sell = True
                is_holding_exception = True
                sell_ratio = 0.30
                reason_tag = f"단일종목 편중 급팽창 리밸런싱 예외(비중 {pos_weight * 100:.1f}%, 수익 +{pnl_pct:.1f}%)"
            elif (
                desk.crash_guard_enabled
                and sig.crash_risk_score >= desk.crash_buy_freeze_threshold
                and pos.symbol not in SAFE_CASH_SYMBOLS
                and (
                    pos.asset_type == AssetType.STOCK
                    or (pos_quote is not None and pos_quote.volatility_pct >= 22.0)
                )
            ):
                should_sell = True
                if desk.early_exit_exceptions_enabled and pnl_pct <= -4.0:
                    is_holding_exception = True
                    sell_ratio = 0.35
                    reason_tag = f"하락 경계(DEFENSIVE {sig.crash_risk_score:.0f}점) 손실 종목 선제 축소 예외(평가손익 {pnl_pct:.1f}%)"
                else:
                    sell_ratio = 0.30
                    reason_tag = f"하락 경계(DEFENSIVE {sig.crash_risk_score:.0f}점) 고변동 비중 축소"
            elif (
                sig.overheat_score >= desk.overheat_fomo_threshold
                and pos.symbol not in SAFE_CASH_SYMBOLS
                and pos_weight > 0.30
                and pnl_pct >= 12.0
            ):
                should_sell = True
                sell_ratio = 0.35
                reason_tag = "단기 과열(OVERHEAT) 부분 수익 잠금 리밸런싱"
            elif (
                sig.phase == MarketCyclePhase.BREAKOUT
                and pos.symbol in SAFE_CASH_SYMBOLS
                and agent.personality not in {AgentPersonality.CONSERVATIVE, AgentPersonality.DEFENSIVE_HEDGE}
                and agent.cash_balance < agent.allocated_budget * 0.15
            ):
                should_sell = True
                is_holding_exception = True
                sell_ratio = 0.50
                reason_tag = f"상승 돌파(BREAKOUT) 국면 현금성 ETF({pos.symbol}) → 주식 투자 자금 전환"
            elif (
                sig.phase != MarketCyclePhase.BREAKOUT
                and pnl_pct >= 18.0
                and agent.personality != AgentPersonality.AGGRESSIVE
            ):
                should_sell = True
                reason_tag = f"목표 수익 실현(평가수익 {pnl_pct:.1f}%)"
            elif overview.regime == MarketRegime.RISK_OFF and agent.personality in {
                AgentPersonality.CONSERVATIVE,
                AgentPersonality.DEFENSIVE_HEDGE,
            } and pos.symbol not in SAFE_CASH_SYMBOLS:
                should_sell = True
                reason_tag = "RISK-OFF 국면 방어적 비중 축소"
            elif rec and rec.score < 42.0:
                should_sell = True
                reason_tag = f"추천도 하락({rec.score:.1f}%)"

            if should_sell and pos.quantity >= 1.0:
                held_days = max(0, (now_naive - pos.acquired_at.replace(tzinfo=None)).days)
                if desk.cra_anti_daytrading_enabled:
                    if desk.block_same_day_roundtrip and self._has_same_day_opposite_trade(
                        pos.symbol, OrderSide.SELL
                    ):
                        continue
                    allow_early_exception = is_emergency_stop_loss or (
                        is_holding_exception and (not desk.block_same_day_roundtrip or held_days >= 1)
                    )
                    if not allow_early_exception and held_days < desk.min_holding_days:
                        continue
                sell_qty = max(1.0, float(math.floor(pos.quantity * sell_ratio)))
                sell_qty = min(sell_qty, pos.quantity)
                est_cost = round(
                    self._quote_price_in_currency(
                        sell_qty * pos.market_price, pos.currency, agent.budget_currency, usd_cad_rate
                    ),
                    2,
                )
                rationale = self._build_agent_rationale(
                    agent, pos.symbol, OrderSide.SELL, sell_qty, rec, overview, reason_tag
                )
                return {
                    "symbol": pos.symbol,
                    "name": pos.name,
                    "asset_type": pos.asset_type,
                    "side": OrderSide.SELL,
                    "quantity": sell_qty,
                    "estimated_price": pos.market_price,
                    "currency": pos.currency,
                    "estimated_cost_in_budget": est_cost,
                    "rec": rec,
                    "rationale": rationale,
                    "is_emergency_stop_loss": is_emergency_stop_loss,
                    "is_holding_exception": bool(is_emergency_stop_loss or is_holding_exception),
                }

        # 2. Evaluate BUY candidates within allowed universe, budget, and 5-stage market cycle
        crash_buy_freeze = desk.crash_guard_enabled and sig.crash_risk_score >= desk.crash_buy_freeze_threshold
        overheat_fomo = sig.overheat_score >= desk.overheat_fomo_threshold
        is_breakout = sig.surge_score >= desk.surge_breakout_threshold and sig.crash_risk_score < 40.0

        team_total_cad = float((firm_metrics or {}).get("total_equity_cad", 0.0))
        team_sym_cad: dict[str, float] = (firm_metrics or {}).get("symbol_values_cad", {}) or {}
        held_map_budget: dict[str, float] = {
            pos.symbol: self._quote_price_in_currency(
                pos.market_value, pos.currency, agent.budget_currency, usd_cad_rate
            )
            for pos in agent.positions
        }

        candidates: list[tuple[float, Recommendation]] = []
        for rec in recs:
            if not rec.tfsa_eligible or not rec.wealthsimple_tradable:
                continue
            if rec.asset_type not in agent.allowed_asset_types:
                continue
            if rec.currency not in agent.allowed_currencies:
                continue
            if crash_buy_freeze and rec.symbol not in SAFE_CASH_SYMBOLS:
                continue
            if (
                desk.cra_anti_daytrading_enabled
                and desk.block_same_day_roundtrip
                and self._has_same_day_opposite_trade(rec.symbol, OrderSide.BUY)
            ):
                continue
            adj = self._personality_adjusted_score(agent, rec)
            if is_breakout and rec.symbol not in SAFE_CASH_SYMBOLS:
                adj = round(min(100.0, adj + 3.0), 1)
            # Soft diversification penalty so PMs & teammates spread across multiple holdings
            if len(recs) > 1:
                if agent.total_value > 0:
                    held_pct = held_map_budget.get(rec.symbol, 0.0) / agent.total_value
                    if held_pct > 0:
                        adj -= min(12.0, held_pct * 30.0)
                if team_total_cad > 0:
                    team_pct = float(team_sym_cad.get(rec.symbol, 0.0)) / team_total_cad
                    if team_pct >= 0.12:
                        adj -= min(10.0, (team_pct - 0.10) * 35.0)
            if adj >= agent.min_recommendation_score:
                candidates.append((round(adj, 1), rec))

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        if not candidates:
            return None

        max_trade_budget = min(
            agent.cash_balance,
            agent.total_value * (agent.max_single_trade_pct / 100.0),
        )
        if max_trade_budget <= 10.0:
            return None

        # Enforce both per-PM diversification cap (28%) and team-wide concentration cap
        for adj_score, rec in candidates:
            unit_price_in_budget = self._quote_price_in_currency(
                rec.current_price, rec.currency, agent.budget_currency, usd_cad_rate
            )
            if unit_price_in_budget <= 0:
                continue

            cand_q = self.orchestrator.market_provider.get_quote(rec.symbol)
            vol_pct = float(cand_q.volatility_pct) if cand_q else 18.0
            vol_scale = (
                max(0.35, min(1.0, 18.0 / vol_pct))
                if (rec.symbol not in SAFE_CASH_SYMBOLS and vol_pct > 18.0)
                else 1.0
            )

            held_val = held_map_budget.get(rec.symbol, 0.0)
            eff_budget = (
                max_trade_budget
                * vol_scale
                * (0.5 if (overheat_fomo and rec.symbol not in SAFE_CASH_SYMBOLS) else 1.0)
            )
            if len(candidates) > 1 and agent.total_value > 0:
                pm_cap_ratio = (
                    0.45
                    if (
                        rec.symbol in SAFE_CASH_SYMBOLS
                        and (crash_buy_freeze or overview.regime == MarketRegime.RISK_OFF)
                    )
                    else max(0.10, min(0.28, round(0.28 * vol_scale, 4)))
                )
                remaining_pm_room = max(0.0, agent.total_value * pm_cap_ratio - held_val)
                if remaining_pm_room < unit_price_in_budget:
                    continue
                eff_budget = min(eff_budget, remaining_pm_room)

            if team_total_cad > 0 and float(team_sym_cad.get(rec.symbol, 0.0)) > 0:
                cur_team_val = float(team_sym_cad.get(rec.symbol, 0.0))
                max_team_val = team_total_cad * (desk.firm_max_single_symbol_pct / 100.0)
                remaining_team_cad = max(0.0, max_team_val - cur_team_val)
                remaining_team_budget = self._quote_price_in_currency(
                    remaining_team_cad, Currency.CAD, agent.budget_currency, usd_cad_rate
                )
                if remaining_team_budget < unit_price_in_budget:
                    continue
                eff_budget = min(eff_budget, remaining_team_budget)

            qty = float(math.floor(eff_budget / unit_price_in_budget))
            if qty < 1.0:
                continue

            ai_note = ""
            if chief.ai_conviction_gate_enabled and agent.ai_provider != "deterministic" and agent.ai_model:
                headlines = " | ".join(n.title for n in overview.news[:3])
                pm_prompt = (
                    f"너는 '{agent.name}'({agent.personality.value}) 펀드매니저다. "
                    f"종목 {rec.symbol} (추천도 {adj_score:.1f}%, 국면 {sig.phase.value}), 뉴스: [{headlines}], "
                    f"지시사항: [{agent.custom_instructions}]. "
                    '매수 진행 여부를 JSON으로만 답하라: {"decision":"PROCEED"|"REDUCE_50"|"HOLD","confidence":0-100,"reason":"한국어 1문장"}'
                )
                pm_raw = self.model_registry.generate_text(
                    agent.ai_provider, agent.ai_model, pm_prompt, max_tokens=160
                )
                pm_dec = self._parse_ai_decision(pm_raw)
                if pm_dec:
                    if pm_dec["decision"] in {"HOLD", "REJECT"} or pm_dec["confidence"] < chief.ai_min_conviction:
                        continue
                    if pm_dec["decision"] == "REDUCE_50" and qty >= 2.0:
                        qty = max(1.0, float(math.floor(qty * 0.5)))
                        ai_note = f" [AI 비중 50% 축소({agent.ai_model}, {pm_dec['confidence']:.0f}%): {pm_dec['reason']}]"
                    elif pm_dec["reason"]:
                        ai_note = f" [AI 판단({agent.ai_model}, {pm_dec['confidence']:.0f}%): {pm_dec['reason']}]"

            est_cost = round(qty * unit_price_in_budget, 2)
            cycle_tag = f" · 국면 {sig.phase.value}" + ("(FOMO 50% 축소)" if (overheat_fomo and rec.symbol != "CASH.TO") else "")
            rationale = self._build_agent_rationale(
                agent,
                rec.symbol,
                OrderSide.BUY,
                qty,
                rec,
                overview,
                f"성향({agent.personality.value}) 보정 추천도 {adj_score:.1f}%{cycle_tag}",
            ) + ai_note
            return {
                "symbol": rec.symbol,
                "name": rec.name,
                "asset_type": rec.asset_type,
                "side": OrderSide.BUY,
                "quantity": qty,
                "estimated_price": rec.current_price,
                "currency": rec.currency,
                "estimated_cost_in_budget": est_cost,
                "rec": rec,
                "rationale": rationale,
            }
        return None

    def _build_agent_rationale(
        self,
        agent: FundManagerAgent,
        symbol: str,
        side: OrderSide,
        qty: float,
        rec: Recommendation | None,
        overview: MarketOverview,
        trigger: str,
    ) -> str:
        lesson_ctx = ""
        raw_mem = self.repo.get_runtime_setting("fm_learning_memory")
        if raw_mem:
            try:
                import json as _json
                mem = _json.loads(raw_mem)
                if mem.get("enabled", True) and mem.get("lessons"):
                    lesson_ctx = " 과거 모의투자 교훈: " + "; ".join(str(x) for x in mem["lessons"][:2])
            except Exception:
                pass
        prompt = (
            f"너는 '{agent.name}' ({agent.personality.value} 성향) 펀드매니저다. "
            f"현재 {overview.regime.value} 장세에서 {symbol} {side.value} {qty:g}주({trigger})를 "
            "CRA TFSA 데이트레이딩 금지(비과세 지위 유지를 위한 장기·스윙 매매) 원칙을 준수하며 "
            f"대장 에이전트에게 승인 요청하는 이유를 한국어 2문장으로 작성하라. 지시사항: {agent.custom_instructions}{lesson_ctx}"
        )
        ai_text = self.model_registry.generate_text(
            agent.ai_provider, agent.ai_model, prompt, max_tokens=160
        )
        if ai_text:
            return ai_text
        score_str = f"기본 추천도 {rec.score:.1f}%, " if rec else ""
        return (
            f"[{agent.name}] {trigger} 기준에 따라 {symbol} {side.value} {qty:g}주를 요청합니다. "
            f"({score_str}CRA 비데이트레이딩 원칙·국면 {overview.regime.value}, 가용 현금 {agent.cash_balance:,.2f} {agent.budget_currency.value})"
        )

    def chief_consult(
        self,
        agent: FundManagerAgent,
        chief: ChiefAgentConfig,
        proposal: dict[str, Any],
        overview: MarketOverview,
        desk_override: InstitutionalDeskConfig | None = None,
    ) -> tuple[ChiefDecision, str]:
        """Subordinate requests Chief CIO's opinion and approval before execution."""
        side: OrderSide = proposal["side"]
        est_cost: float = proposal["estimated_cost_in_budget"]
        rec: Recommendation | None = proposal.get("rec")
        symbol: str = proposal["symbol"]

        # Deterministic Chief Risk & CRA Gate
        desk = desk_override or self.repo.get_desk_config()
        if desk.cra_anti_daytrading_enabled:
            if desk.block_same_day_roundtrip and self._has_same_day_opposite_trade(symbol, side):
                return (
                    ChiefDecision.REJECTED,
                    f"[대장 반려 - CRA] {symbol} 당일 반대 매매(왕복 데이트레이딩)는 TFSA 비과세 유지를 위해 불허합니다.",
                )
            firm_trades_30d = self._count_firm_trades_30d(sum(a.trades_today for a in self.repo.list_agents()))
            if firm_trades_30d >= desk.max_firm_trades_per_30d:
                return (
                    ChiefDecision.REJECTED,
                    f"[대장 반려 - CRA] 팀 30일 누적 거래({firm_trades_30d}회)가 TFSA 안전 상한({desk.max_firm_trades_per_30d}회)에 도달했습니다.",
                )
        if desk.crash_guard_enabled and (
            overview.cycle_signal.crash_risk_score >= desk.crash_buy_freeze_threshold
        ) and side == OrderSide.BUY and symbol not in SAFE_CASH_SYMBOLS:
            return (
                ChiefDecision.REJECTED,
                f"[대장 반려 - 폭락방어] 시장 사이클 {overview.cycle_signal.phase.value}(위험도 {overview.cycle_signal.crash_risk_score:.0f}점)로 회복 시까지 안전 현금성 ETF(CASH.TO·CBIL.TO) 외 신규 매수를 불허합니다.",
            )
        if agent.trades_today >= agent.max_daily_trades:
            return (
                ChiefDecision.REJECTED,
                f"[대장 반려] 일일 최대 거래 횟수({agent.max_daily_trades}회)에 도달하여 추가 주문을 불허합니다.",
            )
        if side == OrderSide.BUY and est_cost > agent.cash_balance:
            return (
                ChiefDecision.REJECTED,
                f"[대장 반려] 요청 금액({est_cost:,.2f})이 가용 예산({agent.cash_balance:,.2f} {agent.budget_currency.value})을 초과합니다.",
            )
        if side == OrderSide.BUY and agent.total_value > 0:
            trade_pct = (est_cost / agent.total_value) * 100.0
            if trade_pct > agent.max_single_trade_pct + 0.5:
                return (
                    ChiefDecision.REJECTED,
                    f"[대장 반려] 단일 거래 비중({trade_pct:.1f}%)이 상한({agent.max_single_trade_pct:.1f}%)을 초과합니다.",
                )

        if chief.strictness == ChiefStrictness.STRICT and side == OrderSide.BUY:
            if overview.regime == MarketRegime.RISK_OFF and symbol not in SAFE_CASH_SYMBOLS:
                return (
                    ChiefDecision.REJECTED,
                    "[대장 반려 - STRICT] RISK-OFF 장세에서는 안전 현금성 ETF(CASH.TO·CBIL.TO) 외 신규 매수를 제한합니다.",
                )
            if rec and rec.score < 68.0:
                return (
                    ChiefDecision.REJECTED,
                    f"[대장 반려 - STRICT] 추천도({rec.score:.1f}%)가 엄격 기준(68%) 미만입니다.",
                )

        if (
            chief.strictness == ChiefStrictness.BALANCED
            and side == OrderSide.BUY
            and rec
            and rec.us_withholding_tax_applies
            and agent.personality == AgentPersonality.CAD_TFSA_OPTIMIZER
        ):
            return (
                ChiefDecision.REJECTED,
                "[대장 반려] CAD TFSA 최적화 성향 에이전트의 미국 배당 원천징수 자산 매수는 부적합합니다.",
            )

        # AI Conviction Gate (when Chief CIO uses a live LLM and gate is enabled)
        headlines = " | ".join(n.title for n in overview.news[:3])
        if chief.ai_conviction_gate_enabled and chief.ai_provider != "deterministic" and chief.ai_model:
            gate_prompt = (
                f"너는 총괄 대장 에이전트({chief.name})다. 현재 5단계 시장 사이클은 {overview.cycle_signal.phase.value}다. "
                f"부하 '{agent.name}'의 {symbol} {side.value} {proposal['quantity']:g}주 요청 "
                f"(근거: {proposal['rationale']}, 최신뉴스: [{headlines}], 대장지시: [{chief.custom_instructions}])을 심사하라. "
                '반드시 JSON으로만 답하라: {"decision":"APPROVE"|"REDUCE_50"|"REJECT","confidence":0-100,"reason":"한국어 1~2문장"}'
            )
            raw_gate = self.model_registry.generate_text(
                chief.ai_provider, chief.ai_model, gate_prompt, max_tokens=160
            )
            parsed = self._parse_ai_decision(raw_gate)
            if parsed:
                dec = parsed["decision"]
                conf = parsed["confidence"]
                rsn = parsed["reason"] or "정성 리스크 심사 반영"
                if dec == "REJECT" or (side == OrderSide.BUY and conf < chief.ai_min_conviction):
                    return (
                        ChiefDecision.REJECTED,
                        f"[대장 AI 반려 · {chief.ai_model} · 확신도 {conf:.0f}%] {rsn}",
                    )
                if dec == "REDUCE_50" and proposal["quantity"] >= 2.0:
                    orig_qty = float(proposal["quantity"])
                    new_qty = max(1.0, float(math.floor(orig_qty * 0.5)))
                    proposal["quantity"] = new_qty
                    proposal["estimated_cost_in_budget"] = round(
                        est_cost * (new_qty / max(orig_qty, 1.0)), 2
                    )
                    return (
                        ChiefDecision.APPROVED,
                        f"[대장 AI 50% 축소 승인 · {chief.ai_model} · 확신도 {conf:.0f}%] {rsn}",
                    )
                return (
                    ChiefDecision.APPROVED,
                    f"[대장 AI 승인 · {chief.ai_model} · 확신도 {conf:.0f}%] {rsn}",
                )

        # Fallback commentary when deterministic or non-JSON LLM response
        prompt = (
            f"너는 총괄 대장 에이전트({chief.name})다. 현재 5단계 시장 사이클은 {overview.cycle_signal.phase.value}다. "
            f"부하 '{agent.name}'의 {symbol} {side.value} "
            f"{proposal['quantity']:g}주 요청({proposal['agent_rationale'] if 'agent_rationale' in proposal else proposal['rationale']})을 "
            "CRA TFSA 데이트레이딩 과세 오인 방지(최소 보유기간 및 월간 빈도 준수) 및 리스크 점검 후 승인하면서 "
            f"한국어 1~2문장 코멘트를 작성하라. 지시: {chief.custom_instructions}"
        )
        ai_opinion = self.model_registry.generate_text(
            chief.ai_provider, chief.ai_model, prompt, max_tokens=140
        )
        opinion = ai_opinion or (
            f"[대장 승인 · {overview.cycle_signal.phase.value}] 예산·손실한도·CRA 비데이트레이딩 TFSA 규정 점검 통과. "
            f"{symbol} {side.value} {proposal['quantity']:g}주 집행을 승인합니다."
        )
        return ChiefDecision.APPROVED, opinion

    def _execute_approved_trade(
        self,
        agent: FundManagerAgent,
        proposal: dict[str, Any],
        usd_cad_rate: float,
    ) -> tuple[bool, str, str]:
        """Execute Chief-approved trade according to the agent's execution_policy."""
        side: OrderSide = proposal["side"]
        symbol: str = proposal["symbol"]
        qty: float = proposal["quantity"]
        price: float = proposal["estimated_price"]
        asset_currency: Currency = proposal["currency"]
        est_cost_budget: float = proposal["estimated_cost_in_budget"]

        if agent.execution_policy == AgentExecutionPolicy.HUMAN_FINAL_GATE:
            try:
                order_prop = self.orchestrator.create_order_proposal(
                    symbol=symbol,
                    side=side,
                    quantity=qty,
                    user_note=f"펀드매니저 '{agent.name}' 요청 (대장 승인 완료)",
                )
                return (
                    True,
                    f"사용자 최종 승인 큐 등록({order_prop.proposal_id})",
                    order_prop.proposal_id,
                )
            except ProposalError as exc:
                return False, f"승인 큐 등록 실패: {exc.message}", ""

        # Execute in subordinate agent's own budget sub-ledger
        if side == OrderSide.BUY:
            agent.cash_balance = round(agent.cash_balance - est_cost_budget, 2)
            existing = next((p for p in agent.positions if p.symbol == symbol), None)
            if existing:
                total_qty = existing.quantity + qty
                existing.avg_cost = round(
                    ((existing.quantity * existing.avg_cost) + (qty * price)) / total_qty,
                    4,
                )
                existing.quantity = round(total_qty, 4)
                existing.market_price = price
                existing.peak_price = round(max(existing.peak_price or 0.0, price), 4)
            else:
                agent.positions.append(
                    AgentPosition(
                        symbol=symbol,
                        name=proposal["name"],
                        asset_type=proposal["asset_type"],
                        currency=asset_currency,
                        quantity=qty,
                        avg_cost=price,
                        market_price=price,
                        market_value=round(qty * price, 2),
                        peak_price=price,
                    )
                )
        else:
            existing = next((p for p in agent.positions if p.symbol == symbol), None)
            if existing:
                realized_native = (price - existing.avg_cost) * qty
                agent.realized_pnl = round(
                    agent.realized_pnl
                    + self._quote_price_in_currency(
                        realized_native, asset_currency, agent.budget_currency, usd_cad_rate
                    ),
                    2,
                )
                rem = round(existing.quantity - qty, 4)
                if rem <= 0:
                    agent.positions = [p for p in agent.positions if p.symbol != symbol]
                else:
                    existing.quantity = rem
                    existing.last_partial_trim_at = utc_now()
                    existing.last_partial_trim_price = round(price, 4)
            agent.cash_balance = round(agent.cash_balance + est_cost_budget, 2)

        agent.trades_today += 1
        agent.last_action_at = utc_now()

        mode_label = "PAPER 예산 체결"
        if agent.execution_policy == AgentExecutionPolicy.LIVE_AUTONOMOUS:
            ps = self.repo.get_portfolio_settings()
            if not ps.dry_run and ps.live_trading_enabled:
                mode_label = "실계좌 자율 연동 체결(LIVE)"
            else:
                mode_label = "PAPER 예산 체결(전역 DRY-RUN 활성)"

        return True, f"[{mode_label}] {symbol} {side.value} {qty:g}주 완료", ""

    def _has_same_day_opposite_trade(self, symbol: str, side: OrderSide) -> bool:
        """Check whether the same symbol had an opposite-side execution today (CRA day-trading guard)."""
        today = utc_now().date()
        for c in self.repo.list_consultations(limit=100):
            if c.symbol == symbol and c.executed and c.side != side and c.created_at.date() == today:
                return True
        for p in self.repo.list_proposals():
            dt = p.executed_at or p.created_at
            if p.symbol == symbol and p.status.value == "EXECUTED" and p.side != side and dt.date() == today:
                return True
        return False

    def _count_firm_trades_30d(self, firm_trades_today: int) -> int:
        """Count executed team consultations over the trailing 30 days."""
        cutoff = utc_now().replace(tzinfo=None) - timedelta(days=30)
        count = sum(
            1
            for c in self.repo.list_consultations(limit=300)
            if c.executed and c.created_at.replace(tzinfo=None) >= cutoff
        )
        return max(count, firm_trades_today)

    def compute_firm_metrics(
        self, usd_cad_rate: float, agents: list[FundManagerAgent] | None = None
    ) -> dict[str, Any]:
        """Compute cross-PM firm-wide exposure, AUM in CAD, and CRA trade frequency totals."""
        target_agents = agents if agents is not None else self.repo.list_agents()
        total_allocated_cad = 0.0
        total_equity_cad = 0.0
        firm_trades_today = 0
        symbol_val_cad: dict[str, float] = {}

        for ag in target_agents:
            total_allocated_cad += self._quote_price_in_currency(
                ag.allocated_budget, ag.budget_currency, Currency.CAD, usd_cad_rate
            )
            total_equity_cad += self._quote_price_in_currency(
                ag.total_value, ag.budget_currency, Currency.CAD, usd_cad_rate
            )
            firm_trades_today += ag.trades_today
            for pos in ag.positions:
                val_cad = self._quote_price_in_currency(
                    pos.market_value, pos.currency, Currency.CAD, usd_cad_rate
                )
                symbol_val_cad[pos.symbol] = symbol_val_cad.get(pos.symbol, 0.0) + val_cad

        exposure_pct: dict[str, float] = {}
        if total_equity_cad > 0:
            for sym, val in symbol_val_cad.items():
                exposure_pct[sym] = round((val / total_equity_cad) * 100.0, 2)

        top_symbol = ""
        top_symbol_pct = 0.0
        if exposure_pct:
            top_symbol = max(exposure_pct, key=lambda k: exposure_pct[k])
            top_symbol_pct = exposure_pct[top_symbol]

        firm_return_pct = (
            round(((total_equity_cad - total_allocated_cad) / total_allocated_cad) * 100.0, 2)
            if total_allocated_cad > 0
            else 0.0
        )
        firm_trades_30d = self._count_firm_trades_30d(firm_trades_today)
        xray = self.compute_overlap_xray(usd_cad_rate, agents=target_agents)
        return {
            "total_allocated_cad": round(total_allocated_cad, 2),
            "total_equity_cad": round(total_equity_cad, 2),
            "firm_return_pct": firm_return_pct,
            "firm_trades_today": firm_trades_today,
            "firm_trades_30d": firm_trades_30d,
            "symbol_exposure_pct": exposure_pct,
            "symbol_values_cad": {k: round(v, 2) for k, v in symbol_val_cad.items()},
            "factor_exposure_pct": xray["factor_exposure_pct"],
            "top_symbol": top_symbol,
            "top_symbol_pct": top_symbol_pct,
        }

    def research_analyst_pitch(
        self,
        desk: InstitutionalDeskConfig,
        proposal: dict[str, Any],
        overview: MarketOverview,
        rec: Recommendation | None,
    ) -> str:
        """Stage 1: Research Analyst summarizes catalysts and macro alignment."""
        symbol = proposal["symbol"]
        if not desk.research_analyst.enabled:
            return "[리서치 비활성] 기본 정량 스코어 참조"

        if rec:
            bulls = "; ".join(rec.bullish_factors[:2])
            bears = "; ".join(rec.bearish_factors[:1])
            prompt = (
                f"너는 자산운용사 리서치 애널리스트다. {symbol}({rec.name})의 추천도 {rec.score:.1f}%, "
                f"호재({bulls}), 악재({bears}), 시장국면({overview.regime.value})을 바탕으로 "
                f"PM에게 전달할 핵심 투자 피치를 한국어 2문장으로 작성하라. 지시: {desk.research_analyst.custom_instructions}"
            )
            ai = self.model_registry.generate_text(
                desk.research_analyst.ai_provider,
                desk.research_analyst.ai_model,
                prompt,
                max_tokens=140,
            )
            if ai:
                return ai
            return (
                f"[리서치 피치] {symbol} 추천도 {rec.score:.1f}% ({rec.action.value}). "
                f"호재: {bulls or '-'} / 유의 리스크: {bears or '-'}"
            )
        return f"[리서치 피치] {symbol} {proposal['side'].value} 종목 기본 펀더멘털 점검 완료."

    def bull_bear_debate(
        self,
        desk: InstitutionalDeskConfig,
        proposal: dict[str, Any],
        overview: MarketOverview,
        rec: Recommendation | None,
    ) -> tuple[str, str]:
        """Generate opposing Bull vs Bear debate arguments to counter confirmation bias."""
        symbol = proposal["symbol"]
        if rec:
            bulls = "; ".join(rec.bullish_factors[:2]) or "모멘텀 및 실적 성장"
            bears = "; ".join(rec.bearish_factors[:2]) or "밸류에이션 및 변동성 유의"
            bull_case = f"[강세론] {symbol}: {bulls} ({overview.regime.value} 장세 추세 점수 {rec.breakdown.technical:.0f}점)"
            bear_case = f"[약세론] {symbol}: {bears} (리스크 품질 {rec.breakdown.risk_quality:.0f}점)"
            if desk.research_analyst.ai_provider not in {"", "deterministic"} and desk.research_analyst.ai_model:
                ai_bull = self.model_registry.generate_text(
                    desk.research_analyst.ai_provider,
                    desk.research_analyst.ai_model,
                    f"{symbol} 매수/보유 강세론 핵심 근거를 한국어 1문장으로 주장하라: {bulls}",
                    max_tokens=90,
                )
                ai_bear = self.model_registry.generate_text(
                    desk.research_analyst.ai_provider,
                    desk.research_analyst.ai_model,
                    f"{symbol} 투자 시 가장 경계할 약세론 리스크를 한국어 1문장으로 반박하라: {bears}",
                    max_tokens=90,
                )
                if ai_bull:
                    bull_case = f"[강세론] {ai_bull}"
                if ai_bear:
                    bear_case = f"[약세론] {ai_bear}"
            return bull_case, bear_case
        return f"[강세론] {symbol} 포트폴리오 다변화 기여", f"[약세론] {symbol} 단기 변동성 유의"

    _FACTOR_MAP: dict[str, dict[str, float]] = {
        "NVDA": {"US_MEGA_TECH": 1.0},
        "NVDA.NE": {"US_MEGA_TECH": 1.0},
        "MSFT": {"US_MEGA_TECH": 1.0},
        "MSFT.NE": {"US_MEGA_TECH": 1.0},
        "AAPL": {"US_MEGA_TECH": 1.0},
        "AAPL.NE": {"US_MEGA_TECH": 1.0},
        "AMZN": {"US_MEGA_TECH": 1.0},
        "AMZN.NE": {"US_MEGA_TECH": 1.0},
        "GOOGL": {"US_MEGA_TECH": 1.0},
        "GOOG.NE": {"US_MEGA_TECH": 1.0},
        "META": {"US_MEGA_TECH": 1.0},
        "META.NE": {"US_MEGA_TECH": 1.0},
        "TSLA": {"US_MEGA_TECH": 1.0},
        "TSLA.NE": {"US_MEGA_TECH": 1.0},
        "AVGO": {"US_MEGA_TECH": 1.0},
        "AMD": {"US_MEGA_TECH": 1.0},
        "TSM": {"US_MEGA_TECH": 0.85, "GLOBAL_BROAD": 0.15},
        "PLTR": {"US_MEGA_TECH": 1.0},
        "SMH": {"US_MEGA_TECH": 0.90, "GLOBAL_BROAD": 0.10},
        "SOXX": {"US_MEGA_TECH": 0.90, "GLOBAL_BROAD": 0.10},
        "SOXL": {"US_MEGA_TECH": 1.0},
        "TQQQ": {"US_MEGA_TECH": 0.85, "GLOBAL_BROAD": 0.15},
        "QLD": {"US_MEGA_TECH": 0.80, "GLOBAL_BROAD": 0.20},
        "XLK": {"US_MEGA_TECH": 0.88, "GLOBAL_BROAD": 0.12},
        "QQQM": {"US_MEGA_TECH": 0.72, "GLOBAL_BROAD": 0.28},
        "XQQ.TO": {"US_MEGA_TECH": 0.72, "GLOBAL_BROAD": 0.28},
        "QQC.TO": {"US_MEGA_TECH": 0.72, "GLOBAL_BROAD": 0.28},
        "VFV.TO": {"US_MEGA_TECH": 0.34, "GLOBAL_BROAD": 0.66},
        "VOO": {"US_MEGA_TECH": 0.34, "GLOBAL_BROAD": 0.66},
        "VTI": {"US_MEGA_TECH": 0.30, "GLOBAL_BROAD": 0.70},
        "XUU.TO": {"US_MEGA_TECH": 0.30, "GLOBAL_BROAD": 0.70},
        "XEQT.TO": {"US_MEGA_TECH": 0.16, "CA_FINANCIALS": 0.08, "GLOBAL_BROAD": 0.76},
        "VEQT.TO": {"US_MEGA_TECH": 0.16, "CA_FINANCIALS": 0.08, "GLOBAL_BROAD": 0.76},
        "ZEB.TO": {"CA_FINANCIALS": 1.0},
        "RY.TO": {"CA_FINANCIALS": 1.0},
        "TD.TO": {"CA_FINANCIALS": 1.0},
        "BNS.TO": {"CA_FINANCIALS": 1.0},
        "BMO.TO": {"CA_FINANCIALS": 1.0},
        "VDY.TO": {"CA_FINANCIALS": 0.55, "CA_ENERGY_DIV": 0.45},
        "XDIV.TO": {"CA_FINANCIALS": 0.50, "CA_ENERGY_DIV": 0.50},
        "XEI.TO": {"CA_ENERGY_DIV": 0.65, "CA_FINANCIALS": 0.35},
        "XEG.TO": {"CA_ENERGY_DIV": 1.0},
        "ENB.TO": {"CA_ENERGY_DIV": 1.0},
        "CNQ.TO": {"CA_ENERGY_DIV": 1.0},
        "SU.TO": {"CA_ENERGY_DIV": 1.0},
        "SHOP.TO": {"US_MEGA_TECH": 0.55, "GLOBAL_BROAD": 0.45},
        "CASH.TO": {"CASH_SAFE": 1.0},
        "CBIL.TO": {"CASH_SAFE": 1.0},
        "ZAG.TO": {"CASH_SAFE": 0.75, "GLOBAL_BROAD": 0.25},
        "XBB.TO": {"CASH_SAFE": 0.75, "GLOBAL_BROAD": 0.25},
        "GLD": {"GOLD_COMMODITY": 1.0},
        "ZGLD.TO": {"GOLD_COMMODITY": 1.0},
        "SCHD": {"GLOBAL_BROAD": 0.85, "US_MEGA_TECH": 0.15},
        "TLT": {"CASH_SAFE": 0.65, "GLOBAL_BROAD": 0.35},
    }

    def _infer_symbol_factors(self, symbol: str) -> dict[str, float]:
        """Return explicit factor weights or dynamically infer sector/volatility factors for any ticker."""
        sym = symbol.strip().upper()
        if sym in self._FACTOR_MAP:
            return self._FACTOR_MAP[sym]
        if sym in SAFE_CASH_SYMBOLS:
            return {"CASH_SAFE": 1.0}
        q = self.orchestrator.market_provider.get_quote(sym)
        if q is None:
            return {"GLOBAL_BROAD": 1.0}
        sec = (q.sector or "").lower()
        if any(k in sec for k in ("bio", "health", "pharma", "med", "oncology")):
            primary = "HEALTHCARE_BIOTECH"
        elif any(k in sec for k in ("semi", "software", "cloud", "quantum", "cyber", "robotics", "infotech", "technology", " ai")) or sec == "ai":
            primary = "US_MEGA_TECH"
        elif any(k in sec for k in ("bank", "finan", "insur")):
            primary = "CA_FINANCIALS" if q.currency == Currency.CAD else "FINANCIALS"
        elif any(k in sec for k in ("energy", "oil", "gas", "uranium", "mining", "metal", "material")):
            primary = "CA_ENERGY_DIV"
        elif any(k in sec for k in ("gold", "silver", "precious")):
            primary = "GOLD_COMMODITY"
        elif any(k in sec for k in ("bond", "fixed", "treasury", "cash", "income")):
            primary = "CASH_SAFE"
        elif any(k in sec for k in ("reit", "real estate", "util", "telecom", "consumer")):
            primary = "DEFENSIVE_EQUITY"
        else:
            primary = "GLOBAL_BROAD"

        if q.volatility_pct >= 35.0 or q.beta >= 1.5:
            return {primary: 0.50, "HIGH_BETA_SPECULATIVE": 0.50}
        return {primary: 1.0}

    def compute_overlap_xray(
        self, usd_cad_rate: float, agents: list[FundManagerAgent] | None = None
    ) -> dict[str, Any]:
        """Quantify hidden cross-PM & ETF underlying factor overlap across the firm."""
        target_agents = agents if agents is not None else self.repo.list_agents()
        total_equity_cad = 0.0
        factor_cad: dict[str, float] = {}
        for ag in target_agents:
            total_equity_cad += self._quote_price_in_currency(
                ag.total_value, ag.budget_currency, Currency.CAD, usd_cad_rate
            )
            for pos in ag.positions:
                val_cad = self._quote_price_in_currency(
                    pos.market_value, pos.currency, Currency.CAD, usd_cad_rate
                )
                weights = self._infer_symbol_factors(pos.symbol)
                for factor, ratio in weights.items():
                    factor_cad[factor] = factor_cad.get(factor, 0.0) + val_cad * ratio

        factor_pct: dict[str, float] = {}
        if total_equity_cad > 0:
            for k, v in factor_cad.items():
                factor_pct[k] = round((v / total_equity_cad) * 100.0, 2)
        top_factor = max(factor_pct, key=lambda k: factor_pct[k]) if factor_pct else ""
        top_factor_pct = factor_pct.get(top_factor, 0.0)
        return {
            "factor_exposure_pct": factor_pct,
            "top_factor": top_factor,
            "top_factor_pct": top_factor_pct,
        }

    def reallocate_capital(self) -> dict[str, Any]:
        """CIO dynamically reallocates up to 10% free cash from laggards/suspended PMs to top PM."""
        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        self.supervise_all_agents()
        agents = self.repo.list_agents()
        active = [a for a in agents if a.status == AgentStatus.ACTIVE]
        if len(agents) < 2 or not active:
            return {"reallocated": False, "reason": "재배분 가능한 활성 에이전트가 부족합니다."}

        # Rank active PMs by risk-adjusted return
        ranked = sorted(active, key=lambda a: a.return_pct - a.drawdown_pct * 0.5, reverse=True)
        winner = ranked[0]
        donors = [a for a in agents if a.agent_id != winner.agent_id and a.cash_balance >= 200.0]
        if not donors:
            return {"reallocated": False, "reason": "이체 가능한 여유 현금을 보유한 다른 PM이 없습니다."}

        donor = min(donors, key=lambda a: a.return_pct - a.drawdown_pct * 0.5)
        move_in_donor_cur = round(min(donor.cash_balance * 0.10, 500.0), 2)
        if move_in_donor_cur < 50.0:
            return {"reallocated": False, "reason": "재배분 규모가 최소 기준($50) 미만입니다."}

        move_in_winner_cur = round(
            self._quote_price_in_currency(
                move_in_donor_cur, donor.budget_currency, winner.budget_currency, usd_cad
            ),
            2,
        )
        # Crystallize TWR return before external cash flow so reallocation does not distort PM return_pct
        for ag_flow, delta in ((donor, -move_in_donor_cur), (winner, move_in_winner_cur)):
            base_v = ag_flow.twr_base_value if ag_flow.twr_base_value > 0.0 else ag_flow.allocated_budget
            if base_v > 0.0:
                ag_flow.twr_factor = round(ag_flow.twr_factor * (max(ag_flow.total_value, 0.01) / base_v), 6)
            ag_flow.cash_balance = round(max(0.0, ag_flow.cash_balance + delta), 2)
            ag_flow.allocated_budget = round(max(100.0, ag_flow.allocated_budget + delta), 2)
            ag_flow.twr_base_value = round(max(1.0, ag_flow.total_value + delta), 2)
            self.mark_to_market(ag_flow, usd_cad)

        self.repo.save_agent(donor)
        self.repo.save_agent(winner)

        msg = (
            f"{donor.name}의 여유 예산 ${move_in_donor_cur:,.2f} {donor.budget_currency.value}를 "
            f"우수 성과 PM '{winner.name}'(${move_in_winner_cur:,.2f} {winner.budget_currency.value})에게 재배분했습니다."
        )
        evt = ChiefSupervisionEvent(
            agent_id=winner.agent_id,
            agent_name=winner.name,
            event_type="CAPITAL_REALLOCATED",
            reason=msg,
            metrics={"donor": donor.name, "winner": winner.name, "amount_donor": move_in_donor_cur},
        )
        self.repo.save_supervision_event(evt)
        self.repo.append_audit_log(
            AuditLogEntry(event_type="CAPITAL_REALLOCATED", symbol=winner.name, summary=msg)
        )
        return {"reallocated": True, "message": msg, "donor": donor.name, "winner": winner.name}

    def risk_manager_review(
        self,
        desk: InstitutionalDeskConfig,
        agent: FundManagerAgent,
        proposal: dict[str, Any],
        firm_metrics: dict[str, Any],
        usd_cad_rate: float,
        rec: Recommendation | None,
        overview: MarketOverview,
    ) -> tuple[DeskVerdict, str]:
        """Stage 4: Independent Risk Manager checks cross-PM concentration & volatility."""
        role = desk.risk_manager
        if not role.enabled:
            return DeskVerdict.PASS, "[리스크 데스크 비활성]"

        symbol = proposal["symbol"]
        side: OrderSide = proposal["side"]
        order_val_cad = self._quote_price_in_currency(
            proposal["estimated_cost_in_budget"], agent.budget_currency, Currency.CAD, usd_cad_rate
        )
        total_equity_cad = max(float(firm_metrics["total_equity_cad"]), order_val_cad, 1.0)
        cur_sym_cad = float(firm_metrics["symbol_values_cad"].get(symbol, 0.0))

        if side == OrderSide.BUY:
            if (
                desk.crash_guard_enabled
                and overview.cycle_signal.phase == MarketCyclePhase.CRASH
                and symbol not in SAFE_CASH_SYMBOLS
            ):
                verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                return (
                    verdict,
                    f"[리스크 폭락방어 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                    f"시장 폭락 경보(CRASH {overview.cycle_signal.crash_risk_score:.0f}점) 중 {symbol} 위험자산 신규 매수를 차단합니다.",
                )
            post_pct = ((cur_sym_cad + order_val_cad) / total_equity_cad) * 100.0
            if post_pct > desk.firm_max_single_symbol_pct:
                verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                return (
                    verdict,
                    f"[리스크 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                    f"팀 합산 {symbol} 집중도 {post_pct:.1f}%가 펀드 전체 상한({desk.firm_max_single_symbol_pct:.1f}%)을 초과합니다.",
                )

            quote = self.orchestrator.market_provider.get_quote(symbol)
            if quote and quote.volatility_pct > desk.firm_max_volatility_pct and (
                overview.regime == MarketRegime.RISK_OFF
                or agent.personality in {AgentPersonality.CONSERVATIVE, AgentPersonality.DEFENSIVE_HEDGE}
            ):
                verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                return (
                    verdict,
                    f"[리스크 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                    f"{symbol} 변동성({quote.volatility_pct:.1f}%)이 허용 한도({desk.firm_max_volatility_pct:.1f}%)를 초과합니다.",
                )

            # Hidden ETF / factor correlation X-Ray check (must execute before non-blocking WARN)
            factor_exposure = firm_metrics.get("factor_exposure_pct")
            if factor_exposure is None:
                factor_exposure = self.compute_overlap_xray(usd_cad_rate)["factor_exposure_pct"]
            sym_factors = self._infer_symbol_factors(symbol)
            for factor, ratio in sym_factors.items():
                if factor == "CASH_SAFE":
                    continue
                cur_f_pct = float(factor_exposure.get(factor, 0.0))
                add_f_pct = (order_val_cad * ratio / total_equity_cad) * 100.0
                if (cur_f_pct + add_f_pct) > desk.firm_max_factor_pct and total_equity_cad > order_val_cad * 1.5:
                    verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                    return (
                        verdict,
                        f"[리스크 X-Ray {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                        f"숨겨진 '{factor}' 팩터 합산 비중({cur_f_pct + add_f_pct:.1f}%)이 상한({desk.firm_max_factor_pct:.1f}%)을 초과합니다.",
                    )

            if post_pct >= desk.firm_max_single_symbol_pct * 0.8:
                return (
                    DeskVerdict.WARN,
                    f"[리스크 주의] 팀 합산 {symbol} 비중이 {post_pct:.1f}%로 상한({desk.firm_max_single_symbol_pct:.1f}%)에 근접했습니다.",
                )

        prompt = (
            f"너는 CIO로부터 독립된 리스크 매니저다. {agent.name}의 {symbol} {side.value} 주문 승인 여부에 대해 "
            f"한국어 1문장 리스크 소견을 작성하라. 지시: {role.custom_instructions}"
        )
        ai = self.model_registry.generate_text(role.ai_provider, role.ai_model, prompt, max_tokens=110)
        return DeskVerdict.PASS, ai or f"[리스크 통과] 팀 합산 집중도·변동성 한도 내 정상 범위입니다."

    def compliance_officer_review(
        self,
        desk: InstitutionalDeskConfig,
        agent: FundManagerAgent,
        proposal: dict[str, Any],
        firm_metrics: dict[str, Any],
        rec: Recommendation | None,
    ) -> tuple[DeskVerdict, str]:
        """Stage 5: Independent TFSA Compliance Officer enforces CRA & mandate guidelines."""
        role = desk.compliance_officer
        if not role.enabled:
            return DeskVerdict.PASS, "[준법감시 데스크 비활성]"

        symbol = proposal["symbol"]
        side: OrderSide = proposal["side"]
        if desk.cra_anti_daytrading_enabled:
            if desk.block_same_day_roundtrip and self._has_same_day_opposite_trade(symbol, side):
                verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                return (
                    verdict,
                    f"[준법감시 CRA {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                    f"{symbol} 당일 반대 매매(왕복 데이트레이딩)는 TFSA 사업소득 과세 위험으로 차단됩니다.",
                )
            if side == OrderSide.SELL and not proposal.get("is_emergency_stop_loss") and not proposal.get("is_holding_exception"):
                held_pos = next((p for p in agent.positions if p.symbol == symbol), None)
                if held_pos:
                    held_days = (utc_now().replace(tzinfo=None) - held_pos.acquired_at.replace(tzinfo=None)).days
                    if held_days < desk.min_holding_days:
                        verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                        return (
                            verdict,
                            f"[준법감시 CRA {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                            f"{symbol} 보유 기간({held_days}일)이 최소 보유 기준({desk.min_holding_days}일) 미만이라 단기 매매 오인 방지를 위해 매도를 제한합니다.",
                        )
            firm_trades_30d = int(firm_metrics.get("firm_trades_30d", 0))
            if firm_trades_30d >= desk.max_firm_trades_per_30d:
                verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
                return (
                    verdict,
                    f"[준법감시 CRA {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                    f"팀 30일 누적 거래({firm_trades_30d}회)가 CRA TFSA 안전 상한({desk.max_firm_trades_per_30d}회)에 도달했습니다.",
                )

        if firm_metrics["firm_trades_today"] >= desk.max_firm_trades_per_day:
            verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
            return (
                verdict,
                f"[준법감시 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                f"팀 합산 금일 거래 {firm_metrics['firm_trades_today']}회가 일일 상한({desk.max_firm_trades_per_day}회)에 도달하여 CRA 단타 과세 리스크를 차단합니다.",
            )

        if rec and (not rec.tfsa_eligible or not rec.wealthsimple_tradable):
            verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
            return (
                verdict,
                f"[준법감시 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                f"{symbol}은 TFSA 비적격 또는 Wealthsimple 미지원 종목입니다.",
            )

        if proposal["currency"] not in agent.allowed_currencies:
            verdict = DeskVerdict.VETO if role.veto_power else DeskVerdict.WARN
            return (
                verdict,
                f"[준법감시 {'거부(VETO)' if verdict == DeskVerdict.VETO else '경고'}] "
                f"{proposal['currency'].value} 통화는 {agent.name}의 허용 위임 통화가 아닙니다.",
            )

        warnings: list[str] = []
        if rec and rec.estimated_fx_fee_pct > 0:
            warnings.append(f"환전수수료 {rec.estimated_fx_fee_pct:.1f}%")
        if rec and rec.us_withholding_tax_applies and proposal["side"] == OrderSide.BUY:
            warnings.append("미국 배당 15% 원천징수")
        if warnings:
            return DeskVerdict.WARN, f"[준법감시 유의] TFSA 규정 적격 (참고: {', '.join(warnings)})."

        return DeskVerdict.PASS, "[준법감시 통과] CRA TFSA 적격성 및 에이전트 위임 규정 준수."

    def execution_trader_plan(
        self,
        desk: InstitutionalDeskConfig,
        agent: FundManagerAgent,
        proposal: dict[str, Any],
        usd_cad_rate: float,
    ) -> str:
        """Stage 6: Execution Trader selects order routing (LIMIT vs MARKET) & slippage guard."""
        role = desk.execution_trader
        if not role.enabled:
            return "[트레이더 기본] 시장가 표준 집행"

        order_val_cad = self._quote_price_in_currency(
            proposal["estimated_cost_in_budget"], agent.budget_currency, Currency.CAD, usd_cad_rate
        )
        if order_val_cad >= desk.prefer_limit_above_cad:
            style = f"지정가(LIMIT) 분할 집행 권장 (${order_val_cad:,.0f} CAD ≥ 기준 ${desk.prefer_limit_above_cad:,.0f})"
        else:
            style = f"시장가(MARKET) 즉시 체결 (${order_val_cad:,.0f} CAD)"
        fx_note = "CAD 0% FX" if proposal["currency"] == Currency.CAD else "USD FX 확인"
        return f"[트레이더 집행계획] {style} · 슬리피지 한도 {desk.max_slippage_bps:.0f}bps · {fx_note}"

    def run_cycle(self, agent_id: str | None = None, team_id: str | None = None) -> dict[str, Any]:
        """Run the 6-role institutional workflow (Analyst -> PM -> CIO -> Risk -> Compliance -> Trader)."""
        ps = self.repo.get_portfolio_settings()
        if ps.emergency_stop:
            usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
            return {
                "emergency_stop_active": True,
                "consultations_count": 0,
                "consultations": [],
                "supervision_events_count": 0,
                "supervision_events": [],
                "firm_metrics": self.compute_firm_metrics(usd_cad),
                "message": "비상 종료 발동 중으로 펀드매니저 운용이 중지되었습니다.",
            }
        sup_events = self.supervise_all_agents()
        chief = self.repo.get_chief_config()
        desk = self.repo.get_desk_config()
        overview, recs = self.orchestrator.ensure_seeded_intelligence()
        usd_cad = overview.usd_cad_rate
        teams_by_id = {t.team_instance_id: t for t in self.repo.list_teams()}
        if team_id and team_id not in teams_by_id:
            raise KeyError(f"Unknown team: {team_id}")

        if agent_id:
            targets = [a for a in [self.repo.get_agent(agent_id)] if a is not None]
        elif team_id:
            targets = [a for a in self.repo.list_agents() if a.team_id == team_id]
        else:
            targets = self.repo.list_agents()

        consultations: list[AgentConsultationRecord] = []
        for agent in targets:
            if agent.status != AgentStatus.ACTIVE:
                continue
            team_cfg = teams_by_id.get(agent.team_id) if agent.team_id else None
            if team_cfg is not None and team_cfg.status != AgentStatus.ACTIVE:
                continue

            eff_chief = (
                chief.model_copy(
                    update={
                        "strictness": team_cfg.strictness,
                        "global_max_drawdown_pct": team_cfg.max_drawdown_pct,
                        "ai_min_conviction": team_cfg.ai_min_conviction,
                    }
                )
                if team_cfg is not None
                else chief
            )
            eff_desk = (
                desk.model_copy(
                    update={
                        "trailing_stop_pct": team_cfg.trailing_stop_pct,
                        "max_firm_trades_per_day": max(
                            desk.max_firm_trades_per_day,
                            team_cfg.max_trades_per_day,
                        ),
                    }
                )
                if team_cfg is not None
                else desk
            )

            all_live_agents = self.repo.list_agents()
            scope_agents = (
                [a for a in all_live_agents if a.team_id == agent.team_id]
                if agent.team_id
                else all_live_agents
            )
            firm_metrics = self.compute_firm_metrics(usd_cad, agents=scope_agents)
            proposal = self.decide_for_agent(
                agent, overview, recs, usd_cad, firm_metrics=firm_metrics, desk_override=eff_desk
            )
            if proposal is None:
                continue

            rec: Recommendation | None = proposal.get("rec")

            # 1. Research Analyst Pitch & Bull/Bear Debate
            analyst_pitch = self.research_analyst_pitch(eff_desk, proposal, overview, rec)
            bull_case, bear_case = self.bull_bear_debate(eff_desk, proposal, overview, rec)
            # 2 & 3. PM requests Chief CIO approval
            decision, opinion = self.chief_consult(
                agent, eff_chief, proposal, overview, desk_override=eff_desk
            )
            # 4 & 5. Independent Risk Manager & Compliance Officer reviews
            risk_verdict, risk_opinion = self.risk_manager_review(
                eff_desk, agent, proposal, firm_metrics, usd_cad, rec, overview
            )
            comp_verdict, comp_opinion = self.compliance_officer_review(
                eff_desk, agent, proposal, firm_metrics, rec
            )

            executed = False
            exec_note = ""
            linked_prop_id = ""
            trader_plan = ""

            vetoed_by: list[str] = []
            if risk_verdict == DeskVerdict.VETO:
                vetoed_by.append("리스크 매니저 VETO")
            if comp_verdict == DeskVerdict.VETO:
                vetoed_by.append("준법감시 VETO")

            if decision == ChiefDecision.APPROVED and not vetoed_by:
                agent.consecutive_rejections = 0
                trader_plan = self.execution_trader_plan(eff_desk, agent, proposal, usd_cad)
                executed, exec_note, linked_prop_id = self._execute_approved_trade(
                    agent, proposal, usd_cad
                )
            else:
                agent.consecutive_rejections += 1
                if decision != ChiefDecision.APPROVED:
                    exec_note = "대장 CIO 반려로 실행되지 않음"
                else:
                    exec_note = f"{', '.join(vetoed_by)}로 실행 차단됨"

            record = AgentConsultationRecord(
                agent_id=agent.agent_id,
                agent_name=agent.name,
                team_id=agent.team_id,
                team_name=agent.team_name,
                symbol=proposal["symbol"],
                side=proposal["side"],
                quantity=proposal["quantity"],
                estimated_price=proposal["estimated_price"],
                currency=proposal["currency"],
                estimated_cost=proposal["estimated_cost_in_budget"],
                agent_rationale=proposal["rationale"],
                analyst_pitch=analyst_pitch,
                bull_case=bull_case,
                bear_case=bear_case,
                chief_decision=decision,
                chief_opinion=opinion,
                risk_verdict=risk_verdict,
                risk_opinion=risk_opinion,
                compliance_verdict=comp_verdict,
                compliance_opinion=comp_opinion,
                trader_execution_plan=trader_plan,
                executed=executed,
                execution_note=exec_note,
                linked_proposal_id=linked_prop_id,
            )
            self.repo.save_consultation(record)
            consultations.append(record)

            # Re-run Chief supervision right after each agent action
            sup_events.extend(self.supervise_agent(agent, eff_chief, usd_cad))

        return {
            "consultations_count": len(consultations),
            "supervision_events_count": len(sup_events),
            "consultations": [c.model_dump(mode="json") for c in consultations],
            "supervision_events": [e.model_dump(mode="json") for e in sup_events],
        }

    def evaluate_and_run_live_cycle(self, now_override: datetime | None = None) -> dict[str, Any]:
        """Run live Fund Manager cycle with the exact same market-hours hybrid 2-tier schedule as Paper Test."""
        ps = self.repo.get_portfolio_settings()
        chief = self.repo.get_chief_config()
        if ps.emergency_stop or not chief.fund_manager_mode_enabled:
            return {
                "ran": False,
                "reason": "disabled_or_emergency",
                "consultations_count": 0,
                "supervision_events_count": 0,
                "supervision_events": [],
            }

        raw_cfg = self.repo.get_runtime_setting("fm_paper_auto_step_config")
        if raw_cfg:
            try:
                cfg = PaperAutoStepConfig.model_validate_json(raw_cfg)
            except Exception:
                cfg = PaperAutoStepConfig()
        else:
            cfg = PaperAutoStepConfig()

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
                return {
                    "ran": False,
                    "reason": "market_closed",
                    "market_status": market_msg,
                    "consultations_count": 0,
                    "supervision_events_count": 0,
                    "supervision_events": [],
                }

        today_str = open_today_utc.strftime("%Y-%m-%d")
        if cfg.live_urgent_steps_date != today_str:
            cfg.live_urgent_steps_date = today_str
            cfg.live_urgent_steps_today = 0

        sup_events = self.supervise_all_agents()
        overview, _ = self.orchestrator.ensure_seeded_intelligence()
        mp = self.orchestrator.market_provider
        quotes = mp.list_universe()
        if getattr(getattr(mp, "settings", None), "live_market_data", False) and getattr(mp, "last_data_source", "") == "BASELINE_FALLBACK":
            return {"ran": False, "reason": "stale_market_data", "market_status": market_msg}
        quote_map = {q.symbol: q for q in quotes}
        phase = overview.cycle_signal.phase.value
        agents = [a for a in self.repo.list_agents() if a.status == AgentStatus.ACTIVE]

        urgent_reasons = collect_hybrid_urgent_reasons(
            agents=agents,
            overview=overview,
            quote_map=quote_map,
            last_market_phase=cfg.live_last_market_phase,
            price_move_trigger_pct=cfg.price_move_trigger_pct,
            last_step_prices=cfg.live_last_step_prices,
            fallback_symbols=getattr(mp, "last_fallback_symbols", set()),
        )
        should_run, trigger, next_min = evaluate_hybrid_trigger(
            now_utc=now,
            market_hours_only=cfg.market_hours_only,
            open_today_utc=open_today_utc,
            market_msg=market_msg,
            last_step_at=cfg.live_last_step_at,
            regular_interval_minutes=cfg.regular_interval_minutes,
            urgent_cooldown_minutes=cfg.urgent_cooldown_minutes,
            urgent_reasons=urgent_reasons,
            urgent_steps_today=cfg.live_urgent_steps_today,
            max_urgent_steps_per_day=cfg.max_urgent_steps_per_day,
        )
        if not should_run:
            cfg.live_last_market_phase = phase
            self.repo.set_runtime_setting("fm_paper_auto_step_config", cfg.model_dump_json())
            return {
                "ran": False,
                "reason": "interval_not_elapsed",
                "mtm_updated": True,
                "market_status": market_msg,
                "next_regular_in_min": next_min,
                "consultations_count": 0,
                "supervision_events_count": len(sup_events),
                "supervision_events": [e.model_dump(mode="json") for e in sup_events],
            }

        res = self.run_cycle()
        cfg.live_last_step_at = now
        cfg.live_last_trigger_reason = trigger
        cfg.live_last_market_phase = phase
        if trigger.startswith("긴급 대응"):
            cfg.live_urgent_steps_today += 1
        live_snap: dict[str, float] = {}
        for ag in self.repo.list_agents():
            for pos in ag.positions:
                q_obj = quote_map.get(pos.symbol)
                live_snap[pos.symbol] = float(q_obj.price if q_obj else pos.market_price or 0.0)
        cfg.live_last_step_prices = live_snap
        self.repo.set_runtime_setting("fm_paper_auto_step_config", cfg.model_dump_json())
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="LIVE_HYBRID_AUTO_CYCLE",
                summary=f"실투자 하이브리드 자동 사이클 실행 (상담 {res.get('consultations_count', 0)}건) — 사유: {trigger}",
            )
        )
        return {
            **res,
            "ran": True,
            "trigger": trigger,
            "stepped_at": now.isoformat(),
        }

    def discover_new_preset(
        self,
        chief: ChiefAgentConfig,
        overview: MarketOverview,
    ) -> dict[str, Any] | None:
        """Discover and add a new regime/performance-tailored preset to the library."""
        if len(self._list_discovered_presets()) >= _MAX_DISCOVERED_PRESETS:
            return None
        existing_presets = self._all_presets()
        existing_names = {str(p["name"]) for p in existing_presets}
        phase = overview.cycle_signal.phase.value
        candidate: dict[str, Any] | None = None

        # 1. Try Chief CIO LLM preset discovery when configured
        if chief.ai_provider != "deterministic" and chief.ai_model:
            top_syms = ", ".join(r.symbol for r in self.orchestrator.repo.list_recommendations()[:5])
            prompt = (
                f"너는 자산운용사 총괄 CIO({chief.name})다. 현재 시장 국면은 {phase}(폭락위험 {overview.cycle_signal.crash_risk_score:.0f}, "
                f"상승돌파 {overview.cycle_signal.surge_score:.0f}, 과열 {overview.cycle_signal.overheat_score:.0f})이고 상위 추천 종목은 [{top_syms}]이다. "
                f"기존 프리셋({', '.join(list(existing_names)[:8])})과 겹치지 않는 새로운 캐나다 TFSA 펀드매니저 전략 프리셋 1개를 JSON으로만 제안하라: "
                '{"name":"짧은 한국어 이름","tagline":"한줄 설명","personality":"CONSERVATIVE|BALANCED|AGGRESSIVE|INCOME_DIVIDEND|VALUE_CONTRARIAN|MOMENTUM_TREND|DEFENSIVE_HEDGE|CAD_TFSA_OPTIMIZER",'
                '"budget_currency":"CAD|USD","allocated_budget":2000,"max_drawdown_pct":10,"custom_instructions":"전략 지시","discovery_rationale":"발굴 사유"}'
            )
            raw = self.model_registry.generate_text(chief.ai_provider, chief.ai_model, prompt, max_tokens=1024)
            if raw:
                start, end = raw.find("{"), raw.rfind("}")
                if start != -1 and end > start:
                    try:
                        obj = json.loads(raw[start : end + 1])
                        name = str(obj.get("name", "")).strip()
                        pers = str(obj.get("personality", "BALANCED")).strip().upper()
                        cur = str(obj.get("budget_currency", "CAD")).strip().upper()
                        valid_pers = {p.value for p in AgentPersonality}
                        if name and name not in existing_names and pers in valid_pers and cur in {"CAD", "USD"}:
                            candidate = {
                                "preset_id": f"cio_{utc_now().strftime('%Y%m%d%H%M%S')}_{len(existing_presets)}",
                                "name": name,
                                "tagline": str(obj.get("tagline", "")) or f"CIO AI({chief.ai_model}) 발굴 {phase} 맞춤 전략",
                                "personality": pers,
                                "budget_currency": cur,
                                "allocated_budget": max(500.0, min(10000.0, float(obj.get("allocated_budget", 2000.0)))),
                                "max_drawdown_pct": max(4.0, min(25.0, float(obj.get("max_drawdown_pct", 10.0)))),
                                "max_single_trade_pct": 35.0,
                                "min_recommendation_score": 60.0,
                                "allowed_asset_types": ["ETF", "STOCK"],
                                "allowed_currencies": [cur] if cur == "CAD" else ["USD", "CAD"],
                                "custom_instructions": str(obj.get("custom_instructions", "")) or f"{phase} 국면 최적화 운용",
                                "discovered_by_chief": True,
                                "discovery_rationale": str(obj.get("discovery_rationale", "")) or f"CIO AI({chief.ai_model})가 {phase} 장세 분석 후 발굴",
                                "discovered_at": utc_now().isoformat(),
                            }
                    except Exception:
                        candidate = None

        # 2. Deterministic archetype fallback matching current market cycle phase
        if candidate is None:
            ranked = sorted(
                _DISCOVERY_ARCHETYPES,
                key=lambda a: (0 if phase in a.get("regimes", []) else 1),
            )
            chosen = next((a for a in ranked if a["name"] not in existing_names), None)
            if chosen is not None:
                candidate = {
                    "preset_id": f"cio_{chosen['base_id']}",
                    "name": chosen["name"],
                    "tagline": chosen["tagline"],
                    "personality": chosen["personality"],
                    "budget_currency": chosen["budget_currency"],
                    "allocated_budget": chosen["allocated_budget"],
                    "max_drawdown_pct": chosen["max_drawdown_pct"],
                    "max_single_trade_pct": chosen["max_single_trade_pct"],
                    "min_recommendation_score": chosen["min_recommendation_score"],
                    "allowed_asset_types": list(chosen["allowed_asset_types"]),
                    "allowed_currencies": list(chosen["allowed_currencies"]),
                    "custom_instructions": chosen["custom_instructions"],
                    "discovered_by_chief": True,
                    "discovery_rationale": f"정기 평가 시 시장 국면({phase}) 대응을 위해 CIO가 자동 발굴",
                    "discovered_at": utc_now().isoformat(),
                }

        if candidate is None:
            return None

        discovered = self._list_discovered_presets()
        discovered.insert(0, candidate)
        self._save_discovered_presets(discovered)

        evt = ChiefSupervisionEvent(
            agent_id=candidate["preset_id"],
            agent_name=candidate["name"],
            event_type="DISCOVERED_NEW_PRESET",
            reason=f"{candidate['discovery_rationale']} ({candidate['tagline']})",
        )
        self.repo.save_supervision_event(evt)
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="CHIEF_DISCOVERED_PRESET",
                symbol=candidate["personality"],
                summary=f"대장 CIO 신규 추천 프리셋 발굴: '{candidate['name']}' — {candidate['discovery_rationale']}",
            )
        )
        return candidate

    def discover_new_team_preset(
        self,
        chief: ChiefAgentConfig,
        overview: MarketOverview,
    ) -> dict[str, Any] | None:
        """Discover and add a new regime/performance-tailored multi-manager team preset."""
        if len(self._list_discovered_team_presets()) >= _MAX_DISCOVERED_TEAM_PRESETS:
            return None
        existing_teams = self._all_team_presets()
        existing_names = {str(t["name"]) for t in existing_teams}
        phase = overview.cycle_signal.phase.value
        all_pm_presets = self._all_presets()
        valid_pm_ids = {str(p["preset_id"]) for p in all_pm_presets}
        candidate: dict[str, Any] | None = None

        if chief.ai_provider != "deterministic" and chief.ai_model:
            pm_opts = ", ".join(f"{p['preset_id']}({p['name']})" for p in all_pm_presets[:10])
            top_syms = ", ".join(r.symbol for r in self.orchestrator.repo.list_recommendations()[:5])
            prompt = (
                f"너는 자산운용사 총괄 CIO({chief.name})다. 현재 시장 국면은 {phase}(위험 {overview.cycle_signal.crash_risk_score:.0f})이고 "
                f"상위 추천 종목은 [{top_syms}]이다. 선택 가능 매니저 preset_id: [{pm_opts}]. "
                f"기존 팀({', '.join(list(existing_names)[:8])})과 겹치지 않는 새 TFSA 멀티매니저 팀 1개를 JSON으로만 제안하라: "
                '{"name":"팀 이름","subtitle":"한줄 요약","risk_profile":"LOW|LOW_MED|MEDIUM|HIGH","description":"설명",'
                '"members":[{"preset_id":"...","weight":0.4},{"preset_id":"...","weight":0.35},{"preset_id":"...","weight":0.25}],'
                '"discovery_rationale":"발굴 사유"}'
            )
            raw = self.model_registry.generate_text(chief.ai_provider, chief.ai_model, prompt, max_tokens=1200)
            if raw:
                start, end = raw.find("{"), raw.rfind("}")
                if start != -1 and end > start:
                    try:
                        obj = json.loads(raw[start : end + 1])
                        name = str(obj.get("name", "")).strip()
                        rprof = str(obj.get("risk_profile", "MEDIUM")).strip().upper()
                        raw_members = [
                            m
                            for m in (obj.get("members") or [])
                            if isinstance(m, dict) and str(m.get("preset_id", "")) in valid_pm_ids
                        ]
                        if (
                            name
                            and name not in existing_names
                            and rprof in {"LOW", "LOW_MED", "MEDIUM", "HIGH"}
                            and len(raw_members) >= 2
                        ):
                            w_sum = sum(max(0.05, float(m.get("weight", 0.33))) for m in raw_members) or 1.0
                            norm_members = [
                                {
                                    "preset_id": str(m["preset_id"]),
                                    "weight": round(max(0.05, float(m.get("weight", 0.33))) / w_sum, 3),
                                }
                                for m in raw_members[:4]
                            ]
                            base_arch = next(
                                (a for a in _TEAM_DISCOVERY_ARCHETYPES if a["risk_profile"] == rprof),
                                _TEAM_DISCOVERY_ARCHETYPES[1],
                            )
                            candidate = {
                                "team_id": f"cio_team_{utc_now().strftime('%Y%m%d%H%M%S')}_{len(existing_teams)}",
                                "name": name,
                                "subtitle": str(obj.get("subtitle", "")) or f"CIO AI({chief.ai_model}) {phase} 맞춤 팀",
                                "risk_profile": rprof,
                                "description": str(obj.get("description", "")) or f"{phase} 장세 대응 자동 편성 팀",
                                "members": norm_members,
                                "chief_overrides": dict(base_arch["chief_overrides"]),
                                "desk_overrides": dict(base_arch["desk_overrides"]),
                                "discovered_by_chief": True,
                                "discovery_rationale": str(obj.get("discovery_rationale", "")) or f"CIO AI({chief.ai_model}) {phase} 장세 팀 발굴",
                                "discovered_at": utc_now().isoformat(),
                            }
                    except Exception:
                        candidate = None

        if candidate is None:
            ranked = sorted(
                _TEAM_DISCOVERY_ARCHETYPES,
                key=lambda a: (0 if phase in a.get("regimes", []) else 1),
            )
            chosen = next((a for a in ranked if a["name"] not in existing_names), None)
            if chosen is not None:
                candidate = {
                    "team_id": f"cio_team_{chosen['base_id']}",
                    "name": chosen["name"],
                    "subtitle": chosen["subtitle"],
                    "risk_profile": chosen["risk_profile"],
                    "description": chosen["description"],
                    "members": list(chosen["members"]),
                    "chief_overrides": dict(chosen["chief_overrides"]),
                    "desk_overrides": dict(chosen["desk_overrides"]),
                    "discovered_by_chief": True,
                    "discovery_rationale": f"정기 평가 시 시장 국면({phase}) 대응을 위해 CIO가 신규 팀 프리셋 자동 발굴",
                    "discovered_at": utc_now().isoformat(),
                }

        if candidate is None:
            return None

        discovered = self._list_discovered_team_presets()
        discovered.insert(0, candidate)
        self._save_discovered_team_presets(discovered)

        evt = ChiefSupervisionEvent(
            agent_id=candidate["team_id"],
            agent_name=candidate["name"],
            event_type="DISCOVERED_NEW_TEAM_PRESET",
            reason=f"{candidate['discovery_rationale']} ({candidate['subtitle']})",
        )
        self.repo.save_supervision_event(evt)
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="CHIEF_DISCOVERED_TEAM_PRESET",
                symbol=candidate["risk_profile"],
                summary=f"대장 CIO 신규 팀 프리셋 발굴: '{candidate['name']}' — {candidate['discovery_rationale']}",
            )
        )
        return candidate

    def run_talent_review(self, force: bool = False) -> dict[str, Any]:
        """Chief CIO evaluates PM performance, fires losers, auto-hires replacements, and discovers PM & Team presets."""
        chief = self.repo.get_chief_config()
        ps = self.repo.get_portfolio_settings()
        now = utc_now()

        if not force:
            if not chief.talent_review_enabled or ps.emergency_stop:
                return {"ran": False, "reason": "talent_review_disabled_or_emergency"}
            if chief.last_talent_review_at is not None:
                elapsed = now.replace(tzinfo=None) - chief.last_talent_review_at.replace(tzinfo=None)
                if elapsed < timedelta(hours=chief.talent_review_interval_hours):
                    return {"ran": False, "reason": "interval_not_elapsed"}

        overview, _ = self.orchestrator.ensure_seeded_intelligence()
        mp = self.orchestrator.market_provider
        if not force and getattr(getattr(mp, "settings", None), "live_market_data", False) and getattr(mp, "last_data_source", "") == "BASELINE_FALLBACK":
            return {"ran": False, "reason": "stale_market_data", "fired_count": 0, "hired_count": 0}
        usd_cad = overview.usd_cad_rate
        agents = self.repo.list_agents()
        for ag in agents:
            self.mark_to_market(ag, usd_cad)
            self.repo.save_agent(ag)

        now_naive = now.replace(tzinfo=None)
        active_or_suspended = [a for a in agents if a.status in {AgentStatus.ACTIVE, AgentStatus.SUSPENDED_BY_CHIEF}]
        active_count = sum(1 for a in agents if a.status == AgentStatus.ACTIVE)

        fire_candidates: list[FundManagerAgent] = []
        for ag in active_or_suspended:
            age_days = max(0, (now_naive - ag.created_at.replace(tzinfo=None)).days)
            if age_days < chief.fire_min_age_days:
                continue
            poor_return = ag.return_pct <= chief.fire_return_threshold_pct
            suspended_loser = ag.status == AgentStatus.SUSPENDED_BY_CHIEF and ag.return_pct < 0.0
            if poor_return or suspended_loser:
                fire_candidates.append(ag)

        fire_candidates.sort(key=lambda a: a.return_pct)
        fired_agents: list[dict[str, Any]] = []
        fired_slots: list[dict[str, Any]] = []
        for ag in fire_candidates:
            if ag.status == AgentStatus.ACTIVE and active_count <= chief.min_active_agents:
                continue
            fired_slots.append(
                {
                    "allocated_budget": max(100.0, float(ag.total_value or ag.allocated_budget)),
                    "cash_balance": float(ag.cash_balance),
                    "positions": [p.model_copy(deep=True) for p in ag.positions if p.quantity > 0],
                    "budget_currency": ag.budget_currency,
                    "team_id": ag.team_id,
                    "team_name": ag.team_name,
                    "ai_provider": ag.ai_provider,
                    "ai_model": ag.ai_model,
                    "replaced_name": ag.name,
                    "allowed_currencies": list(ag.allowed_currencies),
                    "allowed_asset_types": list(ag.allowed_asset_types),
                }
            )
            self.repo.delete_agent(ag.agent_id)
            if ag.status == AgentStatus.ACTIVE:
                active_count -= 1
            reason = (
                f"수익률 {ag.return_pct:+.2f}% (해고 기준 {chief.fire_return_threshold_pct:+.1f}%, "
                f"낙폭 {ag.drawdown_pct:.1f}%) 부진으로 정기 평가 해고"
            )
            self.repo.save_supervision_event(
                ChiefSupervisionEvent(
                    agent_id=ag.agent_id,
                    agent_name=ag.name,
                    event_type="FIRED_UNDERPERFORMER",
                    reason=reason,
                )
            )
            self.repo.append_audit_log(
                AuditLogEntry(
                    event_type="CHIEF_FIRED_AGENT",
                    summary=f"대장 CIO 인사평가 해고: {ag.name} — {reason}",
                )
            )
            fired_agents.append({"agent_id": ag.agent_id, "name": ag.name, "return_pct": ag.return_pct})

        discovered_preset = self.discover_new_preset(chief, overview) if chief.auto_discover_presets else None
        discovered_team_preset = (
            self.discover_new_team_preset(chief, overview) if chief.auto_discover_team_presets else None
        )

        hired_agents: list[dict[str, Any]] = []
        if fired_slots and chief.auto_hire_replacements:
            existing_names = {a.name for a in self.repo.list_agents()}
            all_candidates = ([discovered_preset] if discovered_preset else []) + self._all_presets()
            for slot in fired_slots:
                chosen = self.select_compatible_replacement_preset(
                    candidates=all_candidates,
                    used_names=existing_names,
                    fired_name=str(slot.get("replaced_name") or ""),
                    held_positions=slot.get("positions") or [],
                    fired_allowed_currencies=slot.get("allowed_currencies") or [],
                    fired_allowed_asset_types=slot.get("allowed_asset_types") or [],
                )
                if chosen is None:
                    continue
                new_ag = self._build_agent_from_preset(chosen)
                budget = round(float(slot["allocated_budget"]), 2)
                new_ag.budget_currency = slot["budget_currency"]
                new_ag.team_id = str(slot["team_id"] or "")
                new_ag.team_name = str(slot["team_name"] or "")
                if slot["ai_provider"] and slot["ai_provider"] != "deterministic":
                    new_ag.ai_provider = str(slot["ai_provider"])
                    new_ag.ai_model = str(slot["ai_model"] or new_ag.ai_model)

                kept_positions: list[AgentPosition] = []
                handed_over_symbols: list[str] = []
                liquidated_symbols: list[str] = []
                cash_from_liq = 0.0
                for pos in slot.get("positions") or []:
                    q = self.orchestrator.market_provider.get_quote(pos.symbol)
                    px = float(q.price if q else (pos.market_price or pos.avg_cost))
                    liq_reason = self._smart_handover_liquidation_reason(pos, px, new_ag)
                    if liq_reason:
                        pos_val_budget = self._quote_price_in_currency(
                            pos.quantity * px, pos.currency, new_ag.budget_currency, usd_cad
                        )
                        cash_from_liq += pos_val_budget
                        liquidated_symbols.append(pos.symbol)
                    else:
                        kept_pos = pos.model_copy(deep=True)
                        kept_pos.market_price = px
                        kept_pos.market_value = round(kept_pos.quantity * px, 2)
                        kept_positions.append(kept_pos)
                        handed_over_symbols.append(pos.symbol)

                new_ag.positions = kept_positions
                new_ag.cash_balance = round(max(0.0, float(slot["cash_balance"]) + cash_from_liq), 2)
                if kept_positions or cash_from_liq > 0:
                    self.mark_to_market(new_ag, usd_cad)
                    transfer_budget = round(max(100.0, float(new_ag.total_value or budget)), 2)
                else:
                    new_ag.cash_balance = budget
                    new_ag.total_value = budget
                    transfer_budget = budget
                new_ag.allocated_budget = transfer_budget
                new_ag.peak_value = transfer_budget
                new_ag.return_pct = 0.0
                new_ag.drawdown_pct = 0.0

                saved = self.repo.save_agent(new_ag)
                existing_names.add(saved.name)
                handover_note = (
                    f", 현물 인계: {', '.join(handed_over_symbols)}" if handed_over_symbols else ""
                ) + (
                    f", 선별 정리: {', '.join(liquidated_symbols)}" if liquidated_symbols else ""
                )
                hire_reason = (
                    f"부진 해고된 '{slot['replaced_name']}' 빈자리에 신규/적합 프리셋 '{saved.name}' 자동 채용 "
                    f"(이월 평가금 ${transfer_budget:,.2f} {saved.budget_currency.value}{handover_note})"
                )
                self.repo.save_supervision_event(
                    ChiefSupervisionEvent(
                        agent_id=saved.agent_id,
                        agent_name=saved.name,
                        event_type="AUTO_HIRED_REPLACEMENT",
                        reason=hire_reason,
                    )
                )
                self.repo.append_audit_log(
                    AuditLogEntry(
                        event_type="CHIEF_AUTO_HIRED_AGENT",
                        summary=f"대장 CIO 후임 자동 채용: {hire_reason}",
                    )
                )
                hired_agents.append(
                    {
                        "agent_id": saved.agent_id,
                        "name": saved.name,
                        "preset_id": chosen["preset_id"],
                        "handed_over_symbols": handed_over_symbols,
                        "liquidated_symbols": liquidated_symbols,
                    }
                )

        chief.last_talent_review_at = now
        self.repo.save_chief_config(chief)
        return {
            "ran": True,
            "evaluated_count": len(agents),
            "fired_count": len(fired_agents),
            "fired_agents": fired_agents,
            "hired_count": len(hired_agents),
            "hired_agents": hired_agents,
            "discovered_preset": discovered_preset,
            "discovered_team_preset": discovered_team_preset,
            "reviewed_at": now.isoformat(),
        }

    def list_team_presets(self) -> list[dict[str, Any]]:
        """Return curated & Chief-discovered multi-manager team presets enriched with member metadata."""
        preset_map = {str(p["preset_id"]): p for p in self._all_presets()}
        existing_names = {a.name for a in self.repo.list_agents()}
        active_teams = self.repo.list_teams()
        teams: list[dict[str, Any]] = []
        for team in self._all_team_presets():
            members_info: list[dict[str, Any]] = []
            member_names: set[str] = set()
            for m in team["members"]:
                p = preset_map.get(m["preset_id"])
                if not p:
                    continue
                member_names.add(str(p["name"]))
                members_info.append(
                    {
                        "preset_id": m["preset_id"],
                        "name": p["name"],
                        "personality": p["personality"],
                        "budget_currency": p["budget_currency"],
                        "weight_pct": round(float(m["weight"]) * 100.0, 1),
                    }
                )
            active_count = sum(1 for t in active_teams if t.preset_id == team["team_id"])
            teams.append(
                {
                    "team_id": team["team_id"],
                    "name": team["name"],
                    "subtitle": team["subtitle"],
                    "risk_profile": team["risk_profile"],
                    "description": team["description"],
                    "members": members_info,
                    "chief_overrides": dict(team["chief_overrides"]),
                    "desk_overrides": dict(team["desk_overrides"]),
                    "active_instance_count": active_count,
                    "is_active_team": active_count > 0 or (bool(member_names) and member_names == existing_names),
                    "discovered_by_chief": bool(team.get("discovered_by_chief", False)),
                    "discovery_rationale": str(team.get("discovery_rationale", "")),
                }
            )
        return teams

    def list_active_teams(self, usd_cad_rate: float | None = None) -> list[dict[str, Any]]:
        """Return all active concurrent teams with aggregated live equity and risk metrics."""
        usd_cad = usd_cad_rate or self.orchestrator.market_provider.get_usd_cad_rate()
        agents = self.repo.list_agents()
        agents_by_team: dict[str, list[FundManagerAgent]] = {}
        for a in agents:
            if a.team_id:
                agents_by_team.setdefault(a.team_id, []).append(a)

        summaries: list[dict[str, Any]] = []
        for team in self.repo.list_teams():
            members = agents_by_team.get(team.team_instance_id, [])
            alloc_cad = sum(
                self._quote_price_in_currency(a.allocated_budget, a.budget_currency, Currency.CAD, usd_cad)
                for a in members
            )
            equity_cad = sum(
                self._quote_price_in_currency(a.total_value, a.budget_currency, Currency.CAD, usd_cad)
                for a in members
            )
            return_pct = (
                round(((equity_cad - alloc_cad) / alloc_cad) * 100.0, 2)
                if alloc_cad > 0
                else 0.0
            )
            max_dd = round(max((a.drawdown_pct for a in members), default=0.0), 2)
            trades_today = sum(a.trades_today for a in members)
            active_count = sum(1 for a in members if a.status == AgentStatus.ACTIVE)
            summaries.append(
                {
                    **team.model_dump(mode="json"),
                    "live_allocated_cad": round(alloc_cad, 2),
                    "live_equity_cad": round(equity_cad, 2),
                    "return_pct": return_pct,
                    "current_max_drawdown_pct": max_dd,
                    "trades_today": trades_today,
                    "agent_count": len(members),
                    "active_agent_count": active_count,
                    "agent_ids": [a.agent_id for a in members],
                }
            )
        return summaries

    def set_team_status(self, team_instance_id: str, status: AgentStatus) -> dict[str, Any]:
        """Pause or resume an entire concurrent team and all its member agents."""
        team = self.repo.get_team(team_instance_id)
        if team is None:
            raise KeyError(f"Unknown team: {team_instance_id}")
        team.status = status
        self.repo.upsert_team(team)

        updated_agents = 0
        for agent in self.repo.list_agents():
            if agent.team_id != team_instance_id:
                continue
            agent.status = status
            if status == AgentStatus.ACTIVE:
                agent.suspended_reason = ""
                agent.consecutive_rejections = 0
                agent.trades_today = 0
                agent.peak_value = max(agent.total_value, agent.allocated_budget)
            else:
                agent.suspended_reason = f"팀 '{team.name}' 일시 중지"
            self.repo.save_agent(agent)
            updated_agents += 1

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type=f"TEAM_STATUS_{status.value}",
                summary=f"팀 '{team.name}' 상태 변경 -> {status.value} (소속 매니저 {updated_agents}명)",
            )
        )
        return {"team": team.model_dump(mode="json"), "updated_agents": updated_agents}

    def delete_team(self, team_instance_id: str) -> bool:
        """Delete a concurrent team and all member agents assigned to it."""
        team = self.repo.get_team(team_instance_id)
        if team is None:
            return False
        removed_agents = 0
        for agent in self.repo.list_agents():
            if agent.team_id == team_instance_id:
                self.repo.delete_agent(agent.agent_id)
                removed_agents += 1
        self.repo.delete_team(team_instance_id)
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="TEAM_DELETED",
                summary=f"팀 '{team.name}' 해산 (소속 매니저 {removed_agents}명 삭제)",
            )
        )
        return True

    def apply_team_preset(
        self,
        team_id: str,
        total_budget_cad: float = 10000.0,
        mode: str = "replace",
        custom_name: str = "",
    ) -> dict[str, Any]:
        """Apply a curated or Chief-discovered team preset either replacing the desk or adding a concurrent team."""
        team = next((t for t in self._all_team_presets() if t["team_id"] == team_id), None)
        if team is None:
            raise KeyError(f"Unknown team preset: {team_id}")

        op_mode = "add" if str(mode).strip().lower() == "add" else "replace"
        budget_cad = max(500.0, float(total_budget_cad or 10000.0))
        preset_map = {str(p["preset_id"]): p for p in self._all_presets()}
        existing_agents = self.repo.list_agents()
        preserved_sub_ai: tuple[str, str] = ("gemini", "gemini-4-hydrogen:high")
        for existing in existing_agents:
            if (
                existing.ai_provider
                and existing.ai_provider != "deterministic"
                and (existing.ai_provider, existing.ai_model) != ("gemini", "gemini-4-hydrogen:high")
            ):
                preserved_sub_ai = (existing.ai_provider, existing.ai_model)
                break

        if op_mode == "replace":
            for existing in existing_agents:
                self.repo.delete_agent(existing.agent_id)
            self.repo.save_teams([])

        existing_team_names = {t.name for t in self.repo.list_teams()}
        base_name = custom_name.strip() or str(team["name"])
        team_display_name = base_name
        if op_mode == "add" and team_display_name in existing_team_names:
            idx = 2
            while f"{base_name} #{idx}" in existing_team_names:
                idx += 1
            team_display_name = f"{base_name} #{idx}"

        co = team["chief_overrides"]
        do = team["desk_overrides"]
        team_obj = FundManagerTeam(
            preset_id=team["team_id"],
            name=team_display_name,
            risk_profile=team["risk_profile"],
            description=team["description"],
            status=AgentStatus.ACTIVE,
            allocated_budget_cad=budget_cad,
            strictness=co["strictness"],
            max_drawdown_pct=float(co["global_max_drawdown_pct"]),
            ai_min_conviction=float(co["ai_min_conviction"]),
            trailing_stop_pct=float(do["trailing_stop_pct"]),
            max_trades_per_day=int(do["max_firm_trades_per_day"]),
        )
        self.repo.upsert_team(team_obj)

        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        created_agents: list[FundManagerAgent] = []
        for member in team["members"]:
            preset = preset_map.get(member["preset_id"])
            if preset is None:
                continue
            agent = self._build_agent_from_preset(preset)
            agent.team_id = team_obj.team_instance_id
            agent.team_name = team_obj.name
            if op_mode == "add":
                agent.name = f"{preset['name']} [{team_obj.name}]"
            slice_cad = round(budget_cad * float(member["weight"]), 2)
            scaled_budget = (
                round(slice_cad / max(usd_cad, 0.01), 2)
                if agent.budget_currency == Currency.USD
                else slice_cad
            )
            scaled_budget = max(100.0, scaled_budget)
            agent.allocated_budget = scaled_budget
            agent.cash_balance = scaled_budget
            agent.total_value = scaled_budget
            agent.peak_value = scaled_budget
            if preserved_sub_ai[0] != "deterministic":
                agent.ai_provider, agent.ai_model = preserved_sub_ai
            created_agents.append(self.repo.save_agent(agent))

        chief = self.repo.get_chief_config()
        desk = self.repo.get_desk_config()
        if op_mode == "replace":
            chief = chief.model_copy(update=dict(team["chief_overrides"]))
            self.repo.save_chief_config(chief)
            desk = desk.model_copy(update=dict(team["desk_overrides"]))
            self.repo.save_desk_config(desk)

        strict_str = (
            team_obj.strictness.value
            if isinstance(team_obj.strictness, ChiefStrictness)
            else str(team_obj.strictness)
        )
        reason = (
            f"팀 '{team_obj.name}' {'동시 운용 추가' if op_mode == 'add' else '단독 전환'} "
            f"(총 예산 ${budget_cad:,.0f} CAD · 부하 {len(created_agents)}명 · {strict_str} / MDD {team_obj.max_drawdown_pct}%)"
        )
        self.repo.save_supervision_event(
            ChiefSupervisionEvent(
                agent_id=team_obj.team_instance_id,
                agent_name=team_obj.name,
                event_type="TEAM_PRESET_ADDED" if op_mode == "add" else "TEAM_PRESET_APPLIED",
                reason=reason,
                metrics={"total_budget_cad": budget_cad, "agent_count": len(created_agents)},
            )
        )
        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="TEAM_PRESET_ADDED" if op_mode == "add" else "TEAM_PRESET_APPLIED",
                summary=reason,
            )
        )
        return {
            "team": {
                "team_instance_id": team_obj.team_instance_id,
                "team_id": team["team_id"],
                "preset_id": team["team_id"],
                "name": team_obj.name,
                "risk_profile": team_obj.risk_profile,
                "mode": op_mode,
            },
            "total_budget_cad": budget_cad,
            "agents": [a.model_dump(mode="json") for a in created_agents],
            "chief": chief.model_dump(mode="json"),
            "desk": desk.model_dump(mode="json"),
            "active_teams": self.list_active_teams(usd_cad),
        }

    def get_state(self) -> dict[str, Any]:
        """Return full hierarchical Fund Manager Mode snapshot."""
        self.supervise_all_agents()
        usd_cad = self.orchestrator.market_provider.get_usd_cad_rate()
        return {
            "usd_cad_rate": usd_cad,
            "chief": self.repo.get_chief_config().model_dump(mode="json"),
            "desk": self.repo.get_desk_config().model_dump(mode="json"),
            "firm_metrics": self.compute_firm_metrics(usd_cad),
            "overlap_xray": self.compute_overlap_xray(usd_cad),
            "active_teams": self.list_active_teams(usd_cad),
            "agents": [a.model_dump(mode="json") for a in self.repo.list_agents()],
            "consultations": [c.model_dump(mode="json") for c in self.repo.list_consultations(100)],
            "supervision_events": [
                e.model_dump(mode="json") for e in self.repo.list_supervision_events(20)
            ],
            "personalities": PERSONALITY_CATALOG,
            "presets": self.list_presets(),
            "team_presets": self.list_team_presets(),
        }
