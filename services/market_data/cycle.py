"""5-stage market cycle analyzer detecting crash risk, early breakouts, and FOMO overheating."""

from __future__ import annotations

from shared.schemas import (
    SAFE_CASH_SYMBOLS,
    AssetQuote,
    MarketCyclePhase,
    MarketIndex,
    MarketSignalAssessment,
    NewsItem,
    SectorTrend,
    Sentiment,
)


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def evaluate_market_cycle(
    indices: list[MarketIndex],
    sector_trends: list[SectorTrend],
    news: list[NewsItem],
    quotes: list[AssetQuote] | None = None,
) -> MarketSignalAssessment:
    """Compute crash_risk_score, surge_score, overheat_score and map to 5 cycle phases."""
    signals: list[str] = []

    vix_item = next((i for i in indices if i.symbol == "^VIX"), None)
    vix_val = vix_item.value if vix_item else 15.0
    vix_chg = vix_item.change_pct if vix_item else 0.0

    eq_indices = [i for i in indices if i.symbol != "^VIX" and "CAD" not in i.symbol.upper()]
    avg_eq_chg = (
        sum(i.change_pct for i in eq_indices) / len(eq_indices)
        if eq_indices
        else 0.0
    )

    non_cash_sectors = [s for s in sector_trends if "cash" not in s.sector.lower()]
    if non_cash_sectors:
        neg_sector_ratio = sum(1 for s in non_cash_sectors if s.change_pct < 0) / len(non_cash_sectors)
        pos_sector_ratio = sum(1 for s in non_cash_sectors if s.change_pct > 0.15) / len(non_cash_sectors)
    else:
        neg_sector_ratio = 0.0
        pos_sector_ratio = 0.0

    bear_count = sum(1 for n in news if n.sentiment == Sentiment.BEARISH)
    bull_count = sum(1 for n in news if n.sentiment == Sentiment.BULLISH)
    bear_ratio = (bear_count / len(news)) if news else 0.0
    bull_ratio = (bull_count / len(news)) if news else 0.0

    risky_quotes = [q for q in (quotes or []) if q.symbol not in SAFE_CASH_SYMBOLS]
    avg_drawdown_from_high = 0.0
    near_high_ratio = 0.0
    hot_3m_ratio = 0.0
    trend_3m_ret = 0.0
    trend_dd_from_high = 0.0
    if risky_quotes:
        drawdowns = [
            max(0.0, (q.week52_high - q.price) / max(q.week52_high, 0.01) * 100.0)
            for q in risky_quotes
        ]
        avg_drawdown_from_high = sum(drawdowns) / len(drawdowns)
        broad_refs = [
            q
            for q in risky_quotes
            if q.symbol in {"XEQT.TO", "VEQT.TO", "VFV.TO", "VOO", "VTI", "SPY", "QQQM", "XIC.TO", "XIU.TO"}
        ]
        trend_quotes = broad_refs or risky_quotes
        trend_3m_ret = sum(q.change_pct_3m for q in trend_quotes) / len(trend_quotes)
        trend_dd_from_high = (
            sum(max(0.0, (q.week52_high - q.price) / max(q.week52_high, 0.01) * 100.0) for q in trend_quotes)
            / len(trend_quotes)
        )
        near_high_ratio = sum(
            1
            for q in risky_quotes
            if ((q.price - q.week52_low) / max(q.week52_high - q.week52_low, 0.01)) >= 0.93
        ) / len(risky_quotes)
        hot_3m_ratio = sum(1 for q in risky_quotes if q.change_pct_3m >= 18.0) / len(risky_quotes)

    # 1. Crash Risk Score (0..100)
    crash_score = 0.0
    if vix_val >= 35.0:
        crash_score += 45.0
        signals.append(f"VIX 공포지수 극단치 ({vix_val:.1f} ≥ 35)")
    elif vix_val >= 28.0:
        crash_score += 35.0
        signals.append(f"VIX 급등 경계 ({vix_val:.1f} ≥ 28)")
    elif vix_val >= 22.0:
        crash_score += 20.0
        signals.append(f"VIX 변동성 확대 ({vix_val:.1f})")
    elif vix_val >= 18.0:
        crash_score += 8.0

    if vix_chg >= 15.0:
        crash_score += 18.0
        signals.append(f"VIX 당일 급등 (+{vix_chg:.1f}%)")
    elif vix_chg >= 8.0:
        crash_score += 10.0

    if avg_eq_chg <= -2.5:
        crash_score += 25.0
        signals.append(f"주요 지수 급락 (평균 {avg_eq_chg:.2f}%)")
    elif avg_eq_chg <= -1.5:
        crash_score += 15.0
        signals.append(f"주요 지수 약세 (평균 {avg_eq_chg:.2f}%)")
    elif avg_eq_chg <= -0.7:
        crash_score += 7.0

    if neg_sector_ratio >= 0.8:
        crash_score += 12.0
        signals.append("전 업종 동반 하락세")
    elif neg_sector_ratio >= 0.6:
        crash_score += 6.0

    if bear_ratio >= 0.6:
        crash_score += 15.0
        signals.append(f"악재 뉴스 편중 ({int(bear_ratio * 100)}%)")
    elif bear_ratio >= 0.4:
        crash_score += 8.0

    if avg_drawdown_from_high >= 15.0:
        crash_score += 15.0
        signals.append(f"52주 고점 대비 평균 낙폭 -{avg_drawdown_from_high:.1f}%")
    elif avg_drawdown_from_high >= 8.0:
        crash_score += 8.0

    # 2. Early Breakout / Surge Score (0..100)
    surge_score = 0.0
    if vix_val < 18.0:
        surge_score += 25.0
    elif vix_val < 22.0:
        surge_score += 12.0
    if vix_chg <= -2.0:
        surge_score += 10.0
        signals.append(f"VIX 안정·하락 ({vix_val:.1f}, {vix_chg:+.1f}%)")

    if avg_eq_chg >= 1.2:
        surge_score += 25.0
        signals.append(f"지수 강한 상승 돌파 (평균 {avg_eq_chg:+.2f}%)")
    elif avg_eq_chg >= 0.5:
        surge_score += 15.0
        signals.append(f"지수 상승 탄력 양호 (평균 {avg_eq_chg:+.2f}%)")
    elif avg_eq_chg > 0.0:
        surge_score += 8.0

    if pos_sector_ratio >= 0.75:
        surge_score += 20.0
        signals.append("다수 섹터 동반 강세")
    elif pos_sector_ratio >= 0.50:
        surge_score += 10.0

    if bull_ratio >= 0.50:
        surge_score += 20.0
    elif bull_ratio >= 0.30:
        surge_score += 10.0

    # Guard against Dead Cat Bounce: cap BREAKOUT surge_score when broad market medium-term trend is weak
    if risky_quotes and (trend_3m_ret <= -8.0 or trend_dd_from_high >= 12.0):
        surge_score = min(surge_score, 55.0)
        signals.append(
            f"중기 추세 약세(시장 3M 평균 {trend_3m_ret:+.1f}%, 고점 대비 -{trend_dd_from_high:.1f}%)로 단기 반등 돌파 제한"
        )

    # 3. Overheat / FOMO Score (0..100)
    overheat_score = 0.0
    if avg_eq_chg >= 2.2:
        overheat_score += 25.0
        signals.append(f"단기 지수 과열 급등 (평균 {avg_eq_chg:+.2f}%)")
    elif avg_eq_chg >= 1.5:
        overheat_score += 15.0

    overheat_score += near_high_ratio * 25.0 + hot_3m_ratio * 25.0
    if near_high_ratio >= 0.6 or hot_3m_ratio >= 0.5:
        signals.append("종목 다수 52주 신고가·3개월 급등권 진입")

    if bull_ratio >= 0.75 and bear_count == 0 and news:
        overheat_score += 15.0
        signals.append("뉴스 센티멘트 극단적 낙관 편중")
    if vix_val < 13.0:
        overheat_score += 15.0
        signals.append(f"VIX 극저점 안도감 ({vix_val:.1f})")

    crash_risk_score = _clamp_score(crash_score)
    surge_score = _clamp_score(surge_score)
    overheat_score = _clamp_score(overheat_score)

    buy_freeze_active = False
    fomo_brake_active = False
    if crash_risk_score >= 80.0:
        phase = MarketCyclePhase.CRASH
        buy_freeze_active = True
        cash_target = 70.0
        action = "폭락 비상 경보: 위험자산 신규 매수 전면 동결(CASH.TO만 허용) 및 방어적 현금화 권고"
    elif crash_risk_score >= 65.0:
        phase = MarketCyclePhase.DEFENSIVE
        buy_freeze_active = True
        cash_target = 45.0
        action = "하락 경계 모드: 위험자산 신규 매수 자제·CASH.TO 대기 및 고변동 종목 부분 축소"
    elif overheat_score >= 75.0:
        phase = MarketCyclePhase.OVERHEAT
        fomo_brake_active = True
        cash_target = 25.0
        action = "단기 과열(FOMO) 경보: 추격 매수 비중 50% 축소 및 장기 보유분 부분 수익 잠금"
    elif surge_score >= 65.0 and crash_risk_score < 40.0:
        phase = MarketCyclePhase.BREAKOUT
        cash_target = 5.0
        action = "상승 돌파(Breakout): 대기 현금 분할 투입 및 트레일링 스탑으로 추세 수익 유지"
    else:
        phase = MarketCyclePhase.NEUTRAL
        cash_target = 15.0
        action = "중립 균형 국면: TFSA 분산 적립 및 CRA 비데이트레이딩 원칙 준수 운용"

    if not signals:
        signals.append("주요 거시·변동성 지표가 안정적 중립 범위입니다.")

    return MarketSignalAssessment(
        phase=phase,
        crash_risk_score=crash_risk_score,
        surge_score=surge_score,
        overheat_score=overheat_score,
        buy_freeze_active=buy_freeze_active,
        fomo_brake_active=fomo_brake_active,
        recommended_cash_target_pct=cash_target,
        recommended_action=action,
        signals=signals[:6],
    )
