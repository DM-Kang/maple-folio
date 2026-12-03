"""TFSA contribution room, FX fee, withholding tax, and order limit guardrails."""

from __future__ import annotations

from shared.schemas import (
    SAFE_CASH_SYMBOLS,
    AssetQuote,
    Currency,
    GuardrailIssue,
    GuardrailResult,
    GuardrailStatus,
    MarketCyclePhase,
    MarketSignalAssessment,
    OrderSide,
    PortfolioSettings,
    TFSAAccountSnapshot,
    us_dividend_withholding_ratio,
    utc_now,
)


class TFSAGuardrailEvaluator:
    """Evaluates proposed Wealthsimple TFSA orders against CRA & account safety rules."""

    def evaluate(
        self,
        quote: AssetQuote,
        side: OrderSide,
        quantity: float,
        estimated_price: float,
        usd_cad_rate: float,
        account: TFSAAccountSnapshot,
        settings: PortfolioSettings,
        requires_new_contribution: bool = False,
        same_day_opposite_trade: bool = False,
        cycle_signal: MarketSignalAssessment | None = None,
    ) -> tuple[GuardrailResult, float, float]:
        """Return (GuardrailResult, estimated_total_cad, estimated_fx_fee_cad)."""
        issues: list[GuardrailIssue] = []

        gross_native = quantity * estimated_price
        gross_cad = gross_native * usd_cad_rate if quote.currency == Currency.USD else gross_native

        fx_fee_cad = 0.0
        if quote.currency == Currency.USD and not settings.ws_has_usd_account:
            fx_fee_cad = round(gross_cad * (settings.ws_fx_fee_pct / 100.0), 2)

        total_cad = round(gross_cad + (fx_fee_cad if side == OrderSide.BUY else 0.0), 2)

        # 0. Global Emergency Kill Switch
        if settings.emergency_stop:
            issues.append(
                GuardrailIssue(
                    code="EMERGENCY_STOP_ACTIVE",
                    severity=GuardrailStatus.BLOCK,
                    message=(
                        "비상 종료(Emergency Kill Switch)가 발동되어 모든 주문이 차단되었습니다. "
                        f"({settings.emergency_stop_reason or '해제 후 다시 시도하세요.'})"
                    ),
                )
            )

        # 1. TFSA eligibility & Wealthsimple tradability
        if not quote.tfsa_eligible:
            issues.append(
                GuardrailIssue(
                    code="TFSA_INELIGIBLE",
                    severity=GuardrailStatus.BLOCK,
                    message=f"{quote.symbol} 종목은 CRA TFSA 적격 자산(지정 거래소 상장)이 아닙니다.",
                )
            )
        if not quote.wealthsimple_tradable:
            issues.append(
                GuardrailIssue(
                    code="WEALTHSIMPLE_UNTRADABLE",
                    severity=GuardrailStatus.BLOCK,
                    message=f"{quote.symbol} 종목은 현재 Wealthsimple에서 직접 거래를 지원하지 않습니다.",
                )
            )

        # 2. Buy-side checks: order cap, cash balance, TFSA contribution room, concentration
        if side == OrderSide.BUY:
            if total_cad > settings.max_single_order_cad:
                issues.append(
                    GuardrailIssue(
                        code="ORDER_CAP_EXCEEDED",
                        severity=GuardrailStatus.BLOCK,
                        message=(
                            f"예상 매수 금액(${total_cad:,.2f} CAD)이 1회 주문 상한"
                            f"(${settings.max_single_order_cad:,.2f} CAD)을 초과합니다."
                        ),
                    )
                )

            if requires_new_contribution and total_cad > settings.tfsa_available_room_cad:
                issues.append(
                    GuardrailIssue(
                        code="TFSA_OVER_CONTRIBUTION",
                        severity=GuardrailStatus.BLOCK,
                        message=(
                            f"신규 입금액(${total_cad:,.2f} CAD)이 잔여 TFSA 한도"
                            f"(${settings.tfsa_available_room_cad:,.2f} CAD)를 초과해 CRA 월 1% 페널티 위험이 있습니다."
                        ),
                    )
                )
            elif settings.tfsa_available_room_cad <= 0.0 and requires_new_contribution:
                issues.append(
                    GuardrailIssue(
                        code="TFSA_NO_ROOM",
                        severity=GuardrailStatus.BLOCK,
                        message="잔여 TFSA 기여 한도가 0 CAD이므로 신규 입금 매수를 차단합니다.",
                    )
                )

            if settings.require_cash_check and not requires_new_contribution:
                if quote.currency == Currency.USD and settings.ws_has_usd_account:
                    if gross_native > account.cash_usd:
                        issues.append(
                            GuardrailIssue(
                                code="INSUFFICIENT_USD_CASH",
                                severity=GuardrailStatus.BLOCK,
                                message=(
                                    f"USD 현금 잔고(${account.cash_usd:,.2f} USD)가 필요 금액"
                                    f"(${gross_native:,.2f} USD)보다 부족합니다."
                                ),
                            )
                        )
                else:
                    if total_cad > account.cash_cad:
                        issues.append(
                            GuardrailIssue(
                                code="INSUFFICIENT_CAD_CASH",
                                severity=GuardrailStatus.BLOCK,
                                message=(
                                    f"CAD 현금 잔고(${account.cash_cad:,.2f} CAD)가 예상 매수 금액"
                                    f"(${total_cad:,.2f} CAD)보다 부족합니다."
                                ),
                            )
                        )

            # Position concentration check
            existing_val = sum(
                p.market_value_cad for p in account.positions if p.symbol == quote.symbol
            )
            equity = max(account.total_equity_cad, total_cad, 1.0)
            post_weight = ((existing_val + gross_cad) / equity) * 100.0
            if post_weight > settings.max_single_position_pct:
                issues.append(
                    GuardrailIssue(
                        code="POSITION_CONCENTRATION",
                        severity=GuardrailStatus.WARN,
                        message=(
                            f"매수 후 {quote.symbol} 비중이 {post_weight:.1f}%로 권장 상한"
                            f"({settings.max_single_position_pct:.1f}%)을 초과합니다."
                        ),
                    )
                )

        # 3. Sell-side checks: position quantity available
        if side == OrderSide.SELL:
            held_qty = sum(p.quantity for p in account.positions if p.symbol == quote.symbol)
            if quantity > held_qty:
                issues.append(
                    GuardrailIssue(
                        code="INSUFFICIENT_POSITION",
                        severity=GuardrailStatus.BLOCK,
                        message=(
                            f"보유 수량({held_qty:g}주)보다 많은 매도 수량({quantity:g}주)은 허용되지 않습니다."
                        ),
                    )
                )

        # 4. Wealthsimple FX fee & US dividend withholding warnings
        if quote.currency == Currency.USD and not settings.ws_has_usd_account:
            issues.append(
                GuardrailIssue(
                    code="WS_FX_FEE_WARNING",
                    severity=GuardrailStatus.WARN,
                    message=(
                        f"USD 종목 거래 시 Wealthsimple 환전 수수료 {settings.ws_fx_fee_pct:.1f}%"
                        f"(약 ${fx_fee_cad:,.2f} CAD)가 발생합니다."
                    ),
                )
            )
        us_wh_ratio = us_dividend_withholding_ratio(quote.symbol, quote.currency)
        if us_wh_ratio > 0.0 and quote.dividend_yield_pct > 0.0 and side == OrderSide.BUY:
            if quote.currency == Currency.USD:
                wh_msg = "TFSA 내 미국 상장 종목 배당금에는 미국 원천징수세 15%가 부과되며 환급되지 않습니다."
            else:
                wh_msg = (
                    f"{quote.symbol}은(는) CAD 상장 미국 편입 ETF(미국 비중 약 {int(us_wh_ratio * 100)}%)로 "
                    "TFSA 내 미국 배당분에 대해 펀드 레벨에서 15% 원천징수세가 적용됩니다."
                )
            issues.append(
                GuardrailIssue(
                    code="US_WITHHOLDING_TAX_15",
                    severity=GuardrailStatus.WARN,
                    message=wh_msg,
                )
            )

        # 5. CRA frequent-trading & day-trading (business income reclassification) checks
        if settings.cra_safe_tfsa_mode and same_day_opposite_trade:
            issues.append(
                GuardrailIssue(
                    code="CRA_SAME_DAY_ROUNDTRIP",
                    severity=GuardrailStatus.BLOCK,
                    message=(
                        f"{quote.symbol} 종목은 금일 이미 반대 방향 매매가 체결되어 "
                        "CRA TFSA 데이트레이딩(당일 왕복 매매) 방지를 위해 차단되었습니다."
                    ),
                )
            )

        warn_threshold = max(1, int(settings.max_30d_trades * 0.75))
        if account.recent_30d_trades >= settings.max_30d_trades:
            severity = GuardrailStatus.BLOCK if settings.cra_safe_tfsa_mode else GuardrailStatus.WARN
            issues.append(
                GuardrailIssue(
                    code="CRA_FREQUENT_TRADING",
                    severity=severity,
                    message=(
                        f"최근 30일 거래 횟수({account.recent_30d_trades}회)가 CRA TFSA 안전 상한"
                        f"({settings.max_30d_trades}회)에 도달했습니다. "
                        "데이트레이딩 및 사업소득(Business Income) 과세 오인을 방지하기 위해 거래를 제한합니다."
                    ),
                )
            )
        elif account.recent_30d_trades >= warn_threshold:
            issues.append(
                GuardrailIssue(
                    code="CRA_FREQUENT_TRADING",
                    severity=GuardrailStatus.WARN,
                    message=(
                        f"최근 30일 거래 횟수가 {account.recent_30d_trades}/{settings.max_30d_trades}회로 "
                        "CRA TFSA 안전 상한에 근접했습니다. 단기 빈번 매매 자제를 권장합니다."
                    ),
                )
            )

        # 6. 5-stage Market Cycle Crash Freeze & FOMO Overheat Guard
        if (
            cycle_signal is not None
            and settings.crash_buy_freeze_enabled
            and side == OrderSide.BUY
            and quote.symbol not in SAFE_CASH_SYMBOLS
        ):
            if cycle_signal.phase == MarketCyclePhase.CRASH:
                issues.append(
                    GuardrailIssue(
                        code="MARKET_CRASH_BUY_FREEZE",
                        severity=GuardrailStatus.BLOCK,
                        message=(
                            f"시장 폭락 경보(CRASH, 위험도 {cycle_signal.crash_risk_score:.0f}점)로 인해 "
                            f"회복 시점까지 {quote.symbol} 신규 매수가 동결되었습니다. (CASH.TO·CBIL.TO 등 안전자산 대피만 허용)"
                        ),
                    )
                )
            elif cycle_signal.phase == MarketCyclePhase.DEFENSIVE:
                issues.append(
                    GuardrailIssue(
                        code="MARKET_DEFENSIVE_CAUTION",
                        severity=GuardrailStatus.WARN,
                        message=(
                            f"시장 하락 경계(DEFENSIVE, 위험도 {cycle_signal.crash_risk_score:.0f}점) 상태입니다. "
                            "안정화 전까지 신규 매수를 자제하고 분할·현금 비중 확보를 권장합니다."
                        ),
                    )
                )
            elif cycle_signal.phase == MarketCyclePhase.OVERHEAT:
                issues.append(
                    GuardrailIssue(
                        code="MARKET_OVERHEAT_FOMO_WARN",
                        severity=GuardrailStatus.WARN,
                        message=(
                            f"시장 단기 과열(OVERHEAT, 과열도 {cycle_signal.overheat_score:.0f}점) 구간입니다. "
                            "추격 매수(FOMO) 비중을 줄이고 분할 접근하세요."
                        ),
                    )
                )

        if any(i.severity == GuardrailStatus.BLOCK for i in issues):
            final_status = GuardrailStatus.BLOCK
        elif any(i.severity == GuardrailStatus.WARN for i in issues):
            final_status = GuardrailStatus.WARN
        else:
            final_status = GuardrailStatus.PASS

        return GuardrailResult(status=final_status, issues=issues, checked_at=utc_now()), total_cad, fx_fee_cad
