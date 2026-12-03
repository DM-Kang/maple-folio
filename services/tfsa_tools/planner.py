"""Canadian TFSA planner: target rebalancer, dividend/DRIP tracker, contribution ledger, calendar."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any

from services.market_data.provider import CAD_CDR_ALTERNATIVES
from shared.schemas import (
    AssetQuote,
    Currency,
    EconomicEvent,
    OrderSide,
    PortfolioSettings,
    TargetAllocationItem,
    TFSAAccountSnapshot,
    TFSATransaction,
    us_dividend_withholding_ratio,
    utc_now,
)


class TFSAPlannerService:
    """Provides Passiv-style rebalancing, Sharesight-style dividend/TFSA ledger, and calendar."""

    def compute_rebalance_plan(
        self,
        snapshot: TFSAAccountSnapshot,
        targets: list[TargetAllocationItem],
        universe_map: dict[str, AssetQuote],
        extra_cash_cad: float = 0.0,
    ) -> dict[str, Any]:
        """Compute exact BUY/SELL shares needed to reach target portfolio weights."""
        usd_cad = snapshot.usd_cad_rate
        held_map = {p.symbol: p for p in snapshot.positions}
        investable_cad = max(snapshot.total_equity_cad + extra_cash_cad, 0.0)
        total_target_pct = sum(t.target_weight_pct for t in targets)

        actions: list[dict[str, Any]] = []
        target_syms: set[str] = set()
        for t in targets:
            sym = t.symbol.strip().upper()
            target_syms.add(sym)
            q = universe_map.get(sym)
            held = held_map.get(sym)
            price = q.price if q else (held.market_price if held else 0.0)
            currency = q.currency if q else (held.currency if held else Currency.CAD)
            price_cad = price * usd_cad if currency == Currency.USD else price
            current_cad = held.market_value_cad if held else 0.0
            current_pct = round((current_cad / investable_cad) * 100.0, 2) if investable_cad > 0 else 0.0
            target_cad = investable_cad * (t.target_weight_pct / 100.0)
            delta_cad = round(target_cad - current_cad, 2)

            shares = 0.0
            side = "HOLD"
            if price_cad > 0 and abs(delta_cad) >= price_cad:
                if delta_cad > 0:
                    side = OrderSide.BUY.value
                    shares = float(math.floor(delta_cad / price_cad))
                else:
                    side = OrderSide.SELL.value
                    max_sell = held.quantity if held else 0.0
                    shares = min(max_sell, float(math.floor(abs(delta_cad) / price_cad)))

            alt_sym, alt_note = CAD_CDR_ALTERNATIVES.get(sym, ("", ""))
            actions.append(
                {
                    "symbol": sym,
                    "currency": currency.value,
                    "current_pct": current_pct,
                    "target_pct": t.target_weight_pct,
                    "current_cad": round(current_cad, 2),
                    "target_cad": round(target_cad, 2),
                    "delta_cad": delta_cad,
                    "side": side,
                    "shares": shares,
                    "estimated_price": price,
                    "estimated_order_cad": round(shares * price_cad, 2),
                    "cad_alternative": alt_sym,
                    "cad_alternative_note": alt_note,
                }
            )

        # Include held positions missing from targets as 0% target SELL candidates
        for held in snapshot.positions:
            sym = held.symbol.strip().upper()
            if sym in target_syms or held.quantity <= 0:
                continue
            q = universe_map.get(sym)
            price = q.price if q else held.market_price
            currency = q.currency if q else held.currency
            price_cad = price * usd_cad if currency == Currency.USD else price
            current_cad = held.market_value_cad
            current_pct = round((current_cad / investable_cad) * 100.0, 2) if investable_cad > 0 else 0.0
            shares = float(math.floor(held.quantity)) if held.quantity >= 1.0 else round(held.quantity, 4)
            alt_sym, alt_note = CAD_CDR_ALTERNATIVES.get(sym, ("", ""))
            actions.append(
                {
                    "symbol": sym,
                    "currency": currency.value,
                    "current_pct": current_pct,
                    "target_pct": 0.0,
                    "current_cad": round(current_cad, 2),
                    "target_cad": 0.0,
                    "delta_cad": round(-current_cad, 2),
                    "side": OrderSide.SELL.value if shares > 0 else "HOLD",
                    "shares": shares,
                    "estimated_price": price,
                    "estimated_order_cad": round(shares * price_cad, 2),
                    "cad_alternative": alt_sym,
                    "cad_alternative_note": alt_note,
                }
            )

        # Execute SELLs before BUYs so proceeds fund purchases cleanly
        order_rank = {OrderSide.SELL.value: 0, OrderSide.BUY.value: 1, "HOLD": 2}
        actions.sort(key=lambda a: (order_rank.get(str(a["side"]), 2), -abs(float(a["delta_cad"]))))
        sell_proceeds = round(
            sum(float(a["estimated_order_cad"]) for a in actions if a["side"] == OrderSide.SELL.value), 2
        )
        buy_required = round(
            sum(float(a["estimated_order_cad"]) for a in actions if a["side"] == OrderSide.BUY.value), 2
        )
        avail_cash = round(
            max(0.0, snapshot.cash_cad + snapshot.cash_usd * usd_cad + extra_cash_cad + sell_proceeds), 2
        )

        return {
            "investable_total_cad": round(investable_cad, 2),
            "extra_cash_cad": round(extra_cash_cad, 2),
            "total_target_pct": round(total_target_pct, 2),
            "sell_proceeds_cad": sell_proceeds,
            "buy_required_cad": buy_required,
            "cash_shortfall_cad": round(max(0.0, buy_required - avail_cash), 2),
            "actions": actions,
        }

    def compute_dividend_projection(
        self,
        snapshot: TFSAAccountSnapshot,
        universe_map: dict[str, AssetQuote],
    ) -> dict[str, Any]:
        """Project annual/monthly TFSA dividends, US 15% withholding drag, and 5-year DRIP."""
        gross_annual_cad = 0.0
        us_withholding_cad = 0.0
        holdings_div: list[dict[str, Any]] = []

        for pos in snapshot.positions:
            q = universe_map.get(pos.symbol)
            yield_pct = q.dividend_yield_pct if q else 0.0
            gross = pos.market_value_cad * (yield_pct / 100.0)
            wh_ratio = us_dividend_withholding_ratio(pos.symbol, pos.currency)
            withholding = gross * 0.15 * wh_ratio
            net = gross - withholding
            gross_annual_cad += gross
            us_withholding_cad += withholding
            holdings_div.append(
                {
                    "symbol": pos.symbol,
                    "currency": pos.currency.value,
                    "market_value_cad": pos.market_value_cad,
                    "yield_pct": yield_pct,
                    "gross_annual_cad": round(gross, 2),
                    "withholding_tax_cad": round(withholding, 2),
                    "net_annual_cad": round(net, 2),
                    "frequency": "월배당" if pos.symbol in {"XEI.TO", "CASH.TO"} else "분기배당",
                }
            )

        net_annual_cad = round(gross_annual_cad - us_withholding_cad, 2)
        net_yield_pct = (
            round((net_annual_cad / snapshot.total_equity_cad) * 100.0, 2)
            if snapshot.total_equity_cad > 0
            else 0.0
        )

        # 5-year DRIP projection assuming 6.5% price appreciation + net dividend reinvestment
        drip_years: list[dict[str, Any]] = []
        principal = max(snapshot.total_equity_cad, 1.0)
        eff_yield = net_yield_pct / 100.0
        for yr in range(1, 6):
            annual_div = principal * eff_yield
            principal = principal * 1.065 + annual_div
            drip_years.append(
                {
                    "year": yr,
                    "projected_equity_cad": round(principal, 2),
                    "projected_annual_dividend_cad": round(annual_div, 2),
                }
            )

        return {
            "gross_annual_cad": round(gross_annual_cad, 2),
            "us_withholding_tax_cad": round(us_withholding_cad, 2),
            "net_annual_cad": net_annual_cad,
            "net_monthly_cad": round(net_annual_cad / 12.0, 2),
            "portfolio_net_yield_pct": net_yield_pct,
            "holdings": holdings_div,
            "drip_5yr": drip_years,
        }

    def compute_tfsa_room_summary(
        self,
        settings: PortfolioSettings,
        txs: list[TFSATransaction],
        reference_year: int | None = None,
    ) -> dict[str, Any]:
        """Compute current TFSA room, CRA 1%/month penalty risk, and next-year Jan 1 restored room."""
        cur_year = reference_year or utc_now().year
        contrib_this_year = 0.0
        withdrawals_this_year = 0.0
        total_contrib = 0.0
        total_withdrawals = 0.0

        monthly_contrib: dict[int, float] = {m: 0.0 for m in range(1, 13)}
        for tx in txs:
            amt = float(tx.amount_cad)
            try:
                tx_yr = int(tx.tx_date[:4])
                tx_mo = max(1, min(12, int(tx.tx_date[5:7]))) if len(tx.tx_date) >= 7 else 12
            except Exception:
                tx_yr = cur_year
                tx_mo = 12
            if tx.tx_type.upper() == "CONTRIBUTION":
                total_contrib += amt
                if tx_yr == cur_year:
                    contrib_this_year += amt
                    monthly_contrib[tx_mo] += amt
            elif tx.tx_type.upper() == "WITHDRAWAL":
                total_withdrawals += amt
                if tx_yr == cur_year:
                    withdrawals_this_year += amt

        base_room = settings.tfsa_available_room_cad
        remaining_this_year = round(base_room - contrib_this_year, 2)
        over_contrib_cad = round(max(0.0, -remaining_this_year), 2)
        cum_m = 0.0
        monthly_excesses: list[float] = []
        for m in range(1, 13):
            cum_m += monthly_contrib[m]
            monthly_excesses.append(max(0.0, cum_m - base_room))
        peak_monthly_excess = round(max(monthly_excesses + [over_contrib_cad]), 2)
        estimated_monthly_penalty = round(peak_monthly_excess * 0.01, 2)
        next_year_restored = round(
            max(0.0, remaining_this_year) + withdrawals_this_year + settings.tfsa_annual_limit_cad,
            2,
        )

        return {
            "current_year": cur_year,
            "base_available_room_cad": round(base_room, 2),
            "contributions_this_year_cad": round(contrib_this_year, 2),
            "withdrawals_this_year_cad": round(withdrawals_this_year, 2),
            "remaining_room_this_year_cad": remaining_this_year,
            "over_contribution_cad": over_contrib_cad,
            "cra_peak_monthly_excess_cad": peak_monthly_excess,
            "cra_monthly_penalty_cad": estimated_monthly_penalty,
            "room_basis_note": "base_available_room_cad는 연초(1월 1일) 기준 기여 가능 한도이며, 당해 인출액은 익년 1월 1일에 복원됩니다.",
            "next_year_jan1_projected_room_cad": next_year_restored,
            "total_ledger_contributions_cad": round(total_contrib, 2),
            "total_ledger_withdrawals_cad": round(total_withdrawals, 2),
        }

    def get_event_calendar(self, tracked_symbols: list[str] | None = None) -> list[EconomicEvent]:
        """Generate upcoming macro (BoC, Fed, CPI) and earnings/dividend calendar events."""
        today = utc_now().date()
        tracked = {s.upper() for s in (tracked_symbols or ["NVDA", "MSFT", "RY.TO", "SHOP.TO", "XEQT.TO", "ZEB.TO"])}

        events = [
            EconomicEvent(
                event_id="evt_boc_rate",
                date=(today + timedelta(days=6)).isoformat(),
                title="캐나다 중앙은행(BoC) 기준금리 결정",
                category="MACRO",
                related_symbols=["ZEB.TO", "RY.TO", "XEI.TO", "CASH.TO"],
                impact="HIGH",
                note="금리 인하 시 은행·배당 ETF 강세, CASH.TO 분배율 점진 하락 가능",
            ),
            EconomicEvent(
                event_id="evt_us_cpi",
                date=(today + timedelta(days=9)).isoformat(),
                title="미국 소비자물가지수(CPI) 발표",
                category="MACRO",
                related_symbols=["VFV.TO", "QQQM", "NVDA", "MSFT"],
                impact="HIGH",
                note="인플레이션 서프라이즈 시 성장주·나스닥 단기 변동성 확대",
            ),
            EconomicEvent(
                event_id="evt_fed_fomc",
                date=(today + timedelta(days=14)).isoformat(),
                title="미국 연준(FOMC) 금리 및 점도표 발표",
                category="MACRO",
                related_symbols=["VFV.TO", "QQQM", "XEQT.TO"],
                impact="HIGH",
                note="USD/CAD 환율 및 북미 증시 위험선호(RISK-ON/OFF) 방향 결정",
            ),
            EconomicEvent(
                event_id="evt_ca_div_ex",
                date=(today + timedelta(days=3)).isoformat(),
                title="캐나다 월배당 ETF 배당락일 (XEI.TO / CASH.TO)",
                category="DIVIDEND",
                related_symbols=["XEI.TO", "CASH.TO"],
                impact="MEDIUM",
                note="TFSA 비과세 월분배 수령을 위한 보유 기준일 확인",
            ),
            EconomicEvent(
                event_id="evt_ry_earnings",
                date=(today + timedelta(days=5)).isoformat(),
                title="Royal Bank of Canada (RY.TO) 분기 실적 발표",
                category="EARNINGS",
                related_symbols=["RY.TO", "ZEB.TO"],
                impact="MEDIUM",
                note="대손충당금 및 배당 인상 여부 주목",
            ),
            EconomicEvent(
                event_id="evt_nvda_earnings",
                date=(today + timedelta(days=11)).isoformat(),
                title="NVIDIA (NVDA) 실적 및 데이터센터 가이던스",
                category="EARNINGS",
                related_symbols=["NVDA", "QQQM", "VFV.TO"],
                impact="HIGH",
                note="실적 발표 전후 내재 변동성 상승으로 분할 접근 권장",
            ),
        ]
        # Keep events relevant to tracked symbols or high-impact macro
        return [
            e for e in events
            if e.impact == "HIGH" or not tracked or any(s in tracked for s in e.related_symbols)
        ]
