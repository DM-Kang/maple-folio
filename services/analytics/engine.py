"""Backtesting, Monte Carlo simulation, and portfolio breakdown analytics."""

from __future__ import annotations

import math
import random
from typing import Any

from services.market_data.provider import MarketDataProvider
from shared.schemas import Currency, TFSAAccountSnapshot
from shared.storage import InvestmentRepository


class PortfolioAnalyticsEngine:
    """Computes backtests vs benchmark, Monte Carlo risk cones, and portfolio breakdowns."""

    def __init__(
        self,
        repo: InvestmentRepository,
        market_provider: MarketDataProvider,
    ) -> None:
        self.repo = repo
        self.market_provider = market_provider

    @staticmethod
    def _align_series_to_dates(dates: list[str], series: list[tuple[str, float]]) -> list[float]:
        """Align a (date, close) series onto a target date grid using forward/back fill for holiday mismatches."""
        if not dates:
            return []
        by_date = {d: float(px) for d, px in series if float(px) > 0}
        if not by_date:
            return [1.0] * len(dates)
        sorted_pairs = sorted(by_date.items(), key=lambda x: x[0])
        first_px = sorted_pairs[0][1]
        aligned: list[float] = []
        last_px = first_px
        idx_s = 0
        for d in dates:
            if d in by_date:
                last_px = by_date[d]
            else:
                while idx_s + 1 < len(sorted_pairs) and sorted_pairs[idx_s + 1][0] <= d:
                    idx_s += 1
                    last_px = sorted_pairs[idx_s][1]
            aligned.append(last_px)
        return aligned

    def _aligned_returns(
        self,
        weights: dict[str, float],
        benchmark: str,
        range_str: str,
    ) -> tuple[list[str], list[float], list[float]]:
        """Fetch date-aligned, FX-adjusted closes and return quarterly-rebalanced portfolio & benchmark daily returns."""
        clean_weights = {k.strip().upper(): float(v) for k, v in weights.items() if float(v) > 0}
        if not clean_weights:
            clean_weights = {"XEQT.TO": 100.0}
        total_w = sum(clean_weights.values())
        norm_w = {k: v / total_w for k, v in clean_weights.items()}

        bench_sym = benchmark.strip().upper() or "XEQT.TO"
        bench_series = self.market_provider.fetch_history_closes(bench_sym, range_str=range_str)
        if len(bench_series) < 3:
            return ["D001", "D002"], [0.0], [0.0]

        dates = [pt[0] for pt in bench_series]
        bench_closes = [float(pt[1]) for pt in bench_series]
        bench_rets = [
            (bench_closes[i] - bench_closes[i - 1]) / bench_closes[i - 1]
            if bench_closes[i - 1] > 0
            else 0.0
            for i in range(1, len(dates))
        ]

        # Fetch historical USD/CAD FX closes when any weighted asset is USD-denominated
        fx_series: list[float] | None = None
        has_usd = False
        for sym in norm_w:
            q = self.market_provider.get_quote(sym)
            if q is not None and q.currency == Currency.USD:
                has_usd = True
                break
        if has_usd and self.market_provider.settings.live_market_data:
            raw_fx = self.market_provider.fetch_history_closes("CAD=X", range_str=range_str)
            if len(raw_fx) >= 3:
                fx_series = self._align_series_to_dates(dates, raw_fx)

        sym_daily_rets: dict[str, list[float]] = {}
        for sym in norm_w:
            raw_s = self.market_provider.fetch_history_closes(sym, range_str=range_str)
            if len(raw_s) < 3:
                sym_daily_rets[sym] = [0.0] * (len(dates) - 1)
                continue
            closes = self._align_series_to_dates(dates, raw_s)
            q = self.market_provider.get_quote(sym)
            if fx_series is not None and q is not None and q.currency == Currency.USD:
                closes = [closes[i] * fx_series[i] for i in range(len(dates))]
            sym_daily_rets[sym] = [
                (closes[i] - closes[i - 1]) / closes[i - 1] if closes[i - 1] > 0 else 0.0
                for i in range(1, len(dates))
            ]

        # Quarterly (every 63 trading days) sleeve rebalancing instead of unrealistic daily costless rebalancing
        sleeves = {sym: w for sym, w in norm_w.items()}
        port_rets: list[float] = []
        for i in range(len(dates) - 1):
            prev_tot = max(sum(sleeves.values()), 1e-8)
            for sym in norm_w:
                sleeves[sym] *= (1.0 + sym_daily_rets[sym][i])
            new_tot = sum(sleeves.values())
            port_rets.append((new_tot - prev_tot) / prev_tot)
            if (i + 1) % 63 == 0 and new_tot > 0:
                sleeves = {sym: new_tot * w for sym, w in norm_w.items()}

        return dates, port_rets, bench_rets

    @staticmethod
    def _curve_metrics(rets: list[float], initial_capital: float) -> dict[str, Any]:
        curve = [round(initial_capital, 2)]
        peak = initial_capital
        max_dd = 0.0
        for r in rets:
            nxt = max(1.0, curve[-1] * (1.0 + r))
            curve.append(round(nxt, 2))
            peak = max(peak, nxt)
            dd = (peak - nxt) / peak * 100.0 if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

        total_ret = ((curve[-1] - initial_capital) / initial_capital * 100.0) if initial_capital > 0 else 0.0
        n = max(len(rets), 1)
        mean_r = sum(rets) / n
        var = sum((r - mean_r) ** 2 for r in rets) / max(n - 1, 1)
        std = math.sqrt(var)
        ann_vol = std * math.sqrt(252.0) * 100.0
        rf_daily = 0.03 / 252.0
        sharpe = ((mean_r - rf_daily) / std * math.sqrt(252.0)) if std > 1e-8 else 0.0

        downside = [min(0.0, r - rf_daily) for r in rets]
        down_std = math.sqrt(sum(d * d for d in downside) / max(n - 1, 1))
        sortino = ((mean_r - rf_daily) / down_std * math.sqrt(252.0)) if down_std > 1e-8 else 0.0

        return {
            "curve": curve,
            "final_value": curve[-1],
            "total_return_pct": round(total_ret, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "annualized_volatility_pct": round(ann_vol, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
        }

    def run_backtest(
        self,
        weights: dict[str, float],
        initial_capital_cad: float = 10000.0,
        benchmark: str = "XEQT.TO",
        range_str: str = "1y",
    ) -> dict[str, Any]:
        """Run historical backtest and compare portfolio curve against a benchmark."""
        dates, port_rets, bench_rets = self._aligned_returns(weights, benchmark, range_str)
        port_m = self._curve_metrics(port_rets, initial_capital_cad)
        bench_m = self._curve_metrics(bench_rets, initial_capital_cad)
        alpha = round(port_m["total_return_pct"] - bench_m["total_return_pct"], 2)

        # Downsample chart points to <= 60 points for crisp SVG rendering
        total_pts = len(dates)
        step = max(1, total_pts // 60)
        idxs = list(range(0, total_pts, step))
        if idxs[-1] != total_pts - 1:
            idxs.append(total_pts - 1)

        return {
            "benchmark": benchmark.strip().upper() or "XEQT.TO",
            "range": range_str,
            "initial_capital_cad": initial_capital_cad,
            "final_value_cad": port_m["final_value"],
            "benchmark_final_value_cad": bench_m["final_value"],
            "total_return_pct": port_m["total_return_pct"],
            "benchmark_return_pct": bench_m["total_return_pct"],
            "alpha_pct": alpha,
            "max_drawdown_pct": port_m["max_drawdown_pct"],
            "annualized_volatility_pct": port_m["annualized_volatility_pct"],
            "sharpe_ratio": port_m["sharpe_ratio"],
            "sortino_ratio": port_m["sortino_ratio"],
            "dates": [dates[i] for i in idxs],
            "portfolio_curve": [port_m["curve"][i] for i in idxs],
            "benchmark_curve": [bench_m["curve"][i] for i in idxs],
        }

    def run_monte_carlo(
        self,
        weights: dict[str, float],
        initial_capital_cad: float = 10000.0,
        days: int = 252,
        paths: int = 1000,
    ) -> dict[str, Any]:
        """Simulate future wealth distribution via GBM with fat-tail jump shocks."""
        _, port_rets, _ = self._aligned_returns(weights, "XEQT.TO", "1y")
        log_rets = [math.log(max(1.0 + r, 1e-4)) for r in port_rets] or [0.0]
        n = max(len(log_rets), 1)
        log_mean = sum(log_rets) / n
        log_std = math.sqrt(sum((lr - log_mean) ** 2 for lr in log_rets) / max(n - 1, 1))
        log_std = max(log_std, 0.004)
        drift = log_mean - 0.5 * log_std * log_std

        rng = random.Random(42)
        finals: list[float] = []
        for _ in range(paths):
            val = initial_capital_cad
            for _d in range(days):
                # Mixture fat-tail (5% probability of 2.2x tail volatility regime)
                scale = 2.2 if rng.random() < 0.05 else 1.0
                val *= math.exp(drift + log_std * scale * rng.gauss(0.0, 1.0))
            finals.append(round(max(1.0, val), 2))
        finals.sort()

        p10 = finals[max(0, int(paths * 0.10) - 1)]
        p50 = finals[max(0, int(paths * 0.50) - 1)]
        p90 = finals[min(paths - 1, int(paths * 0.90))]
        loss_count = sum(1 for f in finals if f < initial_capital_cad)

        return {
            "initial_capital_cad": initial_capital_cad,
            "horizon_days": days,
            "paths": paths,
            "p10_cad": p10,
            "p50_cad": p50,
            "p90_cad": p90,
            "prob_loss_pct": round((loss_count / max(paths, 1)) * 100.0, 1),
            "expected_return_pct": round(((p50 - initial_capital_cad) / initial_capital_cad) * 100.0, 2),
        }

    def get_portfolio_breakdown(self, snapshot: TFSAAccountSnapshot) -> dict[str, Any]:
        """Compute currency, asset-type, and sector breakdowns + persisted equity snapshots."""
        usd_cad = snapshot.usd_cad_rate
        cad_total = snapshot.cash_cad + sum(
            p.market_value_cad for p in snapshot.positions if p.currency.value == "CAD"
        )
        usd_total_cad = snapshot.cash_usd * usd_cad + sum(
            p.market_value_cad for p in snapshot.positions if p.currency.value == "USD"
        )

        by_asset: dict[str, float] = {"CASH": round(snapshot.cash_cad + snapshot.cash_usd * usd_cad, 2)}
        by_sector: dict[str, float] = {}
        for pos in snapshot.positions:
            key = pos.asset_type.value
            by_asset[key] = round(by_asset.get(key, 0.0) + pos.market_value_cad, 2)
            q = self.market_provider.get_quote(pos.symbol)
            sec = q.sector if q else "Other"
            by_sector[sec] = round(by_sector.get(sec, 0.0) + pos.market_value_cad, 2)

        return {
            "total_equity_cad": snapshot.total_equity_cad,
            "currency_split_cad": {
                "CAD": round(cad_total, 2),
                "USD_IN_CAD": round(usd_total_cad, 2),
            },
            "asset_type_split_cad": by_asset,
            "sector_split_cad": by_sector,
            "equity_history": self.repo.list_equity_snapshots(60),
        }
