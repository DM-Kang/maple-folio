"""Backtesting, Monte Carlo simulation, and portfolio breakdown analytics."""

from __future__ import annotations

import math
import random
from typing import Any

from services.market_data.provider import MarketDataProvider
from shared.schemas import TFSAAccountSnapshot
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

    def _aligned_returns(
        self,
        weights: dict[str, float],
        benchmark: str,
        range_str: str,
    ) -> tuple[list[str], list[float], list[float]]:
        """Fetch historical closes and return aligned (dates, portfolio_daily_rets, bench_daily_rets)."""
        clean_weights = {k.strip().upper(): float(v) for k, v in weights.items() if float(v) > 0}
        if not clean_weights:
            clean_weights = {"XEQT.TO": 100.0}
        total_w = sum(clean_weights.values())
        norm_w = {k: v / total_w for k, v in clean_weights.items()}

        bench_sym = benchmark.strip().upper() or "XEQT.TO"
        bench_series = self.market_provider.fetch_history_closes(bench_sym, range_str=range_str)
        symbol_series = {
            sym: self.market_provider.fetch_history_closes(sym, range_str=range_str)
            for sym in norm_w
        }

        min_len = min([len(bench_series)] + [len(s) for s in symbol_series.values()])
        if min_len < 3:
            return ["D001", "D002"], [0.0], [0.0]

        dates = [pt[0] for pt in bench_series[-min_len:]]
        bench_closes = [pt[1] for pt in bench_series[-min_len:]]
        bench_rets = [
            (bench_closes[i] - bench_closes[i - 1]) / bench_closes[i - 1]
            for i in range(1, min_len)
        ]

        port_rets = [0.0] * (min_len - 1)
        for sym, w in norm_w.items():
            cls = [pt[1] for pt in symbol_series[sym][-min_len:]]
            for i in range(1, min_len):
                ret = (cls[i] - cls[i - 1]) / cls[i - 1] if cls[i - 1] > 0 else 0.0
                port_rets[i - 1] += w * ret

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
        paths: int = 200,
    ) -> dict[str, Any]:
        """Simulate future wealth distribution using empirical drift & volatility."""
        _, port_rets, _ = self._aligned_returns(weights, "XEQT.TO", "1y")
        n = max(len(port_rets), 1)
        mean_r = sum(port_rets) / n
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in port_rets) / max(n - 1, 1))
        std_r = max(std_r, 0.004)

        rng = random.Random(42)
        finals: list[float] = []
        for _ in range(paths):
            val = initial_capital_cad
            for _d in range(days):
                shock = rng.gauss(mean_r, std_r)
                val = max(1.0, val * (1.0 + shock))
            finals.append(round(val, 2))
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
