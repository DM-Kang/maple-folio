"""Tests for Last-Known-Good quote caching and stale-price protection in PaperTradingLab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from services.api.orchestrator import InvestmentOrchestrator
from services.fund_managers.engine import FundManagerEngine
from services.fund_managers.paper_lab import PaperTradingLab
from services.market_data.provider import MarketDataProvider
from shared.config import Settings
from shared.schemas import (
    AgentPosition,
    AssetType,
    Currency,
    FundManagerAgent,
    PaperTestSession,
)
from shared.storage import InvestmentRepository


class _FailingHttpClient:
    """Stub HTTP client that returns 503 after an initial success toggle."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def get(self, url: str, headers: dict | None = None, timeout: float = 6.0) -> httpx.Response:
        req = httpx.Request("GET", url)
        if self.fail:
            return httpx.Response(503, request=req)
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "regularMarketPrice": 70.30,
                            "previousClose": 70.10,
                            "fiftyTwoWeekHigh": 72.00,
                            "fiftyTwoWeekLow": 55.00,
                        },
                        "indicators": {"quote": [{"close": [65.0, 68.0, 70.10, 70.30]}]},
                    }
                ]
            }
        }
        return httpx.Response(200, request=req, json=payload)


class StalePriceGuardTests(unittest.TestCase):
    """Verify LKG quote persistence and stale-price protection for paper trading."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp_dir.name)
        self.settings = Settings(
            MAPLE_HOME=self.home,
            MAPLE_DRY_RUN=True,
            MAPLE_LIVE_MARKET_DATA=True,
            MAPLE_ALLOW_HOST_OLLAMA=False,
        )
        self.repo = InvestmentRepository(db_path=self.home / "stale_guard.db", settings=self.settings)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_lkg_quote_persists_across_yahoo_failure_and_restart(self) -> None:
        client = _FailingHttpClient(fail=False)
        mp = MarketDataProvider(settings=self.settings, http_client=client, repo=self.repo)
        metrics = mp._fetch_yahoo_chart("ZEB.TO")
        self.assertIsNotNone(metrics)
        self.assertAlmostEqual(metrics["price"], 70.30)
        mp._persist_last_live_quotes()

        # Simulate Yahoo failure on subsequent fetch after cache clear
        client.fail = True
        mp.clear_cache()
        lkg = mp._fetch_yahoo_chart("ZEB.TO")
        self.assertIsNotNone(lkg)
        self.assertAlmostEqual(lkg["price"], 70.30)

        # Simulate fresh MarketDataProvider after container restart while Yahoo is down
        mp_restarted = MarketDataProvider(settings=self.settings, http_client=client, repo=self.repo)
        restarted_lkg = mp_restarted._fetch_yahoo_chart("ZEB.TO")
        self.assertIsNotNone(restarted_lkg)
        self.assertAlmostEqual(restarted_lkg["price"], 70.30)

    def test_sanitize_live_price_map_blocks_fallback_and_etf_spike(self) -> None:
        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        lab = PaperTradingLab(repo=self.repo, orchestrator=orch, fm_engine=fm)

        pos_etf = AgentPosition(
            symbol="ZEB.TO",
            name="BMO Equal Weight Banks Index ETF",
            asset_type=AssetType.ETF,
            currency=Currency.CAD,
            quantity=10.0,
            avg_cost=70.0,
            market_price=70.30,
            market_value=703.0,
        )
        pos_etf2 = AgentPosition(
            symbol="XEI.TO",
            name="iShares High Dividend ETF",
            asset_type=AssetType.ETF,
            currency=Currency.CAD,
            quantity=10.0,
            avg_cost=40.0,
            market_price=40.48,
            market_value=404.8,
        )
        pos_stock = AgentPosition(
            symbol="TSLA",
            name="Tesla",
            asset_type=AssetType.STOCK,
            currency=Currency.USD,
            quantity=2.0,
            avg_cost=410.0,
            market_price=410.0,
            market_value=820.0,
        )
        ag = FundManagerAgent(
            agent_id="a1",
            name="Test PM",
            allocated_budget=5000.0,
            cash_balance=1000.0,
            positions=[pos_etf, pos_etf2, pos_stock],
        )
        sess = PaperTestSession(name="Test Session", paper_agents=[ag])

        orch.market_provider.last_fallback_symbols = {"ZEB.TO"}
        sanitized = lab._sanitize_live_price_map(
            sess,
            {
                "ZEB.TO": 41.60,   # marked as fallback
                "XEI.TO": 28.95,   # -28.5% single-tick ETF outlier even without fallback flag
                "TSLA": 366.13,    # -10.7% normal single-stock drop -> allowed
            },
        )
        self.assertAlmostEqual(sanitized["ZEB.TO"], 70.30)
        self.assertAlmostEqual(sanitized["XEI.TO"], 40.48)
        self.assertAlmostEqual(sanitized["TSLA"], 366.13)

    def test_run_paper_talent_review_skips_when_market_closed_or_stale(self) -> None:
        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        lab = PaperTradingLab(repo=self.repo, orchestrator=orch, fm_engine=fm)

        ag = FundManagerAgent(
            agent_id="a1",
            name="Test PM",
            allocated_budget=5000.0,
            cash_balance=5000.0,
        )
        sess = PaperTestSession(name="Active Test", paper_agents=[ag])
        lab._save_active_session(sess)

        # Sunday UTC 00:34 -> market closed
        with patch("services.fund_managers.paper_lab.utc_now", return_value=datetime(2026, 12, 6, 0, 34, tzinfo=timezone.utc)):
            res_closed = lab.run_paper_talent_review(respect_market_hours=True)
        self.assertFalse(res_closed["ran"])
        self.assertEqual(res_closed.get("reason"), "market_closed")

        # Market open but market_provider fell back completely to BASELINE_FALLBACK
        with (
            patch("services.fund_managers.paper_lab.is_north_american_market_open", return_value=(True, datetime(2026, 12, 8, 14, 30, tzinfo=timezone.utc), "정규장")),
            patch.object(orch, "ensure_seeded_intelligence", side_effect=lambda: (self._dummy_overview(), [])),
        ):
            # Force baseline fallback when listing universe
            with patch.object(orch.market_provider, "list_universe", side_effect=lambda: setattr(orch.market_provider, "last_data_source", "BASELINE_FALLBACK") or []):
                res_stale = lab.run_paper_talent_review()
        self.assertFalse(res_stale["ran"])
        self.assertEqual(res_stale.get("reason"), "stale_market_data")

    def _dummy_overview(self):
        from shared.schemas import MarketOverview, MarketRegime, MarketSignalAssessment
        return MarketOverview(regime=MarketRegime.NEUTRAL, macro_summary="test", usd_cad_rate=1.42, cycle_signal=MarketSignalAssessment())

    def test_usd_account_monthly_fee_split_across_concurrent_teams_and_zero_fx(self) -> None:
        from shared.schemas import OrderSide

        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        lab = PaperTradingLab(repo=self.repo, orchestrator=orch, fm_engine=fm)

        # Default ws_has_usd_account=False -> no monthly plan fee
        ag0 = FundManagerAgent(agent_id="a0", name="PM0", allocated_budget=5000.0, cash_balance=5000.0)
        sess0 = PaperTestSession(name="No USD Plan", paper_agents=[ag0])
        self.assertEqual(lab._accrue_usd_plan_fee(sess0, 1.0 / 12.0, active_team_count=8), 0.0)

        # Enable USD account ($10 CAD/mo single-account plan)
        ps = self.repo.get_portfolio_settings()
        ps.ws_has_usd_account = True
        ps.ws_usd_account_monthly_fee_cad = 10.0
        self.repo.save_portfolio_settings(ps)

        # Across 8 concurrent teams for 1 month (1/12 yr): $10 / 8 = $1.25 per team -> $10 total across all 8
        ag1 = FundManagerAgent(agent_id="a1", name="PM1", allocated_budget=6000.0, cash_balance=6000.0)
        ag2 = FundManagerAgent(agent_id="a2", name="PM2", allocated_budget=4000.0, cash_balance=4000.0)
        sess = PaperTestSession(name="With USD Plan", paper_agents=[ag1, ag2])
        fee = lab._accrue_usd_plan_fee(sess, 1.0 / 12.0, active_team_count=8)
        self.assertAlmostEqual(fee, 1.25, places=2)
        self.assertAlmostEqual(ag1.cash_balance + ag2.cash_balance, 9998.75, places=2)
        self.assertAlmostEqual(sess.total_fees_cad, 1.25, places=2)

        # Also verify USD buy incurs 0.0 FX fee when ws_has_usd_account=True
        rec_trade = lab._execute_virtual_trade(
            session=sess,
            agent=ag1,
            symbol="NVDA",
            name="NVIDIA",
            asset_type=AssetType.STOCK,
            currency=Currency.USD,
            side=OrderSide.BUY,
            qty=1.0,
            price=140.0,
            usd_cad_rate=1.40,
            market_phase="NEUTRAL",
            rationale="USD plan 0% FX test",
            sim_dt=datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc),
            sim_label="LIVE",
        )
        self.assertEqual(rec_trade.fx_fee_cad, 0.0)


if __name__ == "__main__":
    unittest.main()
