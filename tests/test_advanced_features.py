"""Tests for all 14 advanced features: custom universe, CAD/CDR alts, Bull/Bear, X-Ray, backtest, TFSA tools, alerts, backup, PIN."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from services.api.main import create_app
from services.api.orchestrator import InvestmentOrchestrator
from services.fund_managers.engine import FundManagerEngine
from services.tfsa_tools.planner import TFSAPlannerService
from shared.config import Settings
from shared.schemas import PortfolioSettings, TFSATransaction
from shared.storage import InvestmentRepository


class AdvancedFeaturesTests(unittest.TestCase):
    """End-to-end verification of all 14 extended portfolio and fund-manager features."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp_dir.name)
        self.settings = Settings(
            MAPLE_HOME=self.home,
            MAPLE_DRY_RUN=True,
            MAPLE_LIVE_MARKET_DATA=False,
            MAPLE_ALLOW_HOST_OLLAMA=False,
        )
        self.repo = InvestmentRepository(db_path=self.home / "adv.db", settings=self.settings)
        self.app = create_app(settings=self.settings, repo=self.repo)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_custom_ticker_search_add_and_cad_cdr_alternatives(self) -> None:
        search_res = self.client.get("/api/market/search?q=XEQT")
        self.assertEqual(search_res.status_code, 200)
        self.assertGreaterEqual(search_res.json()["count"], 1)

        add_res = self.client.post(
            "/api/market/universe",
            json={"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ", "asset_type": "STOCK", "currency": "USD"},
        )
        self.assertEqual(add_res.status_code, 200)

        recs = self.client.get("/api/recommendations").json()["items"]
        aapl = next((r for r in recs if r["symbol"] == "AAPL"), None)
        nvda = next((r for r in recs if r["symbol"] == "NVDA"), None)
        self.assertIsNotNone(aapl)
        self.assertIsNotNone(nvda)
        assert nvda is not None
        self.assertEqual(nvda["cad_alternative"], "NVDA.NE")

        del_res = self.client.delete("/api/market/universe/AAPL")
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.json()["deleted"])

    def test_bull_bear_debate_overlap_xray_and_cio_reallocation(self) -> None:
        # Run a full team cycle and verify Bull/Bear debate + Overlap X-Ray
        cycle_res = self.client.post("/api/fund-managers/run-cycle")
        self.assertEqual(cycle_res.status_code, 200)
        c_list = cycle_res.json()["consultations"]
        self.assertGreaterEqual(len(c_list), 1)
        self.assertTrue(c_list[0]["bull_case"])
        self.assertTrue(c_list[0]["bear_case"])

        state = self.client.get("/api/fund-managers").json()
        self.assertIn("overlap_xray", state)
        self.assertIn("factor_exposure_pct", state["overlap_xray"])

        # Reallocate capital from laggard to top-performing PM
        agents = self.repo.list_agents()
        agents[0].return_pct = 8.0
        agents[1].return_pct = -2.0
        self.repo.save_agent(agents[0])
        self.repo.save_agent(agents[1])
        realloc = self.client.post("/api/fund-managers/reallocate")
        self.assertEqual(realloc.status_code, 200)
        self.assertTrue(realloc.json()["reallocated"])

    def test_backtest_monte_carlo_rebalance_dividends_tfsa_ledger_and_calendar(self) -> None:
        bt = self.client.post(
            "/api/analytics/backtest",
            json={"weights": {"XEQT.TO": 60, "VFV.TO": 40}, "initial_capital_cad": 10000, "benchmark": "XEQT.TO"},
        )
        self.assertEqual(bt.status_code, 200)
        bt_json = bt.json()
        self.assertIn("alpha_pct", bt_json)
        self.assertGreater(len(bt_json["portfolio_curve"]), 5)

        mc = self.client.post(
            "/api/analytics/monte-carlo",
            json={"weights": {"XEQT.TO": 60, "VFV.TO": 40}, "initial_capital_cad": 10000},
        )
        self.assertEqual(mc.status_code, 200)
        self.assertGreater(mc.json()["p90_cad"], mc.json()["p10_cad"])

        reb = self.client.post("/api/tfsa/rebalance", json={"extra_cash_cad": 1000})
        self.assertEqual(reb.status_code, 200)
        self.assertEqual(reb.json()["extra_cash_cad"], 1000.0)

        divs = self.client.get("/api/tfsa/dividends")
        self.assertEqual(divs.status_code, 200)
        self.assertEqual(len(divs.json()["drip_5yr"]), 5)

        # TFSA Ledger: contribution exceeding 7000 triggers CRA monthly penalty & withdrawal restores next-year room
        planner = TFSAPlannerService()
        summary = planner.compute_tfsa_room_summary(
            PortfolioSettings(tfsa_available_room_cad=7000.0, tfsa_annual_limit_cad=7000.0),
            [
                TFSATransaction(tx_type="CONTRIBUTION", amount_cad=8000.0, tx_date="2026-03-01"),
                TFSATransaction(tx_type="WITHDRAWAL", amount_cad=2500.0, tx_date="2026-06-01"),
            ],
            reference_year=2026,
        )
        self.assertEqual(summary["over_contribution_cad"], 1000.0)
        self.assertEqual(summary["cra_monthly_penalty_cad"], 10.0)
        self.assertEqual(summary["next_year_jan1_projected_room_cad"], 9500.0)

        cal = self.client.get("/api/market/calendar")
        self.assertEqual(cal.status_code, 200)
        self.assertGreaterEqual(cal.json()["count"], 4)

    def test_notifications_telegram_callback_backup_restore_and_pin_lock(self) -> None:
        # 1. Notifications & Daily Briefing
        save_noti = self.client.put(
            "/api/notifications/settings",
            json={"telegram_chat_id": "99999", "notify_on_proposal": True},
        )
        self.assertEqual(save_noti.status_code, 200)
        brief = self.client.post("/api/notifications/briefing")
        self.assertEqual(brief.status_code, 200)
        self.assertIn("MapleFolio 데일리 브리핑", brief.json()["briefing"])

        # 2. Telegram remote approval callback
        prop = self.client.post(
            "/api/orders/proposals",
            json={"symbol": "XEQT.TO", "side": "BUY", "quantity": 5},
        ).json()
        cb = self.client.post(
            "/api/notifications/telegram/callback",
            json={"callback_data": f"APPROVE:{prop['proposal_id']}"},
        )
        self.assertEqual(cb.status_code, 200)
        self.assertEqual(cb.json()["status"], "APPROVED")

        # 3. SQLite ZIP backup & restore
        bkp = self.client.get("/api/ops/backup")
        self.assertEqual(bkp.status_code, 200)
        self.assertGreater(len(bkp.content), 500)
        rst = self.client.post(
            "/api/ops/restore",
            files={"file": ("backup.zip", bkp.content, "application/zip")},
        )
        self.assertEqual(rst.status_code, 200)
        self.assertTrue(rst.json()["restored"])

        # 4. PIN lock enforcement -> unlock -> clear
        pin_set = self.client.post("/api/auth/pin", json={"pin": "2468"})
        self.assertEqual(pin_set.status_code, 200)
        self.assertTrue(pin_set.json()["pin_enabled"])

        # Clear cookies to simulate unauthenticated caller
        self.client.cookies.clear()
        blocked = self.client.get("/api/portfolio")
        self.assertEqual(blocked.status_code, 401)

        unlock = self.client.post("/api/auth/unlock", json={"pin": "2468"})
        self.assertEqual(unlock.status_code, 200)
        allowed = self.client.get("/api/portfolio")
        self.assertEqual(allowed.status_code, 200)

        clear = self.client.post("/api/auth/pin", json={"pin": ""})
        self.assertEqual(clear.status_code, 200)
        self.assertFalse(clear.json()["pin_enabled"])

    def test_financial_realism_rebalance_twr_xray_and_simulation_upgrades(self) -> None:
        from shared.schemas import (
            AgentPersonality,
            AgentPosition,
            AssetQuote,
            AssetType,
            Currency,
            FundManagerAgent,
            Position,
            TargetAllocationItem,
            TFSAAccountSnapshot,
        )

        # 1. Rebalance planner emits 0%-target SELL before BUY & computes cash shortfall / sell proceeds
        planner = TFSAPlannerService()
        snap = TFSAAccountSnapshot(
            cash_cad=100.0,
            total_equity_cad=2100.0,
            positions=[
                Position(
                    symbol="ZEB.TO",
                    name="BMO Equal Weight Banks",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=20.0,
                    avg_cost=50.0,
                    market_price=50.0,
                    market_value_cad=1000.0,
                ),
                Position(
                    symbol="XEQT.TO",
                    name="iShares Core Equity",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=20.0,
                    avg_cost=50.0,
                    market_price=50.0,
                    market_value_cad=1000.0,
                ),
            ],
        )
        umap = {
            "XEQT.TO": AssetQuote(
                symbol="XEQT.TO", name="iShares Core Equity", exchange="TSX",
                asset_type=AssetType.ETF, currency=Currency.CAD, sector="Global Equity",
                price=50.0, week52_low=40.0, week52_high=55.0, dividend_yield_pct=1.8,
            ),
            "ZEB.TO": AssetQuote(
                symbol="ZEB.TO", name="BMO Banks", exchange="TSX",
                asset_type=AssetType.ETF, currency=Currency.CAD, sector="Canadian Financials",
                price=50.0, week52_low=40.0, week52_high=55.0, dividend_yield_pct=4.5,
            ),
            "VFV.TO": AssetQuote(
                symbol="VFV.TO", name="Vanguard S&P 500", exchange="TSX",
                asset_type=AssetType.ETF, currency=Currency.CAD, sector="US Equity",
                price=100.0, week52_low=80.0, week52_high=110.0, dividend_yield_pct=1.5,
            ),
        }
        reb = planner.compute_rebalance_plan(
            snap,
            targets=[TargetAllocationItem(symbol="XEQT.TO", target_weight_pct=100.0)],
            universe_map=umap,
        )
        self.assertEqual(reb["actions"][0]["side"], "SELL")
        self.assertEqual(reb["actions"][0]["symbol"], "ZEB.TO")
        self.assertEqual(reb["sell_proceeds_cad"], 1000.0)

        # Dividend projection applies 15% Level-1 withholding to CAD-listed US ETF (VFV.TO)
        snap_vfv = TFSAAccountSnapshot(
            total_equity_cad=10000.0,
            positions=[
                Position(
                    symbol="VFV.TO", name="Vanguard S&P 500", asset_type=AssetType.ETF,
                    currency=Currency.CAD, quantity=100.0, avg_cost=100.0, market_price=100.0,
                    market_value_cad=10000.0,
                )
            ],
        )
        div_res = planner.compute_dividend_projection(snap_vfv, umap)
        self.assertEqual(div_res["gross_annual_cad"], 150.0)
        self.assertEqual(div_res["us_withholding_tax_cad"], 22.5)
        self.assertEqual(div_res["net_annual_cad"], 127.5)

        # 2. TWR preservation on capital reallocation & dynamic sector/beta X-Ray classification
        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        for existing_ag in self.repo.list_agents():
            self.repo.delete_agent(existing_ag.agent_id)
        ag_win = FundManagerAgent(
            name="TWR 승자 PM",
            personality=AgentPersonality.BALANCED,
            allocated_budget=3000.0,
            cash_balance=3240.0,
            total_value=3240.0,
            peak_value=3240.0,
            return_pct=8.0,
        )
        ag_lag = FundManagerAgent(
            name="TWR 부진 PM",
            personality=AgentPersonality.CONSERVATIVE,
            allocated_budget=3000.0,
            cash_balance=2700.0,
            total_value=2700.0,
            peak_value=3000.0,
            return_pct=-10.0,
        )
        self.repo.save_agent(ag_win)
        self.repo.save_agent(ag_lag)
        fm.reallocate_capital()
        win_after = self.repo.get_agent(ag_win.agent_id)
        lag_after = self.repo.get_agent(ag_lag.agent_id)
        assert win_after is not None and lag_after is not None
        self.assertEqual(win_after.return_pct, 8.0)
        self.assertEqual(lag_after.return_pct, -10.0)

        # Dynamic X-Ray classifies unlisted high-vol Biotech stock into HEALTHCARE_BIOTECH + HIGH_BETA_SPECULATIVE
        from unittest.mock import patch
        smmt_q = AssetQuote(
            symbol="SMMT",
            name="Summit Therapeutics",
            exchange="NASDAQ",
            asset_type=AssetType.STOCK,
            currency=Currency.USD,
            sector="Healthcare Biotech",
            price=22.0,
            week52_low=12.0,
            week52_high=28.0,
            volatility_pct=55.0,
            beta=1.9,
        )
        with patch.object(orch.market_provider, "get_quote", return_value=smmt_q):
            factors_smmt = fm._infer_symbol_factors("SMMT")
        self.assertIn("HEALTHCARE_BIOTECH", factors_smmt)
        self.assertIn("HIGH_BETA_SPECULATIVE", factors_smmt)

        # 3. Monte Carlo defaults to 1000 paths with GBM + fat-tail distribution & backtest works cleanly
        from services.analytics.engine import PortfolioAnalyticsEngine
        analytics = PortfolioAnalyticsEngine(repo=self.repo, market_provider=orch.market_provider)
        mc = analytics.run_monte_carlo({"XEQT.TO": 100.0}, initial_capital_cad=10000.0)
        self.assertEqual(mc["paths"], 1000)
        self.assertGreater(mc["p90_cad"], mc["p10_cad"])
        bt = analytics.run_backtest({"XEQT.TO": 60.0, "VFV.TO": 40.0}, initial_capital_cad=10000.0)
        self.assertIn("total_return_pct", bt)


if __name__ == "__main__":
    unittest.main()
