"""Unit tests for 0~100% scoring, catalysts, and Canadian TFSA guardrails."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from services.api.orchestrator import InvestmentOrchestrator
from services.guardrails.tfsa import TFSAGuardrailEvaluator
from services.market_data.news import NewsDigestService
from services.market_data.provider import MarketDataProvider
from services.recommender.scorer import RecommendationEngine
from shared.config import Settings
from shared.schemas import (
    GuardrailStatus,
    OrderSide,
    PortfolioSettings,
    TFSAAccountSnapshot,
)
from shared.storage import InvestmentRepository


class GuardrailsAndScoringTests(unittest.TestCase):
    """Verify multi-factor scoring and TFSA guardrail BLOCK/WARN rules."""

    def setUp(self) -> None:
        self.provider = MarketDataProvider()
        self.overview = NewsDigestService(self.provider).build_market_overview()
        self.scorer = RecommendationEngine()
        self.guardrails = TFSAGuardrailEvaluator()
        self.settings = PortfolioSettings()

    def test_universe_scores_within_0_to_100_with_catalysts(self) -> None:
        quotes = self.provider.list_universe()
        recs = self.scorer.score_universe(quotes, self.overview, self.settings)
        self.assertGreaterEqual(len(recs), 10)
        for rec in recs:
            self.assertGreaterEqual(rec.score, 0.0)
            self.assertLessEqual(rec.score, 100.0)
            self.assertTrue(rec.rationale)
            self.assertTrue(rec.bullish_factors)
            self.assertTrue(rec.bearish_factors)
        # Untradable mutual fund should rank below tradable CAD ETFs
        xeqt = next(r for r in recs if r.symbol == "XEQT.TO")
        tdb = next(r for r in recs if r.symbol == "TDB902")
        self.assertGreater(xeqt.score, tdb.score)
        self.assertEqual(xeqt.estimated_fx_fee_pct, 0.0)

    def test_usd_stock_triggers_fx_and_withholding_warnings(self) -> None:
        quote = self.provider.get_quote("NVDA")
        self.assertIsNotNone(quote)
        assert quote is not None
        account = TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=15000.0)
        result, total_cad, fx_fee = self.guardrails.evaluate(
            quote=quote,
            side=OrderSide.BUY,
            quantity=5,
            estimated_price=quote.price,
            usd_cad_rate=1.395,
            account=account,
            settings=self.settings,
        )
        codes = {i.code for i in result.issues}
        self.assertEqual(result.status, GuardrailStatus.WARN)
        self.assertIn("WS_FX_FEE_WARNING", codes)
        self.assertIn("US_WITHHOLDING_TAX_15", codes)
        self.assertGreater(fx_fee, 0.0)
        self.assertGreater(total_cad, 0.0)

    def test_order_cap_and_untradable_block(self) -> None:
        xeqt = self.provider.get_quote("XEQT.TO")
        tdb = self.provider.get_quote("TDB902")
        assert xeqt is not None and tdb is not None
        account = TFSAAccountSnapshot(cash_cad=10000.0, total_equity_cad=20000.0, recent_30d_trades=12)

        cap_res, _, _ = self.guardrails.evaluate(
            quote=xeqt,
            side=OrderSide.BUY,
            quantity=200,  # > 2500 CAD cap
            estimated_price=xeqt.price,
            usd_cad_rate=1.395,
            account=account,
            settings=self.settings,
        )
        self.assertEqual(cap_res.status, GuardrailStatus.BLOCK)
        codes = {i.code for i in cap_res.issues}
        self.assertIn("ORDER_CAP_EXCEEDED", codes)
        self.assertIn("CRA_FREQUENT_TRADING", codes)

        untradable_res, _, _ = self.guardrails.evaluate(
            quote=tdb,
            side=OrderSide.BUY,
            quantity=2,
            estimated_price=tdb.price,
            usd_cad_rate=1.395,
            account=account,
            settings=self.settings,
        )
        self.assertEqual(untradable_res.status, GuardrailStatus.BLOCK)
        self.assertIn("WEALTHSIMPLE_UNTRADABLE", {i.code for i in untradable_res.issues})

    def test_cra_same_day_roundtrip_and_30d_limit_block(self) -> None:
        xeqt = self.provider.get_quote("XEQT.TO")
        assert xeqt is not None

        # 1. Early WARN at 75% of 30d limit (9 / 12)
        warn_acc = TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=15000.0, recent_30d_trades=9)
        warn_res, _, _ = self.guardrails.evaluate(
            quote=xeqt,
            side=OrderSide.BUY,
            quantity=5,
            estimated_price=xeqt.price,
            usd_cad_rate=1.395,
            account=warn_acc,
            settings=self.settings,
        )
        self.assertEqual(warn_res.status, GuardrailStatus.WARN)
        self.assertIn("CRA_FREQUENT_TRADING", {i.code for i in warn_res.issues})

        # 2. Hard BLOCK at max_30d_trades (12 / 12) in CRA-safe mode
        blk_acc = TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=15000.0, recent_30d_trades=12)
        blk_res, _, _ = self.guardrails.evaluate(
            quote=xeqt,
            side=OrderSide.BUY,
            quantity=5,
            estimated_price=xeqt.price,
            usd_cad_rate=1.395,
            account=blk_acc,
            settings=self.settings,
        )
        self.assertEqual(blk_res.status, GuardrailStatus.BLOCK)
        self.assertIn("CRA_FREQUENT_TRADING", {i.code for i in blk_res.issues})

        # 3. Same-day round-trip via orchestrator proposal history
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "cra.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)

            buy_prop = orch.create_order_proposal(symbol="XEQT.TO", side=OrderSide.BUY, quantity=2)
            orch.decide_proposal(buy_prop.proposal_id, decision="APPROVE", note="CRA test buy")
            orch.execute_proposal(buy_prop.proposal_id)

            sell_prop = orch.create_order_proposal(symbol="XEQT.TO", side=OrderSide.SELL, quantity=2)
            self.assertEqual(sell_prop.guardrail.status, GuardrailStatus.BLOCK)
            self.assertIn("CRA_SAME_DAY_ROUNDTRIP", {i.code for i in sell_prop.guardrail.issues})

    def test_cad_us_etf_withholding_unprofitable_pe_penalty_and_cbil_crash_safe(self) -> None:
        from shared.schemas import AssetQuote, AssetType, Currency, MarketCyclePhase, MarketSignalAssessment

        # 1. CAD-listed US ETF (VFV.TO) triggers US_WITHHOLDING_TAX_15 warning & scorer withholding flag without FX fee
        vfv = self.provider.get_quote("VFV.TO")
        assert vfv is not None
        rec_vfv = self.scorer.score_asset(vfv, self.overview, self.settings)
        self.assertTrue(rec_vfv.us_withholding_tax_applies)
        self.assertEqual(rec_vfv.estimated_fx_fee_pct, 0.0)

        acc = TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=10000.0)
        g_vfv, _, fx_vfv = self.guardrails.evaluate(
            quote=vfv,
            side=OrderSide.BUY,
            quantity=5,
            estimated_price=vfv.price,
            usd_cad_rate=1.395,
            account=acc,
            settings=self.settings,
        )
        self.assertEqual(fx_vfv, 0.0)
        self.assertIn("US_WITHHOLDING_TAX_15", {i.code for i in g_vfv.issues})

        # 2. Unprofitable individual stock (pe_ratio=None) scores lower fundamentally than profitable peer
        base_q = AssetQuote(
            symbol="TESTBIO",
            name="Test Biotech Inc",
            exchange="NASDAQ",
            asset_type=AssetType.STOCK,
            currency=Currency.USD,
            sector="Biotech",
            price=20.0,
            week52_low=10.0,
            week52_high=25.0,
            dividend_yield_pct=0.0,
            volatility_pct=25.0,
            pe_ratio=20.0,
        )
        unprofitable_q = base_q.model_copy(update={"pe_ratio": None})
        r_prof = self.scorer.score_asset(base_q, self.overview, self.settings)
        r_unprof = self.scorer.score_asset(unprofitable_q, self.overview, self.settings)
        self.assertGreater(r_prof.breakdown.fundamental, r_unprof.breakdown.fundamental)

        # 3. CBIL.TO is allowed as safe-cash parking during CRASH
        cbil = self.provider.get_quote("CBIL.TO")
        assert cbil is not None
        crash_sig = MarketSignalAssessment(
            phase=MarketCyclePhase.CRASH,
            crash_risk_score=85.0,
            buy_freeze_active=True,
        )
        g_cbil, _, _ = self.guardrails.evaluate(
            quote=cbil,
            side=OrderSide.BUY,
            quantity=10,
            estimated_price=cbil.price,
            usd_cad_rate=1.395,
            account=acc,
            settings=self.settings,
            cycle_signal=crash_sig,
        )
        self.assertEqual(g_cbil.status, GuardrailStatus.PASS)


if __name__ == "__main__":
    unittest.main()
