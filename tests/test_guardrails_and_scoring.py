"""Unit tests for 0~100% scoring, catalysts, and Canadian TFSA guardrails."""

from __future__ import annotations

import unittest

from services.guardrails.tfsa import TFSAGuardrailEvaluator
from services.market_data.news import NewsDigestService
from services.market_data.provider import MarketDataProvider
from services.recommender.scorer import RecommendationEngine
from shared.schemas import (
    GuardrailStatus,
    OrderSide,
    PortfolioSettings,
    TFSAAccountSnapshot,
)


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


if __name__ == "__main__":
    unittest.main()
