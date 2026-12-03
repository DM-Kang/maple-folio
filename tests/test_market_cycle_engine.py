"""Tests for 5-stage Market Cycle Engine: Crash Guard, Breakout Trailing Stop, and Overheat FOMO Brake."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

from services.api.orchestrator import InvestmentOrchestrator
from services.fund_managers.engine import FundManagerEngine
from services.guardrails.tfsa import TFSAGuardrailEvaluator
from services.market_data.cycle import evaluate_market_cycle
from services.market_data.provider import MarketDataProvider
from shared.config import Settings
from shared.schemas import (
    SAFE_CASH_SYMBOLS,
    AgentPersonality,
    AgentPosition,
    AssetType,
    ChiefAgentConfig,
    ChiefDecision,
    Currency,
    DeskVerdict,
    FundManagerAgent,
    GuardrailStatus,
    InstitutionalDeskConfig,
    MarketCyclePhase,
    MarketIndex,
    MarketOverview,
    MarketRegime,
    MarketSignalAssessment,
    NewsItem,
    OrderSide,
    PortfolioSettings,
    SectorTrend,
    Sentiment,
    TFSAAccountSnapshot,
    utc_now,
)
from shared.storage import InvestmentRepository


class MarketCycleEngineTests(unittest.TestCase):
    """Verify CRASH liquidation/freeze, BREAKOUT trailing stop, and OVERHEAT FOMO brake."""

    def test_crash_detection_blocks_risky_buy_and_liquidates_pm_positions(self) -> None:
        provider = MarketDataProvider()
        crash_indices = [
            MarketIndex(symbol="^GSPTSE", name="TSX", value=23000.0, change_pct=-3.4, currency="CAD"),
            MarketIndex(symbol="^GSPC", name="S&P 500", value=5500.0, change_pct=-3.9, currency="USD"),
            MarketIndex(symbol="^VIX", name="VIX", value=38.5, change_pct=22.0, currency="PTS"),
        ]
        crash_sectors = [
            SectorTrend(sector="Tech", change_pct=-4.2, sentiment=Sentiment.BEARISH, driver="Selloff"),
            SectorTrend(sector="Banks", change_pct=-2.8, sentiment=Sentiment.BEARISH, driver="Credit fear"),
        ]
        crash_news = [
            NewsItem(title="Global selloff deepens", source="Test", sentiment=Sentiment.BEARISH, summary="Panic"),
            NewsItem(title="Tariff & recession slump", source="Test", sentiment=Sentiment.BEARISH, summary="Risk off"),
        ]
        assessment = evaluate_market_cycle(crash_indices, crash_sectors, crash_news, provider.list_universe())
        self.assertEqual(assessment.phase, MarketCyclePhase.CRASH)
        self.assertTrue(assessment.buy_freeze_active)
        self.assertGreaterEqual(assessment.crash_risk_score, 80.0)

        # Manual TFSA Guardrail: blocks XEQT.TO BUY during CRASH, allows CASH.TO parking
        guardrails = TFSAGuardrailEvaluator()
        xeqt = provider.get_quote("XEQT.TO")
        cashto = provider.get_quote("CASH.TO")
        assert xeqt is not None and cashto is not None
        acc = TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=10000.0)
        ps = PortfolioSettings()

        res_xeqt, _, _ = guardrails.evaluate(
            quote=xeqt,
            side=OrderSide.BUY,
            quantity=10,
            estimated_price=xeqt.price,
            usd_cad_rate=1.395,
            account=acc,
            settings=ps,
            cycle_signal=assessment,
        )
        self.assertEqual(res_xeqt.status, GuardrailStatus.BLOCK)
        self.assertIn("MARKET_CRASH_BUY_FREEZE", {i.code for i in res_xeqt.issues})

        res_cash, _, _ = guardrails.evaluate(
            quote=cashto,
            side=OrderSide.BUY,
            quantity=10,
            estimated_price=cashto.price,
            usd_cad_rate=1.395,
            account=acc,
            settings=ps,
            cycle_signal=assessment,
        )
        self.assertEqual(res_cash.status, GuardrailStatus.PASS)

        # Fund Manager: decides to liquidate held XEQT.TO (75%) and CIO + Risk VETO risky BUYs
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "crash_fm.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm = FundManagerEngine(repo=repo, orchestrator=orch)
            _, recs = orch.ensure_seeded_intelligence()
            crash_overview = MarketOverview(
                regime=MarketRegime.RISK_OFF,
                cycle_signal=assessment,
                macro_summary="Crash simulation",
                usd_cad_rate=1.395,
                indices=crash_indices,
                sector_trends=crash_sectors,
                news=crash_news,
            )

            pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=Currency.CAD,
                quantity=20.0,
                avg_cost=xeqt.price,
                market_price=xeqt.price,
                market_value=round(20.0 * xeqt.price, 2),
                peak_price=xeqt.price,
            )
            agent = FundManagerAgent(
                name="폭락 대응 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=4000.0,
                total_value=round(4000.0 + pos.market_value, 2),
                peak_value=round(4000.0 + pos.market_value, 2),
                positions=[pos],
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(agent)
            desk = InstitutionalDeskConfig()
            repo.save_desk_config(desk)

            prop = fm.decide_for_agent(agent, crash_overview, recs, 1.395)
            self.assertIsNotNone(prop)
            assert prop is not None
            self.assertEqual(prop["side"], OrderSide.SELL)
            self.assertEqual(prop["symbol"], "XEQT.TO")
            self.assertEqual(prop["quantity"], 15.0)  # 75% defensive liquidation
            self.assertTrue(prop["is_emergency_stop_loss"])

            # Verify risky BUY is frozen to SAFE_CASH_SYMBOLS only when no positions are held
            agent.positions = []
            buy_only_prop = fm.decide_for_agent(agent, crash_overview, recs, 1.395)
            if buy_only_prop is not None:
                self.assertIn(buy_only_prop["symbol"], SAFE_CASH_SYMBOLS)

            # Direct CIO & Risk Manager check blocks XEQT.TO BUY in CRASH
            cio_dec, _ = fm.chief_consult(
                agent,
                ChiefAgentConfig(),
                {"symbol": "XEQT.TO", "side": OrderSide.BUY, "quantity": 5, "estimated_cost_in_budget": 170.0, "rationale": "test"},
                crash_overview,
            )
            self.assertEqual(cio_dec, ChiefDecision.REJECTED)
            risk_v, _ = fm.risk_manager_review(
                desk,
                agent,
                {"symbol": "XEQT.TO", "side": OrderSide.BUY, "quantity": 5, "estimated_cost_in_budget": 170.0},
                fm.compute_firm_metrics(1.395),
                1.395,
                None,
                crash_overview,
            )
            self.assertEqual(risk_v, DeskVerdict.VETO)

    def test_breakout_trailing_stop_and_overheat_fomo_brake(self) -> None:
        provider = MarketDataProvider()
        # 1. Breakout signal detection
        bo_indices = [
            MarketIndex(symbol="^GSPTSE", name="TSX", value=26000.0, change_pct=1.35, currency="CAD"),
            MarketIndex(symbol="^GSPC", name="S&P 500", value=6150.0, change_pct=1.45, currency="USD"),
            MarketIndex(symbol="^VIX", name="VIX", value=14.2, change_pct=-5.0, currency="PTS"),
        ]
        bo_sectors = [
            SectorTrend(sector="AI", change_pct=1.8, sentiment=Sentiment.BULLISH, driver="Rally"),
            SectorTrend(sector="Banks", change_pct=0.9, sentiment=Sentiment.BULLISH, driver="Rally"),
        ]
        bo_news = [
            NewsItem(title="Market rally broadens", source="Test", sentiment=Sentiment.BULLISH, summary="Up"),
            NewsItem(title="Earnings beat estimates", source="Test", sentiment=Sentiment.BULLISH, summary="Strong"),
        ]
        bo_sig = evaluate_market_cycle(bo_indices, bo_sectors, bo_news, provider.list_universe())
        self.assertEqual(bo_sig.phase, MarketCyclePhase.BREAKOUT)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "bo_fm.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm = FundManagerEngine(repo=repo, orchestrator=orch)
            _, recs = orch.ensure_seeded_intelligence()
            vfv = next(r for r in recs if r.symbol == "VFV.TO")

            bo_overview = MarketOverview(
                regime=MarketRegime.RISK_ON,
                cycle_signal=bo_sig,
                macro_summary="Breakout",
                usd_cad_rate=1.395,
            )

            # Position up +22% and still near peak (no trailing stop hit) -> BREAKOUT lets winner run (buys instead of fixed +18% sell)
            winner_pos = AgentPosition(
                symbol="VFV.TO",
                name=vfv.name,
                asset_type=vfv.asset_type,
                currency=Currency.CAD,
                quantity=10.0,
                avg_cost=round(vfv.current_price / 1.22, 2),
                market_price=vfv.current_price,
                market_value=round(10.0 * vfv.current_price, 2),
                peak_price=round(vfv.current_price * 1.02, 2),  # only -2% off peak (< 8% trailing stop)
                acquired_at=utc_now() - timedelta(days=30),
            )
            agent = FundManagerAgent(
                name="돌파 추세 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=3000.0,
                total_value=round(3000.0 + winner_pos.market_value, 2),
                peak_value=round(3000.0 + winner_pos.market_value, 2),
                positions=[winner_pos],
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(agent)
            repo.save_desk_config(InstitutionalDeskConfig(trailing_stop_pct=8.0))

            prop_run = fm.decide_for_agent(agent, bo_overview, recs, 1.395)
            self.assertIsNotNone(prop_run)
            assert prop_run is not None
            self.assertEqual(prop_run["side"], OrderSide.BUY)

            # Now peak dropped by 10% (>= 8% trailing stop) -> triggers SELL trailing stop lock
            winner_pos.peak_price = round(vfv.current_price * 1.12, 2)
            prop_trail = fm.decide_for_agent(agent, bo_overview, recs, 1.395)
            self.assertIsNotNone(prop_trail)
            assert prop_trail is not None
            self.assertEqual(prop_trail["side"], OrderSide.SELL)
            self.assertIn("트레일링 스탑", prop_trail["rationale"])

            # 2. Overheat FOMO brake: cuts risky BUY budget by 50% and triggers WARN guardrail
            hot_quotes = [q.model_copy(update={"price": q.week52_high, "change_pct_3m": 24.0}) for q in provider.list_universe()]
            hot_indices = [
                MarketIndex(symbol="^GSPTSE", name="TSX", value=27000.0, change_pct=2.5, currency="CAD"),
                MarketIndex(symbol="^GSPC", name="S&P 500", value=6350.0, change_pct=2.6, currency="USD"),
                MarketIndex(symbol="^VIX", name="VIX", value=11.8, change_pct=-8.0, currency="PTS"),
            ]
            overheat_sig = evaluate_market_cycle(hot_indices, bo_sectors, bo_news, hot_quotes)
            self.assertEqual(overheat_sig.phase, MarketCyclePhase.OVERHEAT)
            self.assertTrue(overheat_sig.fomo_brake_active)

            # Guardrail WARN for OVERHEAT
            g_res, _, _ = TFSAGuardrailEvaluator().evaluate(
                quote=provider.get_quote("VFV.TO"),  # type: ignore[arg-type]
                side=OrderSide.BUY,
                quantity=5,
                estimated_price=vfv.current_price,
                usd_cad_rate=1.395,
                account=TFSAAccountSnapshot(cash_cad=5000.0, total_equity_cad=10000.0),
                settings=PortfolioSettings(),
                cycle_signal=overheat_sig,
            )
            self.assertIn("MARKET_OVERHEAT_FOMO_WARN", {i.code for i in g_res.issues})

    def test_dead_cat_bounce_downtrend_caps_breakout_surge_score(self) -> None:
        provider = MarketDataProvider(settings=Settings(MAPLE_LIVE_MARKET_DATA=False))
        # Short-term 1-day bounce even when broad benchmarks remain -15% over 3 months & off highs
        bear_quotes = [
            q.model_copy(
                update={
                    "price": round(q.week52_high * 0.80, 2),
                    "change_pct_3m": -15.0,
                    "change_pct_1d": 1.8,
                }
            )
            for q in provider.list_universe()
        ]
        bounce_indices = [
            MarketIndex(symbol="^GSPTSE", name="TSX", value=23000.0, change_pct=1.4, currency="CAD"),
            MarketIndex(symbol="^GSPC", name="S&P 500", value=5500.0, change_pct=1.6, currency="USD"),
            MarketIndex(symbol="^VIX", name="VIX", value=17.0, change_pct=-4.0, currency="PTS"),
        ]
        bo_sectors = [
            SectorTrend(sector="AI", change_pct=1.5, sentiment=Sentiment.BULLISH, driver="Bounce"),
            SectorTrend(sector="Banks", change_pct=1.1, sentiment=Sentiment.BULLISH, driver="Bounce"),
        ]
        bo_news = [
            NewsItem(title="Oversold bounce", source="Test", sentiment=Sentiment.BULLISH, summary="Rebound"),
        ]
        sig = evaluate_market_cycle(bounce_indices, bo_sectors, bo_news, bear_quotes)
        self.assertLessEqual(sig.surge_score, 55.0)
        self.assertNotEqual(sig.phase, MarketCyclePhase.BREAKOUT)


if __name__ == "__main__":
    unittest.main()
