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

    def test_live_engine_mtm_urgent_reasons_and_talent_review_stale_guard(self) -> None:
        from types import SimpleNamespace
        from services.fund_managers.engine import collect_hybrid_urgent_reasons

        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)

        pos_etf = AgentPosition(
            symbol="XEI.TO",
            name="High Dividend ETF",
            asset_type=AssetType.ETF,
            currency=Currency.CAD,
            quantity=10.0,
            avg_cost=40.0,
            market_price=40.48,
            market_value=404.80,
        )
        ag = FundManagerAgent(
            agent_id="ag_live_guard",
            name="Live PM",
            allocated_budget=5000.0,
            cash_balance=4000.0,
            positions=[pos_etf],
        )
        self.repo.save_agent(ag)

        # Fallback symbol should not overwrite healthy mark_to_market price or fire urgent trigger
        orch.market_provider.last_fallback_symbols = {"XEI.TO"}
        stale_quote = SimpleNamespace(symbol="XEI.TO", price=28.95)
        with patch.object(orch.market_provider, "get_quote", return_value=stale_quote):
            fm.mark_to_market(ag, usd_cad_rate=1.42)
        self.assertAlmostEqual(ag.positions[0].market_price, 40.48)

        reasons = collect_hybrid_urgent_reasons(
            agents=[ag],
            overview=self._dummy_overview(),
            quote_map={"XEI.TO": stale_quote},
            last_market_phase="NEUTRAL",
            price_move_trigger_pct=3.0,
            last_step_prices={"XEI.TO": 40.48},
            fallback_symbols={"XEI.TO"},
        )
        self.assertEqual(reasons, [])

        # Live talent review skips when entire market feed fell back to BASELINE_FALLBACK
        with (
            patch.object(orch, "ensure_seeded_intelligence", return_value=(self._dummy_overview(), [])),
            patch.object(orch.market_provider, "list_universe", return_value=[]),
        ):
            orch.market_provider.last_data_source = "BASELINE_FALLBACK"
            res = fm.run_talent_review(force=False)
        self.assertFalse(res["ran"])
        self.assertEqual(res.get("reason"), "stale_market_data")

    def test_step_forward_tracks_last_dividend_at_without_duplicate_accrual(self) -> None:
        from datetime import timedelta

        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        lab = PaperTradingLab(repo=self.repo, orchestrator=orch, fm_engine=fm)

        pos = AgentPosition(
            symbol="XEI.TO",
            name="High Dividend ETF",
            asset_type=AssetType.ETF,
            currency=Currency.CAD,
            quantity=100.0,
            avg_cost=40.0,
            market_price=40.0,
            market_value=4000.0,
        )
        ag = FundManagerAgent(
            agent_id="ag_div",
            name="Div PM",
            allocated_budget=5000.0,
            cash_balance=1000.0,
            positions=[pos],
        )
        start_dt = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
        sess = PaperTestSession(
            name="Div Check",
            cycles_run=1,
            started_at=start_dt,
            last_usd_fee_at=start_dt,
            paper_agents=[ag],
        )
        lab._save_active_session(sess)

        from shared.schemas import AssetQuote

        q = AssetQuote(
            symbol="XEI.TO",
            name="High Dividend ETF",
            exchange="TSX",
            asset_type=AssetType.ETF,
            currency=Currency.CAD,
            sector="Dividend",
            price=40.0,
            week52_low=35.0,
            week52_high=42.0,
            dividend_yield_pct=5.0,
        )
        t1 = start_dt + timedelta(days=10)
        t2 = t1 + timedelta(seconds=10)

        with (
            patch.object(orch, "ensure_seeded_intelligence", return_value=(self._dummy_overview(), [])),
            patch.object(orch.market_provider, "list_universe", return_value=[q]),
            patch.object(fm, "decide_for_agent", return_value=None),
            patch.object(fm, "supervise_agent"),
            patch("services.fund_managers.paper_lab.utc_now", return_value=t1),
        ):
            s1 = lab.step_forward_session(sess.session_id)
        div_after_10d = s1.total_dividends_cad
        self.assertGreater(div_after_10d, 5.0)

        # Second step just 10s later with 0 trades must NOT re-credit another 10 days of dividends
        with (
            patch.object(orch, "ensure_seeded_intelligence", return_value=(self._dummy_overview(), [])),
            patch.object(orch.market_provider, "list_universe", return_value=[q]),
            patch.object(fm, "decide_for_agent", return_value=None),
            patch.object(fm, "supervise_agent"),
            patch("services.fund_managers.paper_lab.utc_now", return_value=t2),
        ):
            s2 = lab.step_forward_session(sess.session_id)
        self.assertAlmostEqual(s2.total_dividends_cad, div_after_10d, places=2)

    def test_cio_replacement_prefers_compatible_currency_and_asset_mandate(self) -> None:
        cio_cad_etf_preset = {
            "name": "CIO CAD ETF Shield",
            "discovered_by_chief": True,
            "allowed_currencies": [Currency.CAD],
            "allowed_asset_types": [AssetType.ETF],
        }
        multi_growth_preset = {
            "name": "North America Multi-Asset Growth",
            "discovered_by_chief": False,
            "allowed_currencies": [Currency.CAD, Currency.USD],
            "allowed_asset_types": [AssetType.ETF, AssetType.STOCK],
        }
        held_usd_stocks = [
            AgentPosition(
                symbol="CRCT",
                name="Cricut",
                asset_type=AssetType.STOCK,
                currency=Currency.USD,
                quantity=50.0,
                avg_cost=9.8,
                market_price=9.9,
                market_value=495.0,
            ),
            AgentPosition(
                symbol="CHTR",
                name="Charter",
                asset_type=AssetType.STOCK,
                currency=Currency.USD,
                quantity=3.0,
                avg_cost=173.0,
                market_price=174.0,
                market_value=522.0,
            ),
        ]

        # When firing a USD/STOCK growth PM holding USD stocks, compatible USD+STOCK preset wins over CIO CAD/ETF preset
        chosen_growth = FundManagerEngine.select_compatible_replacement_preset(
            candidates=[cio_cad_etf_preset, multi_growth_preset],
            used_names={"Fired Momentum PM"},
            fired_name="Fired Momentum PM",
            held_positions=held_usd_stocks,
            fired_allowed_currencies=[Currency.CAD, Currency.USD],
            fired_allowed_asset_types=[AssetType.ETF, AssetType.STOCK],
        )
        self.assertEqual(chosen_growth["name"], "North America Multi-Asset Growth")

        # When firing a CAD/ETF PM holding XEI.TO, CIO-discovered CAD/ETF preset is still preferred
        held_cad_etf = [
            AgentPosition(
                symbol="XEI.TO",
                name="High Dividend ETF",
                asset_type=AssetType.ETF,
                currency=Currency.CAD,
                quantity=20.0,
                avg_cost=40.0,
                market_price=40.4,
                market_value=808.0,
            ),
        ]
        chosen_cad = FundManagerEngine.select_compatible_replacement_preset(
            candidates=[cio_cad_etf_preset, multi_growth_preset],
            used_names={"Fired CAD PM"},
            fired_name="Fired CAD PM",
            held_positions=held_cad_etf,
            fired_allowed_currencies=[Currency.CAD],
            fired_allowed_asset_types=[AssetType.ETF],
        )
        self.assertEqual(chosen_cad["name"], "CIO CAD ETF Shield")

    def test_gemini_thinking_output_extraction_llm_discovery_after_pool_and_auto_launch(self) -> None:
        from fastapi.testclient import TestClient
        from services.api.main import create_app
        from services.fund_managers.engine import _TEAM_DISCOVERY_ARCHETYPES, _MAX_DISCOVERED_TEAM_PRESETS
        from services.recommender.model_sync import AIModelRegistry

        captured: dict[str, object] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            import json as _json
            captured["body"] = _json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "internal chain-of-thought reasoning", "thought": True},
                                    {
                                        "text": '{"name":"AI 동적 방어 알파 팀","subtitle":"테스트 팀","risk_profile":"MEDIUM","description":"테스트","members":[{"preset_id":"core_conservative","weight":0.5},{"preset_id":"na_growth","weight":0.5}],"discovery_rationale":"LLM 발굴"}'
                                    },
                                ]
                            }
                        }
                    ]
                },
            )

        cfg = Settings(
            MAPLE_HOME=self.home,
            MAPLE_DRY_RUN=True,
            MAPLE_LIVE_MARKET_DATA=False,
            MAPLE_ALLOW_HOST_OLLAMA=False,
            GEMINI_API_KEY="test-key",
        )
        reg = AIModelRegistry(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(_handler)))
        out = reg.generate_text("gemini", "gemini-4-neon:medium", "test", max_tokens=240)
        self.assertNotIn("internal chain-of-thought", out)
        self.assertIn("AI 동적 방어 알파 팀", out)
        self.assertGreaterEqual(captured["body"]["generationConfig"]["maxOutputTokens"], 1024)

        # Even when all built-in team archetypes are already discovered, LLM discovery adds a new team up to cap
        repo = InvestmentRepository(db_path=self.home / "auto_launch.db", settings=cfg)
        app = create_app(settings=cfg, repo=repo)
        client = TestClient(app)
        pre_built = [
            {
                "team_id": f"cio_team_{a['base_id']}",
                "name": a["name"],
                "subtitle": a["subtitle"],
                "risk_profile": a["risk_profile"],
                "description": a["description"],
                "members": list(a["members"]),
                "chief_overrides": dict(a["chief_overrides"]),
                "desk_overrides": dict(a["desk_overrides"]),
                "discovered_by_chief": True,
                "discovery_rationale": "seeded",
            }
            for a in _TEAM_DISCOVERY_ARCHETYPES
        ]
        repo.set_runtime_setting("fm_discovered_team_presets", __import__("json").dumps(pre_built, ensure_ascii=False))

        # Start 1 existing live paper session so auto-launch activates
        start_res = client.post("/api/fund-managers/paper-test/start", json={"team_preset_id": "capital_shield"})
        self.assertEqual(start_res.status_code, 200)

        with patch.object(AIModelRegistry, "generate_text", return_value=out):
            rev = client.post("/api/fund-managers/chief/talent-review")
        self.assertEqual(rev.status_code, 200)
        body = rev.json()
        self.assertIsNotNone(body.get("discovered_team_preset"))
        self.assertEqual(body["discovered_team_preset"]["name"], "AI 동적 방어 알파 팀")
        self.assertTrue(body.get("paper_auto_launched"))

        paper_state = client.get("/api/fund-managers/paper-test").json()
        team_names = {s["team_name"] for s in paper_state["active_sessions"]}
        self.assertIn("AI 동적 방어 알파 팀", team_names)

        # Verify _MAX_DISCOVERED_TEAM_PRESETS cap stops further discovery once reached
        capped = pre_built + [dict(pre_built[0], team_id=f"extra_{i}", name=f"Extra {i}") for i in range(_MAX_DISCOVERED_TEAM_PRESETS)]
        repo.set_runtime_setting("fm_discovered_team_presets", __import__("json").dumps(capped[:_MAX_DISCOVERED_TEAM_PRESETS], ensure_ascii=False))
        orch = InvestmentOrchestrator(repo=repo, settings=cfg)
        fm = FundManagerEngine(repo=repo, orchestrator=orch, model_registry=reg)
        self.assertIsNone(fm.discover_new_team_preset(repo.get_chief_config(), self._dummy_overview()))

    def test_held_screener_symbols_fetched_live_and_growth_scoring_plus_breakout_cash_rotation(self) -> None:
        from shared.schemas import (
            AgentPersonality,
            MarketCyclePhase,
            MarketOverview,
            MarketRegime,
            MarketSignalAssessment,
            Recommendation,
            RecommendationAction,
            ScoreBreakdown,
        )

        # 1. Held screener symbol absent from baseline/screener still gets stubbed & fetched live
        ag_hold = FundManagerAgent(
            agent_id="ag_hold",
            name="Growth PM",
            allocated_budget=5000.0,
            cash_balance=1000.0,
            positions=[
                AgentPosition(
                    symbol="ADT",
                    name="ADT Inc.",
                    asset_type=AssetType.STOCK,
                    currency=Currency.USD,
                    quantity=50.0,
                    avg_cost=8.0,
                    market_price=8.0,
                    market_value=400.0,
                )
            ],
        )
        sess_hold = PaperTestSession(name="Held Screener Test", paper_agents=[ag_hold])
        self.repo.set_runtime_setting(
            "fm_paper_active_sessions",
            __import__("json").dumps([sess_hold.model_dump(mode="json")]),
        )

        mp = MarketDataProvider(settings=self.settings, http_client=_FailingHttpClient(fail=False), repo=self.repo)
        with patch.object(mp, "_discover_live_market_candidates", return_value=[]):
            merged = mp._merged_universe_dicts(include_live_screener=True)
        adt_stubs = [m for m in merged if m["symbol"] == "ADT"]
        self.assertEqual(len(adt_stubs), 1)
        self.assertFalse(bool(adt_stubs[0].get("_from_screener")))

        # 2. AGGRESSIVE scoring ranks rebounding NVDA/QQQM higher than low-vol defensive FTS.TO
        orch = InvestmentOrchestrator(repo=self.repo, settings=self.settings)
        fm = FundManagerEngine(repo=self.repo, orchestrator=orch)
        ag_growth = FundManagerAgent(
            agent_id="ag_g",
            name="Growth",
            personality=AgentPersonality.AGGRESSIVE,
            allocated_budget=5000.0,
            cash_balance=5000.0,
        )
        rec_nvda = Recommendation(
            symbol="NVDA", name="NVIDIA", exchange="NASDAQ", asset_type=AssetType.STOCK,
            currency=Currency.USD, sector="Semiconductors", current_price=145.0, change_pct_1d=12.15,
            score=52.0, action=RecommendationAction.WATCH,
            breakdown=ScoreBreakdown(technical=40.0, fundamental=64.0, sentiment=84.0, tfsa_efficiency=88.0, risk_quality=0.0),
            rationale="test",
        )
        rec_fts = Recommendation(
            symbol="FTS.TO", name="Fortis", exchange="TSX", asset_type=AssetType.STOCK,
            currency=Currency.CAD, sector="Utilities", current_price=60.0, change_pct_1d=-0.2,
            score=68.0, action=RecommendationAction.BUY,
            breakdown=ScoreBreakdown(technical=55.0, fundamental=70.0, sentiment=60.0, tfsa_efficiency=96.0, risk_quality=80.0),
            rationale="test",
        )
        self.assertGreater(
            fm._personality_adjusted_score(ag_growth, rec_nvda),
            fm._personality_adjusted_score(ag_growth, rec_fts),
        )

        # CAD_TFSA_OPTIMIZER in CDR team boosts NVDA.NE
        ag_cdr = FundManagerAgent(
            agent_id="ag_cdr",
            name="CAD Optimizer",
            team_name="캐나다 CDR 환율제로 빅테크 팀",
            personality=AgentPersonality.CAD_TFSA_OPTIMIZER,
            allocated_budget=5000.0,
            cash_balance=5000.0,
        )
        rec_nvda_ne = rec_nvda.model_copy(update={"symbol": "NVDA.NE", "currency": Currency.CAD, "score": 71.7})
        self.assertGreater(fm._personality_adjusted_score(ag_cdr, rec_nvda_ne), 85.0)

        # 3. BREAKOUT cash-ETF rotation for BALANCED PM with low cash, skipped for CONSERVATIVE PM
        from datetime import timedelta
        from shared.schemas import utc_now
        cash_pos = AgentPosition(
            symbol="CASH.TO", name="Cash ETF", asset_type=AssetType.FUND,
            currency=Currency.CAD, quantity=20.0, avg_cost=50.0, market_price=50.0, market_value=1000.0,
            acquired_at=utc_now() - timedelta(days=2),
        )
        ag_bal = FundManagerAgent(
            agent_id="ag_bal", name="Balanced", personality=AgentPersonality.BALANCED,
            allocated_budget=5000.0, cash_balance=100.0, total_value=1100.0, positions=[cash_pos],
        )
        ag_cons = FundManagerAgent(
            agent_id="ag_cons", name="Conservative", personality=AgentPersonality.CONSERVATIVE,
            allocated_budget=5000.0, cash_balance=100.0, total_value=1100.0, positions=[cash_pos.model_copy(deep=True)],
        )
        ov_breakout = MarketOverview(
            regime=MarketRegime.NEUTRAL,
            macro_summary="Breakout",
            usd_cad_rate=1.44,
            cycle_signal=MarketSignalAssessment(phase=MarketCyclePhase.BREAKOUT, surge_score=87.0, crash_risk_score=20.0),
        )
        with patch.object(orch.market_provider, "get_quote", return_value=None):
            prop_bal = fm.decide_for_agent(ag_bal, ov_breakout, [rec_nvda_ne], 1.44)
            prop_cons = fm.decide_for_agent(ag_cons, ov_breakout, [rec_nvda_ne], 1.44)
        self.assertIsNotNone(prop_bal)
        self.assertEqual(prop_bal["side"].value, "SELL")
        self.assertEqual(prop_bal["symbol"], "CASH.TO")
        self.assertTrue(prop_bal["is_holding_exception"])
        self.assertTrue(prop_cons is None or prop_cons["symbol"] != "CASH.TO")


if __name__ == "__main__":
    unittest.main()
