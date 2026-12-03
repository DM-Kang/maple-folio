"""Tests for hierarchical Fund Manager Mode, Chief supervision, and live AI model sync."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import httpx

from services.api.main import create_app
from services.api.orchestrator import InvestmentOrchestrator
from services.fund_managers.engine import FundManagerEngine
from services.recommender.model_sync import AIModelRegistry
from shared.config import Settings
from shared.schemas import (
    AgentExecutionPolicy,
    AgentPersonality,
    AgentPosition,
    AgentStatus,
    AssetType,
    ChiefAgentConfig,
    ChiefDecision,
    Currency,
    DeskVerdict,
    FundManagerAgent,
    InstitutionalDeskConfig,
    OrderSide,
    utc_now,
)
from shared.storage import InvestmentRepository


class FundManagerTests(unittest.TestCase):
    """Verify dynamic model sync, Chief-subordinate consultations, and auto-suspension."""

    def test_dynamic_ai_model_sync_zero_hardcoding(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "generativelanguage.googleapis.com" in url:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                        ]
                    },
                )
            if "api.openai.com/v1/models" in url:
                return httpx.Response(
                    200,
                    json={"data": [{"id": "gpt-4.1-mini"}, {"id": "text-embedding-3-small"}]},
                )
            if "api.anthropic.com/v1/models" in url:
                return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-5"}]})
            if "/api/tags" in url:
                return httpx.Response(200, json={"models": [{"name": "qwen2.5:14b"}]})
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        settings = Settings(
            GEMINI_API_KEY="gem-key",
            OPENAI_API_KEY="oai-key",
            ANTHROPIC_API_KEY="ant-key",
            MAPLE_ALLOW_HOST_OLLAMA=True,
        )
        registry = AIModelRegistry(settings=settings, http_client=client)
        providers = {p.provider: p for p in registry.sync_all(force=True)}

        self.assertEqual(providers["gemini"].models, ["gemini-2.5-flash"])
        self.assertEqual(providers["openai"].models, ["gpt-4.1-mini"])
        self.assertEqual(providers["anthropic"].models, ["claude-sonnet-4-5"])
        self.assertEqual(providers["ollama"].models, ["qwen2.5:14b"])

    def test_chief_consultation_budget_execution_and_auto_suspension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            settings = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "fm.db", settings=settings)
            orch = InvestmentOrchestrator(repo=repo, settings=settings)
            engine = FundManagerEngine(repo=repo, orchestrator=orch)

            # Create a custom CAD agent and run a consultation + execution cycle
            agent = FundManagerAgent(
                name="테스트 CAD 매니저",
                personality=AgentPersonality.CAD_TFSA_OPTIMIZER,
                budget_currency=Currency.CAD,
                allocated_budget=2000.0,
                cash_balance=2000.0,
                total_value=2000.0,
                peak_value=2000.0,
                max_drawdown_pct=10.0,
                allowed_currencies=[Currency.CAD],
                execution_policy=AgentExecutionPolicy.PAPER_AUTONOMOUS,
            )
            repo.save_agent(agent)

            res = engine.run_cycle(agent_id=agent.agent_id)
            self.assertEqual(res["consultations_count"], 1)
            self.assertEqual(res["consultations"][0]["chief_decision"], ChiefDecision.APPROVED.value)
            self.assertTrue(res["consultations"][0]["executed"])

            updated = repo.get_agent(agent.agent_id)
            assert updated is not None
            self.assertLess(updated.cash_balance, 2000.0)
            self.assertEqual(len(updated.positions), 1)
            self.assertEqual(updated.trades_today, 1)

            # Simulate severe loss exceeding max_drawdown_pct -> Chief auto-suspends
            updated.positions[0].avg_cost = 100.0
            updated.positions[0].quantity = 18.0
            updated.cash_balance = 100.0
            updated.peak_value = 2000.0
            repo.save_agent(updated)

            sup_events = engine.supervise_all_agents()
            self.assertTrue(any(e.agent_id == agent.agent_id and e.event_type == "SUSPENDED_DRAWDOWN" for e in sup_events))
            suspended = repo.get_agent(agent.agent_id)
            assert suspended is not None
            self.assertEqual(suspended.status, AgentStatus.SUSPENDED_BY_CHIEF)

            # Suspended agent must not execute new trades
            blocked_cycle = engine.run_cycle(agent_id=agent.agent_id)
            self.assertEqual(blocked_cycle["consultations_count"], 0)

            # Simulate anomaly trade frequency breach
            agent2 = FundManagerAgent(
                name="이상행동 테스트 매니저",
                allocated_budget=2000.0,
                cash_balance=2000.0,
                total_value=2000.0,
                peak_value=2000.0,
                trades_today=99,
            )
            repo.save_agent(agent2)
            chief = ChiefAgentConfig(anomaly_max_trades_per_day=5, auto_suspend_enabled=True)
            repo.save_chief_config(chief)
            sup_events2 = engine.supervise_all_agents()
            self.assertTrue(any(e.agent_id == agent2.agent_id and e.event_type == "SUSPENDED_ANOMALY" for e in sup_events2))

    def test_fund_manager_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            settings = Settings(
                MAPLE_HOME=home,
                MAPLE_DRY_RUN=True,
                MAPLE_LIVE_MARKET_DATA=False,
                MAPLE_ALLOW_HOST_OLLAMA=False,
            )
            repo = InvestmentRepository(db_path=home / "fm_api.db", settings=settings)
            app = create_app(settings=settings, repo=repo)
            client = TestClient(app)

            models_resp = client.get("/api/ai/models")
            self.assertEqual(models_resp.status_code, 200)
            self.assertEqual(len(models_resp.json()["providers"]), 4)

            state_resp = client.get("/api/fund-managers")
            self.assertEqual(state_resp.status_code, 200)
            state_json = state_resp.json()
            self.assertGreaterEqual(len(state_json["agents"]), 3)
            self.assertIn("desk", state_json)
            self.assertIn("firm_metrics", state_json)

            # Verify PUT /api/fund-managers/desk persists institutional rules
            desk_resp = client.put(
                "/api/fund-managers/desk",
                json={
                    "firm_max_single_symbol_pct": 40.0,
                    "firm_max_volatility_pct": 30.0,
                    "max_firm_trades_per_day": 15,
                    "prefer_limit_above_cad": 500.0,
                },
            )
            self.assertEqual(desk_resp.status_code, 200)
            self.assertEqual(desk_resp.json()["firm_max_single_symbol_pct"], 40.0)

            create_resp = client.post(
                "/api/fund-managers/agents",
                json={
                    "name": "USD 모멘텀 봇",
                    "personality": "MOMENTUM_TREND",
                    "budget_currency": "USD",
                    "allocated_budget": 1200,
                    "execution_policy": "HUMAN_FINAL_GATE",
                },
            )
            self.assertEqual(create_resp.status_code, 200)
            agt_id = create_resp.json()["agent_id"]

            cycle_resp = client.post("/api/fund-managers/run-cycle", json={"agent_id": agt_id})
            self.assertEqual(cycle_resp.status_code, 200)
            c_data = cycle_resp.json()
            self.assertEqual(c_data["consultations_count"], 1)
            c0 = c_data["consultations"][0]
            self.assertTrue(c0["analyst_pitch"])
            self.assertEqual(c0["risk_verdict"], DeskVerdict.PASS.value)
            self.assertIn(c0["compliance_verdict"], {DeskVerdict.PASS.value, DeskVerdict.WARN.value})
            self.assertTrue(c0["trader_execution_plan"])

            # Because policy was HUMAN_FINAL_GATE, a PENDING_APPROVAL proposal was queued
            props = client.get("/api/orders/proposals").json()["items"]
            self.assertTrue(any(p["status"] == "PENDING_APPROVAL" for p in props))

            # Pause & delete agent
            pause_resp = client.post(
                f"/api/fund-managers/agents/{agt_id}/status",
                json={"status": "PAUSED", "reason": "Test pause"},
            )
            self.assertEqual(pause_resp.status_code, 200)
            self.assertEqual(pause_resp.json()["status"], "PAUSED")

            del_resp = client.delete(f"/api/fund-managers/agents/{agt_id}")
            self.assertEqual(del_resp.status_code, 200)

    def test_independent_risk_and_compliance_veto_blocks_even_if_cio_approves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            settings = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "veto.db", settings=settings)
            orch = InvestmentOrchestrator(repo=repo, settings=settings)
            engine = FundManagerEngine(repo=repo, orchestrator=orch)

            agent = FundManagerAgent(
                name="집중 투자 PM",
                personality=AgentPersonality.CAD_TFSA_OPTIMIZER,
                budget_currency=Currency.CAD,
                allocated_budget=2000.0,
                cash_balance=2000.0,
                total_value=2000.0,
                peak_value=2000.0,
                max_single_trade_pct=45.0,
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(agent)

            # 1. Risk Manager VETO: firm_max_single_symbol_pct set below single trade size (10%)
            repo.save_desk_config(InstitutionalDeskConfig(firm_max_single_symbol_pct=10.0))
            res1 = engine.run_cycle(agent_id=agent.agent_id)
            c1 = res1["consultations"][0]
            self.assertEqual(c1["chief_decision"], ChiefDecision.APPROVED.value)
            self.assertEqual(c1["risk_verdict"], DeskVerdict.VETO.value)
            self.assertFalse(c1["executed"])

            # 2. Compliance Officer VETO: firm daily trade limit reached
            agent_reloaded = repo.get_agent(agent.agent_id)
            assert agent_reloaded is not None
            agent_reloaded.trades_today = 2
            agent_reloaded.max_daily_trades = 10
            repo.save_agent(agent_reloaded)
            repo.save_desk_config(
                InstitutionalDeskConfig(firm_max_single_symbol_pct=60.0, max_firm_trades_per_day=2)
            )
            res2 = engine.run_cycle(agent_id=agent.agent_id)
            c2 = res2["consultations"][0]
            self.assertEqual(c2["chief_decision"], ChiefDecision.APPROVED.value)
            self.assertEqual(c2["compliance_verdict"], DeskVerdict.VETO.value)
            self.assertFalse(c2["executed"])

    def test_cra_anti_daytrading_holding_period_and_same_day_roundtrip_veto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            settings = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "cra_fm.db", settings=settings)
            orch = InvestmentOrchestrator(repo=repo, settings=settings)
            engine = FundManagerEngine(repo=repo, orchestrator=orch)
            overview, recs = orch.ensure_seeded_intelligence()
            xeqt = next(r for r in recs if r.symbol == "XEQT.TO")

            # Position acquired 2 days ago (< min_holding_days=14) with +25% gain (non-emergency profit take)
            recent_pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=xeqt.currency,
                quantity=20.0,
                avg_cost=28.0,
                market_price=xeqt.current_price,
                market_value=round(20.0 * xeqt.current_price, 2),
                acquired_at=utc_now() - timedelta(days=2),
            )
            agent = FundManagerAgent(
                name="단타 방지 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=4000.0,
                total_value=round(4000.0 + recent_pos.market_value, 2),
                peak_value=round(4000.0 + recent_pos.market_value, 2),
                positions=[recent_pos],
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(agent)
            desk = InstitutionalDeskConfig(min_holding_days=14, max_firm_trades_per_30d=12)
            repo.save_desk_config(desk)

            # 1. PM itself skips short-term profit-taking SELL (< 14 days held)
            prop = engine.decide_for_agent(agent, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop)
            assert prop is not None
            self.assertEqual(prop["side"], OrderSide.BUY)

            # 2. Compliance Officer independently VETOes a premature SELL (< 14 days held)
            firm_metrics = engine.compute_firm_metrics(overview.usd_cad_rate)
            self.assertIn("firm_trades_30d", firm_metrics)
            verdict_hold, msg_hold = engine.compliance_officer_review(
                desk,
                agent,
                {
                    "symbol": "XEQT.TO",
                    "side": OrderSide.SELL,
                    "currency": Currency.CAD,
                    "is_emergency_stop_loss": False,
                },
                firm_metrics,
                xeqt,
            )
            self.assertEqual(verdict_hold, DeskVerdict.VETO)
            self.assertIn("최소 보유 기준", msg_hold)

            # 3. Execute 1 BUY cycle, then verify Compliance Officer VETOes same-day SELL round-trip
            res = engine.run_cycle(agent_id=agent.agent_id)
            executed_c = next(c for c in res["consultations"] if c["executed"])
            verdict_rt, msg_rt = engine.compliance_officer_review(
                desk,
                agent,
                {
                    "symbol": executed_c["symbol"],
                    "side": OrderSide.SELL,
                    "currency": Currency(executed_c["currency"]),
                    "is_emergency_stop_loss": False,
                },
                engine.compute_firm_metrics(overview.usd_cad_rate),
                next(r for r in recs if r.symbol == executed_c["symbol"]),
            )
            self.assertEqual(verdict_rt, DeskVerdict.VETO)
            self.assertIn("반대 매매", msg_rt)

    def test_preset_manager_catalog_and_one_click_hire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "presets.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Ensure starter 3 seeded first, then inspect 8 presets
            client.get("/api/fund-managers")
            p_res = client.get("/api/fund-managers/presets")
            self.assertEqual(p_res.status_code, 200)
            presets = p_res.json()["presets"]
            self.assertEqual(len(presets), 8)
            self.assertEqual(sum(1 for p in presets if p["already_added"]), 3)

            # One-click hire CAD TFSA Optimizer preset
            add1 = client.post("/api/fund-managers/presets/cad_tfsa_optimizer/add")
            self.assertEqual(add1.status_code, 200)
            self.assertEqual(add1.json()["personality"], "CAD_TFSA_OPTIMIZER")

            # Batch add remaining 4 presets without duplicating existing 4
            add_rest = client.post("/api/fund-managers/presets/add-all-missing")
            self.assertEqual(add_rest.status_code, 200)
            self.assertEqual(add_rest.json()["added_count"], 4)
            self.assertEqual(len(client.get("/api/fund-managers").json()["agents"]), 8)

    def test_ai_conviction_gate_rejects_and_reduces_position_size(self) -> None:
        class StubRegistry(AIModelRegistry):
            def __init__(self, settings: Settings, response_map: dict[str, str]) -> None:
                super().__init__(settings=settings)
                self.response_map = response_map

            def generate_text(self, provider: str, model: str, prompt: str, max_tokens: int = 220) -> str:
                return self.response_map.get(model, "")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "ai_gate.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)

            # 1. Chief AI returns REJECT with low confidence -> blocks trade even when quantitative score passes
            stub_reject = StubRegistry(
                cfg,
                {"gemini-2.5-pro": '{"decision":"REJECT","confidence":35,"reason":"단기 악재로 매수 보류"}'},
            )
            fm1 = FundManagerEngine(repo=repo, orchestrator=orch, model_registry=stub_reject)
            repo.save_chief_config(
                ChiefAgentConfig(
                    ai_provider="gemini",
                    ai_model="gemini-2.5-pro",
                    ai_conviction_gate_enabled=True,
                    ai_min_conviction=60.0,
                )
            )
            agent = FundManagerAgent(
                name="AI 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=3000.0,
                cash_balance=3000.0,
                total_value=3000.0,
                peak_value=3000.0,
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(agent)
            res_rej = fm1.run_cycle(agent_id=agent.agent_id)
            c_rej = res_rej["consultations"][0]
            self.assertEqual(c_rej["chief_decision"], ChiefDecision.REJECTED.value)
            self.assertFalse(c_rej["executed"])

            # 2. Chief AI returns REDUCE_50 -> halves requested quantity and approves
            stub_half = StubRegistry(
                cfg,
                {"gemini-2.5-pro": '{"decision":"REDUCE_50","confidence":72,"reason":"변동성으로 비중 절반 축소"}'},
            )
            fm2 = FundManagerEngine(repo=repo, orchestrator=orch, model_registry=stub_half)
            overview, recs = orch.ensure_seeded_intelligence()
            prop = fm2.decide_for_agent(agent, overview, recs, overview.usd_cad_rate)
            assert prop is not None
            orig_qty = prop["quantity"]
            dec, msg = fm2.chief_consult(agent, repo.get_chief_config(), prop, overview)
            self.assertEqual(dec, ChiefDecision.APPROVED)
            self.assertIn("50% 축소 승인", msg)
            if orig_qty >= 2.0:
                self.assertEqual(prop["quantity"], float(int(orig_qty // 2)))

            # 3. Subordinate PM AI returning HOLD skips candidate
            stub_pm_hold = StubRegistry(
                cfg,
                {"gemini-2.5-flash": '{"decision":"HOLD","confidence":40,"reason":"관망 유지"}'},
            )
            fm3 = FundManagerEngine(repo=repo, orchestrator=orch, model_registry=stub_pm_hold)
            agent.ai_provider = "gemini"
            agent.ai_model = "gemini-2.5-flash"
            self.assertIsNone(fm3.decide_for_agent(agent, overview, recs, overview.usd_cad_rate))

    def test_dashboard_ai_credentials_encrypt_save_and_live_sync(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "generativelanguage.googleapis.com" in url and "key=AIza-dashboard-secret" in url:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            return httpx.Response(401)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False, MAPLE_ALLOW_HOST_OLLAMA=False)
            repo = InvestmentRepository(db_path=home / "ai_creds.db", settings=cfg)
            mock_reg = AIModelRegistry(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)), repo=repo)
            app = create_app(settings=cfg, repo=repo, model_registry=mock_reg)
            client = TestClient(app)

            # Initially not configured
            init_c = client.get("/api/ai/credentials").json()
            self.assertFalse(init_c["gemini_api_key_set"])

            # Save key via dashboard API -> encrypted, sanitized in response, and immediately synced!
            put_res = client.put("/api/ai/credentials", json={"gemini_api_key": "AIza-dashboard-secret"})
            self.assertEqual(put_res.status_code, 200)
            body = put_res.json()
            self.assertTrue(body["credentials"]["gemini_api_key_set"])
            self.assertNotIn("AIza-dashboard-secret", put_res.text)
            gem = next(p for p in body["providers"] if p["provider"] == "gemini")
            self.assertEqual(gem["status"], "synced")
            self.assertEqual(gem["models"], ["gemini-2.5-flash", "gemini-2.5-pro"])

            # Clear Gemini key
            clr = client.put("/api/ai/credentials", json={"clear_gemini": True})
            self.assertEqual(clr.status_code, 200)
            self.assertFalse(clr.json()["credentials"]["gemini_api_key_set"])

    def test_chief_periodic_talent_review_fires_underperformer_and_discovers_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "talent.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Seed 2 healthy active PMs + 1 aged underperforming PM (-8.5%, 14 days old)
            for idx in range(2):
                repo.save_agent(
                    FundManagerAgent(
                        name=f"우수 PM {idx + 1}",
                        personality=AgentPersonality.BALANCED,
                        budget_currency=Currency.CAD,
                        allocated_budget=3000.0,
                        cash_balance=3150.0,
                        total_value=3150.0,
                        peak_value=3150.0,
                        return_pct=5.0,
                    )
                )
            loser = FundManagerAgent(
                name="부진 PM",
                personality=AgentPersonality.AGGRESSIVE,
                budget_currency=Currency.CAD,
                allocated_budget=2000.0,
                cash_balance=1830.0,
                total_value=1830.0,
                peak_value=2000.0,
                return_pct=-8.5,
                created_at=utc_now() - timedelta(days=14),
            )
            repo.save_agent(loser)
            repo.save_chief_config(
                ChiefAgentConfig(
                    talent_review_enabled=True,
                    talent_review_interval_hours=24,
                    fire_return_threshold_pct=-5.0,
                    fire_min_age_days=7,
                    min_active_agents=2,
                    auto_discover_presets=True,
                )
            )

            # Run talent review -> fires '부진 PM', auto-hires a replacement PM (keeps 3 agents), discovers new PM & Team presets
            rev_res = client.post("/api/fund-managers/chief/talent-review")
            self.assertEqual(rev_res.status_code, 200)
            rev = rev_res.json()
            self.assertTrue(rev["ran"])
            self.assertEqual(rev["fired_count"], 1)
            self.assertEqual(rev["fired_agents"][0]["name"], "부진 PM")
            self.assertIsNone(repo.get_agent(loser.agent_id))
            self.assertEqual(rev["hired_count"], 1)
            self.assertEqual(len(repo.list_agents()), 3)
            self.assertIsNotNone(rev["discovered_preset"])

            # Verify live Smart Handover: healthy CAD ETF is handed over in-kind while deep-loss position is liquidated
            fired_live = FundManagerAgent(
                name="현물 인계 테스트 부진 PM",
                personality=AgentPersonality.AGGRESSIVE,
                budget_currency=Currency.CAD,
                allocated_budget=2500.0,
                cash_balance=500.0,
                total_value=1700.0,
                peak_value=2500.0,
                return_pct=-12.0,
                created_at=utc_now() - timedelta(days=14),
                positions=[
                    AgentPosition(
                        symbol="XEQT.TO",
                        name="iShares Core Equity ETF Portfolio",
                        asset_type=AssetType.ETF,
                        currency=Currency.CAD,
                        quantity=20.0,
                        avg_cost=30.0,
                        market_price=34.25,
                        market_value=685.0,
                        acquired_at=utc_now() - timedelta(days=4),
                    ),
                    AgentPosition(
                        symbol="VFV.TO",
                        name="Vanguard S&P 500 Index ETF",
                        asset_type=AssetType.ETF,
                        currency=Currency.CAD,
                        quantity=2.0,
                        avg_cost=180.0,
                        market_price=140.0,
                        market_value=280.0,
                        acquired_at=utc_now() - timedelta(days=4),
                    ),
                ],
            )
            repo.save_agent(fired_live)
            rev2_res = client.post("/api/fund-managers/chief/talent-review")
            self.assertEqual(rev2_res.status_code, 200)
            rev2 = rev2_res.json()
            self.assertEqual(rev2["hired_count"], 1)
            hired_info = rev2["hired_agents"][0]
            self.assertIn("XEQT.TO", hired_info["handed_over_symbols"])
            self.assertIn("VFV.TO", hired_info["liquidated_symbols"])
            successor = repo.get_agent(hired_info["agent_id"])
            assert successor is not None
            self.assertEqual([p.symbol for p in successor.positions], ["XEQT.TO"])
            self.assertGreater(successor.cash_balance, 500.0)
            self.assertIsNotNone(rev["discovered_team_preset"])
            disc_id = rev["discovered_preset"]["preset_id"]
            disc_team_id = rev["discovered_team_preset"]["team_id"]

            # Discovered PM preset appears in preset catalog, can be hired and deleted
            presets = client.get("/api/fund-managers/presets").json()["presets"]
            disc_entry = next(p for p in presets if p["preset_id"] == disc_id)
            self.assertTrue(disc_entry["discovered_by_chief"])

            del_p = client.delete(f"/api/fund-managers/presets/{disc_id}")
            self.assertEqual(del_p.status_code, 200)

            # Discovered Team preset appears in team_presets, can be applied and deleted
            fm_state = client.get("/api/fund-managers").json()
            disc_team = next(t for t in fm_state["team_presets"] if t["team_id"] == disc_team_id)
            self.assertTrue(disc_team["discovered_by_chief"])

            applied = client.post(
                f"/api/fund-managers/team-presets/{disc_team_id}/apply",
                json={"total_budget_cad": 10000.0, "mode": "add"},
            )
            self.assertEqual(applied.status_code, 200)

            del_tp = client.delete(f"/api/fund-managers/team-presets/{disc_team_id}")
            self.assertEqual(del_tp.status_code, 200)

            # Non-forced review immediately afterward skips because interval has not elapsed
            from services.api.orchestrator import InvestmentOrchestrator
            from services.fund_managers.engine import FundManagerEngine
            eng = FundManagerEngine(repo=repo, orchestrator=InvestmentOrchestrator(repo=repo, settings=cfg))
            self.assertFalse(eng.run_talent_review(force=False)["ran"])

    def test_team_presets_apply_and_preserve_ai_models(self) -> None:
        """Applying a team preset scales budgets, updates Chief/Desk risk, and keeps AI models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = InvestmentRepository(Path(tmpdir) / "team_presets.db")
            cfg = Settings(db_path=Path(tmpdir) / "team_presets.db")
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Configure custom AI models for Chief, Desk Analyst, and an existing subordinate agent
            chief_resp = client.get("/api/fund-managers").json()["chief"]
            chief_resp["ai_provider"] = "gemini"
            chief_resp["ai_model"] = "neon-medium"
            client.put("/api/fund-managers/chief", json=chief_resp)

            desk_resp = client.get("/api/fund-managers").json()["desk"]
            desk_resp["research_analyst"]["ai_provider"] = "gemini"
            desk_resp["research_analyst"]["ai_model"] = "neon-medium"
            client.put("/api/fund-managers/desk", json=desk_resp)

            client.post(
                "/api/fund-managers/agents",
                json={
                    "name": "Existing AI PM",
                    "personality": "BALANCED",
                    "ai_provider": "gemini",
                    "ai_model": "hydrogen-high",
                    "budget_currency": "CAD",
                    "allocated_budget": 3000.0,
                },
            )

            # List team presets and confirm all 5 curated teams exist
            list_res = client.get("/api/fund-managers/team-presets")
            self.assertEqual(list_res.status_code, 200)
            teams = list_res.json()["team_presets"]
            self.assertGreaterEqual(len(teams), 5)
            team_ids = {t["team_id"] for t in teams}
            self.assertTrue(
                {
                    "capital_shield",
                    "balanced_core",
                    "high_alpha_growth",
                    "tfsa_tax_free_income",
                    "all_weather_barbell",
                }.issubset(team_ids)
            )

            # Apply Capital Shield team with 20,000 CAD budget
            apply_res = client.post(
                "/api/fund-managers/team-presets/capital_shield/apply",
                json={"total_budget_cad": 20000.0},
            )
            self.assertEqual(apply_res.status_code, 200)
            payload = apply_res.json()
            self.assertEqual(payload["team"]["team_id"], "capital_shield")
            self.assertEqual(payload["chief"]["strictness"], "STRICT")
            self.assertEqual(payload["chief"]["global_max_drawdown_pct"], 5.0)
            self.assertEqual(payload["chief"]["ai_provider"], "gemini")
            self.assertEqual(payload["chief"]["ai_model"], "neon-medium")
            self.assertEqual(payload["desk"]["trailing_stop_pct"], 4.0)
            self.assertEqual(payload["desk"]["research_analyst"]["ai_provider"], "gemini")
            self.assertEqual(payload["desk"]["research_analyst"]["ai_model"], "neon-medium")
            self.assertEqual(len(payload["agents"]), 3)
            self.assertTrue(all(a["ai_provider"] == "gemini" and a["ai_model"] == "hydrogen-high" for a in payload["agents"]))
            self.assertAlmostEqual(sum(a["allocated_budget"] for a in payload["agents"]), 20000.0, delta=5.0)

            # Apply High Alpha Growth team (includes USD manager -> converted at mock FX rate)
            alpha_res = client.post(
                "/api/fund-managers/team-presets/high_alpha_growth/apply",
                json={"total_budget_cad": 10000.0},
            )
            self.assertEqual(alpha_res.status_code, 200)
            alpha_payload = alpha_res.json()
            self.assertEqual(alpha_payload["chief"]["strictness"], "FLEXIBLE")
            self.assertEqual(alpha_payload["chief"]["global_max_drawdown_pct"], 22.0)
            self.assertEqual(alpha_payload["desk"]["trailing_stop_pct"], 14.0)
            self.assertEqual(len(alpha_payload["agents"]), 3)
            self.assertTrue(all(a["ai_provider"] == "gemini" and a["ai_model"] == "hydrogen-high" for a in alpha_payload["agents"]))

            # Unknown team preset returns 404
            missing_res = client.post(
                "/api/fund-managers/team-presets/does_not_exist/apply",
                json={"total_budget_cad": 10000.0},
            )
            self.assertEqual(missing_res.status_code, 404)

    def test_multi_team_concurrent_operation_isolation_and_lifecycle(self) -> None:
        """Multiple preset teams can run concurrently with independent risk limits & controls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = InvestmentRepository(Path(tmpdir) / "multi_team.db")
            cfg = Settings(db_path=Path(tmpdir) / "multi_team.db")
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Configure subordinate AI model to verify concurrent teams inherit it
            client.post(
                "/api/fund-managers/agents",
                json={
                    "name": "Seed AI PM",
                    "personality": "BALANCED",
                    "ai_provider": "gemini",
                    "ai_model": "hydrogen-high",
                    "budget_currency": "CAD",
                    "allocated_budget": 1000.0,
                },
            )

            # Reset/replace with Capital Shield Team #1
            t1_res = client.post(
                "/api/fund-managers/team-presets/capital_shield/apply",
                json={"total_budget_cad": 12000.0, "mode": "replace"},
            )
            self.assertEqual(t1_res.status_code, 200)
            t1 = t1_res.json()["team"]

            # Add High Alpha Growth Team concurrently (mode="add")
            t2_res = client.post(
                "/api/fund-managers/team-presets/high_alpha_growth/apply",
                json={"total_budget_cad": 8000.0, "mode": "add"},
            )
            self.assertEqual(t2_res.status_code, 200)
            t2 = t2_res.json()["team"]
            self.assertNotEqual(t1["team_instance_id"], t2["team_instance_id"])

            # Both teams and all 6 subordinate agents are active simultaneously
            teams_res = client.get("/api/fund-managers/teams")
            self.assertEqual(teams_res.status_code, 200)
            teams = teams_res.json()["teams"]
            self.assertEqual(len(teams), 2)
            state_agents = client.get("/api/fund-managers").json()["agents"]
            self.assertEqual(len(state_agents), 6)
            self.assertTrue(
                all(a["ai_provider"] == "gemini" and a["ai_model"] == "hydrogen-high" for a in state_agents)
            )
            # Concurrent team risk parameters stay isolated per team
            by_id = {x["team_instance_id"]: x for x in teams}
            self.assertEqual(by_id[t1["team_instance_id"]]["strictness"], "STRICT")
            self.assertEqual(by_id[t1["team_instance_id"]]["max_drawdown_pct"], 5.0)
            self.assertEqual(by_id[t2["team_instance_id"]]["strictness"], "FLEXIBLE")
            self.assertEqual(by_id[t2["team_instance_id"]]["max_drawdown_pct"], 22.0)

            # Pause team 1 -> only team 1 and its 3 agents pause; team 2 remains active
            pause_res = client.post(
                f"/api/fund-managers/teams/{t1['team_instance_id']}/status",
                json={"status": "PAUSED"},
            )
            self.assertEqual(pause_res.status_code, 200)
            self.assertEqual(pause_res.json()["updated_agents"], 3)
            after_pause_agents = client.get("/api/fund-managers").json()["agents"]
            t1_statuses = {a["status"] for a in after_pause_agents if a["team_id"] == t1["team_instance_id"]}
            t2_statuses = {a["status"] for a in after_pause_agents if a["team_id"] == t2["team_instance_id"]}
            self.assertEqual(t1_statuses, {"PAUSED"})
            self.assertEqual(t2_statuses, {"ACTIVE"})

            # Run cycle scoped to team 2 only -> only team 2 consultations appear
            cyc_res = client.post(f"/api/fund-managers/teams/{t2['team_instance_id']}/run-cycle")
            self.assertEqual(cyc_res.status_code, 200)
            consults = cyc_res.json()["consultations"]
            self.assertTrue(all(c["team_id"] == t2["team_instance_id"] for c in consults))

            # Disband team 1 -> team 2 and its 3 agents stay intact
            del_res = client.delete(f"/api/fund-managers/teams/{t1['team_instance_id']}")
            self.assertEqual(del_res.status_code, 200)
            rem_teams = client.get("/api/fund-managers/teams").json()["teams"]
            self.assertEqual([t["team_instance_id"] for t in rem_teams], [t2["team_instance_id"]])
            rem_agents = client.get("/api/fund-managers").json()["agents"]
            self.assertEqual(len(rem_agents), 3)
            self.assertTrue(all(a["team_id"] == t2["team_instance_id"] for a in rem_agents))

    def test_default_gemini_4_models_and_thinking_level_payload(self) -> None:
        """Defaults use Gemini 4 Neon/Hydrogen with thinkingLevel sent to Gemini API."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = InvestmentRepository(Path(tmpdir) / "defaults.db")
            cfg = Settings(db_path=Path(tmpdir) / "defaults.db")
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            state = client.get("/api/fund-managers").json()
            self.assertEqual(state["chief"]["ai_provider"], "gemini")
            self.assertEqual(state["chief"]["ai_model"], "gemini-4-neon:medium")
            self.assertEqual(state["desk"]["research_analyst"]["ai_provider"], "gemini")
            self.assertEqual(state["desk"]["research_analyst"]["ai_model"], "gemini-4-neon:medium")
            self.assertTrue(
                all(
                    a["ai_provider"] == "gemini" and a["ai_model"] == "gemini-4-hydrogen:high"
                    for a in state["agents"]
                )
            )

            captured: dict[str, object] = {}

            def handler(request: httpx.Request) -> httpx.Response:
                if request.method == "GET" and "models?" in str(request.url):
                    return httpx.Response(
                        200,
                        json={
                            "models": [
                                {"name": "models/gemini-4-neon", "supportedGenerationMethods": ["generateContent"]},
                                {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                            ]
                        },
                    )
                if request.method == "POST" and ":generateContent" in str(request.url):
                    import json as _json
                    captured["url"] = str(request.url)
                    captured["body"] = _json.loads(request.content.decode("utf-8"))
                    return httpx.Response(
                        200,
                        json={"candidates": [{"content": {"parts": [{"text": "OK"}]}}]},
                    )
                return httpx.Response(404)

            transport = httpx.MockTransport(handler)
            mock_cfg = Settings(
                db_path=Path(tmpdir) / "defaults.db",
                GEMINI_API_KEY="test-gem-key",
            )
            reg = AIModelRegistry(settings=mock_cfg, http_client=httpx.Client(transport=transport))
            synced = {p.provider: p for p in reg.sync_all(force=True)}
            self.assertIn("gemini-4-neon:medium", synced["gemini"].models)
            self.assertIn("gemini-4-hydrogen:high", synced["gemini"].models)

            reply = reg.generate_text("gemini", "gemini-4-neon:medium", "test prompt")
            self.assertEqual(reply, "OK")
            self.assertIn("/models/gemini-4-neon:generateContent", str(captured["url"]))
            self.assertEqual(
                captured["body"]["generationConfig"]["thinkingConfig"],
                {"thinkingLevel": "MEDIUM"},
            )

    def test_cra_early_exit_exception_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "early_exc.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            engine = FundManagerEngine(repo=repo, orchestrator=orch)
            overview, recs = orch.ensure_seeded_intelligence()
            xeqt = next(r for r in recs if r.symbol == "XEQT.TO")

            desk = InstitutionalDeskConfig(min_holding_days=14, max_firm_trades_per_30d=12)
            repo.save_desk_config(desk)

            # 1) +27% surge after 2 days (qty=10) -> 35% partial take-profit SELL (qty=3.0) & compliance PASS
            surge_pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=xeqt.currency,
                quantity=10.0,
                avg_cost=round(xeqt.current_price / 1.27, 4),
                market_price=xeqt.current_price,
                market_value=round(10.0 * xeqt.current_price, 2),
                peak_price=xeqt.current_price,
                acquired_at=utc_now() - timedelta(days=2),
            )
            ag_surge = FundManagerAgent(
                name="급등 예외 테스트 PM",
                personality=AgentPersonality.AGGRESSIVE,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=4000.0,
                total_value=round(4000.0 + surge_pos.market_value, 2),
                peak_value=round(4000.0 + surge_pos.market_value, 2),
                positions=[surge_pos],
                allowed_currencies=[Currency.CAD],
            )
            repo.save_agent(ag_surge)
            prop_surge = engine.decide_for_agent(ag_surge, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop_surge)
            assert prop_surge is not None
            self.assertEqual(prop_surge["side"], OrderSide.SELL)
            self.assertEqual(prop_surge["quantity"], 3.0)
            self.assertTrue(prop_surge["is_holding_exception"])
            self.assertIn("급등 부분 익절 예외", prop_surge["rationale"])
            v_surge, _ = engine.compliance_officer_review(
                desk, ag_surge, prop_surge, engine.compute_firm_metrics(overview.usd_cad_rate), xeqt
            )
            self.assertEqual(v_surge, DeskVerdict.PASS)

            # 2) Peak +16% then -11% drop after 2 days -> 50% protective SELL
            peak_pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=xeqt.currency,
                quantity=10.0,
                avg_cost=round(xeqt.current_price / 1.0324, 4),
                market_price=xeqt.current_price,
                market_value=round(10.0 * xeqt.current_price, 2),
                peak_price=round(xeqt.current_price / 0.89, 4),
                acquired_at=utc_now() - timedelta(days=2),
            )
            ag_peak = FundManagerAgent(
                name="고점 하락 보호 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=4000.0,
                total_value=round(4000.0 + peak_pos.market_value, 2),
                peak_value=round(4000.0 + peak_pos.market_value, 2),
                positions=[peak_pos],
                allowed_currencies=[Currency.CAD],
            )
            prop_peak = engine.decide_for_agent(ag_peak, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop_peak)
            assert prop_peak is not None
            self.assertEqual(prop_peak["side"], OrderSide.SELL)
            self.assertEqual(prop_peak["quantity"], 5.0)
            self.assertTrue(prop_peak["is_holding_exception"])
            self.assertIn("수익보호 예외", prop_peak["rationale"])

            # 3) Single-day flash crash (-8.5% 1d change, -4% PnL) after 2 days -> 50% emergency SELL
            from unittest.mock import patch

            xeqt_q = orch.market_provider.get_quote("XEQT.TO")
            assert xeqt_q is not None
            crashed_q = xeqt_q.model_copy(update={"change_pct_1d": -8.5})
            flash_pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=xeqt.currency,
                quantity=10.0,
                avg_cost=round(xeqt.current_price / 0.96, 4),
                market_price=xeqt.current_price,
                market_value=round(10.0 * xeqt.current_price, 2),
                peak_price=round(xeqt.current_price / 0.96, 4),
                acquired_at=utc_now() - timedelta(days=2),
            )
            ag_flash = FundManagerAgent(
                name="단일일 급락 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=4000.0,
                total_value=round(4000.0 + flash_pos.market_value, 2),
                peak_value=round(4000.0 + flash_pos.market_value, 2),
                positions=[flash_pos],
                allowed_currencies=[Currency.CAD],
            )
            with patch.object(orch.market_provider, "get_quote", return_value=crashed_q):
                prop_flash = engine.decide_for_agent(ag_flash, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop_flash)
            assert prop_flash is not None
            self.assertEqual(prop_flash["side"], OrderSide.SELL)
            self.assertEqual(prop_flash["quantity"], 5.0)
            self.assertTrue(prop_flash["is_emergency_stop_loss"])
            self.assertTrue(prop_flash["is_holding_exception"])
            self.assertIn("서킷브레이커 예외", prop_flash["rationale"])

            # 4) Concentration drift (weight >= 40%, +18% gain) after 2 days -> 30% trim SELL
            conc_pos = AgentPosition(
                symbol="XEQT.TO",
                name=xeqt.name,
                asset_type=xeqt.asset_type,
                currency=xeqt.currency,
                quantity=100.0,
                avg_cost=round(xeqt.current_price / 1.18, 4),
                market_price=xeqt.current_price,
                market_value=round(100.0 * xeqt.current_price, 2),
                peak_price=xeqt.current_price,
                acquired_at=utc_now() - timedelta(days=2),
            )
            ag_conc = FundManagerAgent(
                name="편중 리밸런싱 테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=5000.0,
                cash_balance=1000.0,
                total_value=round(1000.0 + conc_pos.market_value, 2),
                peak_value=round(1000.0 + conc_pos.market_value, 2),
                positions=[conc_pos],
                allowed_currencies=[Currency.CAD],
            )
            prop_conc = engine.decide_for_agent(ag_conc, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop_conc)
            assert prop_conc is not None
            self.assertEqual(prop_conc["side"], OrderSide.SELL)
            self.assertEqual(prop_conc["quantity"], 30.0)
            self.assertTrue(prop_conc["is_holding_exception"])
            self.assertIn("편중 급팽창 리밸런싱 예외", prop_conc["rationale"])

            # 5) Cooldown & +5% step gate: same-day trim blocked; next-day +2% blocked; next-day +6% allowed
            surge_pos.last_partial_trim_at = utc_now()
            surge_pos.last_partial_trim_price = xeqt.current_price
            prop_same_day = engine.decide_for_agent(ag_surge, overview, recs, overview.usd_cad_rate)
            if prop_same_day is not None:
                self.assertNotEqual(prop_same_day["side"], OrderSide.SELL)

            surge_pos.last_partial_trim_at = utc_now() - timedelta(days=1)
            surge_pos.last_partial_trim_price = round(xeqt.current_price / 1.02, 4)  # only +2% above last trim
            prop_small_step = engine.decide_for_agent(ag_surge, overview, recs, overview.usd_cad_rate)
            if prop_small_step is not None:
                self.assertNotEqual(prop_small_step["side"], OrderSide.SELL)

            surge_pos.last_partial_trim_price = round(xeqt.current_price / 1.06, 4)  # +6% >= +5% step
            prop_next_step = engine.decide_for_agent(ag_surge, overview, recs, overview.usd_cad_rate)
            self.assertIsNotNone(prop_next_step)
            assert prop_next_step is not None
            self.assertEqual(prop_next_step["side"], OrderSide.SELL)
            self.assertIn("급등 부분 익절 예외", prop_next_step["rationale"])


if __name__ == "__main__":
    unittest.main()
