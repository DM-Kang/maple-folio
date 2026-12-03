"""Tests for Fund Manager Paper Test Lab: live forward, historical replay, adaptive learning, and reports."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from services.api.main import create_app
from shared.config import Settings
from shared.schemas import PortfolioSettings
from shared.storage import InvestmentRepository


class PaperTestLabTests(unittest.TestCase):
    """Verify sandbox isolation, historical replay report, learning feedback loop, and markdown export."""

    def test_historical_replay_generates_report_updates_learning_and_exports_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_replay.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            replay = client.post(
                "/api/fund-managers/paper-test/replay",
                json={
                    "name": "30일 고속 시뮬레이션",
                    "initial_capital_cad": 10000,
                    "days": 30,
                    "benchmark_symbol": "XEQT.TO",
                    "apply_learning": True,
                },
            )
            self.assertEqual(replay.status_code, 200)
            data = replay.json()
            sess = data["session"]
            rep = data["report"]
            mem = data["learning_memory"]

            self.assertEqual(sess["status"], "COMPLETED")
            self.assertEqual(sess["mode"], "HISTORICAL_REPLAY")
            self.assertGreaterEqual(len(sess["equity_curve"]), 5)
            self.assertIn(rep["readiness_verdict"], {"READY", "CAUTION", "NOT_READY"})
            self.assertGreaterEqual(len(rep["agent_summaries"]), 3)
            self.assertTrue(rep["markdown_report"])
            self.assertEqual(mem["sessions_learned"], 1)

            # Confirm real/live order proposal queue remained completely untouched
            self.assertEqual(len(repo.list_proposals()), 0)

            # Confirm Markdown report export returns 200
            md_res = client.get(f"/api/fund-managers/paper-test/reports/{sess['session_id']}/markdown")
            self.assertEqual(md_res.status_code, 200)
            self.assertIn("MapleFolio 펀드매니저 모의투자 종료 리포트", md_res.text)

    def test_live_forward_paper_test_lifecycle_and_learning_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_live.db", settings=cfg)
            repo.save_portfolio_settings(PortfolioSettings(dry_run=False, live_trading_enabled=True))
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            start_res = client.post(
                "/api/fund-managers/paper-test/start",
                json={"name": "실시간 포워드 테스트", "initial_capital_cad": 12000, "benchmark_symbol": "XEQT.TO"},
            )
            self.assertEqual(start_res.status_code, 200)
            self.assertEqual(start_res.json()["status"], "RUNNING")

            step_res = client.post("/api/fund-managers/paper-test/step")
            self.assertEqual(step_res.status_code, 200)
            self.assertEqual(step_res.json()["cycles_run"], 1)
            self.assertGreaterEqual(len(step_res.json()["trades"]), 1)

            # Ensure zero live/real order proposals leaked to production queue
            self.assertEqual(len(repo.list_proposals()), 0)

            fin_res = client.post("/api/fund-managers/paper-test/finish", json={"apply_learning": True})
            self.assertEqual(fin_res.status_code, 200)
            self.assertEqual(fin_res.json()["session"]["status"], "COMPLETED")
            self.assertEqual(fin_res.json()["learning_memory"]["sessions_learned"], 1)

            # Toggle learning off & reset works cleanly
            tog = client.put("/api/fund-managers/paper-test/learning", json={"enabled": False})
            self.assertEqual(tog.status_code, 200)
            self.assertFalse(tog.json()["enabled"])

            rst = client.post("/api/fund-managers/paper-test/learning/reset")
            self.assertEqual(rst.status_code, 200)
            self.assertEqual(rst.json()["sessions_learned"], 0)

    def test_strict_readiness_never_marks_negative_return_ready_and_supports_250d_replay(self) -> None:
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import PaperEquityPoint, PaperTestModeType, PaperTestSession, PaperTestStatus

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_strict.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm)

            # Negative return + negative Sharpe even with positive alpha must NOT get READY
            neg_sess = PaperTestSession(
                name="하락장 방어 테스트",
                mode=PaperTestModeType.HISTORICAL_REPLAY,
                status=PaperTestStatus.COMPLETED,
                initial_capital_cad=10000.0,
                current_equity_cad=9837.0,
                peak_equity_cad=10100.0,
                max_drawdown_pct=3.5,
                cycles_run=60,
                equity_curve=[
                    PaperEquityPoint(label="D1", equity_cad=10000.0, benchmark_cad=10000.0),
                    PaperEquityPoint(label="D2", equity_cad=9900.0, benchmark_cad=9700.0),
                    PaperEquityPoint(label="D3", equity_cad=9837.0, benchmark_cad=9587.0),
                ],
            )
            rep = lab._build_report(neg_sess, ["테스트 교훈"])
            self.assertLess(rep.total_return_pct, 0.0)
            self.assertGreater(rep.alpha_pct, 0.0)
            self.assertNotEqual(rep.readiness_verdict, "READY")

            # 250-day API replay works end-to-end
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)
            r250 = client.post(
                "/api/fund-managers/paper-test/replay",
                json={"name": "250일 검증", "initial_capital_cad": 10000, "days": 250},
            )
            self.assertEqual(r250.status_code, 200)
            self.assertEqual(r250.json()["session"]["status"], "COMPLETED")

    def test_per_team_and_all_teams_paper_replay_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_multi_team.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Single preset team replay test
            single = client.post(
                "/api/fund-managers/paper-test/replay",
                json={
                    "name": "원금보장팀 검증",
                    "initial_capital_cad": 10000,
                    "days": 30,
                    "team_preset_id": "capital_shield",
                },
            )
            self.assertEqual(single.status_code, 200)
            self.assertEqual(single.json()["session"]["team_id"], "preset:capital_shield")
            self.assertEqual(single.json()["session"]["team_name"], "원금보장 안정형 팀")
            single_rep = single.json()["report"]
            self.assertTrue(len(single_rep["symbol_summaries"]) >= 1)
            self.assertTrue(any(a["traded_symbols"] for a in single_rep["agent_summaries"]))
            self.assertIn("## 팀 투자 종목별 요약", single_rep["markdown_report"])

            # Launch 2 concurrent active teams and compare them in batch
            client.post(
                "/api/fund-managers/team-presets/capital_shield/apply",
                json={"total_budget_cad": 10000, "mode": "replace"},
            )
            client.post(
                "/api/fund-managers/team-presets/high_alpha_growth/apply",
                json={"total_budget_cad": 10000, "mode": "add"},
            )
            cmp_active = client.post(
                "/api/fund-managers/paper-test/replay-all-teams",
                json={"initial_capital_cad": 10000, "days": 30, "scope": "auto"},
            )
            self.assertEqual(cmp_active.status_code, 200)
            self.assertEqual(cmp_active.json()["scope"], "active")
            self.assertEqual(len(cmp_active.json()["results"]), 2)
            self.assertEqual(cmp_active.json()["results"][0]["rank"], 1)

            # Batch compare all 5 curated presets
            cmp_presets = client.post(
                "/api/fund-managers/paper-test/replay-all-teams",
                json={"initial_capital_cad": 10000, "days": 30, "scope": "presets"},
            )
            self.assertEqual(cmp_presets.status_code, 200)
            self.assertEqual(cmp_presets.json()["scope"], "presets")
            self.assertEqual(len(cmp_presets.json()["results"]), 5)
            # Persisted in paper-test overview state across refresh
            overview = client.get("/api/fund-managers/paper-test").json()
            self.assertEqual(len(overview["last_team_comparison"]["results"]), 5)

    def test_concurrent_multi_team_live_forward_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_multi_live.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Start 2 preset teams simultaneously in live forward paper mode
            s1 = client.post(
                "/api/fund-managers/paper-test/start",
                json={"name": "안정팀 라이브", "initial_capital_cad": 10000, "team_preset_id": "capital_shield"},
            )
            s2 = client.post(
                "/api/fund-managers/paper-test/start",
                json={"name": "공격팀 라이브", "initial_capital_cad": 10000, "team_preset_id": "high_alpha_growth"},
            )
            self.assertEqual(s1.status_code, 200)
            self.assertEqual(s2.status_code, 200)
            id1 = s1.json()["session_id"]
            id2 = s2.json()["session_id"]
            self.assertNotEqual(id1, id2)

            ov = client.get("/api/fund-managers/paper-test").json()
            self.assertEqual(len(ov["active_sessions"]), 2)

            # Step all concurrent live sessions together
            step_all = client.post("/api/fund-managers/paper-test/step-all")
            self.assertEqual(step_all.status_code, 200)
            self.assertEqual(step_all.json()["count"], 2)
            self.assertTrue(all(x["cycles_run"] == 1 for x in step_all.json()["sessions"]))

            # Finish only session 1 -> session 2 stays active!
            fin1 = client.post("/api/fund-managers/paper-test/finish", json={"session_id": id1, "apply_learning": False})
            self.assertEqual(fin1.status_code, 200)
            self.assertEqual(fin1.json()["session"]["session_id"], id1)
            ov2 = client.get("/api/fund-managers/paper-test").json()
            self.assertEqual([x["session_id"] for x in ov2["active_sessions"]], [id2])

            # Finish remaining via finish-all -> ranked comparison returned and zero active remain
            fin_all = client.post("/api/fund-managers/paper-test/finish-all", json={"apply_learning": True})
            self.assertEqual(fin_all.status_code, 200)
            self.assertEqual(len(fin_all.json()["results"]), 1)
            ov3 = client.get("/api/fund-managers/paper-test").json()
            self.assertEqual(ov3["active_sessions"], [])
            self.assertIsNone(ov3["active_session"])

    def test_yearly_stress_test_with_time_decay_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_yearly.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            res = client.post(
                "/api/fund-managers/paper-test/yearly-stress-test",
                json={
                    "start_year": 2018,
                    "end_year": 2022,
                    "initial_capital_cad": 10000,
                    "benchmark_symbol": "XEQT.TO",
                    "team_preset_id": "balanced_core",
                    "apply_learning": True,
                    "use_time_decay": True,
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["years_tested"], 5)
            self.assertEqual([r["year"] for r in data["results"]], [2018, 2019, 2020, 2021, 2022])
            self.assertTrue(data["use_time_decay"])
            self.assertEqual(data["learning_memory"]["sessions_learned"], 5)
            # Time-decay weights increase monotonically toward end_year
            weights = [r["learning_weight"] for r in data["results"]]
            self.assertEqual(weights, sorted(weights))
            self.assertEqual(weights[-1], 1.0)
            # Persisted in paper-test overview state
            ov = client.get("/api/fund-managers/paper-test").json()
            self.assertEqual(ov["last_yearly_stress"]["years_tested"], 5)

    def test_scheduled_periodic_auto_learning_respects_interval(self) -> None:
        from datetime import timedelta
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import utc_now

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_sched.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Configure weekly auto-learning (7d interval, 30d window) via API
            upd = client.put(
                "/api/fund-managers/paper-test/learning",
                json={
                    "enabled": True,
                    "auto_learn_enabled": True,
                    "auto_learn_interval_days": 7,
                    "auto_learn_window_days": 30,
                    "auto_learn_benchmark": "XEQT.TO",
                },
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["auto_learn_interval_days"], 7)

            # Manual immediate trigger runs cleanly and stamps last_auto_learned_at
            now_res = client.post("/api/fund-managers/paper-test/learning/run-now")
            self.assertEqual(now_res.status_code, 200)
            self.assertTrue(now_res.json()["ran"])
            self.assertTrue(now_res.json()["learning_memory"]["last_auto_learned_at"])

            # Non-forced call right afterward skips because 7-day interval has not elapsed
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=FundManagerEngine(repo=repo, orchestrator=orch))
            skipped = lab.run_scheduled_learning(force=False)
            self.assertFalse(skipped["ran"])
            self.assertEqual(skipped["reason"], "interval_not_elapsed")

            # Rewind last_auto_learned_at by 8 days -> next non-forced scheduler check runs automatically
            mem = lab.get_learning_memory()
            mem.last_auto_learned_at = utc_now() - timedelta(days=8)
            lab.save_learning_memory(mem)
            ran_due = lab.run_scheduled_learning(force=False)
            self.assertTrue(ran_due["ran"])

    def test_hybrid_auto_step_regular_interval_and_urgent_crash_trigger(self) -> None:
        from datetime import datetime, timedelta, timezone
        from zoneinfo import ZoneInfo
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import MarketCyclePhase

        et_tz = ZoneInfo("America/Toronto")
        # Fixed trading day: Wednesday 10:00 ET, and off-hours: Wednesday 22:00 ET & Saturday 14:00 ET
        wed_open_utc = datetime(2026, 11, 25, 10, 0, tzinfo=et_tz).astimezone(timezone.utc)
        wed_night_utc = datetime(2026, 11, 25, 22, 0, tzinfo=et_tz).astimezone(timezone.utc)
        sat_afternoon_utc = datetime(2026, 11, 28, 14, 0, tzinfo=et_tz).astimezone(timezone.utc)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_hybrid.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Configure hybrid auto-step via API (market_hours_only=True, 360m regular, 15m urgent cooldown, 3% trigger)
            put_res = client.put(
                "/api/fund-managers/paper-test/auto-step",
                json={
                    "enabled": True,
                    "market_hours_only": True,
                    "regular_interval_minutes": 360,
                    "urgent_cooldown_minutes": 15,
                    "price_move_trigger_pct": 3.0,
                },
            )
            self.assertEqual(put_res.status_code, 200)
            self.assertTrue(put_res.json()["market_hours_only"])
            self.assertEqual(put_res.json()["regular_interval_minutes"], 360)

            # Start 2 concurrent preset teams
            client.post("/api/fund-managers/paper-test/start", json={"team_preset_id": "capital_shield"})
            client.post("/api/fund-managers/paper-test/start", json={"team_preset_id": "high_alpha_growth"})

            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=FundManagerEngine(repo=repo, orchestrator=orch))

            # Overnight or weekend evaluations must skip AI step cleanly when market_hours_only=True
            night_skip = lab.evaluate_and_step_auto(now_override=wed_night_utc)
            self.assertFalse(night_skip["stepped"])
            self.assertEqual(night_skip["reason"], "market_closed")

            weekend_skip = lab.evaluate_and_step_auto(now_override=sat_afternoon_utc)
            self.assertFalse(weekend_skip["stepped"])
            self.assertEqual(weekend_skip["reason"], "market_closed")

            # If last_step_at was yesterday afternoon (2 hours before 10:00 ET open = 15h ago? No, say 20:00 ET yesterday, or 15:50 ET yesterday -> < 360m? No, 15:50 ET is 18h10m before 10:00 ET, or even if regular interval were 1440m, opening bell triggers!)
            asc = lab.get_auto_step_config()
            asc.regular_interval_minutes = 720
            asc.last_step_at = wed_open_utc - timedelta(hours=4)  # e.g. 06:00 ET (< open_today_utc 09:30 ET)
            lab.save_auto_step_config(asc)

            # At 10:00 ET market open, triggers immediately because last_step_at < open_today_utc even with 720m interval
            first = lab.evaluate_and_step_auto(now_override=wed_open_utc)
            self.assertTrue(first["stepped"])
            self.assertEqual(first["count"], 2)
            self.assertIn("장 시작", first["trigger"])

            # Immediate re-evaluation 5m later in calm market updates MTM only and skips LLM step
            second = lab.evaluate_and_step_auto(now_override=wed_open_utc + timedelta(minutes=5))
            self.assertFalse(second["stepped"])
            self.assertTrue(second["mtm_updated"])
            self.assertEqual(second["reason"], "interval_not_elapsed")

            # After 20m (> urgent cooldown 15m) during market hours, simulate sudden CRASH signal -> urgent trigger fires immediately
            ov, recs = orch.ensure_seeded_intelligence()
            ov.cycle_signal.phase = MarketCyclePhase.CRASH
            ov.cycle_signal.crash_risk_score = 85.0
            orch.ensure_seeded_intelligence = lambda: (ov, recs)  # type: ignore[method-assign]

            urgent = lab.evaluate_and_step_auto(now_override=wed_open_utc + timedelta(minutes=20))
            self.assertTrue(urgent["stepped"])
            self.assertIn("긴급 대응", urgent["trigger"])

    def test_live_and_paper_share_hybrid_market_hours_scheduler(self) -> None:
        from datetime import datetime, timedelta, timezone
        from zoneinfo import ZoneInfo
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from shared.schemas import MarketCyclePhase

        et_tz = ZoneInfo("America/Toronto")
        wed_open_utc = datetime(2026, 11, 25, 10, 0, tzinfo=et_tz).astimezone(timezone.utc)
        wed_night_utc = datetime(2026, 11, 25, 22, 0, tzinfo=et_tz).astimezone(timezone.utc)
        sat_afternoon_utc = datetime(2026, 11, 28, 14, 0, tzinfo=et_tz).astimezone(timezone.utc)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "live_hybrid.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            client.put(
                "/api/fund-managers/paper-test/auto-step",
                json={
                    "enabled": True,
                    "market_hours_only": True,
                    "regular_interval_minutes": 360,
                    "urgent_cooldown_minutes": 15,
                    "price_move_trigger_pct": 3.0,
                },
            )
            chief = repo.get_chief_config()
            chief.fund_manager_mode_enabled = True
            repo.save_chief_config(chief)

            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            fm_engine.ensure_default_team()

            # Weekend & overnight live evaluations skip AI run_cycle cleanly
            night = fm_engine.evaluate_and_run_live_cycle(now_override=wed_night_utc)
            self.assertFalse(night["ran"])
            self.assertEqual(night["reason"], "market_closed")

            weekend = fm_engine.evaluate_and_run_live_cycle(now_override=sat_afternoon_utc)
            self.assertFalse(weekend["ran"])
            self.assertEqual(weekend["reason"], "market_closed")

            # Market open catch-up runs cycle immediately
            opened = fm_engine.evaluate_and_run_live_cycle(now_override=wed_open_utc)
            self.assertTrue(opened["ran"])
            self.assertIn("장 시작", opened["trigger"])

            # Calm re-evaluation 5m later runs zero-cost supervision only and skips AI cycle
            calm = fm_engine.evaluate_and_run_live_cycle(now_override=wed_open_utc + timedelta(minutes=5))
            self.assertFalse(calm["ran"])
            self.assertTrue(calm["mtm_updated"])
            self.assertEqual(calm["reason"], "interval_not_elapsed")

            # After 20m (> 15m cooldown), CRASH phase shift triggers immediate live cycle
            ov, recs = orch.ensure_seeded_intelligence()
            ov.cycle_signal.phase = MarketCyclePhase.CRASH
            ov.cycle_signal.crash_risk_score = 88.0
            orch.ensure_seeded_intelligence = lambda: (ov, recs)  # type: ignore[method-assign]

            urgent = fm_engine.evaluate_and_run_live_cycle(now_override=wed_open_utc + timedelta(minutes=20))
            self.assertTrue(urgent["ran"])
            self.assertIn("긴급 대응", urgent["trigger"])

    def test_paper_step_applies_chief_drawdown_auto_suspension_like_live(self) -> None:
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import AgentPosition, AgentStatus, AssetType, Currency

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_sup.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess = lab.start_session(name="감독 테스트", initial_capital_cad=10000.0, team_preset_id="capital_shield")
            target_ag = sess.paper_agents[0]
            # Simulate severe loss breaching drawdown limit on sandboxed paper agent clone
            target_ag.cash_balance = 100.0
            target_ag.peak_value = target_ag.allocated_budget
            target_ag.positions = [
                AgentPosition(
                    symbol="XEQT.TO",
                    name="iShares Core Equity ETF",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=1.0,
                    avg_cost=target_ag.allocated_budget * 0.9,
                    market_price=30.0,
                    market_value=30.0,
                    unrealized_pnl=-1000.0,
                )
            ]
            lab._save_active_session(sess)

            real_events_before = len(repo.list_supervision_events(50))
            stepped = lab.step_forward_session(sess.session_id)
            self.assertIsNotNone(stepped)
            assert stepped is not None
            self.assertEqual(stepped.paper_agents[0].status, AgentStatus.SUSPENDED_BY_CHIEF)
            self.assertIn("최대 허용 손실폭 초과", stepped.paper_agents[0].suspended_reason)
            # Confirm sandbox isolation: no supervision events polluted the live repository
            self.assertEqual(len(repo.list_supervision_events(50)), real_events_before)

    def test_team_diversification_prevents_single_symbol_concentration(self) -> None:
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_div.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess = lab.start_session(name="분산투자 테스트", initial_capital_cad=10000.0, team_preset_id="high_alpha_growth")
            for _ in range(3):
                sess = lab.step_forward_session(sess.session_id)
                assert sess is not None

            usd_cad = orch.market_provider.get_usd_cad_rate()
            metrics = lab._compute_paper_firm_metrics(sess.paper_agents, usd_cad)
            sym_pcts = metrics["symbol_exposure_pct"]
            self.assertGreaterEqual(len(sym_pcts), 2, f"Expected diversified holdings >= 2 symbols, got {sym_pcts}")
            self.assertLessEqual(
                max(sym_pcts.values()),
                30.5,
                f"Single symbol concentration exceeded 30.5% cap: {sym_pcts}",
            )
            for ag in sess.paper_agents:
                for pos in ag.positions:
                    if pos.symbol == "CASH.TO":
                        continue
                    held_val = fm_engine._quote_price_in_currency(
                        pos.market_value, pos.currency, ag.budget_currency, usd_cad
                    )
                    if ag.total_value > 0:
                        self.assertLessEqual(
                            (held_val / ag.total_value) * 100.0,
                            30.5,
                            f"PM {ag.name} over-concentrated in {pos.symbol}: {held_val}/{ag.total_value}",
                        )

    def test_paper_session_auto_fires_and_replaces_underperforming_pm(self) -> None:
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import AgentPosition, AgentStatus, AssetType, Currency

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_replace.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess = lab.start_session(name="모의 교체 테스트", initial_capital_cad=10000.0, team_preset_id="capital_shield")
            loser = sess.paper_agents[0]
            orig_name = loser.name
            loser.status = AgentStatus.SUSPENDED_BY_CHIEF
            loser.cash_balance = 500.0
            loser.peak_value = loser.allocated_budget
            loser.positions = [
                AgentPosition(
                    symbol="XEQT.TO",
                    name="iShares Core Equity ETF",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=10.0,
                    avg_cost=100.0,
                    market_price=34.25,
                    market_value=342.5,
                    unrealized_pnl=-657.5,
                )
            ]
            loser.total_value = 842.5
            loser.return_pct = -81.28
            lab._save_active_session(sess)

            live_agents_before = len(repo.list_agents())
            rep = lab.run_paper_talent_review()
            self.assertTrue(rep["ran"])
            self.assertEqual(rep["replaced_count"], 1)
            self.assertEqual(rep["replacements"][0]["fired_agent"], orig_name)

            updated = lab.get_active_session(sess.session_id)
            assert updated is not None
            self.assertEqual(len(updated.paper_agents), len(sess.paper_agents))
            self.assertNotEqual(updated.paper_agents[0].name, orig_name)
            self.assertEqual(updated.paper_agents[0].status, AgentStatus.ACTIVE)
            self.assertEqual(updated.paper_agents[0].positions, [])
            # Verify no pollution of live agents
            self.assertEqual(len(repo.list_agents()), live_agents_before)

    def test_urgent_auto_step_ignores_stale_daily_gain_enforces_daily_cap_and_steps_only_affected_team(self) -> None:
        from datetime import datetime, timedelta, timezone
        from zoneinfo import ZoneInfo
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import AgentPosition, AssetType, Currency, PaperAutoStepConfig

        et_tz = ZoneInfo("America/Toronto")
        wed_open = datetime(2026, 11, 25, 10, 0, tzinfo=et_tz).astimezone(timezone.utc)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_urgent_fix.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess_a = lab.start_session(name="A팀", initial_capital_cad=10000.0, team_preset_id="high_alpha_growth")
            sess_b = lab.start_session(name="B팀", initial_capital_cad=10000.0, team_preset_id="capital_shield")

            # Give Team A XEQT.TO with avg_cost 34.25 and Team B CASH.TO
            sess_a.paper_agents[0].positions = [
                AgentPosition(
                    symbol="XEQT.TO",
                    name="XEQT",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=10.0,
                    avg_cost=34.25,
                    market_price=34.25,
                    market_value=342.5,
                )
            ]
            sess_b.paper_agents[0].positions = [
                AgentPosition(
                    symbol="CASH.TO",
                    name="CASH",
                    asset_type=AssetType.FUND,
                    currency=Currency.CAD,
                    quantity=10.0,
                    avg_cost=50.0,
                    market_price=50.0,
                    market_value=500.0,
                )
            ]
            lab._save_active_sessions([sess_a, sess_b])

            # Seed quote where change_pct_1d is +90% (already priced in at entry), but price vs last_step_prices only +0.3%
            quotes = orch.market_provider.list_universe()
            for q in quotes:
                if q.symbol == "XEQT.TO":
                    q.price = 34.35
                    q.change_pct_1d = 90.0
            orch.market_provider.list_universe = lambda: quotes  # type: ignore[method-assign]

            ov_now, _ = orch.ensure_seeded_intelligence()
            asc = PaperAutoStepConfig(
                enabled=True,
                market_hours_only=True,
                regular_interval_minutes=360,
                urgent_cooldown_minutes=60,
                max_urgent_steps_per_day=2,
                price_move_trigger_pct=3.0,
                last_step_at=wed_open,
                last_market_phase=ov_now.cycle_signal.phase.value,
                urgent_steps_today=0,
                urgent_steps_date=wed_open.astimezone(et_tz).strftime("%Y-%m-%d"),
                last_step_prices={"XEQT.TO": 34.25, "CASH.TO": 50.0},
            )
            lab.save_auto_step_config(asc)

            # 1. Stale +90% change_pct_1d must NOT re-trigger urgent step when incremental delta is +0.3%
            calm = lab.evaluate_and_step_auto(now_override=wed_open + timedelta(minutes=70))
            self.assertFalse(calm["stepped"])
            self.assertEqual(calm["reason"], "interval_not_elapsed")

            # 2. +5% incremental move on XEQT.TO after 60m cooldown -> steps ONLY Team A (Team B untouched)
            for q in quotes:
                if q.symbol == "XEQT.TO":
                    q.price = 36.00
            urgent1 = lab.evaluate_and_step_auto(now_override=wed_open + timedelta(minutes=75))
            self.assertTrue(urgent1["stepped"])
            self.assertEqual(urgent1["count"], 1)
            self.assertEqual(lab.get_active_session(sess_a.session_id).cycles_run, 1)  # type: ignore[union-attr]
            self.assertEqual(lab.get_active_session(sess_b.session_id).cycles_run, 0)  # type: ignore[union-attr]

            # 3. Once urgent_steps_today reaches max_urgent_steps_per_day (2), further spikes are blocked
            asc2 = lab.get_auto_step_config()
            asc2.urgent_steps_today = 2
            lab.save_auto_step_config(asc2)
            for q in quotes:
                if q.symbol == "XEQT.TO":
                    q.price = 38.50
            capped = lab.evaluate_and_step_auto(now_override=wed_open + timedelta(minutes=150))
            self.assertFalse(capped["stepped"])
            self.assertEqual(capped["reason"], "interval_not_elapsed")

    def test_paper_smart_handover_preserves_healthy_positions_and_liquidates_losers(self) -> None:
        from datetime import timedelta
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import AgentPosition, AgentStatus, AssetType, Currency, utc_now

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_handover.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess = lab.start_session(name="현물 인계 테스트", initial_capital_cad=10000.0, team_preset_id="capital_shield")
            loser = sess.paper_agents[0]
            orig_name = loser.name
            orig_acq = utc_now() - timedelta(days=5)
            loser.status = AgentStatus.SUSPENDED_BY_CHIEF
            loser.cash_balance = 400.0
            loser.positions = [
                # Healthy CAD ETF (+2%): should be handed over in-kind
                AgentPosition(
                    symbol="CASH.TO",
                    name="Horizons High Interest Savings ETF",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=20.0,
                    avg_cost=49.0,
                    market_price=50.0,
                    market_value=1000.0,
                    acquired_at=orig_acq,
                ),
                # Deep loser (-10% <= -6% stop): should be liquidated into cash
                AgentPosition(
                    symbol="XEQT.TO",
                    name="iShares Core Equity ETF Portfolio",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=10.0,
                    avg_cost=38.0,
                    market_price=34.25,
                    market_value=342.5,
                    acquired_at=orig_acq,
                ),
            ]
            loser.total_value = 1742.5
            loser.return_pct = -45.0
            lab._save_active_session(sess)

            rep = lab.run_paper_talent_review()
            self.assertTrue(rep["ran"])
            self.assertEqual(rep["replaced_count"], 1)
            info = rep["replacements"][0]
            self.assertEqual(info["fired_agent"], orig_name)
            self.assertEqual(info["handed_over_symbols"], ["CASH.TO"])
            self.assertEqual(info["liquidated_symbols"], ["XEQT.TO"])

            updated = lab.get_active_session(sess.session_id)
            assert updated is not None
            successor = updated.paper_agents[0]
            self.assertNotEqual(successor.name, orig_name)
            self.assertEqual([p.symbol for p in successor.positions], ["CASH.TO"])
            self.assertEqual(successor.positions[0].acquired_at.date(), orig_acq.date())
            self.assertGreater(successor.cash_balance, 700.0)
            self.assertEqual(successor.return_pct, 0.0)

    def test_paper_fx_slippage_fees_dividend_accrual_and_sharpe_rf(self) -> None:
        from datetime import timedelta
        from services.api.orchestrator import InvestmentOrchestrator
        from services.fund_managers.engine import FundManagerEngine
        from services.fund_managers.paper_lab import PaperTradingLab
        from shared.schemas import AssetType, Currency, OrderSide, PaperEquityPoint, PaperTestModeType, utc_now

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "paper_fees.db", settings=cfg)
            orch = InvestmentOrchestrator(repo=repo, settings=cfg)
            fm_engine = FundManagerEngine(repo=repo, orchestrator=orch)
            lab = PaperTradingLab(repo=repo, orchestrator=orch, fm_engine=fm_engine)

            sess = lab.start_session(name="수수료 배당 검증", initial_capital_cad=10000.0, team_preset_id="capital_shield")
            ag = sess.paper_agents[0]
            cash_before = ag.cash_balance

            # Execute virtual USD stock BUY -> charges 1.5% FX fee + stock slippage
            rec_trade = lab._execute_virtual_trade(
                session=sess,
                agent=ag,
                symbol="NVDA",
                name="NVIDIA Corp",
                asset_type=AssetType.STOCK,
                currency=Currency.USD,
                side=OrderSide.BUY,
                qty=5.0,
                price=140.0,
                usd_cad_rate=1.40,
                market_phase="NEUTRAL",
                rationale="Fee test",
                sim_dt=utc_now() - timedelta(days=5),
                sim_label="C1",
            )
            self.assertGreater(rec_trade.fx_fee_cad, 10.0)
            self.assertGreater(rec_trade.slippage_cad, 0.0)
            self.assertGreater(sess.total_fees_cad, rec_trade.fx_fee_cad)
            self.assertLess(ag.cash_balance, cash_before - 980.0)

            # Accrue dividends on held XEI.TO / NVDA -> adds net dividend to cash & session.total_dividends_cad
            quotes = {q.symbol: q for q in orch.market_provider.list_universe()}
            lab._execute_virtual_trade(
                session=sess,
                agent=ag,
                symbol="XEI.TO",
                name="iShares S&P/TSX Composite High Dividend",
                asset_type=AssetType.ETF,
                currency=Currency.CAD,
                side=OrderSide.BUY,
                qty=50.0,
                price=40.0,
                usd_cad_rate=1.40,
                market_phase="NEUTRAL",
                rationale="Div test",
                sim_dt=utc_now() - timedelta(days=5),
                sim_label="C1",
            )
            div_cad = lab._accrue_dividends(sess, quotes, 1.40, elapsed_years=0.25)
            self.assertGreater(div_cad, 0.0)
            self.assertGreater(sess.total_dividends_cad, 0.0)

            # Sharpe deduction of Rf (~3.5%): flat zero-excess steps yield negative Sharpe
            sess.mode = PaperTestModeType.HISTORICAL_REPLAY
            sess.equity_curve = [
                PaperEquityPoint(label="D1", equity_cad=10000.0, benchmark_cad=10000.0),
                PaperEquityPoint(label="D2", equity_cad=10001.0, benchmark_cad=10000.0),
                PaperEquityPoint(label="D3", equity_cad=10000.0, benchmark_cad=10000.0),
                PaperEquityPoint(label="D4", equity_cad=10001.0, benchmark_cad=10000.0),
                PaperEquityPoint(label="D5", equity_cad=10000.0, benchmark_cad=10000.0),
            ]
            rep = lab._build_report(sess, [])
            self.assertLess(rep.sharpe_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
