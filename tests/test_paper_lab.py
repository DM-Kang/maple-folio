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


if __name__ == "__main__":
    unittest.main()
