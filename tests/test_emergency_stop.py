"""Tests for global Emergency Kill Switch (dashboard, remote token webhook, and Telegram callback)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from services.api.main import create_app
from shared.config import Settings
from shared.schemas import (
    AgentPersonality,
    AgentStatus,
    Currency,
    FundManagerAgent,
    PortfolioSettings,
    ProposalStatus,
)
from shared.storage import InvestmentRepository


class EmergencyStopTests(unittest.TestCase):
    """Verify local + remote Emergency Kill Switch blocks all orders, pauses PMs, and disarms safely."""

    def test_dashboard_emergency_stop_halts_orders_pauses_agents_and_resumes_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "estop.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Seed an active PM and an APPROVED order proposal ready for execution
            pm = FundManagerAgent(
                name="테스트 PM",
                personality=AgentPersonality.BALANCED,
                budget_currency=Currency.CAD,
                allocated_budget=3000.0,
                cash_balance=3000.0,
                total_value=3000.0,
                peak_value=3000.0,
            )
            repo.save_agent(pm)
            repo.save_portfolio_settings(PortfolioSettings(dry_run=False, live_trading_enabled=True))

            prop_res = client.post(
                "/api/orders/proposals",
                json={"symbol": "XEQT.TO", "side": "BUY", "quantity": 5},
            )
            self.assertEqual(prop_res.status_code, 200)
            prop_id = prop_res.json()["proposal_id"]
            app_res = client.post(
                f"/api/orders/proposals/{prop_id}/decision",
                json={"decision": "APPROVE", "note": "pre-emergency"},
            )
            self.assertEqual(app_res.status_code, 200)

            # Activate Emergency Kill Switch
            act_res = client.post(
                "/api/ops/emergency-stop/activate",
                json={"reason": "테스트 비상 정지", "source": "DASHBOARD"},
            )
            self.assertEqual(act_res.status_code, 200)
            act_data = act_res.json()
            self.assertTrue(act_data["active"])
            self.assertGreaterEqual(act_data["paused_agents"], 1)
            self.assertEqual(act_data["cancelled_proposals"], 1)
            self.assertTrue(act_data["dry_run"])
            self.assertFalse(act_data["live_trading_enabled"])

            # Verify agent paused, proposal rejected, execution locked (423), new proposal BLOCKED, FM cycle halted
            reloaded_pm = repo.get_agent(pm.agent_id)
            assert reloaded_pm is not None
            self.assertEqual(reloaded_pm.status, AgentStatus.PAUSED)

            reloaded_prop = repo.get_proposal(prop_id)
            assert reloaded_prop is not None
            self.assertEqual(reloaded_prop.status, ProposalStatus.REJECTED)

            exec_res = client.post(f"/api/orders/proposals/{prop_id}/execute")
            self.assertIn(exec_res.status_code, {409, 423})

            blocked_prop = client.post(
                "/api/orders/proposals",
                json={"symbol": "XEQT.TO", "side": "BUY", "quantity": 2},
            )
            self.assertEqual(blocked_prop.status_code, 200)
            self.assertEqual(blocked_prop.json()["guardrail"]["status"], "BLOCK")
            self.assertIn(
                "EMERGENCY_STOP_ACTIVE",
                {i["code"] for i in blocked_prop.json()["guardrail"]["issues"]},
            )

            fm_cycle = client.post("/api/fund-managers/run-cycle").json()
            self.assertTrue(fm_cycle.get("emergency_stop_active"))
            self.assertEqual(fm_cycle["consultations_count"], 0)

            # Resume safely with agent reactivation while keeping DRY-RUN enforced
            res_res = client.post(
                "/api/ops/emergency-stop/resume",
                json={"note": "테스트 해제", "reactivate_agents": True},
            )
            self.assertEqual(res_res.status_code, 200)
            res_data = res_res.json()
            self.assertFalse(res_data["active"])
            self.assertTrue(res_data["dry_run"])
            self.assertFalse(res_data["live_trading_enabled"])
            reloaded_pm2 = repo.get_agent(pm.agent_id)
            assert reloaded_pm2 is not None
            self.assertEqual(reloaded_pm2.status, AgentStatus.ACTIVE)

    def test_remote_token_and_telegram_kill_switch_bypass_pin_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cfg = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
            repo = InvestmentRepository(db_path=home / "remote_estop.db", settings=cfg)
            app = create_app(settings=cfg, repo=repo)
            client = TestClient(app)

            # Generate remote kill token before locking dashboard with PIN
            rot = client.post("/api/ops/emergency-stop/token/rotate")
            self.assertEqual(rot.status_code, 200)
            remote_token = rot.json()["token"]

            pin_set = client.post("/api/auth/pin", json={"pin": "2468"})
            self.assertEqual(pin_set.status_code, 200)
            client.post("/api/auth/logout")

            # Normal dashboard endpoint is locked (401)
            self.assertEqual(client.get("/api/settings").status_code, 401)

            # Invalid token rejected (403)
            bad = client.post(
                "/api/ops/emergency-stop/remote",
                headers={"X-Emergency-Token": "wrong-token"},
            )
            self.assertEqual(bad.status_code, 403)

            # Valid X-Emergency-Token triggers kill switch even while PIN-locked
            ok = client.post(
                "/api/ops/emergency-stop/remote",
                headers={"X-Emergency-Token": remote_token},
                json={"reason": "iPhone 단축어 원격 종료"},
            )
            self.assertEqual(ok.status_code, 200)
            self.assertTrue(ok.json()["active"])
            self.assertEqual(ok.json()["source"], "REMOTE_TOKEN")

            # Reset, then verify Telegram callback button triggers kill switch too
            client.post("/api/auth/unlock", json={"pin": "2468"})
            client.post("/api/ops/emergency-stop/resume", json={"reactivate_agents": False})
            client.post("/api/auth/logout")

            tg_res = client.post(
                "/api/notifications/telegram/callback",
                json={"callback_data": "EMERGENCY_STOP:ALL"},
            )
            self.assertEqual(tg_res.status_code, 200)
            self.assertTrue(tg_res.json()["active"])
            self.assertEqual(tg_res.json()["source"], "TELEGRAM")


if __name__ == "__main__":
    unittest.main()
