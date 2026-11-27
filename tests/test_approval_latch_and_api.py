"""Integration tests for FastAPI endpoints and the immutable human approval latch."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from services.api.main import create_app
from shared.config import Settings
from shared.storage import InvestmentRepository


class ApprovalLatchAndApiTests(unittest.TestCase):
    """Verify no order executes without explicit approval and fingerprint match."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        home = Path(self.tmp_dir.name)
        self.settings = Settings(MAPLE_HOME=home, MAPLE_DRY_RUN=True, MAPLE_LIVE_MARKET_DATA=False)
        self.repo = InvestmentRepository(db_path=home / "test.db", settings=self.settings)
        self.app = create_app(settings=self.settings, repo=self.repo)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_core_endpoints_return_200(self) -> None:
        for path in ("/healthz", "/", "/api/market/overview", "/api/recommendations", "/api/portfolio"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, f"GET {path} failed: {resp.text}")

        health = self.client.get("/healthz").json()
        self.assertIn("auto_refresh_seconds", health)

        html = self.client.get("/").text
        self.assertIn("liveSyncBadge", html)
        self.assertIn("tab-nav", html)
        self.assertIn("switchTab", html)
        self.assertNotIn("시장 · 추천 새로고침", html)

    def test_unapproved_execution_is_blocked(self) -> None:
        create_resp = self.client.post(
            "/api/orders/proposals",
            json={"symbol": "XEQT.TO", "side": "BUY", "quantity": 5},
        )
        self.assertEqual(create_resp.status_code, 200)
        prop = create_resp.json()
        self.assertEqual(prop["status"], "PENDING_APPROVAL")

        exec_resp = self.client.post(f"/api/orders/proposals/{prop['proposal_id']}/execute")
        self.assertEqual(exec_resp.status_code, 409)

    def test_blocked_guardrail_cannot_be_approved(self) -> None:
        create_resp = self.client.post(
            "/api/orders/proposals",
            json={"symbol": "TDB902", "side": "BUY", "quantity": 2},
        )
        self.assertEqual(create_resp.status_code, 200)
        prop = create_resp.json()
        self.assertEqual(prop["guardrail"]["status"], "BLOCK")

        appr_resp = self.client.post(
            f"/api/orders/proposals/{prop['proposal_id']}/decision",
            json={"decision": "APPROVE", "note": "Should be blocked"},
        )
        self.assertEqual(appr_resp.status_code, 400)

    def test_tampered_fingerprint_rejected_and_approved_executes_once(self) -> None:
        # 1. Create valid proposal
        create_resp = self.client.post(
            "/api/orders/proposals",
            json={"symbol": "VFV.TO", "side": "BUY", "quantity": 3},
        )
        self.assertEqual(create_resp.status_code, 200)
        prop_id = create_resp.json()["proposal_id"]

        # 2. Approve it
        appr_resp = self.client.post(
            f"/api/orders/proposals/{prop_id}/decision",
            json={"decision": "APPROVE", "note": "Approved for TFSA core"},
        )
        self.assertEqual(appr_resp.status_code, 200)
        self.assertEqual(appr_resp.json()["status"], "APPROVED")

        # 3. Tamper quantity directly in SQLite and verify execution rejects mismatch
        stored = self.repo.get_proposal(prop_id)
        assert stored is not None
        original_qty = stored.quantity
        stored.quantity = original_qty + 50.0
        self.repo.save_proposal(stored)

        tampered_exec = self.client.post(f"/api/orders/proposals/{prop_id}/execute")
        self.assertEqual(tampered_exec.status_code, 409)

        # 4. Restore original quantity, execute once -> EXECUTED, then duplicate execute -> 409
        stored.quantity = original_qty
        self.repo.save_proposal(stored)

        ok_exec = self.client.post(f"/api/orders/proposals/{prop_id}/execute")
        self.assertEqual(ok_exec.status_code, 200)
        body = ok_exec.json()
        self.assertEqual(body["status"], "EXECUTED")
        self.assertEqual(body["execution_mode"], "DRY_RUN_SIMULATED")
        self.assertTrue(body["broker_order_id"].startswith("ws-sim-"))

        dup_exec = self.client.post(f"/api/orders/proposals/{prop_id}/execute")
        self.assertEqual(dup_exec.status_code, 409)


if __name__ == "__main__":
    unittest.main()
