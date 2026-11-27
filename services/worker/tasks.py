"""Celery tasks for periodic market/recommendation scans (NEVER executes orders)."""

from __future__ import annotations

import os

from celery import Celery

from services.api.orchestrator import InvestmentOrchestrator

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6380/0")

celery_app = Celery("maple_folio", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="America/Toronto",
    beat_schedule={
        "scan-market-every-30m": {
            "task": "maple_folio.refresh_market_and_recommendations",
            "schedule": 1800.0,
        }
    },
)


@celery_app.task(name="maple_folio.refresh_market_and_recommendations")
def refresh_market_and_recommendations() -> dict[str, object]:
    """Refresh market overview and 0~100% scores. Never approves or places orders."""
    orchestrator = InvestmentOrchestrator()
    overview, recs = orchestrator.refresh_market_and_recommendations()
    return {
        "snapshot_id": overview.snapshot_id,
        "regime": overview.regime.value,
        "recommendations_count": len(recs),
    }
