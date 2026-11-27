"""Abstract broker interface for Wealthsimple and future Canadian brokerages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from shared.schemas import OrderProposal, TFSAAccountSnapshot


class BaseBrokerAdapter(ABC):
    """Contract implemented by Wealthsimple / SnapTrade adapters."""

    broker_name: str = "base"

    @abstractmethod
    def get_account_snapshot(self) -> TFSAAccountSnapshot:
        """Fetch current TFSA cash, holdings, and contribution summary."""

    @abstractmethod
    def check_tradable(self, symbol: str) -> bool:
        """Verify whether a ticker symbol is tradable on the broker."""

    @abstractmethod
    def place_order(self, proposal: OrderProposal) -> dict[str, Any]:
        """Execute an already human-approved OrderProposal."""

    @abstractmethod
    def connection_status(self) -> dict[str, Any]:
        """Return sanitized connection readiness status."""
