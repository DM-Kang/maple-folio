"""Broker connection manager for encrypted SnapTrade/Wealthsimple onboarding and credentials."""

from __future__ import annotations

from typing import Any, Callable

from shared.config import Settings, get_settings
from shared.security import mask_secret
from shared.storage import InvestmentRepository
from services.broker.snaptrade_client import SnapTradeGateway


class BrokerConnectionManager:
    """Manages encrypted Wealthsimple / SnapTrade credentials and OAuth onboarding."""

    def __init__(
        self,
        repo: InvestmentRepository,
        settings: Settings | None = None,
        gateway_factory: Callable[[str, str], SnapTradeGateway] | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings or get_settings()
        self._gateway_factory = gateway_factory or (
            lambda cid, ckey: SnapTradeGateway(client_id=cid, consumer_key=ckey)
        )

    def resolve_credentials(self) -> dict[str, Any]:
        """Merge stored encrypted credentials with environment fallback."""
        stored = self.repo.get_broker_connection("wealthsimple", include_secrets=True) or {}
        creds = dict(stored.get("credentials") or {})
        client_id = str(creds.get("snaptrade_client_id") or self.settings.snaptrade_client_id or "").strip()
        consumer_key = str(creds.get("snaptrade_consumer_key") or self.settings.snaptrade_consumer_key or "").strip()
        user_id = str(creds.get("snaptrade_user_id") or self.settings.snaptrade_user_id or "maple-tfsa-user").strip()
        user_secret = str(creds.get("snaptrade_user_secret") or self.settings.snaptrade_user_secret or "").strip()
        account_id = str(creds.get("wealthsimple_account_id") or self.settings.wealthsimple_account_id or "").strip()
        live_enabled = bool(stored.get("live_enabled", False))
        return {
            "client_id": client_id,
            "consumer_key": consumer_key,
            "user_id": user_id,
            "user_secret": user_secret,
            "account_id": account_id,
            "live_enabled": live_enabled,
            "status": stored.get("status", "DISCONNECTED"),
        }

    def save_wealthsimple_connection(
        self,
        snaptrade_client_id: str = "",
        snaptrade_consumer_key: str = "",
        wealthsimple_account_id: str = "",
        snaptrade_user_id: str = "",
        snaptrade_user_secret: str = "",
        auth_mode: str = "SNAPTRADE_API",
        live_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Persist encrypted Wealthsimple/SnapTrade credentials without exposing raw keys."""
        existing = self.resolve_credentials()
        creds = {
            "snaptrade_client_id": snaptrade_client_id.strip() or existing["client_id"],
            "snaptrade_consumer_key": snaptrade_consumer_key.strip() or existing["consumer_key"],
            "snaptrade_user_id": snaptrade_user_id.strip() or existing["user_id"],
            "snaptrade_user_secret": snaptrade_user_secret.strip() or existing["user_secret"],
            "wealthsimple_account_id": wealthsimple_account_id.strip() or existing["account_id"],
        }
        has_keys = bool(creds["snaptrade_client_id"] and creds["snaptrade_consumer_key"])
        if has_keys and creds["snaptrade_user_secret"] and creds["wealthsimple_account_id"]:
            status = "CONNECTED"
        elif has_keys and creds["snaptrade_user_secret"]:
            status = "USER_REGISTERED"
        elif has_keys:
            status = "KEYS_SAVED"
        else:
            status = "DISCONNECTED"

        metadata = {
            "account_id_masked": mask_secret(creds["wealthsimple_account_id"]),
            "client_id_masked": mask_secret(creds["snaptrade_client_id"]),
            "user_id": creds["snaptrade_user_id"],
            "user_secret_configured": bool(creds["snaptrade_user_secret"]),
        }
        final_live = existing["live_enabled"] if live_enabled is None else bool(live_enabled and has_keys)
        return self.repo.upsert_broker_connection(
            broker="wealthsimple",
            auth_mode=auth_mode,
            status=status,
            credentials=creds,
            metadata=metadata,
            live_enabled=final_live,
        )

    def _get_gateway(self) -> tuple[SnapTradeGateway, dict[str, Any]]:
        resolved = self.resolve_credentials()
        if not resolved["client_id"] or not resolved["consumer_key"]:
            raise ValueError("먼저 SNAPTRADE_CLIENT_ID와 SNAPTRADE_CONSUMER_KEY를 입력하세요.")
        return self._gateway_factory(resolved["client_id"], resolved["consumer_key"]), resolved

    def register_snaptrade_user(self, user_id: str | None = None) -> dict[str, Any]:
        """Register SnapTrade user and store returned user_secret encrypted."""
        gw, resolved = self._get_gateway()
        target_user = (user_id or resolved["user_id"] or "maple-tfsa-user").strip()
        secret = gw.register_user(target_user)
        return self.save_wealthsimple_connection(
            snaptrade_user_id=target_user,
            snaptrade_user_secret=secret,
        )

    def get_wealthsimple_portal_url(
        self,
        trade_enabled: bool = False,
        custom_redirect: str | None = None,
    ) -> dict[str, str]:
        """Create a SnapTrade Connection Portal URL for Wealthsimple OAuth login."""
        gw, resolved = self._get_gateway()
        if not resolved["user_secret"]:
            raise ValueError("먼저 '2. SnapTrade 유저 등록'을 완료해야 연결 포털 URL을 생성할 수 있습니다.")
        uri = gw.create_connection_portal_url(
            user_id=resolved["user_id"],
            user_secret=resolved["user_secret"],
            trade_enabled=trade_enabled,
            custom_redirect=custom_redirect,
        )
        return {"redirect_uri": uri, "user_id": resolved["user_id"]}

    def list_wealthsimple_accounts(self) -> list[dict[str, Any]]:
        """List linked brokerage accounts from SnapTrade."""
        gw, resolved = self._get_gateway()
        if not resolved["user_secret"]:
            raise ValueError("SnapTrade user_secret이 없습니다. 먼저 유저 등록을 진행하세요.")
        return gw.list_accounts(user_id=resolved["user_id"], user_secret=resolved["user_secret"])

    def select_wealthsimple_account(self, account_id: str) -> dict[str, Any]:
        """Bind a specific Wealthsimple TFSA account_id for portfolio sync & orders."""
        clean_id = account_id.strip()
        if not clean_id:
            raise ValueError("account_id는 비어 있을 수 없습니다.")
        return self.save_wealthsimple_connection(wealthsimple_account_id=clean_id)

    def list_connections(self) -> list[dict[str, Any]]:
        """List stored broker connections without secrets."""
        return self.repo.list_broker_connections()
