"""Official SnapTrade SDK gateway for Canadian Wealthsimple TFSA accounts."""

from __future__ import annotations

from typing import Any

from snaptrade_client import SnapTrade

from shared.schemas import AssetType, Currency, OrderProposal, OrderType, Position


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return dict(obj.to_dict())
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {}


class SnapTradeGateway:
    """Thin, safe wrapper around snaptrade_client.SnapTrade for Wealthsimple Trade/TFSA."""

    def __init__(self, client_id: str, consumer_key: str) -> None:
        if not client_id or not consumer_key:
            raise ValueError("SNAPTRADE_CLIENT_ID and SNAPTRADE_CONSUMER_KEY are required.")
        self.client = SnapTrade(client_id=client_id, consumer_key=consumer_key)

    def register_user(self, user_id: str) -> str:
        """Register a SnapTrade user ID and return the generated user_secret."""
        resp = self.client.authentication.register_snap_trade_user(user_id=user_id)
        body = _as_dict(getattr(resp, "body", resp))
        secret = str(body.get("userSecret") or body.get("user_secret") or "").strip()
        if not secret:
            raise RuntimeError("SnapTrade did not return userSecret.")
        return secret

    def create_connection_portal_url(
        self,
        user_id: str,
        user_secret: str,
        trade_enabled: bool = False,
        custom_redirect: str | None = None,
    ) -> str:
        """Generate a SnapTrade Connection Portal URL pre-selected for Wealthsimple."""
        kwargs: dict[str, Any] = {
            "user_id": user_id,
            "user_secret": user_secret,
            "broker": "WEALTHSIMPLETRADE",
            "connection_type": "trade" if trade_enabled else "read",
        }
        if custom_redirect:
            kwargs["custom_redirect"] = custom_redirect
        resp = self.client.authentication.login_snap_trade_user(**kwargs)
        body = _as_dict(getattr(resp, "body", resp))
        uri = str(body.get("redirectURI") or body.get("redirect_uri") or "").strip()
        if not uri:
            raise RuntimeError("SnapTrade did not return redirectURI.")
        return uri

    def list_accounts(self, user_id: str, user_secret: str) -> list[dict[str, Any]]:
        """List connected brokerage accounts, highlighting Wealthsimple TFSA."""
        resp = self.client.account_information.list_user_accounts(
            user_id=user_id,
            user_secret=user_secret,
        )
        raw_list = getattr(resp, "body", resp) or []
        accounts: list[dict[str, Any]] = []
        for entry in raw_list:
            item = _as_dict(entry)
            meta = _as_dict(item.get("meta") or {})
            raw_type = str(item.get("raw_type") or meta.get("type") or item.get("name") or "")
            inst = str(item.get("institution_name") or "")
            is_tfsa = "TFSA" in raw_type.upper() or "TFSA" in str(item.get("name") or "").upper()
            accounts.append(
                {
                    "account_id": str(item.get("id") or ""),
                    "name": str(item.get("name") or raw_type or "Wealthsimple Account"),
                    "number": str(item.get("number") or ""),
                    "institution_name": inst,
                    "account_type": raw_type,
                    "is_tfsa": is_tfsa,
                    "currency": str(_as_dict(item.get("balance") or {}).get("total", {}).get("currency") or "CAD"),
                }
            )
        return accounts

    def get_account_balances_and_positions(
        self,
        user_id: str,
        user_secret: str,
        account_id: str,
    ) -> tuple[float, float, list[Position]]:
        """Fetch live CAD/USD cash balances and holdings for the specified Wealthsimple account."""
        bal_resp = self.client.account_information.get_user_account_balance(
            user_id=user_id,
            user_secret=user_secret,
            account_id=account_id,
        )
        bal_list = getattr(bal_resp, "body", bal_resp) or []
        cash_cad = 0.0
        cash_usd = 0.0
        for bal in bal_list:
            b = _as_dict(bal)
            cur = _as_dict(b.get("currency") or {}).get("code") or b.get("currency") or "CAD"
            cur_code = str(cur).upper()
            amount = float(b.get("cash") or 0.0)
            if cur_code == "USD":
                cash_usd += amount
            else:
                cash_cad += amount

        pos_resp = self.client.account_information.get_user_account_positions(
            user_id=user_id,
            user_secret=user_secret,
            account_id=account_id,
        )
        pos_list = getattr(pos_resp, "body", pos_resp) or []
        positions: list[Position] = []
        for raw_pos in pos_list:
            p = _as_dict(raw_pos)
            sym_wrapper = _as_dict(p.get("symbol") or {})
            inner_sym = _as_dict(sym_wrapper.get("symbol") or sym_wrapper)
            ticker = str(inner_sym.get("symbol") or inner_sym.get("raw_symbol") or "UNKNOWN").upper()
            description = str(inner_sym.get("description") or ticker)
            cur_code = str(_as_dict(inner_sym.get("currency") or {}).get("code") or "CAD").upper()
            currency = Currency.USD if cur_code == "USD" else Currency.CAD
            type_code = str(_as_dict(inner_sym.get("type") or {}).get("code") or "").lower()
            asset_type = AssetType.ETF if "etf" in type_code else AssetType.STOCK

            qty = float(p.get("units") or 0.0)
            price = float(p.get("price") or 0.0)
            avg_cost = float(p.get("average_purchase_price") or price or 0.0)
            if qty <= 0:
                continue
            positions.append(
                Position(
                    symbol=ticker,
                    name=description,
                    asset_type=asset_type,
                    currency=currency,
                    quantity=qty,
                    avg_cost=avg_cost,
                    market_price=price,
                    market_value_cad=round(qty * price, 2),
                )
            )
        return round(cash_cad, 2), round(cash_usd, 2), positions

    def _resolve_universal_symbol_id(
        self,
        user_id: str,
        user_secret: str,
        account_id: str,
        symbol: str,
    ) -> str:
        """Resolve SnapTrade universal_symbol_id for a ticker symbol."""
        resp = self.client.reference_data.symbol_search_user_account(
            user_id=user_id,
            user_secret=user_secret,
            account_id=account_id,
            substring=symbol,
        )
        candidates = getattr(resp, "body", resp) or []
        target = symbol.strip().upper()
        for c in candidates:
            item = _as_dict(c)
            sym_val = str(item.get("symbol") or "").upper()
            if sym_val == target and item.get("id"):
                return str(item["id"])
        for c in candidates:
            item = _as_dict(c)
            if item.get("id"):
                return str(item["id"])
        raise RuntimeError(f"SnapTrade universal symbol not found for {symbol}")

    def place_order(
        self,
        user_id: str,
        user_secret: str,
        account_id: str,
        proposal: OrderProposal,
    ) -> dict[str, Any]:
        """Submit an explicitly approved order to Wealthsimple via SnapTrade."""
        universal_id = self._resolve_universal_symbol_id(
            user_id=user_id,
            user_secret=user_secret,
            account_id=account_id,
            symbol=proposal.symbol,
        )
        order_type = "Limit" if proposal.order_type == OrderType.LIMIT else "Market"
        kwargs: dict[str, Any] = {
            "user_id": user_id,
            "user_secret": user_secret,
            "account_id": account_id,
            "action": proposal.side.value,
            "order_type": order_type,
            "time_in_force": "Day",
            "universal_symbol_id": universal_id,
            "units": float(proposal.quantity),
        }
        if order_type == "Limit" and proposal.limit_price is not None:
            kwargs["price"] = float(proposal.limit_price)

        resp = self.client.trading.place_force_order(**kwargs)
        body = _as_dict(getattr(resp, "body", resp))
        order_id = str(body.get("brokerage_order_id") or body.get("id") or body.get("order_id") or "snaptrade-live")
        return {
            "broker_order_id": order_id,
            "execution_mode": "LIVE_SNAPTRADE",
            "message": f"[실계좌 SnapTrade 체결요청 완료] {proposal.symbol} {proposal.side.value} {proposal.quantity:g}주",
        }
