"""Wealthsimple TFSA adapter supporting live SnapTrade sync/orders and dry-run simulation."""

from __future__ import annotations

from typing import Any, Callable
from uuid import uuid4

from shared.config import Settings, get_settings
from shared.schemas import (
    AssetType,
    Currency,
    OrderProposal,
    OrderSide,
    PortfolioSettings,
    Position,
    TFSAAccountSnapshot,
    utc_now,
)
from shared.storage import InvestmentRepository
from services.broker.base import BaseBrokerAdapter
from services.broker.connections import BrokerConnectionManager
from services.broker.snaptrade_client import SnapTradeGateway
from services.market_data.provider import MarketDataProvider


class WealthsimpleBrokerAdapter(BaseBrokerAdapter):
    """Wealthsimple TFSA integration with SnapTrade live read/trade and safe dry-run fallback."""

    broker_name = "wealthsimple"

    def __init__(
        self,
        repo: InvestmentRepository,
        market_provider: MarketDataProvider | None = None,
        settings: Settings | None = None,
        gateway_factory: Callable[[str, str], SnapTradeGateway] | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings or get_settings()
        self.market_provider = market_provider or MarketDataProvider(self.settings)
        self._gateway_factory = gateway_factory or (
            lambda cid, ckey: SnapTradeGateway(client_id=cid, consumer_key=ckey)
        )
        self.connections = BrokerConnectionManager(
            repo=self.repo,
            settings=self.settings,
            gateway_factory=self._gateway_factory,
        )

    def _seed_demo_account(self, ps: PortfolioSettings) -> TFSAAccountSnapshot:
        """Create an initial paper TFSA portfolio when none is persisted yet."""
        usd_cad = self.market_provider.get_usd_cad_rate()
        seed_positions = [
            Position(
                symbol="XEQT.TO",
                name="iShares Core Equity ETF Portfolio",
                asset_type=AssetType.ETF,
                currency=Currency.CAD,
                quantity=180.0,
                avg_cost=31.40,
                market_price=34.25,
                market_value_cad=round(180.0 * 34.25, 2),
                unrealized_pnl_cad=round(180.0 * (34.25 - 31.40), 2),
                unrealized_pnl_pct=round(((34.25 - 31.40) / 31.40) * 100.0, 2),
                weight_pct=0.0,
            ),
            Position(
                symbol="VFV.TO",
                name="Vanguard S&P 500 Index ETF (CAD)",
                asset_type=AssetType.ETF,
                currency=Currency.CAD,
                quantity=32.0,
                avg_cost=131.50,
                market_price=144.80,
                market_value_cad=round(32.0 * 144.80, 2),
                unrealized_pnl_cad=round(32.0 * (144.80 - 131.50), 2),
                unrealized_pnl_pct=round(((144.80 - 131.50) / 131.50) * 100.0, 2),
                weight_pct=0.0,
            ),
            Position(
                symbol="CASH.TO",
                name="Global X High Interest Savings ETF",
                asset_type=AssetType.FUND,
                currency=Currency.CAD,
                quantity=40.0,
                avg_cost=50.02,
                market_price=50.08,
                market_value_cad=round(40.0 * 50.08, 2),
                unrealized_pnl_cad=round(40.0 * (50.08 - 50.02), 2),
                unrealized_pnl_pct=0.12,
                weight_pct=0.0,
            ),
        ]
        snapshot = TFSAAccountSnapshot(
            account_id=self.settings.wealthsimple_account_id or "ws-tfsa-demo",
            broker=self.broker_name,
            connection_mode="DRY_RUN_SIMULATED",
            data_source="DRY_RUN_SIMULATED",
            cash_cad=5400.0,
            cash_usd=450.0,
            usd_cad_rate=usd_cad,
            tfsa_annual_limit_cad=ps.tfsa_annual_limit_cad,
            tfsa_available_room_cad=ps.tfsa_available_room_cad,
            ytd_contributions_cad=max(0.0, ps.tfsa_annual_limit_cad - ps.tfsa_available_room_cad),
            recent_30d_trades=2,
            positions=seed_positions,
        )
        return self._recalculate_totals(snapshot, ps)

    def _recalculate_totals(
        self,
        snapshot: TFSAAccountSnapshot,
        ps: PortfolioSettings,
        refresh_prices_from_market: bool = True,
    ) -> TFSAAccountSnapshot:
        """Refresh market prices, equity total, and portfolio weights."""
        usd_cad = self.market_provider.get_usd_cad_rate()
        snapshot.usd_cad_rate = usd_cad
        snapshot.tfsa_annual_limit_cad = ps.tfsa_annual_limit_cad
        snapshot.tfsa_available_room_cad = ps.tfsa_available_room_cad

        positions_cad = 0.0
        for pos in snapshot.positions:
            if refresh_prices_from_market:
                quote = self.market_provider.get_quote(pos.symbol)
                if quote:
                    pos.market_price = quote.price
            fx = usd_cad if pos.currency == Currency.USD else 1.0
            pos.market_value_cad = round(pos.quantity * pos.market_price * fx, 2)
            cost_cad = pos.quantity * pos.avg_cost * fx
            pos.unrealized_pnl_cad = round(pos.market_value_cad - cost_cad, 2)
            pos.unrealized_pnl_pct = (
                round(((pos.market_price - pos.avg_cost) / pos.avg_cost) * 100.0, 2)
                if pos.avg_cost > 0
                else 0.0
            )
            positions_cad += pos.market_value_cad

        total_equity = round(snapshot.cash_cad + snapshot.cash_usd * usd_cad + positions_cad, 2)
        snapshot.total_equity_cad = total_equity
        for pos in snapshot.positions:
            pos.weight_pct = round((pos.market_value_cad / total_equity) * 100.0, 2) if total_equity > 0 else 0.0
        snapshot.synced_at = utc_now()
        return snapshot

    def _can_read_live(self, creds: dict[str, Any]) -> bool:
        return bool(
            creds["client_id"]
            and creds["consumer_key"]
            and creds["user_secret"]
            and creds["account_id"]
        )

    def _can_execute_live(self, ps: PortfolioSettings, creds: dict[str, Any]) -> bool:
        """Live execution requires explicit opt-in flags AND complete SnapTrade credentials."""
        if ps.dry_run or not ps.live_trading_enabled:
            return False
        if not self._can_read_live(creds):
            return False
        return bool(creds["live_enabled"])

    def get_account_snapshot(self) -> TFSAAccountSnapshot:
        """Return live SnapTrade Wealthsimple TFSA snapshot if connected, else paper simulator."""
        ps = self.repo.get_portfolio_settings()
        creds = self.connections.resolve_credentials()

        if self._can_read_live(creds):
            try:
                gw = self._gateway_factory(creds["client_id"], creds["consumer_key"])
                cash_cad, cash_usd, positions = gw.get_account_balances_and_positions(
                    user_id=creds["user_id"],
                    user_secret=creds["user_secret"],
                    account_id=creds["account_id"],
                )
                live_mode = (
                    "LIVE_SNAPTRADE_TRADING"
                    if self._can_execute_live(ps, creds)
                    else "LIVE_SNAPTRADE_READONLY"
                )
                snapshot = TFSAAccountSnapshot(
                    account_id=creds["account_id"],
                    broker=self.broker_name,
                    connection_mode=live_mode,
                    data_source="LIVE_SNAPTRADE",
                    sync_error="",
                    cash_cad=cash_cad,
                    cash_usd=cash_usd,
                    tfsa_annual_limit_cad=ps.tfsa_annual_limit_cad,
                    tfsa_available_room_cad=ps.tfsa_available_room_cad,
                    ytd_contributions_cad=max(0.0, ps.tfsa_annual_limit_cad - ps.tfsa_available_room_cad),
                    positions=positions,
                )
                return self._recalculate_totals(snapshot, ps, refresh_prices_from_market=False)
            except Exception as exc:
                fallback = self.repo.get_paper_account() or self._seed_demo_account(ps)
                fallback.sync_error = f"SnapTrade 조회 실패로 로컬 캐시 표시: {exc}"
                return self._recalculate_totals(fallback, ps)

        existing = self.repo.get_paper_account()
        if existing is None:
            seeded = self._seed_demo_account(ps)
            self.repo.save_paper_account(seeded)
            return seeded
        existing.connection_mode = "DRY_RUN_SIMULATED"
        existing.data_source = "DRY_RUN_SIMULATED"
        existing.sync_error = ""
        updated = self._recalculate_totals(existing, ps)
        self.repo.save_paper_account(updated)
        return updated

    def check_tradable(self, symbol: str) -> bool:
        """Return True if the ticker is supported in Wealthsimple TFSA."""
        quote = self.market_provider.get_quote(symbol)
        return bool(quote and quote.tfsa_eligible and quote.wealthsimple_tradable)

    def place_order(self, proposal: OrderProposal) -> dict[str, Any]:
        """Execute a human-approved order via live SnapTrade (if enabled) or DRY_RUN simulator."""
        ps = self.repo.get_portfolio_settings()
        creds = self.connections.resolve_credentials()

        if self._can_execute_live(ps, creds):
            gw = self._gateway_factory(creds["client_id"], creds["consumer_key"])
            return gw.place_order(
                user_id=creds["user_id"],
                user_secret=creds["user_secret"],
                account_id=creds["account_id"],
                proposal=proposal,
            )

        snapshot = self.get_account_snapshot()
        usd_cad = snapshot.usd_cad_rate
        fx = usd_cad if proposal.currency == Currency.USD else 1.0
        gross_native = proposal.quantity * proposal.estimated_price
        gross_cad = gross_native * fx

        if proposal.side == OrderSide.BUY:
            if proposal.requires_new_contribution:
                ps.tfsa_available_room_cad = max(
                    0.0, round(ps.tfsa_available_room_cad - proposal.estimated_total_cad, 2)
                )
                snapshot.ytd_contributions_cad = round(
                    snapshot.ytd_contributions_cad + proposal.estimated_total_cad, 2
                )
                self.repo.save_portfolio_settings(ps)
            elif proposal.currency == Currency.USD and ps.ws_has_usd_account:
                snapshot.cash_usd = round(max(0.0, snapshot.cash_usd - gross_native), 2)
            else:
                snapshot.cash_cad = round(max(0.0, snapshot.cash_cad - proposal.estimated_total_cad), 2)

            existing_pos = next((p for p in snapshot.positions if p.symbol == proposal.symbol), None)
            if existing_pos:
                new_qty = existing_pos.quantity + proposal.quantity
                weighted_cost = (
                    (existing_pos.quantity * existing_pos.avg_cost)
                    + (proposal.quantity * proposal.estimated_price)
                ) / new_qty
                existing_pos.quantity = round(new_qty, 4)
                existing_pos.avg_cost = round(weighted_cost, 4)
                existing_pos.market_price = proposal.estimated_price
            else:
                snapshot.positions.append(
                    Position(
                        symbol=proposal.symbol,
                        name=proposal.name,
                        asset_type=proposal.asset_type,
                        currency=proposal.currency,
                        quantity=proposal.quantity,
                        avg_cost=proposal.estimated_price,
                        market_price=proposal.estimated_price,
                        market_value_cad=round(gross_cad, 2),
                    )
                )
        else:
            existing_pos = next((p for p in snapshot.positions if p.symbol == proposal.symbol), None)
            if existing_pos:
                remaining = round(existing_pos.quantity - proposal.quantity, 4)
                if remaining <= 0:
                    snapshot.positions = [p for p in snapshot.positions if p.symbol != proposal.symbol]
                else:
                    existing_pos.quantity = remaining
            proceeds_cad = round(gross_cad - proposal.estimated_fx_fee_cad, 2)
            if proposal.currency == Currency.USD and ps.ws_has_usd_account:
                snapshot.cash_usd = round(snapshot.cash_usd + gross_native, 2)
            else:
                snapshot.cash_cad = round(snapshot.cash_cad + proceeds_cad, 2)

        snapshot.recent_30d_trades += 1
        updated = self._recalculate_totals(snapshot, ps)
        self.repo.save_paper_account(updated)

        broker_order_id = f"ws-sim-{uuid4().hex[:10]}"
        return {
            "broker_order_id": broker_order_id,
            "execution_mode": "DRY_RUN_SIMULATED",
            "message": f"[시뮬레이션 체결] {proposal.symbol} {proposal.side.value} {proposal.quantity:g}주 완료",
        }

    def connection_status(self) -> dict[str, Any]:
        """Return sanitized Wealthsimple / SnapTrade connection status."""
        ps = self.repo.get_portfolio_settings()
        stored = self.repo.get_broker_connection(self.broker_name)
        creds = self.connections.resolve_credentials()
        return {
            "broker": self.broker_name,
            "dry_run": ps.dry_run,
            "live_trading_enabled": ps.live_trading_enabled,
            "live_read_ready": self._can_read_live(creds),
            "live_trade_ready": self._can_execute_live(ps, creds),
            "env_credentials_present": bool(self.settings.snaptrade_client_id and self.settings.snaptrade_consumer_key),
            "stored_connection": stored,
        }
