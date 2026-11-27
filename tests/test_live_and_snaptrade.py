"""Tests for live Yahoo Finance parsing, RSS news parsing, and SnapTrade Wealthsimple sync."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import httpx

from services.api.orchestrator import InvestmentOrchestrator, ProposalError
from services.broker.wealthsimple import WealthsimpleBrokerAdapter
from services.market_data.news import NewsDigestService
from services.market_data.provider import MarketDataProvider
from shared.config import Settings
from shared.schemas import AssetType, Currency, OrderSide, PortfolioSettings, Position
from shared.storage import InvestmentRepository


class _FakeSnapTradeGateway:
    """In-memory fake SnapTradeGateway simulating Wealthsimple TFSA onboarding and trading."""

    def __init__(self, client_id: str, consumer_key: str) -> None:
        self.client_id = client_id
        self.consumer_key = consumer_key
        self.placed_orders: list[str] = []

    def register_user(self, user_id: str) -> str:
        return f"secret-for-{user_id}"

    def create_connection_portal_url(
        self,
        user_id: str,
        user_secret: str,
        trade_enabled: bool = False,
        custom_redirect: str | None = None,
    ) -> str:
        mode = "trade" if trade_enabled else "read"
        return f"https://app.snaptrade.com/connect?user={user_id}&mode={mode}"

    def list_accounts(self, user_id: str, user_secret: str) -> list[dict]:
        return [
            {
                "account_id": "ws-real-tfsa-001",
                "name": "Wealthsimple TFSA",
                "number": "HQ123456TFSA",
                "institution_name": "Wealthsimple",
                "account_type": "TFSA",
                "is_tfsa": True,
                "currency": "CAD",
            }
        ]

    def get_account_balances_and_positions(
        self,
        user_id: str,
        user_secret: str,
        account_id: str,
    ) -> tuple[float, float, list[Position]]:
        return (
            3200.50,
            150.00,
            [
                Position(
                    symbol="XEQT.TO",
                    name="iShares Core Equity ETF Portfolio",
                    asset_type=AssetType.ETF,
                    currency=Currency.CAD,
                    quantity=100.0,
                    avg_cost=30.0,
                    market_price=35.0,
                    market_value_cad=3500.0,
                )
            ],
        )

    def place_order(self, user_id: str, user_secret: str, account_id: str, proposal) -> dict:
        self.placed_orders.append(proposal.proposal_id)
        return {
            "broker_order_id": f"st-live-{proposal.symbol}",
            "execution_mode": "LIVE_SNAPTRADE",
            "message": f"[실계좌 SnapTrade 체결요청 완료] {proposal.symbol}",
        }


class LiveMarketAndSnapTradeTests(unittest.TestCase):
    """Verify mocked live Yahoo/RSS parsing and SnapTrade Wealthsimple integration."""

    def test_live_yahoo_chart_and_rss_parsing(self) -> None:
        sample_chart = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "regularMarketPrice": 36.0,
                            "previousClose": 35.0,
                            "fiftyTwoWeekHigh": 37.5,
                            "fiftyTwoWeekLow": 28.0,
                        },
                        "indicators": {
                            "quote": [{"close": [30.0, 31.2, 32.5, 33.8, 35.0, 36.0]}]
                        },
                    }
                ]
            }
        }
        sample_rss = """<?xml version="1.0" encoding="UTF-8" ?>
        <rss version="2.0"><channel>
          <item>
            <title>NVIDIA surges on record AI data center growth</title>
            <link>https://example.com/nvda</link>
            <description>Strong AI chip demand drives rally for NVDA.</description>
            <pubDate>Fri, 27 Nov 2026 12:00:00 +0000</pubDate>
          </item>
        </channel></rss>"""

        def handler(request: httpx.Request) -> httpx.Response:
            if "finance.yahoo.com/v8/finance/chart" in str(request.url):
                return httpx.Response(200, json=sample_chart)
            return httpx.Response(200, text=sample_rss)

        transport = httpx.MockTransport(handler)
        client = httpx.Client(transport=transport)
        settings = Settings(MAPLE_LIVE_MARKET_DATA=True, MAPLE_ALLOW_HOST_OLLAMA=False)

        provider = MarketDataProvider(settings=settings, http_client=client)
        quote = provider.get_quote("XEQT.TO")
        self.assertIsNotNone(quote)
        assert quote is not None
        self.assertEqual(quote.price, 36.0)
        self.assertAlmostEqual(quote.change_pct_1d, 2.86, places=2)
        self.assertAlmostEqual(quote.change_pct_3m, 20.0, places=2)

        news_svc = NewsDigestService(market_provider=provider, settings=settings, http_client=client)
        overview = news_svc.build_market_overview()
        self.assertIn("LIVE_RSS", overview.data_source)
        self.assertEqual(overview.news[0].sentiment.value, "BULLISH")
        self.assertIn("NVDA", overview.news[0].related_symbols)

    def test_snaptrade_onboarding_live_read_and_approval_gated_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            settings = Settings(
                MAPLE_HOME=home,
                MAPLE_DRY_RUN=True,
                MAPLE_LIVE_TRADING_ENABLED=False,
                MAPLE_LIVE_MARKET_DATA=False,
            )
            repo = InvestmentRepository(db_path=home / "st.db", settings=settings)
            fake_gw = _FakeSnapTradeGateway("cid", "ckey")
            broker = WealthsimpleBrokerAdapter(
                repo=repo,
                settings=settings,
                gateway_factory=lambda cid, ckey: fake_gw,
            )

            # 1. Onboarding steps
            broker.connections.save_wealthsimple_connection(
                snaptrade_client_id="cid",
                snaptrade_consumer_key="ckey",
                snaptrade_user_id="vincent-tfsa",
                live_enabled=True,
            )
            reg = broker.connections.register_snaptrade_user()
            self.assertEqual(reg["status"], "USER_REGISTERED")
            portal = broker.connections.get_wealthsimple_portal_url(trade_enabled=True)
            self.assertIn("mode=trade", portal["redirect_uri"])
            accounts = broker.connections.list_wealthsimple_accounts()
            self.assertTrue(accounts[0]["is_tfsa"])
            sel = broker.connections.select_wealthsimple_account("ws-real-tfsa-001")
            self.assertEqual(sel["status"], "CONNECTED")

            # 2. Live read sync works even while dry_run=True
            snap = broker.get_account_snapshot()
            self.assertEqual(snap.connection_mode, "LIVE_SNAPTRADE_READONLY")
            self.assertEqual(snap.data_source, "LIVE_SNAPTRADE")
            self.assertEqual(snap.cash_cad, 3200.50)
            self.assertEqual(snap.positions[0].symbol, "XEQT.TO")

            # 3. Orchestrator with live trading enabled routes approved orders to SnapTrade
            orch = InvestmentOrchestrator(repo=repo, settings=settings)
            orch.broker = broker
            orch.connections = broker.connections
            ps = repo.get_portfolio_settings()
            ps.dry_run = False
            ps.live_trading_enabled = True
            repo.save_portfolio_settings(ps)

            prop = orch.create_order_proposal(symbol="XEQT.TO", side=OrderSide.BUY, quantity=5)
            with self.assertRaises(ProposalError):
                orch.execute_proposal(prop.proposal_id)

            orch.decide_proposal(prop.proposal_id, "APPROVE", note="Go live")
            executed = orch.execute_proposal(prop.proposal_id)
            self.assertEqual(executed.execution_mode, "LIVE_SNAPTRADE")
            self.assertEqual(executed.broker_order_id, "st-live-XEQT.TO")
            self.assertEqual(fake_gw.placed_orders, [prop.proposal_id])


if __name__ == "__main__":
    unittest.main()
