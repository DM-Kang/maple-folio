"""Market regime, sector trends, and live RSS financial news digest service."""

from __future__ import annotations

from datetime import timezone
from email.utils import parsedate_to_datetime
import html
import re
import xml.etree.ElementTree as ET

import httpx

from shared.config import Settings, get_settings
from shared.schemas import (
    MarketOverview,
    MarketRegime,
    NewsItem,
    SectorTrend,
    Sentiment,
    utc_now,
)
from services.market_data.cycle import evaluate_market_cycle
from services.market_data.provider import MarketDataProvider
from services.recommender.llm_analyst import LLMAnalyst


_BULLISH_WORDS = {
    "rally", "surge", "jump", "gain", "beat", "growth", "upgrade", "record",
    "soar", "bull", "cut rates", "rate cut", "strong", "profit", "buy", "outperform",
}
_BEARISH_WORDS = {
    "drop", "fall", "plunge", "miss", "downgrade", "recession", "tariff", "inflation",
    "risk", "warning", "lawsuit", "cut guidance", "selloff", "slump", "fear", "loss",
}

_SYMBOL_ALIASES: dict[str, list[str]] = {
    "NVDA": ["NVDA", "NVIDIA"],
    "MSFT": ["MSFT", "MICROSOFT"],
    "QQQM": ["QQQM", "QQQ", "NASDAQ"],
    "VFV.TO": ["VFV", "S&P 500", "VANGUARD"],
    "XEQT.TO": ["XEQT", "ISHARES"],
    "ZEB.TO": ["ZEB", "CANADIAN BANKS", "BMO"],
    "XEI.TO": ["XEI", "DIVIDEND", "TSX"],
    "RY.TO": ["RY.TO", "ROYAL BANK", "RBC"],
    "SHOP.TO": ["SHOP", "SHOPIFY"],
    "CASH.TO": ["CASH.TO", "BANK OF CANADA", "BOC", "INTEREST RATE"],
}


def _strip_html(raw: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", html.unescape(raw or ""))
    return re.sub(r"\s+", " ", clean).strip()


def _classify_sentiment(text: str) -> Sentiment:
    lower = text.lower()
    bull_hits = sum(1 for w in _BULLISH_WORDS if w in lower)
    bear_hits = sum(1 for w in _BEARISH_WORDS if w in lower)
    if bull_hits > bear_hits:
        return Sentiment.BULLISH
    if bear_hits > bull_hits:
        return Sentiment.BEARISH
    return Sentiment.NEUTRAL


def _extract_related_symbols(text: str) -> list[str]:
    upper = text.upper()
    matched: list[str] = []
    for sym, aliases in _SYMBOL_ALIASES.items():
        if any(alias in upper for alias in aliases):
            matched.append(sym)
    return matched


class NewsDigestService:
    """Builds structured North American market briefings from live RSS + market quotes."""

    _RSS_URLS = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline"
        "?s=XEQT.TO,VFV.TO,ZEB.TO,RY.TO,SHOP.TO,NVDA,MSFT,QQQM&region=CA&lang=en-CA",
        "https://finance.yahoo.com/news/rssindex",
    )
    _HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MapleFolio/0.1)"}

    def __init__(
        self,
        market_provider: MarketDataProvider | None = None,
        settings: Settings | None = None,
        analyst: LLMAnalyst | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.market_provider = market_provider or MarketDataProvider(self.settings)
        self.analyst = analyst or LLMAnalyst(self.settings)
        self._http_client = http_client

    def _fetch_live_rss(self, max_items: int = 8) -> list[NewsItem]:
        """Fetch and parse Yahoo Finance RSS headlines."""
        if not self.settings.live_market_data:
            return []

        items: list[NewsItem] = []
        seen_titles: set[str] = set()
        for url in self._RSS_URLS:
            if len(items) >= max_items:
                break
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(url, headers=self._HEADERS, timeout=6.0)
                else:
                    with httpx.Client(timeout=6.0, follow_redirects=True) as client:
                        resp = client.get(url, headers=self._HEADERS)
                if resp.status_code != 200 or not resp.text.strip():
                    continue
                root = ET.fromstring(resp.text)
                for node in root.findall(".//item"):
                    title = _strip_html(node.findtext("title") or "")
                    if not title or title in seen_titles:
                        continue
                    seen_titles.add(title)
                    desc = _strip_html(node.findtext("description") or "")
                    link = (node.findtext("link") or "").strip()
                    source = _strip_html(node.findtext("source") or "Yahoo Finance RSS")
                    pub_raw = (node.findtext("pubDate") or "").strip()
                    pub_dt = utc_now()
                    if pub_raw:
                        try:
                            parsed = parsedate_to_datetime(pub_raw)
                            pub_dt = (
                                parsed.astimezone(timezone.utc)
                                if parsed.tzinfo
                                else parsed.replace(tzinfo=timezone.utc)
                            )
                        except Exception:
                            pub_dt = utc_now()
                    combined = f"{title} {desc}"
                    items.append(
                        NewsItem(
                            title=title,
                            source=source or "Yahoo Finance RSS",
                            published_at=pub_dt,
                            sentiment=_classify_sentiment(combined),
                            summary=(desc[:220] + "...") if len(desc) > 220 else (desc or title),
                            related_symbols=_extract_related_symbols(combined),
                            url=link,
                        )
                    )
                    if len(items) >= max_items:
                        break
            except Exception:
                continue
        return items

    def _baseline_news(self) -> list[NewsItem]:
        return [
            NewsItem(
                title="캐나다 중앙은행(BoC) 금리 완화 기조 속 TSX 금융·배당 ETF 자금 유입",
                source="Maple Market Desk",
                sentiment=Sentiment.BULLISH,
                summary="금리 부담 완화 기대로 캐나다 주요 은행주(RY.TO, ZEB.TO)와 고배당 ETF(XEI.TO)에 방어적 매수세가 유입되고 있습니다.",
                related_symbols=["ZEB.TO", "RY.TO", "XEI.TO"],
            ),
            NewsItem(
                title="북미 AI 데이터센터 CapEx 확대… 반도체·클라우드 실적 모멘텀 견인",
                source="North America Tech Brief",
                sentiment=Sentiment.BULLISH,
                summary="클라우드 하이퍼스케일러들의 설비투자 확대가 이어지며 NVDA, MSFT 및 나스닥100(QQQM)의 중기 성장 전망을 지지하고 있습니다.",
                related_symbols=["NVDA", "MSFT", "QQQM", "VFV.TO"],
            ),
            NewsItem(
                title="USD/CAD 환율 변동성 지속 — CAD 상장 ETF vs USD 직접투자 환전 비용 점검",
                source="TFSA Strategy Note",
                sentiment=Sentiment.NEUTRAL,
                summary="USD/CAD 환율 변동성이 커지면서 Wealthsimple 일반 계좌(USD 구독 미사용 시 1.5% FX 수수료) 투자자는 VFV.TO·XEQT.TO 등 CAD 티커 활용 효율이 부각되고 있습니다.",
                related_symbols=["XEQT.TO", "VFV.TO", "QQQM"],
            ),
            NewsItem(
                title="고밸류 기술주 변동성 확대 경고… 단기 급등주 비중 관리 권고",
                source="Global Risk Monitor",
                sentiment=Sentiment.BEARISH,
                summary="PER이 높은 일부 성장주(SHOP.TO, NVDA 등)는 실적 가이던스나 금리 재상승 이슈 시 단기 조정이 커질 수 있어 분할 매수 전략이 유리합니다.",
                related_symbols=["SHOP.TO", "NVDA"],
            ),
        ]

    def build_market_overview(self) -> MarketOverview:
        """Compile indices, sector rotation, and live RSS news into a MarketOverview."""
        indices = self.market_provider.list_indices()
        usd_cad = self.market_provider.get_usd_cad_rate()

        live_news = self._fetch_live_rss()
        if live_news:
            news = live_news
            news_source = f"{self.market_provider.last_data_source}+LIVE_RSS"
        else:
            news = self._baseline_news()
            news_source = (
                f"{self.market_provider.last_data_source}+BASELINE_NEWS"
                if self.market_provider.last_data_source.startswith("LIVE")
                else "BASELINE"
            )

        sectors = [
            SectorTrend(
                sector="Semiconductors & AI",
                change_pct=1.42,
                sentiment=Sentiment.BULLISH,
                driver="데이터센터 AI 인프라 투자 지속 및 대형 기술주 실적 가시성",
            ),
            SectorTrend(
                sector="Canadian Financials",
                change_pct=0.58,
                sentiment=Sentiment.BULLISH,
                driver="BoC 통화정책 완화 기조와 견조한 배당 수익률 유입",
            ),
            SectorTrend(
                sector="Global / US Broad ETFs",
                change_pct=0.71,
                sentiment=Sentiment.BULLISH,
                driver="적립식 인덱스 ETF 자금 순유입 지속",
            ),
            SectorTrend(
                sector="Canadian High Dividend / Energy",
                change_pct=0.19,
                sentiment=Sentiment.NEUTRAL,
                driver="유가 등락 속 배당 방어 수요 유지",
            ),
            SectorTrend(
                sector="Cash / Money Market",
                change_pct=0.02,
                sentiment=Sentiment.NEUTRAL,
                driver="기준금리 변화에 따른 현금성 자산 수익률 점진 조정",
            ),
        ]

        vix_item = next((i for i in indices if i.symbol == "^VIX"), None)
        vix_val = vix_item.value if vix_item else 15.0
        if vix_val < 18.0:
            regime = MarketRegime.RISK_ON
        elif vix_val < 25.0:
            regime = MarketRegime.NEUTRAL
        else:
            regime = MarketRegime.RISK_OFF

        quotes = self.market_provider.list_universe()
        cycle_signal = evaluate_market_cycle(indices, sectors, news, quotes)

        draft = MarketOverview(
            regime=regime,
            cycle_signal=cycle_signal,
            macro_summary="",
            usd_cad_rate=usd_cad,
            data_source=news_source,
            indices=indices,
            sector_trends=sectors,
            news=news,
            generated_at=utc_now(),
        )
        summary_text, _ = self.analyst.summarize_market_brief(draft)
        draft.macro_summary = summary_text
        return draft
