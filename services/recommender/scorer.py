"""0~100% multi-factor investment scoring engine tailored to Wealthsimple TFSA."""

from __future__ import annotations

from shared.config import Settings, get_settings
from shared.schemas import (
    AssetQuote,
    AssetType,
    Currency,
    MarketOverview,
    PortfolioSettings,
    Recommendation,
    RecommendationAction,
    ScoreBreakdown,
    Sentiment,
    us_dividend_withholding_ratio,
    utc_now,
)
from services.market_data.provider import CAD_CDR_ALTERNATIVES
from services.recommender.llm_analyst import LLMAnalyst


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return round(max(low, min(high, value)), 1)


class RecommendationEngine:
    """Scores Wealthsimple TFSA securities from 0 to 100% with bullish/bearish factors."""

    def __init__(
        self,
        analyst: LLMAnalyst | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.analyst = analyst or LLMAnalyst(self.settings)

    def score_universe(
        self,
        quotes: list[AssetQuote],
        overview: MarketOverview,
        portfolio_settings: PortfolioSettings,
    ) -> list[Recommendation]:
        """Score every quote in the universe and sort highest score first."""
        scored = [self.score_asset(q, overview, portfolio_settings) for q in quotes]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def score_asset(
        self,
        quote: AssetQuote,
        overview: MarketOverview,
        portfolio_settings: PortfolioSettings,
    ) -> Recommendation:
        """Compute deterministic 0~100% recommendation score and detailed catalysts."""
        # 1. Technical (25%): 3M momentum + position inside 52-week range
        span = max(quote.week52_high - quote.week52_low, 0.01)
        pos_52w = (quote.price - quote.week52_low) / span
        momentum_pts = 55.0 + quote.change_pct_3m * 1.4
        # Sweet spot near healthy uptrend without extreme overextension
        range_pts = 15.0 if 0.50 <= pos_52w <= 0.92 else 8.0
        technical = _clamp(momentum_pts + range_pts)

        # 2. Fundamental & Cost (25%): low MER, sector-relative P/E (with unprofitable stock penalty), dividend support
        fundamental = 62.0
        if quote.mer_pct is not None:
            if quote.mer_pct <= 0.15:
                fundamental += 18.0
            elif quote.mer_pct <= 0.30:
                fundamental += 12.0
            else:
                fundamental += 4.0

        sec_l = (quote.sector or "").lower()
        if any(k in sec_l for k in ("health", "bio", "pharma", "med")):
            sector_pe_ref = 26.0
        elif any(k in sec_l for k in ("semi", "software", "cloud", "quantum", "cyber", "technology", "tech", " ai")) or sec_l == "ai":
            sector_pe_ref = 32.0
        elif any(k in sec_l for k in ("bank", "fin", "energy", "oil", "util", "reit", "real estate", "telecom")):
            sector_pe_ref = 16.0
        else:
            sector_pe_ref = 22.0

        if quote.pe_ratio is not None:
            pe_rel = quote.pe_ratio / sector_pe_ref
            if pe_rel <= 0.85:
                fundamental += 14.0
            elif pe_rel <= 1.35:
                fundamental += 9.0
            elif pe_rel <= 2.20:
                fundamental += 2.0
            else:
                fundamental -= 6.0
        elif quote.asset_type == AssetType.STOCK:
            # Unprofitable / missing-earnings individual stocks receive penalty instead of neutral 0
            fundamental -= 6.0

        if quote.dividend_yield_pct >= 3.0:
            fundamental += 8.0
        elif quote.dividend_yield_pct >= 1.0:
            fundamental += 4.0
        fundamental = _clamp(fundamental)

        # 3. Sentiment (20%): news matches + sector alignment
        sentiment = 60.0
        for news in overview.news:
            if quote.symbol in news.related_symbols:
                if news.sentiment == Sentiment.BULLISH:
                    sentiment += 14.0
                elif news.sentiment == Sentiment.BEARISH:
                    sentiment -= 12.0
        for sector in overview.sector_trends:
            if any(tok.lower() in quote.sector.lower() for tok in sector.sector.split()):
                if sector.sentiment == Sentiment.BULLISH:
                    sentiment += 8.0
                elif sector.sentiment == Sentiment.BEARISH:
                    sentiment -= 8.0
                break
        sentiment = _clamp(sentiment)

        # 4. TFSA & Wealthsimple Efficiency (15%)
        tfsa_efficiency = 88.0 if quote.tfsa_eligible else 0.0
        if not quote.wealthsimple_tradable:
            tfsa_efficiency = min(tfsa_efficiency, 15.0)
        fx_fee_pct = 0.0
        us_wh_ratio = us_dividend_withholding_ratio(quote.symbol, quote.currency)
        us_withholding = us_wh_ratio > 0.0 and quote.dividend_yield_pct > 0.0
        if quote.currency == Currency.USD:
            if not portfolio_settings.ws_has_usd_account:
                fx_fee_pct = portfolio_settings.ws_fx_fee_pct
                tfsa_efficiency -= 18.0
        elif quote.asset_type in {AssetType.ETF, AssetType.STOCK}:
            tfsa_efficiency += 8.0
        if us_wh_ratio > 0.0 and quote.dividend_yield_pct > 1.0:
            tfsa_efficiency -= round(10.0 * us_wh_ratio, 1)
        tfsa_efficiency = _clamp(tfsa_efficiency)

        # 5. Risk Quality (15%): volatility & beta adjusted by user risk profile
        risk_quality = 85.0 - quote.volatility_pct * 1.15
        if portfolio_settings.risk_profile == "CONSERVATIVE" and quote.volatility_pct > 25.0:
            risk_quality -= 15.0
        elif portfolio_settings.risk_profile == "AGGRESSIVE" and quote.change_pct_3m > 12.0:
            risk_quality += 8.0
        risk_quality = _clamp(risk_quality)

        breakdown = ScoreBreakdown(
            technical=technical,
            fundamental=fundamental,
            sentiment=sentiment,
            tfsa_efficiency=tfsa_efficiency,
            risk_quality=risk_quality,
        )

        weighted = (
            breakdown.technical * 0.25
            + breakdown.fundamental * 0.25
            + breakdown.sentiment * 0.20
            + breakdown.tfsa_efficiency * 0.15
            + breakdown.risk_quality * 0.15
        )
        if not quote.tfsa_eligible or not quote.wealthsimple_tradable:
            weighted = min(weighted, 28.0)

        final_score = _clamp(weighted)
        action = self._map_action(final_score, quote)
        rationale, llm_enriched = self.analyst.build_rationale(
            quote=quote,
            score=final_score,
            breakdown=breakdown,
            overview=overview,
            has_usd_account=portfolio_settings.ws_has_usd_account,
        )

        cad_alt, cad_alt_note = CAD_CDR_ALTERNATIVES.get(quote.symbol, ("", ""))

        return Recommendation(
            symbol=quote.symbol,
            name=quote.name,
            exchange=quote.exchange,
            asset_type=quote.asset_type,
            currency=quote.currency,
            sector=quote.sector,
            current_price=quote.price,
            change_pct_1d=quote.change_pct_1d,
            dividend_yield_pct=quote.dividend_yield_pct,
            mer_pct=quote.mer_pct,
            score=final_score,
            action=action,
            breakdown=breakdown,
            rationale=rationale,
            bullish_factors=list(quote.bullish_catalysts),
            bearish_factors=list(quote.bearish_catalysts),
            tfsa_eligible=quote.tfsa_eligible,
            wealthsimple_tradable=quote.wealthsimple_tradable,
            estimated_fx_fee_pct=fx_fee_pct,
            us_withholding_tax_applies=us_withholding,
            llm_enriched=llm_enriched,
            cad_alternative=cad_alt,
            cad_alternative_note=cad_alt_note,
            data_source=overview.data_source,
            generated_at=utc_now(),
        )

    @staticmethod
    def _map_action(score: float, quote: AssetQuote) -> RecommendationAction:
        if not quote.tfsa_eligible or not quote.wealthsimple_tradable:
            return RecommendationAction.AVOID
        if score >= 78.0:
            return RecommendationAction.STRONG_BUY
        if score >= 65.0:
            return RecommendationAction.BUY
        if score >= 52.0:
            return RecommendationAction.HOLD
        if score >= 38.0:
            return RecommendationAction.WATCH
        return RecommendationAction.AVOID
