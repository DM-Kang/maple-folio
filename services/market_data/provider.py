"""Wealthsimple TFSA tradable universe and live Yahoo Finance v8 market data provider."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import time
from typing import TYPE_CHECKING, Any

import httpx

from shared.config import Settings, get_settings
from shared.schemas import AssetQuote, AssetType, Currency, MarketIndex

if TYPE_CHECKING:
    from shared.storage import InvestmentRepository

_LAST_LIVE_QUOTES_KEY = "market_last_live_quotes_v1"


CAD_CDR_ALTERNATIVES: dict[str, tuple[str, str]] = {
    "NVDA": ("NVDA.NE", "Cboe Canada 상장 NVDA CDR — Wealthsimple CAD 0% 환전수수료 거래 가능"),
    "MSFT": ("MSFT.NE", "Cboe Canada 상장 MSFT CDR — Wealthsimple CAD 0% 환전수수료 거래 가능"),
    "AAPL": ("AAPL.NE", "Cboe Canada 상장 AAPL CDR — Wealthsimple CAD 0% 환전수수료 거래 가능"),
    "AMZN": ("AMZN.NE", "Cboe Canada 상장 AMZN CDR — Wealthsimple CAD 0% 환전수수료 거래 가능"),
    "GOOGL": ("GOOG.NE", "Cboe Canada 상장 Alphabet CDR — CAD 거래 가능"),
    "META": ("META.NE", "Cboe Canada 상장 META CDR — CAD 거래 가능"),
    "VOO": ("VFV.TO", "TSX 상장 Vanguard S&P 500 CAD ETF — 1.5% 환전수수료 절감"),
    "SPY": ("VFV.TO", "TSX 상장 Vanguard S&P 500 CAD ETF — 1.5% 환전수수료 절감"),
    "QQQM": ("XQQ.TO / QQC.TO", "TSX 상장 NASDAQ-100 CAD ETF — 1.5% 환전수수료 절감"),
    "QQQ": ("XQQ.TO / QQC.TO", "TSX 상장 NASDAQ-100 CAD ETF — 1.5% 환전수수료 절감"),
    "VT": ("XEQT.TO", "TSX 상장 글로벌 올인원 CAD ETF — 1.5% 환전수수료 절감"),
}


_BASELINE_UNIVERSE: list[dict[str, Any]] = [
    {
        "symbol": "XEQT.TO",
        "name": "iShares Core Equity ETF Portfolio",
        "exchange": "TSX",
        "asset_type": AssetType.ETF,
        "currency": Currency.CAD,
        "sector": "Global Equity ETF",
        "price": 34.25,
        "change_pct_1d": 0.62,
        "change_pct_3m": 7.8,
        "week52_low": 27.90,
        "week52_high": 35.10,
        "pe_ratio": 19.4,
        "mer_pct": 0.20,
        "dividend_yield_pct": 1.85,
        "beta": 0.96,
        "volatility_pct": 11.8,
        "avg_volume_m": 1.45,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "글로벌 선진국·신흥국 주식 9,000여 종목에 CAD 단일 티커로 초분산 투자",
            "연 보수(MER) 0.20%의 저비용 장기 복리 구조 및 리밸런싱 자동화",
            "Wealthsimple CAD 거래 시 환전 수수료(1.5%) 없이 적립식 매수 가능",
        ],
        "bearish_catalysts": [
            "주식 100% 비중으로 글로벌 증시 조정 시 단기 낙폭 확대 가능",
            "미국·해외 기초자산 배당에 대한 내부 외국납부세액 일부 발생",
        ],
    },
    {
        "symbol": "VFV.TO",
        "name": "Vanguard S&P 500 Index ETF (CAD)",
        "exchange": "TSX",
        "asset_type": AssetType.ETF,
        "currency": Currency.CAD,
        "sector": "US Broad Equity ETF",
        "price": 144.80,
        "change_pct_1d": 0.74,
        "change_pct_3m": 9.4,
        "week52_low": 112.40,
        "week52_high": 147.90,
        "pe_ratio": 24.8,
        "mer_pct": 0.09,
        "dividend_yield_pct": 1.12,
        "beta": 1.02,
        "volatility_pct": 13.4,
        "avg_volume_m": 1.12,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "미국 대형 우량주(S&P 500) 기업 이익 성장세 및 AI 생산성 수혜",
            "MER 0.09% 업계 최저 수준 비용 및 TSX 상장 CAD 거래로 환전 수수료 절감",
            "USD/CAD 강세 구간에서 비환헤지 환노출 방어 효과",
        ],
        "bearish_catalysts": [
            "빅테크 상위 종목 집중도 심화에 따른 밸류에이션 부담",
            "TFSA 내 미국 배당금 15% 원천징수세는 ETF 내부에서 차감(환급 불가)",
        ],
    },
    {
        "symbol": "ZEB.TO",
        "name": "BMO Equal Weight Banks Index ETF",
        "exchange": "TSX",
        "asset_type": AssetType.ETF,
        "currency": Currency.CAD,
        "sector": "Canadian Financials ETF",
        "price": 41.60,
        "change_pct_1d": 0.38,
        "change_pct_3m": 11.2,
        "week52_low": 33.10,
        "week52_high": 42.40,
        "pe_ratio": 12.6,
        "mer_pct": 0.28,
        "dividend_yield_pct": 4.25,
        "beta": 0.88,
        "volatility_pct": 12.1,
        "avg_volume_m": 0.92,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "캐나다 6대 대형 은행 동일가중 분산 및 4%대 세금 면제(TFSA) 배당 수익",
            "캐나다 중앙은행(BoC) 금리 완화 기조에 따른 순이자마진·대출 건전성 개선 기대",
            "캐나다 상장 CAD 배당으로 15% 미국 원천징수세 부담 없음",
        ],
        "bearish_catalysts": [
            "캐나다 가계 부채 및 모기지 갱신 리스크에 따른 대손충당금 확대 우려",
            "금융 단일 섹터 집중으로 성장주 강세장에서 상대 수익률 둔화 가능",
        ],
    },
    {
        "symbol": "XEI.TO",
        "name": "iShares S&P/TSX Composite High Dividend Index ETF",
        "exchange": "TSX",
        "asset_type": AssetType.ETF,
        "currency": Currency.CAD,
        "sector": "Canadian Dividend ETF",
        "price": 28.95,
        "change_pct_1d": 0.21,
        "change_pct_3m": 6.9,
        "week52_low": 24.10,
        "week52_high": 29.40,
        "pe_ratio": 13.8,
        "mer_pct": 0.22,
        "dividend_yield_pct": 5.15,
        "beta": 0.81,
        "volatility_pct": 10.6,
        "avg_volume_m": 0.78,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "월배당(5%대) 캐나다 에너지·유틸리티·금융 우량주로 TFSA 현금흐름 극대화",
            "CAD 상장·CAD 배당으로 환전 수수료 및 해외 원천징수세 제로",
            "낮은 베타(0.81)로 변동성 장세에서 방어적 완충 역할",
        ],
        "bearish_catalysts": [
            "원유·천연가스 가격 변동성에 따른 에너지 섹터 실적 민감도",
            "고금리 장기화 시 배당주 상대 매력도 약화 가능성",
        ],
    },
    {
        "symbol": "CASH.TO",
        "name": "Global X High Interest Savings ETF",
        "exchange": "TSX",
        "asset_type": AssetType.FUND,
        "currency": Currency.CAD,
        "sector": "Money Market / Cash Fund",
        "price": 50.08,
        "change_pct_1d": 0.02,
        "change_pct_3m": 0.95,
        "week52_low": 50.00,
        "week52_high": 50.22,
        "pe_ratio": None,
        "mer_pct": 0.11,
        "dividend_yield_pct": 3.45,
        "beta": 0.02,
        "volatility_pct": 0.6,
        "avg_volume_m": 1.85,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "TFSA 내 대기 현금 파킹에 최적화된 초저변동성 월분배 현금성 펀드",
            "CAD 시중은행 예치 구조로 원금 변동 리스크 극소화",
        ],
        "bearish_catalysts": [
            "BoC 기준금리 인하 시 월 분배금 수익률 점진적 하락",
            "인플레이션 및 주식 강세장에서 자본 차익 기회 제한",
        ],
    },
    {
        "symbol": "RY.TO",
        "name": "Royal Bank of Canada",
        "exchange": "TSX",
        "asset_type": AssetType.STOCK,
        "currency": Currency.CAD,
        "sector": "Financials",
        "price": 173.40,
        "change_pct_1d": 0.45,
        "change_pct_3m": 10.1,
        "week52_low": 131.20,
        "week52_high": 176.80,
        "pe_ratio": 14.3,
        "mer_pct": None,
        "dividend_yield_pct": 3.35,
        "beta": 0.85,
        "volatility_pct": 13.8,
        "avg_volume_m": 3.10,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "캐나다 시가총액 1위 은행의 탄탄한 자본비율(CET1) 및 HSBC 캐나다 인수 시너지",
            "꾸준한 배당 성장 이력과 TFSA 비과세 복리 수혜",
        ],
        "bearish_catalysts": [
            "단기 주가 52주 신고가 부근 도달에 따른 차익실현 매물 출회 가능",
            "캐나다 부동산·상업용 모기지 연체율 상승 리스크",
        ],
    },
    {
        "symbol": "SHOP.TO",
        "name": "Shopify Inc.",
        "exchange": "TSX",
        "asset_type": AssetType.STOCK,
        "currency": Currency.CAD,
        "sector": "Information Technology",
        "price": 152.30,
        "change_pct_1d": 1.65,
        "change_pct_3m": 22.4,
        "week52_low": 71.50,
        "week52_high": 158.90,
        "pe_ratio": 78.5,
        "mer_pct": None,
        "dividend_yield_pct": 0.0,
        "beta": 1.68,
        "volatility_pct": 36.2,
        "avg_volume_m": 2.40,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "글로벌 이커머스 거래액(GMV) 및 B2B 엔터프라이즈 고객 유입 가속",
            "물류 사업 매각 이후 잉여현금흐름(FCF) 마진 구조적 개선",
            "TSX 상장 CAD 주식으로 환전 수수료 없이 고성장 테크 익스포저 확보",
        ],
        "bearish_catalysts": [
            "높은 PER 밸류에이션으로 금리 반등 또는 가이던스 둔화 시 급락 위험",
            "높은 변동성으로 보수적 TFSA 계좌에는 비중 조절 필수",
        ],
    },
    {
        "symbol": "NVDA",
        "name": "NVIDIA Corporation",
        "exchange": "NASDAQ",
        "asset_type": AssetType.STOCK,
        "currency": Currency.USD,
        "sector": "Semiconductors / AI",
        "price": 138.60,
        "change_pct_1d": 1.85,
        "change_pct_3m": 16.5,
        "week52_low": 66.20,
        "week52_high": 149.70,
        "pe_ratio": 46.2,
        "mer_pct": None,
        "dividend_yield_pct": 0.03,
        "beta": 1.62,
        "volatility_pct": 38.5,
        "avg_volume_m": 240.0,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "차세대 AI GPU(Blackwell/Rubin) 데이터센터 수요 지속 및 CUDA 생태계 해자",
            "배당수익률이 0.03%로 극히 낮아 TFSA 내 미국 배당 원천징수 손실 미미",
        ],
        "bearish_catalysts": [
            "빅테크 자체 칩(ASIC) 개발 경쟁 및 수출 규제 리스크",
            "Wealthsimple USD 계좌 미보유 시 1.5% 환전 수수료 발생 및 높은 변동성",
        ],
    },
    {
        "symbol": "QQQM",
        "name": "Invesco NASDAQ 100 ETF",
        "exchange": "NASDAQ",
        "asset_type": AssetType.ETF,
        "currency": Currency.USD,
        "sector": "US Tech / Growth ETF",
        "price": 211.40,
        "change_pct_1d": 0.92,
        "change_pct_3m": 10.4,
        "week52_low": 164.30,
        "week52_high": 215.20,
        "pe_ratio": 29.5,
        "mer_pct": 0.15,
        "dividend_yield_pct": 0.58,
        "beta": 1.18,
        "volatility_pct": 18.2,
        "avg_volume_m": 2.90,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "QQQ 대비 낮은 보수(0.15%)로 미국 나스닥100 혁신 기업 장기 보유 적합",
            "낮은 배당수익률(0.58%)로 TFSA 내 자본 이득 비과세 극대화 전략과 부합",
        ],
        "bearish_catalysts": [
            "USD 매수 시 Wealthsimple 1.5% 환전 수수료(USD 계좌 없을 경우) 발생",
            "미국 상장 ETF 배당금 15% 원천징수세 적용",
        ],
    },
    {
        "symbol": "MSFT",
        "name": "Microsoft Corporation",
        "exchange": "NASDAQ",
        "asset_type": AssetType.STOCK,
        "currency": Currency.USD,
        "sector": "Cloud & Enterprise AI",
        "price": 428.50,
        "change_pct_1d": 0.55,
        "change_pct_3m": 5.2,
        "week52_low": 366.50,
        "week52_high": 468.35,
        "pe_ratio": 33.8,
        "mer_pct": None,
        "dividend_yield_pct": 0.78,
        "beta": 0.94,
        "volatility_pct": 19.4,
        "avg_volume_m": 19.5,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            "Azure 클라우드 성장 및 엔터프라이즈 Copilot 구독 수익 확대",
            "AAA 신용등급과 견조한 영업현금흐름을 갖춘 핵심 우량주",
        ],
        "bearish_catalysts": [
            "AI 데이터센터 대규모 설비투자(CapEx) 증가로 단기 마진 압박 우려",
            "USD 거래 환전 비용(1.5%) 및 배당금 15% 미국 원천징수 적용",
        ],
    },
    {
        "symbol": "TDB902",
        "name": "TD US Index Fund - Series e (Mutual Fund Reference)",
        "exchange": "FUNDSERV",
        "asset_type": AssetType.FUND,
        "currency": Currency.CAD,
        "sector": "Index Mutual Fund",
        "price": 141.20,
        "change_pct_1d": 0.52,
        "change_pct_3m": 8.9,
        "week52_low": 110.80,
        "week52_high": 144.00,
        "pe_ratio": 24.8,
        "mer_pct": 0.28,
        "dividend_yield_pct": 1.05,
        "beta": 1.01,
        "volatility_pct": 13.5,
        "avg_volume_m": 0.15,
        "tfsa_eligible": True,
        "wealthsimple_tradable": False,
        "bullish_catalysts": [
            "저비용 미국 S&P 500 인덱스 펀드 트랙레코드 보유",
        ],
        "bearish_catalysts": [
            "전통 은행 계열 뮤추얼펀드(FundSERV)로 Wealthsimple 직접 거래 미지원(대신 VFV.TO 권장)",
        ],
    },
]


def _build_catalog_entry(
    symbol: str,
    name: str,
    exchange: str,
    asset_type: AssetType,
    currency: Currency,
    sector: str,
    price: float,
    change_pct_3m: float,
    dividend_yield_pct: float = 0.0,
    mer_pct: float | None = None,
    pe_ratio: float | None = None,
    volatility_pct: float = 16.0,
    beta: float = 1.0,
    source_tag: str = "Wealthsimple TFSA 유니버스",
    avg_volume_m: float = 2.5,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "name": name,
        "exchange": exchange,
        "asset_type": asset_type,
        "currency": currency,
        "sector": sector,
        "price": price,
        "change_pct_1d": 0.45,
        "change_pct_3m": change_pct_3m,
        "week52_low": round(price * 0.78, 2),
        "week52_high": round(price * 1.10, 2),
        "pe_ratio": pe_ratio,
        "mer_pct": mer_pct,
        "dividend_yield_pct": dividend_yield_pct,
        "beta": beta,
        "volatility_pct": volatility_pct,
        "avg_volume_m": avg_volume_m,
        "tfsa_eligible": True,
        "wealthsimple_tradable": True,
        "bullish_catalysts": [
            f"{source_tag} 상장 유동성 우수 종목 ({exchange} · {sector})",
        ],
        "bearish_catalysts": [
            "개별 섹터·시장 변동성 및 TFSA 장기 보유 원칙 점검 필요",
        ],
    }


_EXTENDED_WEALTHSIMPLE_CATALOG: list[dict[str, Any]] = [
    # --- TSX Core, Dividend, Bond, Commodity ETFs (CAD, 0% FX) ---
    _build_catalog_entry("VEQT.TO", "Vanguard All-Equity ETF Portfolio", "TSX", AssetType.ETF, Currency.CAD, "Global Equity ETF", 45.20, 7.6, 1.65, 0.24, 19.6, 11.6, 0.96),
    _build_catalog_entry("XUU.TO", "iShares Core S&P U.S. Total Market Index ETF", "TSX", AssetType.ETF, Currency.CAD, "US Broad Equity ETF", 58.10, 8.9, 1.15, 0.07, 24.5, 13.8, 1.02),
    _build_catalog_entry("XQQ.TO", "iShares NASDAQ 100 Index ETF (CAD-Hedged)", "TSX", AssetType.ETF, Currency.CAD, "US Tech Growth ETF", 152.00, 10.5, 0.45, 0.39, 31.0, 18.2, 1.18),
    _build_catalog_entry("QQC.TO", "Invesco NASDAQ 100 Index ETF (CAD)", "TSX", AssetType.ETF, Currency.CAD, "US Tech Growth ETF", 34.40, 10.8, 0.50, 0.20, 31.0, 18.0, 1.16),
    _build_catalog_entry("XIC.TO", "iShares Core S&P/TSX Capped Composite ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Broad Equity ETF", 39.80, 7.1, 2.85, 0.06, 15.8, 11.4, 0.89),
    _build_catalog_entry("XIU.TO", "iShares S&P/TSX 60 Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Large Cap ETF", 38.90, 7.4, 2.95, 0.18, 15.6, 11.2, 0.88),
    _build_catalog_entry("VDY.TO", "Vanguard FTSE Canadian High Dividend Yield ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Dividend ETF", 48.90, 8.2, 4.65, 0.22, 13.4, 10.9, 0.84),
    _build_catalog_entry("XDIV.TO", "iShares Core MSCI Canadian Quality Dividend ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Dividend ETF", 31.10, 7.9, 4.45, 0.11, 13.9, 10.5, 0.82),
    _build_catalog_entry("CBIL.TO", "Global X 0-3 Month T-Bill ETF", "TSX", AssetType.FUND, Currency.CAD, "Cash Equivalents", 50.05, 0.9, 3.80, 0.12, None, 0.6, 0.02),
    _build_catalog_entry("ZAG.TO", "BMO Aggregate Bond Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Fixed Income", 13.95, 2.1, 3.45, 0.09, None, 5.8, 0.22),
    _build_catalog_entry("XBB.TO", "iShares Core Canadian Universe Bond Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Fixed Income", 28.10, 2.0, 3.40, 0.10, None, 5.7, 0.21),
    _build_catalog_entry("ZGLD.TO", "BMO Gold Bullion ETF (CAD)", "TSX", AssetType.ETF, Currency.CAD, "Precious Metals ETF", 42.50, 9.8, 0.0, 0.23, None, 15.5, 0.25),
    _build_catalog_entry("XEG.TO", "iShares S&P/TSX Capped Energy Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Energy ETF", 18.60, 5.4, 3.85, 0.61, 11.5, 22.4, 1.08),
    _build_catalog_entry("XGD.TO", "iShares S&P/TSX Global Gold Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Gold Miners ETF", 24.80, 11.5, 1.10, 0.61, 18.0, 28.5, 0.68),
    _build_catalog_entry("XRE.TO", "iShares S&P/TSX Capped REIT Index ETF", "TSX", AssetType.ETF, Currency.CAD, "Canadian Real Estate", 15.90, 4.2, 4.95, 0.61, 14.5, 14.2, 0.78),
    # --- TSX Blue-Chip Stocks (CAD, 0% FX) ---
    _build_catalog_entry("TD.TO", "Toronto-Dominion Bank", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Financials", 82.40, 5.2, 4.85, None, 11.8, 15.2, 0.85),
    _build_catalog_entry("BNS.TO", "Bank of Nova Scotia", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Financials", 74.10, 6.8, 5.75, None, 11.2, 16.0, 0.90),
    _build_catalog_entry("BMO.TO", "Bank of Montreal", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Financials", 136.50, 7.5, 4.55, None, 12.9, 15.6, 0.92),
    _build_catalog_entry("ENB.TO", "Enbridge Inc.", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Energy Infrastructure", 59.80, 6.4, 6.15, None, 17.2, 13.8, 0.76),
    _build_catalog_entry("CNQ.TO", "Canadian Natural Resources Ltd.", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Energy", 47.90, 6.1, 4.45, None, 12.4, 21.8, 1.05),
    _build_catalog_entry("SU.TO", "Suncor Energy Inc.", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Energy", 54.60, 7.0, 4.10, None, 11.3, 22.0, 1.04),
    _build_catalog_entry("CP.TO", "Canadian Pacific Kansas City", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Industrials", 112.40, 5.8, 0.70, None, 24.2, 16.5, 0.95),
    _build_catalog_entry("CNR.TO", "Canadian National Railway", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Industrials", 156.20, 4.9, 2.15, None, 20.8, 15.4, 0.89),
    _build_catalog_entry("CSU.TO", "Constellation Software Inc.", "TSX", AssetType.STOCK, Currency.CAD, "Canadian Technology", 4420.00, 9.2, 0.12, None, 38.5, 19.8, 0.98),
    _build_catalog_entry("BN.TO", "Brookfield Corporation", "TSX", AssetType.STOCK, Currency.CAD, "Asset Management", 81.20, 11.4, 0.55, None, 22.4, 21.2, 1.15),
    _build_catalog_entry("ATD.TO", "Alimentation Couche-Tard", "TSX", AssetType.STOCK, Currency.CAD, "Consumer Defensive", 79.40, 5.1, 0.95, None, 19.1, 14.9, 0.74),
    _build_catalog_entry("FTS.TO", "Fortis Inc.", "TSX", AssetType.STOCK, Currency.CAD, "Utilities", 61.50, 4.6, 3.95, None, 18.4, 11.8, 0.55),
    # --- Cboe Canada CAD CDRs (0% FX exposure to US mega-caps) ---
    _build_catalog_entry("NVDA.NE", "NVIDIA Corp. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "Semiconductors (CAD CDR)", 34.50, 14.2, 0.03, None, 48.0, 38.0, 1.68),
    _build_catalog_entry("MSFT.NE", "Microsoft Corp. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "US Technology (CAD CDR)", 29.80, 6.2, 0.72, None, 34.0, 20.5, 1.06),
    _build_catalog_entry("AAPL.NE", "Apple Inc. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "US Technology (CAD CDR)", 32.10, 7.5, 0.45, None, 33.5, 21.0, 1.12),
    _build_catalog_entry("AMZN.NE", "Amazon.com Inc. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "US Consumer/Cloud (CAD CDR)", 27.40, 10.6, 0.0, None, 39.0, 25.5, 1.24),
    _build_catalog_entry("GOOG.NE", "Alphabet Inc. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "US Communication (CAD CDR)", 24.90, 8.8, 0.45, None, 23.5, 24.0, 1.15),
    _build_catalog_entry("META.NE", "Meta Platforms CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "US Communication (CAD CDR)", 38.20, 12.4, 0.35, None, 27.5, 29.0, 1.32),
    _build_catalog_entry("TSLA.NE", "Tesla Inc. CAD Hedged CDR", "NEO", AssetType.STOCK, Currency.CAD, "EV & AI Robotics (CAD CDR)", 28.60, 13.5, 0.0, None, 62.0, 48.0, 1.85),
    # --- US NYSE/NASDAQ ETFs, Mega-Caps, Semiconductors & Leveraged ETFs (USD) ---
    _build_catalog_entry("VOO", "Vanguard S&P 500 ETF", "NYSE", AssetType.ETF, Currency.USD, "US Broad Equity ETF", 552.00, 9.1, 1.28, 0.03, 25.0, 13.5, 1.00),
    _build_catalog_entry("VTI", "Vanguard Total Stock Market ETF", "NYSE", AssetType.ETF, Currency.USD, "US Total Market ETF", 296.00, 8.8, 1.32, 0.03, 24.6, 13.9, 1.02),
    _build_catalog_entry("SCHD", "Schwab US Dividend Equity ETF", "NYSE", AssetType.ETF, Currency.USD, "US Dividend ETF", 28.50, 6.4, 3.55, 0.06, 16.2, 11.8, 0.82),
    _build_catalog_entry("SMH", "VanEck Semiconductor ETF", "NASDAQ", AssetType.ETF, Currency.USD, "Semiconductors ETF", 248.00, 11.2, 0.45, 0.35, 32.0, 31.5, 1.55),
    _build_catalog_entry("SOXX", "iShares Semiconductor ETF", "NASDAQ", AssetType.ETF, Currency.USD, "Semiconductors ETF", 224.00, 9.8, 0.65, 0.35, 30.5, 30.2, 1.50),
    _build_catalog_entry("XLK", "Technology Select Sector SPDR Fund", "NYSE", AssetType.ETF, Currency.USD, "US Technology ETF", 234.00, 8.9, 0.68, 0.09, 31.5, 19.8, 1.22),
    _build_catalog_entry("XLV", "Health Care Select Sector SPDR Fund", "NYSE", AssetType.ETF, Currency.USD, "US Healthcare ETF", 148.00, 4.5, 1.55, 0.09, 20.5, 12.6, 0.72),
    _build_catalog_entry("XLF", "Financial Select Sector SPDR Fund", "NYSE", AssetType.ETF, Currency.USD, "US Financials ETF", 49.80, 9.6, 1.42, 0.09, 16.8, 15.8, 1.05),
    _build_catalog_entry("XLE", "Energy Select Sector SPDR Fund", "NYSE", AssetType.ETF, Currency.USD, "US Energy ETF", 94.20, 5.2, 3.25, 0.09, 13.5, 21.5, 0.98),
    _build_catalog_entry("GLD", "SPDR Gold Shares", "NYSE", AssetType.ETF, Currency.USD, "Commodities Gold", 246.00, 10.4, 0.0, 0.40, None, 15.0, 0.18),
    _build_catalog_entry("TLT", "iShares 20+ Year Treasury Bond ETF", "NASDAQ", AssetType.ETF, Currency.USD, "US Treasury Bonds", 92.50, 1.8, 4.15, 0.15, None, 16.5, -0.15),
    _build_catalog_entry("AAPL", "Apple Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "US Technology", 236.00, 8.2, 0.44, None, 33.8, 21.0, 1.14),
    _build_catalog_entry("AMZN", "Amazon.com Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "US Consumer/Cloud", 211.00, 11.4, 0.0, None, 38.5, 26.2, 1.25),
    _build_catalog_entry("GOOGL", "Alphabet Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "US Communication", 174.00, 8.7, 0.46, None, 22.8, 24.4, 1.15),
    _build_catalog_entry("META", "Meta Platforms Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "US Communication", 590.00, 12.8, 0.34, None, 27.2, 29.8, 1.34),
    _build_catalog_entry("TSLA", "Tesla Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "EV & AI Robotics", 345.00, 16.5, 0.0, None, 65.0, 51.0, 1.92),
    _build_catalog_entry("AVGO", "Broadcom Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "Semiconductors & AI", 172.00, 13.0, 1.22, None, 34.0, 34.5, 1.48),
    _build_catalog_entry("AMD", "Advanced Micro Devices Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "Semiconductors", 141.00, 7.6, 0.0, None, 36.5, 42.0, 1.65),
    _build_catalog_entry("TSM", "Taiwan Semiconductor Manufacturing", "NYSE", AssetType.STOCK, Currency.USD, "Semiconductors Foundry", 192.00, 12.4, 1.32, None, 26.5, 32.0, 1.40),
    _build_catalog_entry("NFLX", "Netflix Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "Streaming Media", 885.00, 15.2, 0.0, None, 41.0, 30.5, 1.30),
    _build_catalog_entry("PLTR", "Palantir Technologies Inc.", "NASDAQ", AssetType.STOCK, Currency.USD, "Enterprise AI Software", 66.00, 22.0, 0.0, None, 72.0, 56.0, 1.85),
    _build_catalog_entry("BRK-B", "Berkshire Hathaway Inc. Class B", "NYSE", AssetType.STOCK, Currency.USD, "Diversified Financials", 478.00, 7.2, 0.0, None, 21.5, 13.2, 0.84),
    _build_catalog_entry("JPM", "JPMorgan Chase & Co.", "NYSE", AssetType.STOCK, Currency.USD, "US Financials", 248.00, 10.5, 2.05, None, 13.8, 18.5, 1.08),
    _build_catalog_entry("LLY", "Eli Lilly and Company", "NYSE", AssetType.STOCK, Currency.USD, "Biopharma GLP-1", 815.00, 6.8, 0.65, None, 54.0, 28.0, 0.88),
    _build_catalog_entry("COST", "Costco Wholesale Corporation", "NASDAQ", AssetType.STOCK, Currency.USD, "Consumer Defensive", 965.00, 9.4, 0.48, None, 52.0, 17.5, 0.85),
    _build_catalog_entry("SOXL", "Direxion Daily Semiconductor Bull 3X Shares", "NYSE", AssetType.ETF, Currency.USD, "3x Leveraged Semiconductors ETF", 31.50, 14.5, 0.55, 0.76, None, 82.0, 3.00, "고위험 3배 레버리지 ETF"),
    _build_catalog_entry("TQQQ", "ProShares UltraPro QQQ 3X", "NASDAQ", AssetType.ETF, Currency.USD, "3x Leveraged NASDAQ ETF", 82.00, 15.2, 0.85, 0.84, None, 64.0, 3.00, "고위험 3배 레버리지 ETF"),
    _build_catalog_entry("QLD", "ProShares Ultra QQQ 2X", "NYSE", AssetType.ETF, Currency.USD, "2x Leveraged NASDAQ ETF", 108.00, 13.0, 0.35, 0.95, None, 42.0, 2.00, "2배 레버리지 ETF"),
]

_BASELINE_INDICES: list[MarketIndex] = [
    MarketIndex(symbol="^GSPTSE", name="S&P/TSX Composite", value=25412.60, change_pct=0.44, currency="CAD"),
    MarketIndex(symbol="^GSPC", name="S&P 500", value=6018.35, change_pct=0.68, currency="USD"),
    MarketIndex(symbol="^IXIC", name="NASDAQ Composite", value=19184.20, change_pct=0.95, currency="USD"),
    MarketIndex(symbol="^VIX", name="CBOE Volatility (VIX)", value=14.65, change_pct=-3.10, currency="PTS"),
    MarketIndex(symbol="CAD=X", name="USD/CAD 환율", value=1.395, change_pct=-0.12, currency="CAD"),
]


class MarketDataProvider:
    """Provides live Yahoo Finance quotes/indices/screener discovery with deterministic baseline fallback."""

    _TTL_SECONDS = 180.0
    _SCREENER_TTL_SECONDS = 900.0
    _YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range_str}&interval=1d"
    _YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
    _YAHOO_SCREENER_URL = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
    _SCREENER_IDS = ("most_actives", "day_gainers", "growth_technology_stocks", "undervalued_large_caps")
    _WEALTHSIMPLE_EXCHANGES = {"NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "TOR", "NEO", "TSX", "NYSE", "NASDAQ"}
    _HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MapleFolio/0.1)"}

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
        repo: InvestmentRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self.repo = repo
        self._quote_cache: dict[str, tuple[float, dict[str, float]]] = {}
        self._history_cache: dict[tuple[str, str], tuple[float, list[tuple[str, float]]]] = {}
        self._screener_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._last_live_quotes: dict[str, dict[str, float]] = {}
        self.last_fallback_symbols: set[str] = set()
        self.last_data_source: str = "BASELINE"
        self._hydrate_last_live_quotes()

    def _hydrate_last_live_quotes(self) -> None:
        """Load persisted Last-Known-Good live quotes from runtime settings."""
        if self.repo is None:
            return
        try:
            raw = self.repo.get_runtime_setting(_LAST_LIVE_QUOTES_KEY)
            if not raw:
                return
            data = json.loads(raw)
            if isinstance(data, dict):
                for sym, metrics in data.items():
                    if isinstance(metrics, dict) and float(metrics.get("price", 0.0) or 0.0) > 0.0:
                        self._last_live_quotes[str(sym)] = dict(metrics)
        except Exception:
            pass

    def _persist_last_live_quotes(self) -> None:
        """Persist Last-Known-Good live quotes so restarts/Yahoo blips never revert to stale baseline."""
        if self.repo is None or not self._last_live_quotes:
            return
        try:
            self.repo.set_runtime_setting(_LAST_LIVE_QUOTES_KEY, json.dumps(self._last_live_quotes))
        except Exception:
            pass

    def clear_cache(self) -> None:
        """Clear in-memory Yahoo Finance quote and screener caches."""
        self._quote_cache.clear()
        self._history_cache.clear()
        self._screener_cache = None

    def _fetch_yahoo_chart(self, symbol: str) -> dict[str, float] | None:
        """Fetch 3-month daily chart from Yahoo Finance v8 API and compute live metrics."""
        now = time.monotonic()
        cached = self._quote_cache.get(symbol)
        if cached and (now - cached[0]) < self._TTL_SECONDS:
            return cached[1]

        url = self._YAHOO_CHART_URL.format(symbol=symbol, range_str="3mo")
        try:
            if self._http_client is not None:
                resp = self._http_client.get(url, headers=self._HEADERS, timeout=6.0)
            else:
                with httpx.Client(timeout=6.0, follow_redirects=True) as client:
                    resp = client.get(url, headers=self._HEADERS)
            if resp.status_code != 200:
                return dict(self._last_live_quotes[symbol]) if symbol in self._last_live_quotes else None
            payload = resp.json()
            results = payload.get("chart", {}).get("result") or []
            if not results:
                return dict(self._last_live_quotes[symbol]) if symbol in self._last_live_quotes else None
            result = results[0]
            meta = result.get("meta") or {}
            closes_raw = (result.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
            closes = [float(c) for c in closes_raw if c is not None and float(c) > 0]

            price = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
            if price <= 0.0:
                return dict(self._last_live_quotes[symbol]) if symbol in self._last_live_quotes else None

            prev_close = float(
                meta.get("chartPreviousClose")
                or meta.get("previousClose")
                or (closes[-2] if len(closes) >= 2 else price)
            )
            one_day_ref = float(meta.get("previousClose") or (closes[-2] if len(closes) >= 2 else prev_close))
            change_1d = ((price - one_day_ref) / one_day_ref * 100.0) if one_day_ref > 0 else 0.0
            three_mo_ref = closes[0] if closes else prev_close
            change_3m = ((price - three_mo_ref) / three_mo_ref * 100.0) if three_mo_ref > 0 else 0.0

            w52_high = float(meta.get("fiftyTwoWeekHigh") or (max(closes) if closes else price))
            w52_low = float(meta.get("fiftyTwoWeekLow") or (min(closes) if closes else price))

            vol_pct = 15.0
            if len(closes) >= 5:
                rets = [
                    (closes[i] - closes[i - 1]) / closes[i - 1]
                    for i in range(1, len(closes))
                    if closes[i - 1] > 0
                ]
                if len(rets) >= 2:
                    mean_r = sum(rets) / len(rets)
                    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
                    vol_pct = round(math.sqrt(var) * math.sqrt(252.0) * 100.0, 2)

            metrics = {
                "price": round(price, 4),
                "change_pct_1d": round(change_1d, 2),
                "change_pct_3m": round(change_3m, 2),
                "week52_low": round(min(w52_low, price), 4),
                "week52_high": round(max(w52_high, price), 4),
                "volatility_pct": max(0.3, vol_pct),
            }
            self._quote_cache[symbol] = (now, metrics)
            self._last_live_quotes[symbol] = dict(metrics)
            return metrics
        except Exception:
            return dict(self._last_live_quotes[symbol]) if symbol in self._last_live_quotes else None

    def get_usd_cad_rate(self) -> float:
        """Return live USD/CAD exchange rate, falling back to baseline 1.395."""
        if self.settings.live_market_data:
            live = self._fetch_yahoo_chart("CAD=X")
            if live and live["price"] > 0:
                return round(live["price"], 4)
        return 1.395

    def list_indices(self) -> list[MarketIndex]:
        """Return major North American indices and USD/CAD FX quote."""
        if not self.settings.live_market_data:
            return [idx.model_copy() for idx in _BASELINE_INDICES]

        symbols = [idx.symbol for idx in _BASELINE_INDICES]
        with ThreadPoolExecutor(max_workers=5) as pool:
            fetched = dict(zip(symbols, pool.map(self._fetch_yahoo_chart, symbols)))

        live_hits = 0
        out: list[MarketIndex] = []
        for idx in _BASELINE_INDICES:
            copy = idx.model_copy()
            live = fetched.get(idx.symbol)
            if live:
                live_hits += 1
                copy.value = round(live["price"], 3 if idx.symbol == "CAD=X" else 2)
                copy.change_pct = live["change_pct_1d"]
            out.append(copy)
        if live_hits > 0:
            self.last_data_source = "LIVE_YAHOO"
            self._persist_last_live_quotes()
        return out

    def _fetch_one_screener(self, scr_id: str) -> list[dict[str, Any]]:
        """Fetch one predefined Yahoo Finance market screener bucket."""
        params = {"scrIds": scr_id, "count": 12}
        try:
            if self._http_client is not None:
                resp = self._http_client.get(
                    self._YAHOO_SCREENER_URL, params=params, headers=self._HEADERS, timeout=6.0
                )
            else:
                with httpx.Client(timeout=6.0, follow_redirects=True) as client:
                    resp = client.get(self._YAHOO_SCREENER_URL, params=params, headers=self._HEADERS)
            if resp.status_code != 200:
                return []
            res = (resp.json().get("finance", {}).get("result") or [{}])[0]
            return list(res.get("quotes") or [])
        except Exception:
            return []

    def _discover_live_market_candidates(self) -> list[dict[str, Any]]:
        """Auto-discover active/gainer/growth Wealthsimple-eligible TSX & US tickers via Yahoo screeners."""
        if not self.settings.live_market_data:
            return []
        now = time.monotonic()
        if self._screener_cache is not None and (now - self._screener_cache[0]) < self._SCREENER_TTL_SECONDS:
            return [dict(item) for item in self._screener_cache[1]]

        with ThreadPoolExecutor(max_workers=4) as pool:
            batches = list(pool.map(self._fetch_one_screener, self._SCREENER_IDS))

        discovered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for batch in batches:
            for q in batch:
                sym = str(q.get("symbol") or "").strip().upper()
                exch = str(q.get("exchange") or "").strip().upper()
                qtype = str(q.get("quoteType") or "").strip().upper()
                price = float(q.get("regularMarketPrice") or 0.0)
                avg_vol = float(q.get("averageDailyVolume3Month") or q.get("regularMarketVolume") or 0.0)
                if (
                    not sym
                    or sym in seen
                    or exch not in self._WEALTHSIMPLE_EXCHANGES
                    or qtype not in {"EQUITY", "ETF"}
                    or price < 2.0
                    or avg_vol < 200_000
                ):
                    continue
                seen.add(sym)
                is_cad = sym.endswith((".TO", ".NE", ".V"))
                cur = Currency.CAD if is_cad else Currency.USD
                asset_type = AssetType.ETF if qtype == "ETF" else AssetType.STOCK
                exch_disp = (
                    "TSX"
                    if sym.endswith(".TO")
                    else ("NEO" if sym.endswith(".NE") else ("NASDAQ" if exch in {"NMS", "NGM", "NCM"} else "NYSE"))
                )
                w52_high = max(price, float(q.get("fiftyTwoWeekHigh") or price * 1.15))
                w52_low = max(0.01, min(price, float(q.get("fiftyTwoWeekLow") or price * 0.75)))
                chg_1d = float(q.get("regularMarketChangePercent") or 0.0)
                if q.get("fiftyDayAverageChangePercent") is not None:
                    est_3m = float(q["fiftyDayAverageChangePercent"]) * 100.0
                else:
                    mid = (w52_high + w52_low) / 2.0
                    est_3m = ((price - mid) / max(mid, 0.01)) * 30.0 + chg_1d
                est_vol = max(12.0, min(85.0, ((w52_high - w52_low) / max(price, 0.01)) * 45.0))
                pe_raw = q.get("trailingPE")
                div_raw = q.get("trailingAnnualDividendYield")
                div_pct = round(float(div_raw) * 100.0, 2) if div_raw else 0.0
                sector = str(q.get("sector") or ("Live Screener ETF" if asset_type == AssetType.ETF else "Market Screener Equity"))
                entry = _build_catalog_entry(
                    symbol=sym,
                    name=str(q.get("shortName") or q.get("longName") or sym),
                    exchange=exch_disp,
                    asset_type=asset_type,
                    currency=cur,
                    sector=sector,
                    price=round(price, 4),
                    change_pct_3m=round(max(-45.0, min(60.0, est_3m)), 2),
                    dividend_yield_pct=div_pct,
                    pe_ratio=round(float(pe_raw), 2) if pe_raw else None,
                    volatility_pct=round(est_vol, 2),
                    avg_volume_m=round(avg_vol / 1_000_000.0, 2),
                    source_tag="Yahoo 실시간 마켓 스크리너 발굴",
                )
                entry["change_pct_1d"] = round(chg_1d, 2)
                entry["week52_low"] = round(w52_low, 4)
                entry["week52_high"] = round(w52_high, 4)
                entry["avg_volume_m"] = round(avg_vol / 1_000_000.0, 2)
                entry["_from_screener"] = True
                discovered.append(entry)

        self._screener_cache = (now, discovered)
        return [dict(item) for item in discovered]

    def _collect_held_symbol_stubs(self) -> list[dict[str, Any]]:
        """Collect stub quotes for active live/paper held positions so screener drops never freeze prices."""
        if self.repo is None:
            return []
        stubs: dict[str, dict[str, Any]] = {}

        def _add_pos(symbol: str, name: str, asset_type: Any, currency: Any, price: float) -> None:
            sym = str(symbol or "").strip().upper()
            if not sym or sym in stubs:
                return
            ref_px = max(0.01, float(price or 0.0))
            exch = "TSX" if sym.endswith(".TO") else ("NEO" if sym.endswith(".NE") else "NASDAQ")
            at_val = asset_type.value if hasattr(asset_type, "value") else str(asset_type or "STOCK")
            ccy_val = currency.value if hasattr(currency, "value") else str(currency or ("CAD" if sym.endswith((".TO", ".NE")) else "USD"))
            stubs[sym] = {
                "symbol": sym,
                "name": str(name or sym),
                "exchange": exch,
                "asset_type": at_val,
                "currency": ccy_val,
                "sector": "Held Position",
                "price": ref_px,
                "change_pct_1d": 0.0,
                "change_pct_3m": 0.0,
                "week52_low": round(ref_px * 0.80, 4),
                "week52_high": round(ref_px * 1.20, 4),
                "volatility_pct": 25.0,
                "avg_volume_m": 1.0,
                "tfsa_eligible": True,
                "wealthsimple_tradable": True,
            }

        try:
            for ag in self.repo.list_agents():
                for pos in ag.positions:
                    if float(pos.quantity or 0.0) > 0.0:
                        _add_pos(pos.symbol, pos.name, pos.asset_type, pos.currency, pos.market_price or pos.avg_cost)
        except Exception:
            pass
        try:
            raw_sessions = self.repo.get_runtime_setting("fm_paper_active_sessions")
            if raw_sessions:
                sess_list = json.loads(raw_sessions)
                if isinstance(sess_list, list):
                    for sess in sess_list:
                        if not isinstance(sess, dict):
                            continue
                        for ag in sess.get("paper_agents") or []:
                            for pos in (ag.get("positions") or []):
                                if float(pos.get("quantity", 0.0) or 0.0) > 0.0:
                                    _add_pos(
                                        pos.get("symbol", ""),
                                        pos.get("name", ""),
                                        pos.get("asset_type", "STOCK"),
                                        pos.get("currency", "USD"),
                                        float(pos.get("market_price", 0.0) or pos.get("avg_cost", 0.0) or 0.0),
                                    )
        except Exception:
            pass
        return list(stubs.values())

    def _merged_universe_dicts(self, include_live_screener: bool = True) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = [dict(item) for item in _BASELINE_UNIVERSE]
        seen = {item["symbol"] for item in merged}
        for item in _EXTENDED_WEALTHSIMPLE_CATALOG:
            if item["symbol"] not in seen:
                merged.append(dict(item))
                seen.add(item["symbol"])
        if self.repo is not None:
            for custom in self.repo.list_custom_quotes():
                if custom.symbol not in seen:
                    merged.append(custom.model_dump())
                    seen.add(custom.symbol)
        if include_live_screener and self.settings.live_market_data:
            for item in self._discover_live_market_candidates():
                if item["symbol"] not in seen:
                    merged.append(item)
                    seen.add(item["symbol"])
        elif self._screener_cache is not None:
            for item in self._screener_cache[1]:
                if item["symbol"] not in seen:
                    merged.append(dict(item))
                    seen.add(item["symbol"])
        for stub in self._collect_held_symbol_stubs():
            if stub["symbol"] not in seen:
                merged.append(stub)
                seen.add(stub["symbol"])
        return merged

    def list_universe(self) -> list[AssetQuote]:
        """Return broad curated + custom + live screener stocks, ETFs, and funds with Yahoo quotes."""
        base_items = self._merged_universe_dicts(include_live_screener=True)
        if not self.settings.live_market_data:
            self.last_data_source = "BASELINE"
            return [AssetQuote.model_validate(item) for item in base_items]

        tradable_symbols = [
            item["symbol"]
            for item in base_items
            if item.get("wealthsimple_tradable", True) and not item.get("_from_screener")
        ]
        with ThreadPoolExecutor(max_workers=10) as pool:
            fetched = dict(zip(tradable_symbols, pool.map(self._fetch_yahoo_chart, tradable_symbols)))

        live_hits = 0
        fetched_live_count = 0
        fallback_syms: set[str] = set()
        quotes: list[AssetQuote] = []
        for raw in base_items:
            data = dict(raw)
            from_screener = bool(data.pop("_from_screener", False))
            live = fetched.get(data["symbol"])
            if live:
                live_hits += 1
                if data["symbol"] in self._quote_cache or data["symbol"] in self._last_live_quotes:
                    fetched_live_count += 1
                data["price"] = live["price"]
                data["change_pct_1d"] = live["change_pct_1d"]
                data["change_pct_3m"] = live["change_pct_3m"]
                data["week52_low"] = live["week52_low"]
                data["week52_high"] = live["week52_high"]
                data["volatility_pct"] = live["volatility_pct"]
            elif from_screener:
                live_hits += 1
            else:
                fallback_syms.add(data["symbol"])
            quotes.append(AssetQuote.model_validate(data))

        self.last_fallback_symbols = fallback_syms
        self.last_data_source = "LIVE_YAHOO" if live_hits > 0 else "BASELINE_FALLBACK"
        if fetched_live_count > 0:
            self._persist_last_live_quotes()
        return quotes

    def get_quote(self, symbol: str) -> AssetQuote | None:
        """Look up a single security quote by symbol, refreshing live price when enabled."""
        target = symbol.strip().upper()
        for raw in self._merged_universe_dicts(include_live_screener=False):
            if raw["symbol"] == target:
                data = dict(raw)
                data.pop("_from_screener", None)
                if self.settings.live_market_data and data.get("wealthsimple_tradable", True):
                    live = self._fetch_yahoo_chart(target)
                    if live:
                        data["price"] = live["price"]
                        data["change_pct_1d"] = live["change_pct_1d"]
                        data["change_pct_3m"] = live["change_pct_3m"]
                        data["week52_low"] = live["week52_low"]
                        data["week52_high"] = live["week52_high"]
                        data["volatility_pct"] = live["volatility_pct"]
                return AssetQuote.model_validate(data)
        return None

    def search_tickers(self, query: str) -> list[dict[str, Any]]:
        """Search TSX / US tickers via Yahoo Finance search with local universe fallback."""
        q = query.strip()
        if not q:
            return []
        if self.settings.live_market_data:
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(
                        self._YAHOO_SEARCH_URL,
                        params={"q": q, "quotesCount": 8, "newsCount": 0},
                        headers=self._HEADERS,
                        timeout=5.0,
                    )
                else:
                    with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                        resp = client.get(
                            self._YAHOO_SEARCH_URL,
                            params={"q": q, "quotesCount": 8, "newsCount": 0},
                            headers=self._HEADERS,
                        )
                if resp.status_code == 200:
                    quotes = resp.json().get("quotes") or []
                    results: list[dict[str, Any]] = []
                    for item in quotes:
                        sym = str(item.get("symbol") or "").upper()
                        qtype = str(item.get("quoteType") or "EQUITY").upper()
                        if not sym or qtype not in {"EQUITY", "ETF", "MUTUALFUND"}:
                            continue
                        exch = str(item.get("exchDisp") or item.get("exchange") or "TSX")
                        currency = "CAD" if sym.endswith((".TO", ".NE", ".V")) else "USD"
                        asset_type = "ETF" if qtype == "ETF" else ("FUND" if qtype == "MUTUALFUND" else "STOCK")
                        results.append(
                            {
                                "symbol": sym,
                                "name": str(item.get("shortname") or item.get("longname") or sym),
                                "exchange": exch,
                                "asset_type": asset_type,
                                "currency": currency,
                                "sector": str(item.get("sector") or "Custom"),
                            }
                        )
                    if results:
                        return results[:8]
            except Exception:
                pass

        q_up = q.upper()
        local_matches = []
        for item in self._merged_universe_dicts():
            if q_up in item["symbol"].upper() or q_up in item["name"].upper():
                local_matches.append(
                    {
                        "symbol": item["symbol"],
                        "name": item["name"],
                        "exchange": item["exchange"],
                        "asset_type": item["asset_type"].value if isinstance(item["asset_type"], AssetType) else item["asset_type"],
                        "currency": item["currency"].value if isinstance(item["currency"], Currency) else item["currency"],
                        "sector": item["sector"],
                    }
                )
        return local_matches

    def add_custom_ticker(
        self,
        symbol: str,
        name: str = "",
        exchange: str = "TSX",
        asset_type: AssetType = AssetType.STOCK,
        currency: Currency | None = None,
        sector: str = "Custom Equity",
        dividend_yield_pct: float = 0.0,
        mer_pct: float | None = None,
    ) -> AssetQuote:
        """Fetch live metrics (or seed defaults offline) and persist a custom TFSA ticker."""
        clean_sym = symbol.strip().upper()
        inferred_cur = currency or (Currency.CAD if clean_sym.endswith((".TO", ".NE", ".V")) else Currency.USD)
        inferred_exch = exchange or ("TSX" if inferred_cur == Currency.CAD else "NASDAQ")

        live = self._fetch_yahoo_chart(clean_sym) if self.settings.live_market_data else None
        price = live["price"] if live else 100.0
        quote = AssetQuote(
            symbol=clean_sym,
            name=name.strip() or clean_sym,
            exchange=inferred_exch,
            asset_type=asset_type,
            currency=inferred_cur,
            sector=sector.strip() or "Custom Equity",
            price=price,
            change_pct_1d=live["change_pct_1d"] if live else 0.0,
            change_pct_3m=live["change_pct_3m"] if live else 5.0,
            week52_low=live["week52_low"] if live else round(price * 0.85, 2),
            week52_high=live["week52_high"] if live else round(price * 1.15, 2),
            mer_pct=mer_pct,
            dividend_yield_pct=dividend_yield_pct,
            volatility_pct=live["volatility_pct"] if live else 18.0,
            tfsa_eligible=True,
            wealthsimple_tradable=True,
            bullish_catalysts=[f"사용자 관심 유니버스에 추가된 {clean_sym} 종목 ({inferred_exch})"],
            bearish_catalysts=["개별 종목 실적·변동성 및 환전 비용 사전 점검 필요"],
        )
        if self.repo is not None:
            self.repo.save_custom_quote(quote)
        return quote

    def fetch_history_closes(self, symbol: str, range_str: str = "1y") -> list[tuple[str, float]]:
        """Return [(YYYY-MM-DD, close)] historical prices from Yahoo v8 or synthetic fallback."""
        clean_sym = symbol.strip().upper()
        cache_key = (clean_sym, range_str)
        now_ts = time.monotonic()
        cached_hist = self._history_cache.get(cache_key)
        if cached_hist and (now_ts - cached_hist[0]) < 600.0:
            return cached_hist[1]

        timeout_s = 12.0 if range_str == "max" else 6.0
        if self.settings.live_market_data:
            if range_str == "max":
                url = (
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{clean_sym}"
                    f"?period1=631152000&period2={int(time.time())}&interval=1d"
                )
            else:
                url = self._YAHOO_CHART_URL.format(symbol=clean_sym, range_str=range_str)
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(url, headers=self._HEADERS, timeout=timeout_s)
                else:
                    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
                        resp = client.get(url, headers=self._HEADERS)
                if resp.status_code == 200:
                    res = (resp.json().get("chart", {}).get("result") or [None])[0]
                    if res:
                        ts_list = res.get("timestamp") or []
                        closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
                        series: list[tuple[str, float]] = []
                        for ts, cl in zip(ts_list, closes):
                            if ts is not None and cl is not None and float(cl) > 0:
                                dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
                                series.append((dt_str, round(float(cl), 4)))
                        if len(series) >= 10:
                            self._history_cache[cache_key] = (now_ts, series)
                            return series
            except Exception:
                pass

        # Deterministic synthetic daily curve fallback for offline/unit-test backtesting
        q = self.get_quote(clean_sym)
        base_price = q.price if q else 100.0
        drift = ((q.change_pct_3m / 100.0) / 63.0) if q else 0.0003
        vol = ((q.volatility_pct / 100.0) / math.sqrt(252.0)) if q else 0.01
        seed_offset = sum(ord(ch) for ch in clean_sym) % 17

        if range_str == "max":
            from datetime import date, timedelta
            cur_d = date(1996, 1, 2)
            end_d = date(2026, 11, 27)
            dates_list: list[date] = []
            while cur_d <= end_d:
                if cur_d.weekday() < 5:
                    dates_list.append(cur_d)
                cur_d += timedelta(days=1)
            crisis_years = {2000: -0.0006, 2001: -0.0005, 2002: -0.0008, 2008: -0.0016, 2020: -0.0004, 2022: -0.0007}
            out_max: list[tuple[str, float]] = []
            p = max(1.0, base_price * 0.22)
            for idx, d_obj in enumerate(dates_list):
                yr_drift = crisis_years.get(d_obj.year, drift if clean_sym != "CASH.TO" else 0.00012)
                if clean_sym == "CASH.TO":
                    yr_drift = 0.00012
                wave = math.sin((idx + seed_offset) * 0.21) * vol * (0.15 if clean_sym == "CASH.TO" else 0.85)
                p = max(0.5, p * (1.0 + yr_drift + wave))
                out_max.append((d_obj.isoformat(), round(p, 4)))
            self._history_cache[cache_key] = (now_ts, out_max)
            return out_max

        days = 63 if range_str == "3mo" else 252
        out: list[tuple[str, float]] = []
        p = max(1.0, base_price / ((1.0 + drift) ** days))
        for i in range(days):
            wave = math.sin((i + seed_offset) * 0.27) * vol * 0.85
            p = max(0.5, p * (1.0 + drift + wave))
            day_num = i + 1
            out.append((f"D{day_num:03d}", round(p, 4)))
        self._history_cache[cache_key] = (now_ts, out)
        return out
