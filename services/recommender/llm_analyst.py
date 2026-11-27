"""Multi-provider LLM analyst supporting Gemini, OpenAI, Host Ollama, and Korean fallback."""

from __future__ import annotations

from typing import Any

import httpx

from shared.config import Settings, get_settings
from shared.schemas import AssetQuote, MarketOverview, ScoreBreakdown


class LLMAnalyst:
    """Synthesizes Korean market briefings and investment rationale using configured LLMs."""

    def __init__(self, settings: Settings | None = None, repo: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self.repo = repo

    def _resolve_keys(self) -> dict[str, str]:
        stored = (
            self.repo.get_broker_connection("ai_providers", include_secrets=True) or {}
            if self.repo is not None
            else {}
        )
        creds = dict(stored.get("credentials") or {})
        meta = dict(stored.get("metadata") or {})
        return {
            "gemini": str(creds.get("gemini_api_key") or self.settings.gemini_api_key or "").strip(),
            "openai": str(creds.get("openai_api_key") or self.settings.openai_api_key or "").strip(),
            "ollama": str(meta.get("ollama_base_url") or self.settings.ollama_base_url or "").strip(),
        }

    def summarize_market_brief(self, overview: MarketOverview) -> tuple[str, bool]:
        """Generate a concise Korean macro summary from live indices and headlines."""
        fallback = self._fallback_market_summary(overview)
        if not self._has_any_llm():
            return fallback, False

        idx_text = ", ".join(
            f"{i.name}({i.value:g}, {i.change_pct:+.2f}%)" for i in overview.indices
        )
        headlines = "; ".join(n.title for n in overview.news[:5])
        prompt = (
            "너는 캐나다 Wealthsimple TFSA 투자 전문 애널리스트다. "
            "아래 실시간 지수와 주요 뉴스를 바탕으로 오늘 북미(캐나다/미국) 주식시장 판세와 "
            "TFSA 투자 전략(CAD ETF vs USD 종목 환전 고려 포함)을 한국어 3문장으로 명확하게 요약하라.\n"
            f"시장 국면: {overview.regime.value}\n"
            f"주요 지수: {idx_text}\n"
            f"주요 뉴스: {headlines}"
        )
        ai_text = self._generate_text(prompt, max_tokens=280)
        if ai_text:
            return ai_text, True
        return fallback, False

    def build_rationale(
        self,
        quote: AssetQuote,
        score: float,
        breakdown: ScoreBreakdown,
        overview: MarketOverview,
        has_usd_account: bool,
    ) -> tuple[str, bool]:
        """Return (Korean rationale text, llm_enriched flag)."""
        if self._has_any_llm() and not self.settings.dry_run:
            prompt = (
                f"캐나다 Wealthsimple TFSA 관점에서 {quote.symbol}({quote.name})의 추천도 {score:.1f}% 이유를 "
                f"현재 시장 국면({overview.regime.value})과 호재({quote.bullish_catalysts[:2]}), "
                f"악재({quote.bearish_catalysts[:2]})를 반영해 한국어 2문장으로 요약하라."
            )
            ai_text = self._generate_text(prompt, max_tokens=200)
            if ai_text:
                return ai_text, True

        fx_note = (
            "CAD 상장 종목으로 Wealthsimple 환전 수수료 없이 거래 가능합니다."
            if quote.currency.value == "CAD"
            else (
                "Wealthsimple USD 계좌 활성화 상태로 환전 수수료를 절감할 수 있습니다."
                if has_usd_account
                else "USD 종목이므로 일반 계좌 매수 시 1.5% 환전 수수료가 발생합니다."
            )
        )
        tax_note = (
            " 미국 배당 15% 원천징수세가 TFSA 내에서 적용됩니다."
            if (quote.currency.value == "USD" and quote.dividend_yield_pct > 0.2)
            else ""
        )
        rationale = (
            f"[{quote.symbol}] 종합 추천도 {score:.1f}% "
            f"(추세 {breakdown.technical:.0f} / 펀더멘털 {breakdown.fundamental:.0f} / "
            f"센티멘트 {breakdown.sentiment:.0f} / TFSA효율 {breakdown.tfsa_efficiency:.0f}). "
            f"{overview.regime.value} 장세에서 {quote.sector} 섹터의 핵심 선택지이며, {fx_note}{tax_note}"
        )
        return rationale, False

    def _has_any_llm(self) -> bool:
        keys = self._resolve_keys()
        return bool(
            keys["gemini"]
            or keys["openai"]
            or (self.settings.allow_host_ollama and self.settings.live_market_data)
        )

    def _generate_text(self, prompt: str, max_tokens: int = 240) -> str:
        """Try Gemini -> OpenAI -> Host Ollama; return empty string if unavailable."""
        keys = self._resolve_keys()
        if keys["gemini"]:
            text = self._try_gemini(prompt, max_tokens, keys["gemini"])
            if text:
                return text
        if keys["openai"]:
            text = self._try_openai(prompt, max_tokens, keys["openai"])
            if text:
                return text
        if self.settings.allow_host_ollama:
            text = self._try_ollama(prompt, keys["ollama"])
            if text:
                return text
        return ""

    def _try_gemini(self, prompt: str, max_tokens: int, api_key: str) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={api_key}"
        )
        try:
            resp = httpx.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens},
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts") or []
                    if parts:
                        return str(parts[0].get("text", "")).strip()
        except Exception:
            return ""
        return ""

    def _try_openai(self, prompt: str, max_tokens: int, api_key: str) -> str:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": max_tokens,
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                return str(data["choices"][0]["message"]["content"]).strip()
        except Exception:
            return ""
        return ""

    def _try_ollama(self, prompt: str, base_url: str) -> str:
        base = base_url.rstrip("/")
        try:
            resp = httpx.post(
                f"{base}/api/generate",
                json={"model": self.settings.ollama_model, "prompt": prompt, "stream": False},
                timeout=3.5,
            )
            if resp.status_code == 200:
                return str(resp.json().get("response", "")).strip()
        except Exception:
            return ""
        return ""

    @staticmethod
    def _fallback_market_summary(overview: MarketOverview) -> str:
        vix_item = next((i for i in overview.indices if i.symbol == "^VIX"), None)
        vix_val = vix_item.value if vix_item else 15.0
        if overview.regime.value == "RISK_ON":
            return (
                f"현재 북미 증시는 VIX {vix_val:.2f}pt 수준의 안정된 변동성 속에서 완만한 위험선호(RISK-ON) 흐름을 보이고 있습니다. "
                f"USD/CAD 환율({overview.usd_cad_rate:.3f})을 고려해 Wealthsimple TFSA에서는 XEQT.TO·VFV.TO·ZEB.TO 같은 CAD 상장 ETF를 코어로 두고, "
                "미국 개별 성장주(NVDA·MSFT)는 환전 수수료(1.5%)를 감안해 분할 접근하는 전략이 유리합니다."
            )
        if overview.regime.value == "NEUTRAL":
            return (
                f"현재 VIX {vix_val:.2f}pt로 거시 지표 혼조세 속 중립(NEUTRAL) 장세가 이어지고 있습니다. "
                "배당 ETF(ZEB.TO·XEI.TO)와 코어 인덱스(XEQT.TO) 중심의 균형 비중 유지를 권장합니다."
            )
        return (
            f"변동성 지수(VIX {vix_val:.2f}pt) 상승으로 위험회피(RISK-OFF) 국면입니다. "
            "CASH.TO 및 고배당 방어 자산 비중 확대와 단계적 분할 매수가 유효합니다."
        )
