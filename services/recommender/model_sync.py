"""Live dynamic AI model discovery and text generation across Gemini, OpenAI, Anthropic, and Ollama."""

from __future__ import annotations

import time
from typing import Any

import httpx

from shared.config import Settings, get_settings
from shared.schemas import AIProviderModelList, utc_now


class AIModelRegistry:
    """Dynamically discovers currently available AI models from live provider endpoints."""

    _CACHE_TTL_SECONDS = 60.0

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self._cached_at: float = 0.0
        self._cached_lists: list[AIProviderModelList] = []

    def _get_client(self, timeout: float = 5.0) -> tuple[httpx.Client, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return httpx.Client(timeout=timeout, follow_redirects=True), True

    def sync_all(self, force: bool = False) -> list[AIProviderModelList]:
        """Query Gemini, OpenAI, Anthropic, and Host Ollama for live available models."""
        now = time.monotonic()
        if not force and self._cached_lists and (now - self._cached_at) < self._CACHE_TTL_SECONDS:
            return [item.model_copy() for item in self._cached_lists]

        results = [
            self._sync_gemini(),
            self._sync_openai(),
            self._sync_anthropic(),
            self._sync_ollama(),
        ]
        self._cached_lists = results
        self._cached_at = now
        return [item.model_copy() for item in results]

    def _sync_gemini(self) -> AIProviderModelList:
        key = self.settings.gemini_api_key.strip()
        if not key:
            return AIProviderModelList(provider="gemini", status="not_configured")
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        client, owns = self._get_client(5.0)
        try:
            resp = client.get(url)
            if resp.status_code != 200:
                return AIProviderModelList(
                    provider="gemini",
                    status="unreachable",
                    error=f"HTTP {resp.status_code}",
                )
            raw_models = resp.json().get("models") or []
            models: list[str] = []
            for m in raw_models:
                methods = m.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                name = str(m.get("name") or "")
                if name.startswith("models/"):
                    name = name[len("models/"):]
                if name:
                    models.append(name)
            return AIProviderModelList(
                provider="gemini",
                status="synced",
                models=sorted(set(models)),
                synced_at=utc_now(),
            )
        except Exception as exc:
            return AIProviderModelList(provider="gemini", status="unreachable", error=str(exc))
        finally:
            if owns:
                client.close()

    def _sync_openai(self) -> AIProviderModelList:
        key = self.settings.openai_api_key.strip()
        if not key:
            return AIProviderModelList(provider="openai", status="not_configured")
        client, owns = self._get_client(5.0)
        try:
            resp = client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {key}"},
            )
            if resp.status_code != 200:
                return AIProviderModelList(
                    provider="openai",
                    status="unreachable",
                    error=f"HTTP {resp.status_code}",
                )
            raw_models = resp.json().get("data") or []
            skip_tokens = ("embedding", "whisper", "tts", "dall-e", "moderation", "audio", "realtime")
            models: list[str] = []
            for m in raw_models:
                mid = str(m.get("id") or "")
                low = mid.lower()
                if not mid or any(tok in low for tok in skip_tokens):
                    continue
                models.append(mid)
            return AIProviderModelList(
                provider="openai",
                status="synced",
                models=sorted(set(models)),
                synced_at=utc_now(),
            )
        except Exception as exc:
            return AIProviderModelList(provider="openai", status="unreachable", error=str(exc))
        finally:
            if owns:
                client.close()

    def _sync_anthropic(self) -> AIProviderModelList:
        key = self.settings.anthropic_api_key.strip()
        if not key:
            return AIProviderModelList(provider="anthropic", status="not_configured")
        client, owns = self._get_client(5.0)
        try:
            resp = client.get(
                "https://api.anthropic.com/v1/models",
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                },
            )
            if resp.status_code != 200:
                return AIProviderModelList(
                    provider="anthropic",
                    status="unreachable",
                    error=f"HTTP {resp.status_code}",
                )
            raw_models = resp.json().get("data") or []
            models = sorted({str(m.get("id") or "") for m in raw_models if m.get("id")})
            return AIProviderModelList(
                provider="anthropic",
                status="synced",
                models=models,
                synced_at=utc_now(),
            )
        except Exception as exc:
            return AIProviderModelList(provider="anthropic", status="unreachable", error=str(exc))
        finally:
            if owns:
                client.close()

    def _sync_ollama(self) -> AIProviderModelList:
        if not self.settings.allow_host_ollama:
            return AIProviderModelList(provider="ollama", status="not_configured")
        base = self.settings.ollama_base_url.rstrip("/")
        client, owns = self._get_client(2.5)
        try:
            resp = client.get(f"{base}/api/tags")
            if resp.status_code != 200:
                return AIProviderModelList(
                    provider="ollama",
                    status="unreachable",
                    error=f"HTTP {resp.status_code}",
                )
            raw_models = resp.json().get("models") or []
            models = sorted({str(m.get("name") or "") for m in raw_models if m.get("name")})
            return AIProviderModelList(
                provider="ollama",
                status="synced",
                models=models,
                synced_at=utc_now(),
            )
        except Exception as exc:
            return AIProviderModelList(provider="ollama", status="unreachable", error=str(exc))
        finally:
            if owns:
                client.close()

    def generate_text(
        self,
        provider: str,
        model: str,
        prompt: str,
        max_tokens: int = 240,
    ) -> str:
        """Invoke the chosen provider/model if configured; return empty string on fallback."""
        prov = (provider or "deterministic").strip().lower()
        mod = (model or "").strip()
        if prov in {"", "deterministic"} or not mod:
            return ""

        client, owns = self._get_client(8.0)
        try:
            if prov == "gemini" and self.settings.gemini_api_key:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{mod}:generateContent?key={self.settings.gemini_api_key}"
                )
                resp = client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens},
                    },
                )
                if resp.status_code == 200:
                    cands = resp.json().get("candidates") or []
                    if cands:
                        parts = cands[0].get("content", {}).get("parts") or []
                        if parts:
                            return str(parts[0].get("text", "")).strip()

            elif prov == "openai" and self.settings.openai_api_key:
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    json={
                        "model": mod,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                        "max_tokens": max_tokens,
                    },
                )
                if resp.status_code == 200:
                    choices = resp.json().get("choices") or []
                    if choices:
                        return str(choices[0]["message"]["content"]).strip()

            elif prov == "anthropic" and self.settings.anthropic_api_key:
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.settings.anthropic_api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": mod,
                        "max_tokens": max_tokens,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if resp.status_code == 200:
                    content = resp.json().get("content") or []
                    if content:
                        return str(content[0].get("text", "")).strip()

            elif prov == "ollama" and self.settings.allow_host_ollama:
                base = self.settings.ollama_base_url.rstrip("/")
                resp = client.post(
                    f"{base}/api/generate",
                    json={"model": mod, "prompt": prompt, "stream": False},
                )
                if resp.status_code == 200:
                    return str(resp.json().get("response", "")).strip()
        except Exception:
            return ""
        finally:
            if owns:
                client.close()
        return ""
