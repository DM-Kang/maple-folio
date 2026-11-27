"""Multi-channel notifications (Telegram/Discord/Slack), daily briefings, and watchlist alerts."""

from __future__ import annotations

import json
from typing import Any

import httpx

from shared.config import Settings, get_settings
from shared.schemas import (
    AssetQuote,
    MarketOverview,
    NotificationSettings,
    Recommendation,
    TFSAAccountSnapshot,
    WatchlistItem,
)
from shared.storage import InvestmentRepository


class NotificationService:
    """Sends encrypted-webhook alerts and builds Korean daily market/TFSA briefings."""

    def __init__(
        self,
        repo: InvestmentRepository,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings or get_settings()
        self._http_client = http_client

    def _resolve_channels(self) -> dict[str, Any]:
        stored = self.repo.get_broker_connection("notifications", include_secrets=True) or {}
        creds = dict(stored.get("credentials") or {})
        tg_token = str(creds.get("telegram_bot_token") or self.settings.telegram_bot_token or "").strip()
        tg_chat = str(creds.get("telegram_chat_id") or self.settings.telegram_chat_id or "").strip()
        discord = str(creds.get("discord_webhook_url") or self.settings.discord_webhook_url or "").strip()
        slack = str(creds.get("slack_webhook_url") or self.settings.slack_webhook_url or "").strip()
        return {
            "telegram_bot_token": tg_token,
            "telegram_chat_id": tg_chat,
            "discord_webhook_url": discord,
            "slack_webhook_url": slack,
        }

    def get_settings(self) -> NotificationSettings:
        """Return sanitized notification preferences and channel readiness."""
        ch = self._resolve_channels()
        raw = self.repo.get_runtime_setting("notification_prefs")
        prefs = {}
        if raw:
            try:
                prefs = json.loads(raw)
            except ValueError:
                prefs = {}
        return NotificationSettings(
            telegram_bot_token_set=bool(ch["telegram_bot_token"]),
            telegram_chat_id=ch["telegram_chat_id"],
            discord_webhook_set=bool(ch["discord_webhook_url"]),
            slack_webhook_set=bool(ch["slack_webhook_url"]),
            notify_on_proposal=bool(prefs.get("notify_on_proposal", True)),
            notify_on_suspension=bool(prefs.get("notify_on_suspension", True)),
            notify_on_price_alert=bool(prefs.get("notify_on_price_alert", True)),
            daily_briefing_enabled=bool(prefs.get("daily_briefing_enabled", True)),
        )

    def save_settings(
        self,
        telegram_bot_token: str = "",
        telegram_chat_id: str = "",
        discord_webhook_url: str = "",
        slack_webhook_url: str = "",
        notify_on_proposal: bool = True,
        notify_on_suspension: bool = True,
        notify_on_price_alert: bool = True,
        daily_briefing_enabled: bool = True,
    ) -> NotificationSettings:
        """Persist encrypted notification secrets and preference flags."""
        ch = self._resolve_channels()
        creds = {
            "telegram_bot_token": telegram_bot_token.strip() or ch["telegram_bot_token"],
            "telegram_chat_id": telegram_chat_id.strip() or ch["telegram_chat_id"],
            "discord_webhook_url": discord_webhook_url.strip() or ch["discord_webhook_url"],
            "slack_webhook_url": slack_webhook_url.strip() or ch["slack_webhook_url"],
        }
        has_any = any(creds.values())
        self.repo.upsert_broker_connection(
            broker="notifications",
            auth_mode="WEBHOOK",
            status="CONFIGURED" if has_any else "UNCONFIGURED",
            credentials=creds,
            metadata={"telegram_chat_id": creds["telegram_chat_id"]},
        )
        self.repo.set_runtime_setting(
            "notification_prefs",
            json.dumps(
                {
                    "notify_on_proposal": notify_on_proposal,
                    "notify_on_suspension": notify_on_suspension,
                    "notify_on_price_alert": notify_on_price_alert,
                    "daily_briefing_enabled": daily_briefing_enabled,
                }
            ),
        )
        return self.get_settings()

    def _post_json(self, url: str, payload: dict[str, Any]) -> bool:
        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, json=payload, timeout=5.0)
            else:
                with httpx.Client(timeout=5.0) as client:
                    resp = client.post(url, json=payload)
            return 200 <= resp.status_code < 300
        except Exception:
            return False

    def send_alert(self, title: str, message: str, proposal_id: str = "") -> dict[str, Any]:
        """Dispatch alert across configured Telegram, Discord, and Slack webhooks."""
        ch = self._resolve_channels()
        sent: list[str] = []
        full_text = f"[{title}]\n{message}"

        if ch["telegram_bot_token"] and ch["telegram_chat_id"]:
            tg_url = f"https://api.telegram.org/bot{ch['telegram_bot_token']}/sendMessage"
            tg_payload: dict[str, Any] = {
                "chat_id": ch["telegram_chat_id"],
                "text": full_text,
            }
            if proposal_id:
                tg_payload["reply_markup"] = {
                    "inline_keyboard": [
                        [
                            {"text": "✅ 최종 승인", "callback_data": f"APPROVE:{proposal_id}"},
                            {"text": "❌ 반려", "callback_data": f"REJECT:{proposal_id}"},
                        ],
                        [
                            {"text": "🚨 비상 종료", "callback_data": "EMERGENCY_STOP:ALL"},
                        ],
                    ]
                }
            if self._post_json(tg_url, tg_payload):
                sent.append("telegram")

        if ch["discord_webhook_url"]:
            if self._post_json(ch["discord_webhook_url"], {"content": f"**{title}**\n{message}"}):
                sent.append("discord")

        if ch["slack_webhook_url"]:
            if self._post_json(ch["slack_webhook_url"], {"text": f"*{title}*\n{message}"}):
                sent.append("slack")

        return {
            "delivered_channels": sent,
            "configured": bool(
                (ch["telegram_bot_token"] and ch["telegram_chat_id"])
                or ch["discord_webhook_url"]
                or ch["slack_webhook_url"]
            ),
        }

    def build_daily_briefing(
        self,
        overview: MarketOverview,
        snapshot: TFSAAccountSnapshot,
        recs: list[Recommendation],
        fm_state: dict[str, Any],
    ) -> str:
        """Compile a concise Korean daily briefing for market, TFSA, and Fund Manager team."""
        idx_line = " | ".join(
            f"{i.symbol} {i.value:g} ({i.change_pct:+.2f}%)" for i in overview.indices[:4]
        )
        top3 = ", ".join(f"{r.symbol}({r.score:.0f}%)" for r in recs[:3])
        fm = fm_state.get("firm_metrics") or {}
        agents = fm_state.get("agents") or []
        active_cnt = sum(1 for a in agents if a.get("status") == "ACTIVE")
        susp_cnt = sum(1 for a in agents if a.get("status") == "SUSPENDED_BY_CHIEF")

        return (
            f"🍁 MapleFolio 데일리 브리핑 ({overview.regime.value})\n"
            f"• 주요 지수: {idx_line}\n"
            f"• 시황 요약: {overview.macro_summary}\n"
            f"• 상위 추천 Top 3: {top3}\n"
            f"• 내 Wealthsimple TFSA: 평가총액 ${snapshot.total_equity_cad:,.2f} CAD "
            f"(현금 ${snapshot.cash_cad:,.2f} CAD / 잔여한도 ${snapshot.tfsa_available_room_cad:,.2f} CAD)\n"
            f"• 펀드매니저 팀: 활성 {active_cnt}명 / 중지 {susp_cnt}명 "
            f"(팀 합산 ${fm.get('total_equity_cad', 0):,.2f} CAD, 수익률 {fm.get('firm_return_pct', 0):+.2f}%)"
        )

    def check_watchlist_alerts(
        self,
        watchlist: list[WatchlistItem],
        universe_map: dict[str, AssetQuote],
    ) -> list[dict[str, Any]]:
        """Check if any watchlist ticker reached or crossed its user target price."""
        triggered: list[dict[str, Any]] = []
        prefs = self.get_settings()
        for item in watchlist:
            if item.target_price is None:
                continue
            q = universe_map.get(item.symbol.upper())
            if q and q.price <= item.target_price:
                info = {
                    "symbol": q.symbol,
                    "current_price": q.price,
                    "target_price": item.target_price,
                    "currency": q.currency.value,
                }
                triggered.append(info)
                if prefs.notify_on_price_alert:
                    self.send_alert(
                        "MapleFolio 목표가 도달 알림",
                        f"{q.symbol} 현재가 ${q.price:.2f} {q.currency.value}가 설정 목표가(${item.target_price:.2f}) 이하에 도달했습니다.",
                    )
        return triggered
