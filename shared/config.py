"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for maple-folio services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "maple-folio"
    maple_home: Path = Field(default=Path("./data"), alias="MAPLE_HOME")
    dry_run: bool = Field(default=True, alias="MAPLE_DRY_RUN")
    live_trading_enabled: bool = Field(default=False, alias="MAPLE_LIVE_TRADING_ENABLED")
    live_market_data: bool = Field(default=True, alias="MAPLE_LIVE_MARKET_DATA")
    auto_refresh_seconds: int = Field(default=60, ge=0, alias="MAPLE_AUTO_REFRESH_SECONDS")

    # Database & Queue
    database_url: str = Field(default="", alias="DATABASE_URL")
    redis_url: str = Field(default="redis://localhost:6380/0", alias="REDIS_URL")

    # Wealthsimple / SnapTrade Broker Integration
    snaptrade_client_id: str = Field(default="", alias="SNAPTRADE_CLIENT_ID")
    snaptrade_consumer_key: str = Field(default="", alias="SNAPTRADE_CONSUMER_KEY")
    snaptrade_user_id: str = Field(default="maple-tfsa-user", alias="SNAPTRADE_USER_ID")
    snaptrade_user_secret: str = Field(default="", alias="SNAPTRADE_USER_SECRET")
    wealthsimple_account_id: str = Field(default="", alias="WEALTHSIMPLE_ACCOUNT_ID")

    # Market Data & News APIs
    market_data_api_key: str = Field(default="", alias="MARKET_DATA_API_KEY")
    news_api_key: str = Field(default="", alias="NEWS_API_KEY")

    # LLM Analysis
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    allow_host_ollama: bool = Field(default=True, alias="MAPLE_ALLOW_HOST_OLLAMA")
    ollama_base_url: str = Field(
        default="http://host.docker.internal:11434",
        alias="MAPLE_OLLAMA_BASE_URL",
    )
    ollama_model: str = Field(default="llama3.1", alias="MAPLE_OLLAMA_MODEL")

    # TFSA & Wealthsimple Defaults
    tfsa_annual_limit_cad: float = Field(default=7000.0, alias="TFSA_ANNUAL_LIMIT_CAD")
    tfsa_available_room_cad: float = Field(default=7000.0, alias="TFSA_AVAILABLE_ROOM_CAD")
    max_single_order_cad: float = Field(default=2500.0, alias="MAX_SINGLE_ORDER_CAD")
    max_single_position_pct: float = Field(default=25.0, alias="MAX_SINGLE_POSITION_PCT")
    ws_fx_fee_pct: float = Field(default=1.5, alias="WS_FX_FEE_PCT")
    ws_has_usd_account: bool = Field(default=False, alias="WS_HAS_USD_ACCOUNT")

    # Notifications & Dashboard Security
    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str = Field(default="", alias="TELEGRAM_CHAT_ID")
    telegram_webhook_secret: str = Field(default="", alias="TELEGRAM_WEBHOOK_SECRET")
    discord_webhook_url: str = Field(default="", alias="DISCORD_WEBHOOK_URL")
    slack_webhook_url: str = Field(default="", alias="SLACK_WEBHOOK_URL")
    dashboard_pin: str = Field(default="", alias="MAPLE_DASHBOARD_PIN")

    def ensure_home_dirs(self) -> Path:
        """Ensure runtime data directories exist, falling back to /tmp if root is read-only."""
        home = self.maple_home
        try:
            home.mkdir(parents=True, exist_ok=True)
            (home / "snapshots").mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback = Path("/tmp/maple-data")
            fallback.mkdir(parents=True, exist_ok=True)
            (fallback / "snapshots").mkdir(parents=True, exist_ok=True)
            return fallback
        return home


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
