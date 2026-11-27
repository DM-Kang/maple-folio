"""SQLite persistence layer with WAL mode, encrypted broker connections, and audit trails."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any

from shared.config import Settings, get_settings
from shared.schemas import (
    AgentConsultationRecord,
    ApprovalEvent,
    AssetQuote,
    AuditLogEntry,
    ChiefAgentConfig,
    ChiefSupervisionEvent,
    FundManagerAgent,
    FundManagerTeam,
    InstitutionalDeskConfig,
    MarketOverview,
    OrderProposal,
    PortfolioSettings,
    Recommendation,
    TargetAllocationItem,
    TFSAAccountSnapshot,
    TFSATransaction,
    WatchlistItem,
    utc_now,
)
from shared.security import CredentialCipher


class InvestmentRepository:
    """Durable SQLite repository for market snapshots, recommendations, proposals, and audits."""

    def __init__(self, db_path: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if db_path is not None:
            self.db_path = db_path
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            home = self.settings.ensure_home_dirs()
            self.db_path = home / "maple.db"
        self.cipher = CredentialCipher(self.db_path.parent)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS market_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    regime TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recommendations (
                    symbol TEXT PRIMARY KEY,
                    asset_type TEXT NOT NULL,
                    score REAL NOT NULL,
                    action TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS order_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approval_events (
                    event_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    decided_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    proposal_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    added_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS broker_connections (
                    broker TEXT PRIMARY KEY,
                    auth_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    encrypted_credentials TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    live_enabled INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS fund_manager_agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_consultations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    consultation_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chief_supervision_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_universe (
                    symbol TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    added_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tfsa_ledger (
                    tx_id TEXT PRIMARY KEY,
                    tx_type TEXT NOT NULL,
                    amount_cad REAL NOT NULL,
                    tx_date TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    total_equity_cad REAL NOT NULL,
                    benchmark_value REAL NOT NULL
                );
                """
            )

    def ping(self) -> bool:
        """Verify SQLite database connectivity."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1").fetchone()
        return bool(row and row[0] == 1)

    # --- Market Overview ---

    def save_market_overview(self, overview: MarketOverview) -> None:
        """Persist a market overview snapshot."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO market_snapshots
                    (snapshot_id, regime, payload_json, generated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    overview.snapshot_id,
                    overview.regime.value,
                    overview.model_dump_json(),
                    overview.generated_at.isoformat(),
                ),
            )

    def get_latest_market_overview(self) -> MarketOverview | None:
        """Return the most recent market overview snapshot, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM market_snapshots ORDER BY generated_at DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return MarketOverview.model_validate_json(row["payload_json"])

    # --- Recommendations ---

    def save_recommendations(self, items: list[Recommendation]) -> None:
        """Replace/update current scored recommendations."""
        with self._connect() as conn:
            for item in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO recommendations
                        (symbol, asset_type, score, action, payload_json, generated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.symbol,
                        item.asset_type.value,
                        item.score,
                        item.action.value,
                        item.model_dump_json(),
                        item.generated_at.isoformat(),
                    ),
                )

    def list_recommendations(
        self,
        asset_type: str | None = None,
        currency: str | None = None,
        min_score: float = 0.0,
    ) -> list[Recommendation]:
        """List recommendations ordered by descending score."""
        clauses: list[str] = ["score >= ?"]
        params: list[Any] = [min_score]
        if asset_type:
            clauses.append("asset_type = ?")
            params.append(asset_type)
        where = f"WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM recommendations {where} ORDER BY score DESC",
                params,
            ).fetchall()
        results = [Recommendation.model_validate_json(r["payload_json"]) for r in rows]
        if currency:
            results = [r for r in results if r.currency.value == currency]
        return results

    def get_recommendation(self, symbol: str) -> Recommendation | None:
        """Load a single recommendation by ticker symbol."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM recommendations WHERE symbol = ?",
                (symbol.upper(),),
            ).fetchone()
        if not row:
            return None
        return Recommendation.model_validate_json(row["payload_json"])

    # --- Order Proposals & Approval Latch ---

    def save_proposal(self, proposal: OrderProposal) -> None:
        """Insert or update an order proposal."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO order_proposals
                    (proposal_id, symbol, status, fingerprint, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal.proposal_id,
                    proposal.symbol,
                    proposal.status.value,
                    proposal.fingerprint,
                    proposal.model_dump_json(),
                    proposal.created_at.isoformat(),
                ),
            )

    def get_proposal(self, proposal_id: str) -> OrderProposal | None:
        """Retrieve a single order proposal."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM order_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
        if not row:
            return None
        return OrderProposal.model_validate_json(row["payload_json"])

    def list_proposals(self, status: str | None = None) -> list[OrderProposal]:
        """List order proposals newest first."""
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT payload_json FROM order_proposals WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM order_proposals ORDER BY created_at DESC"
                ).fetchall()
        return [OrderProposal.model_validate_json(r["payload_json"]) for r in rows]

    def record_approval_and_update_proposal(
        self,
        proposal: OrderProposal,
        event: ApprovalEvent,
    ) -> None:
        """Atomically persist the updated proposal status and immutable approval event."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO order_proposals
                    (proposal_id, symbol, status, fingerprint, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal.proposal_id,
                    proposal.symbol,
                    proposal.status.value,
                    proposal.fingerprint,
                    proposal.model_dump_json(),
                    proposal.created_at.isoformat(),
                ),
            )
            conn.execute(
                """
                INSERT INTO approval_events
                    (event_id, proposal_id, decision, fingerprint, payload_json, decided_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.proposal_id,
                    event.decision,
                    event.fingerprint,
                    event.model_dump_json(),
                    event.decided_at.isoformat(),
                ),
            )

    def list_approval_events(self, proposal_id: str | None = None) -> list[ApprovalEvent]:
        """List immutable approval events."""
        with self._connect() as conn:
            if proposal_id:
                rows = conn.execute(
                    "SELECT payload_json FROM approval_events WHERE proposal_id = ? ORDER BY decided_at DESC",
                    (proposal_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM approval_events ORDER BY decided_at DESC LIMIT 100"
                ).fetchall()
        return [ApprovalEvent.model_validate_json(r["payload_json"]) for r in rows]

    def append_audit_log(self, entry: AuditLogEntry) -> None:
        """Append an immutable audit log entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs
                    (log_id, event_type, proposal_id, symbol, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.log_id,
                    entry.event_type,
                    entry.proposal_id,
                    entry.symbol,
                    entry.model_dump_json(),
                    entry.created_at.isoformat(),
                ),
            )

    def list_audit_logs(self, limit: int = 50) -> list[AuditLogEntry]:
        """Return recent audit log entries."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [AuditLogEntry.model_validate_json(r["payload_json"]) for r in rows]

    # --- Watchlist ---

    def upsert_watchlist(self, item: WatchlistItem) -> WatchlistItem:
        """Add or update a symbol on the watchlist."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO watchlist (symbol, payload_json, added_at)
                VALUES (?, ?, ?)
                """,
                (item.symbol.upper(), item.model_dump_json(), item.added_at.isoformat()),
            )
        return item

    def remove_watchlist(self, symbol: str) -> bool:
        """Remove a symbol from the watchlist."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol.upper(),))
        return cur.rowcount > 0

    def list_watchlist(self) -> list[WatchlistItem]:
        """List saved watchlist symbols."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM watchlist ORDER BY added_at DESC"
            ).fetchall()
        return [WatchlistItem.model_validate_json(r["payload_json"]) for r in rows]

    # --- Paper Portfolio State & Runtime Settings ---

    def set_runtime_setting(self, key: str, value: str) -> None:
        """Persist a runtime configuration flag or JSON blob."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runtime_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, value, utc_now().isoformat()),
            )

    def get_runtime_setting(self, key: str, default: str = "") -> str:
        """Fetch a persisted runtime configuration value."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM runtime_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return row["value"] if row else default

    def get_portfolio_settings(self) -> PortfolioSettings:
        """Load PortfolioSettings from runtime_settings or seed from env Settings."""
        raw = self.get_runtime_setting("portfolio_settings")
        if raw:
            try:
                return PortfolioSettings.model_validate_json(raw)
            except ValueError:
                pass
        return PortfolioSettings(
            dry_run=self.settings.dry_run,
            live_trading_enabled=self.settings.live_trading_enabled,
            tfsa_annual_limit_cad=self.settings.tfsa_annual_limit_cad,
            tfsa_available_room_cad=self.settings.tfsa_available_room_cad,
            max_single_order_cad=self.settings.max_single_order_cad,
            max_single_position_pct=self.settings.max_single_position_pct,
            ws_fx_fee_pct=self.settings.ws_fx_fee_pct,
            ws_has_usd_account=self.settings.ws_has_usd_account,
        )

    def save_portfolio_settings(self, ps: PortfolioSettings) -> PortfolioSettings:
        """Persist PortfolioSettings."""
        self.set_runtime_setting("portfolio_settings", ps.model_dump_json())
        return ps

    def get_paper_account(self) -> TFSAAccountSnapshot | None:
        """Load persisted paper TFSA account snapshot if present."""
        raw = self.get_runtime_setting("paper_tfsa_account")
        if not raw:
            return None
        try:
            return TFSAAccountSnapshot.model_validate_json(raw)
        except ValueError:
            return None

    def save_paper_account(self, snapshot: TFSAAccountSnapshot) -> None:
        """Persist paper TFSA account snapshot."""
        self.set_runtime_setting("paper_tfsa_account", snapshot.model_dump_json())

    # --- Encrypted Broker Connections ---

    def upsert_broker_connection(
        self,
        broker: str,
        auth_mode: str,
        status: str,
        credentials: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        live_enabled: bool | None = None,
        clear_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        """Store encrypted broker credentials and non-secret metadata."""
        existing = self.get_broker_connection(broker, include_secrets=True)
        merged_creds = dict(existing.get("credentials", {})) if existing else {}
        for ck in clear_keys or ():
            merged_creds.pop(ck, None)
        if credentials:
            for k, v in credentials.items():
                if v is not None and v != "":
                    merged_creds[k] = v
        merged_meta = dict(existing.get("metadata", {})) if existing else {}
        if metadata:
            merged_meta.update(metadata)
        final_live = (
            live_enabled
            if live_enabled is not None
            else bool(existing.get("live_enabled", False) if existing else False)
        )
        now_iso = utc_now().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO broker_connections
                    (broker, auth_mode, status, encrypted_credentials, metadata_json, live_enabled, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    broker,
                    auth_mode,
                    status,
                    self.cipher.encrypt_dict(merged_creds),
                    json.dumps(merged_meta, ensure_ascii=False),
                    1 if final_live else 0,
                    now_iso,
                ),
            )
        return self.get_broker_connection(broker, include_secrets=False) or {}

    def get_broker_connection(
        self,
        broker: str,
        include_secrets: bool = False,
    ) -> dict[str, Any] | None:
        """Retrieve a broker connection record (secrets omitted by default)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM broker_connections WHERE broker = ?",
                (broker,),
            ).fetchone()
        if not row:
            return None
        creds = self.cipher.decrypt_dict(row["encrypted_credentials"])
        item: dict[str, Any] = {
            "broker": row["broker"],
            "auth_mode": row["auth_mode"],
            "status": row["status"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "live_enabled": bool(row["live_enabled"]),
            "updated_at": row["updated_at"],
            "configured_keys": sorted(creds.keys()),
        }
        if include_secrets:
            item["credentials"] = creds
        return item

    def list_broker_connections(self) -> list[dict[str, Any]]:
        """List all stored broker connection statuses without raw secrets."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT broker FROM broker_connections ORDER BY broker ASC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            info = self.get_broker_connection(row["broker"], include_secrets=False)
            if info:
                results.append(info)
        return results

    # --- Hierarchical Fund Manager Mode ---

    def get_chief_config(self) -> ChiefAgentConfig:
        """Load Chief CIO agent configuration."""
        raw = self.get_runtime_setting("chief_agent_config")
        if raw:
            try:
                return ChiefAgentConfig.model_validate_json(raw)
            except ValueError:
                pass
        return ChiefAgentConfig()

    def save_chief_config(self, config: ChiefAgentConfig) -> ChiefAgentConfig:
        """Persist Chief CIO agent configuration."""
        self.set_runtime_setting("chief_agent_config", config.model_dump_json())
        return config

    def get_desk_config(self) -> InstitutionalDeskConfig:
        """Load institutional specialist desk configuration."""
        raw = self.get_runtime_setting("institutional_desk_config")
        if raw:
            try:
                return InstitutionalDeskConfig.model_validate_json(raw)
            except ValueError:
                pass
        return InstitutionalDeskConfig()

    def save_desk_config(self, config: InstitutionalDeskConfig) -> InstitutionalDeskConfig:
        """Persist institutional specialist desk configuration."""
        self.set_runtime_setting("institutional_desk_config", config.model_dump_json())
        return config

    def save_agent(self, agent: FundManagerAgent) -> FundManagerAgent:
        """Insert or update a subordinate fund manager agent."""
        agent.updated_at = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO fund_manager_agents
                    (agent_id, name, status, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    agent.agent_id,
                    agent.name,
                    agent.status.value,
                    agent.model_dump_json(),
                    agent.updated_at.isoformat(),
                ),
            )
        return agent

    def get_agent(self, agent_id: str) -> FundManagerAgent | None:
        """Load a single subordinate agent by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM fund_manager_agents WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
        if not row:
            return None
        return FundManagerAgent.model_validate_json(row["payload_json"])

    def list_agents(self) -> list[FundManagerAgent]:
        """List all subordinate fund manager agents."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM fund_manager_agents ORDER BY rowid ASC"
            ).fetchall()
        out: list[FundManagerAgent] = []
        for row in rows:
            out.append(FundManagerAgent.model_validate_json(row["payload_json"]))
        return out

    def delete_agent(self, agent_id: str) -> bool:
        """Delete a subordinate fund manager agent."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM fund_manager_agents WHERE agent_id = ?",
                (agent_id,),
            )
        return cur.rowcount > 0

    def save_consultation(self, record: AgentConsultationRecord) -> None:
        """Append a subordinate-to-chief consultation record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_consultations
                    (consultation_id, agent_id, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    record.consultation_id,
                    record.agent_id,
                    record.model_dump_json(),
                    record.created_at.isoformat(),
                ),
            )

    def list_consultations(self, limit: int = 30) -> list[AgentConsultationRecord]:
        """List newest subordinate-to-chief consultations."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM agent_consultations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [AgentConsultationRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_supervision_event(self, event: ChiefSupervisionEvent) -> None:
        """Append a chief supervision event."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chief_supervision_events
                    (event_id, agent_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.agent_id,
                    event.event_type,
                    event.model_dump_json(),
                    event.created_at.isoformat(),
                ),
            )

    def list_supervision_events(self, limit: int = 30) -> list[ChiefSupervisionEvent]:
        """List newest chief supervision events."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM chief_supervision_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [ChiefSupervisionEvent.model_validate_json(r["payload_json"]) for r in rows]

    def list_teams(self) -> list[FundManagerTeam]:
        """List all configured concurrent Fund Manager teams."""
        raw = self.get_runtime_setting("fund_manager_teams")
        if not raw:
            return []
        try:
            items = json.loads(raw)
        except Exception:
            return []
        teams: list[FundManagerTeam] = []
        for item in items:
            try:
                teams.append(FundManagerTeam.model_validate(item))
            except Exception:
                continue
        return teams

    def save_teams(self, teams: list[FundManagerTeam]) -> list[FundManagerTeam]:
        """Persist the list of concurrent Fund Manager teams."""
        payload = json.dumps([t.model_dump(mode="json") for t in teams], ensure_ascii=False)
        self.set_runtime_setting("fund_manager_teams", payload)
        return teams

    def get_team(self, team_instance_id: str) -> FundManagerTeam | None:
        """Load a single Fund Manager team by its instance ID."""
        for t in self.list_teams():
            if t.team_instance_id == team_instance_id:
                return t
        return None

    def upsert_team(self, team: FundManagerTeam) -> FundManagerTeam:
        """Insert or update a concurrent Fund Manager team."""
        teams = [t for t in self.list_teams() if t.team_instance_id != team.team_instance_id]
        teams.append(team)
        self.save_teams(teams)
        return team

    def delete_team(self, team_instance_id: str) -> bool:
        """Delete a Fund Manager team by instance ID."""
        teams = self.list_teams()
        remaining = [t for t in teams if t.team_instance_id != team_instance_id]
        if len(remaining) == len(teams):
            return False
        self.save_teams(remaining)
        return True

    # --- Custom Universe, TFSA Ledger, Target Allocations & Equity History ---

    def save_custom_quote(self, quote: AssetQuote) -> AssetQuote:
        """Persist a user-added ticker into custom_universe."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO custom_universe (symbol, payload_json, added_at)
                VALUES (?, ?, ?)
                """,
                (quote.symbol.upper(), quote.model_dump_json(), utc_now().isoformat()),
            )
        return quote

    def list_custom_quotes(self) -> list[AssetQuote]:
        """List all user-added tickers."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM custom_universe ORDER BY added_at DESC"
            ).fetchall()
        return [AssetQuote.model_validate_json(r["payload_json"]) for r in rows]

    def delete_custom_quote(self, symbol: str) -> bool:
        """Delete a user-added ticker and its cached recommendation."""
        sym = symbol.strip().upper()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM custom_universe WHERE symbol = ?", (sym,))
            conn.execute("DELETE FROM recommendations WHERE symbol = ?", (sym,))
        return cur.rowcount > 0

    def save_tfsa_tx(self, tx: TFSATransaction) -> TFSATransaction:
        """Persist a TFSA contribution or withdrawal ledger entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tfsa_ledger
                    (tx_id, tx_type, amount_cad, tx_date, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tx.tx_id,
                    tx.tx_type.upper(),
                    tx.amount_cad,
                    tx.tx_date,
                    tx.model_dump_json(),
                    tx.created_at.isoformat(),
                ),
            )
        return tx

    def list_tfsa_txs(self) -> list[TFSATransaction]:
        """List TFSA contribution/withdrawal transactions newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM tfsa_ledger ORDER BY tx_date DESC, created_at DESC"
            ).fetchall()
        return [TFSATransaction.model_validate_json(r["payload_json"]) for r in rows]

    def delete_tfsa_tx(self, tx_id: str) -> bool:
        """Delete a TFSA ledger entry."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tfsa_ledger WHERE tx_id = ?", (tx_id,))
        return cur.rowcount > 0

    def save_equity_snapshot(self, total_equity_cad: float, benchmark_value: float = 0.0) -> None:
        """Record an equity curve snapshot (throttled to avoid excessive duplicates)."""
        now_iso = utc_now().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO equity_snapshots (recorded_at, total_equity_cad, benchmark_value)
                VALUES (?, ?, ?)
                """,
                (now_iso, round(total_equity_cad, 2), round(benchmark_value, 2)),
            )

    def list_equity_snapshots(self, limit: int = 120) -> list[dict[str, Any]]:
        """Return equity curve history ordered oldest to newest."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT recorded_at, total_equity_cad, benchmark_value FROM equity_snapshots ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        items = [
            {
                "recorded_at": r["recorded_at"],
                "total_equity_cad": float(r["total_equity_cad"]),
                "benchmark_value": float(r["benchmark_value"]),
            }
            for r in reversed(rows)
        ]
        return items

    def get_target_allocations(self) -> list[TargetAllocationItem]:
        """Load target portfolio allocations or return balanced TFSA starter targets."""
        raw = self.get_runtime_setting("target_allocations")
        if raw:
            try:
                data = json.loads(raw)
                return [TargetAllocationItem.model_validate(item) for item in data]
            except Exception:
                pass
        return [
            TargetAllocationItem(symbol="XEQT.TO", target_weight_pct=50.0),
            TargetAllocationItem(symbol="VFV.TO", target_weight_pct=25.0),
            TargetAllocationItem(symbol="ZEB.TO", target_weight_pct=15.0),
            TargetAllocationItem(symbol="CASH.TO", target_weight_pct=10.0),
        ]

    def save_target_allocations(self, items: list[TargetAllocationItem]) -> list[TargetAllocationItem]:
        """Persist target portfolio allocations."""
        self.set_runtime_setting(
            "target_allocations",
            json.dumps([i.model_dump(mode="json") for i in items], ensure_ascii=False),
        )
        return items
