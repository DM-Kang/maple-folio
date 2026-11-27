"""Orchestrator enforcing human-in-the-loop approval latches for Wealthsimple TFSA orders."""

from __future__ import annotations

from typing import Any

from shared.config import Settings, get_settings
from shared.schemas import (
    ApprovalEvent,
    AuditLogEntry,
    GuardrailStatus,
    MarketOverview,
    OrderProposal,
    OrderSide,
    OrderType,
    PortfolioSettings,
    ProposalStatus,
    Recommendation,
    TFSAAccountSnapshot,
    utc_now,
)
from shared.security import canonical_fingerprint
from shared.storage import InvestmentRepository
from services.broker.wealthsimple import WealthsimpleBrokerAdapter
from services.guardrails.tfsa import TFSAGuardrailEvaluator
from services.market_data.news import NewsDigestService
from services.market_data.provider import MarketDataProvider
from services.recommender.llm_analyst import LLMAnalyst
from services.recommender.scorer import RecommendationEngine


class ProposalError(Exception):
    """Domain error with explicit HTTP status code for API handlers."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def compute_proposal_fingerprint(proposal: OrderProposal) -> str:
    """Compute canonical SHA-256 fingerprint over the immutable terms of an order proposal."""
    payload = {
        "proposal_id": proposal.proposal_id,
        "symbol": proposal.symbol,
        "side": proposal.side.value,
        "order_type": proposal.order_type.value,
        "quantity": round(proposal.quantity, 6),
        "limit_price": round(proposal.limit_price, 6) if proposal.limit_price is not None else None,
        "estimated_price": round(proposal.estimated_price, 6),
        "currency": proposal.currency.value,
        "estimated_total_cad": round(proposal.estimated_total_cad, 2),
        "requires_new_contribution": proposal.requires_new_contribution,
        "guardrail_status": proposal.guardrail.status.value,
    }
    return canonical_fingerprint(payload)


class InvestmentOrchestrator:
    """Coordinates market scans, 0~100% scoring, TFSA guardrails, and approval-gated execution."""

    def __init__(
        self,
        repo: InvestmentRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or InvestmentRepository(settings=self.settings)
        self.market_provider = MarketDataProvider(self.settings, repo=self.repo)
        analyst = LLMAnalyst(settings=self.settings, repo=self.repo)
        self.news_service = NewsDigestService(self.market_provider, self.settings, analyst=analyst)
        self.scorer = RecommendationEngine(analyst=analyst, settings=self.settings)
        self.guardrails = TFSAGuardrailEvaluator()
        self.broker = WealthsimpleBrokerAdapter(self.repo, self.market_provider, self.settings)
        self.connections = self.broker.connections

    def ensure_seeded_intelligence(self) -> tuple[MarketOverview, list[Recommendation]]:
        """Return cached market overview and recommendations, refreshing if empty."""
        overview = self.repo.get_latest_market_overview()
        recs = self.repo.list_recommendations()
        if overview is None or not recs:
            return self.refresh_market_and_recommendations()
        return overview, recs

    def refresh_market_and_recommendations(self, force_live: bool = False) -> tuple[MarketOverview, list[Recommendation]]:
        """Refresh macro market digest and re-score the Wealthsimple TFSA universe."""
        if force_live:
            self.market_provider.clear_cache()
        overview = self.news_service.build_market_overview()
        self.repo.save_market_overview(overview)

        ps = self.repo.get_portfolio_settings()
        quotes = self.market_provider.list_universe()
        recs = self.scorer.score_universe(quotes, overview, ps)
        self.repo.save_recommendations(recs)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="SCAN_REFRESHED",
                summary=f"시장 판세({overview.regime.value}) 및 {len(recs)}개 종목 추천도 갱신 완료",
                details={"snapshot_id": overview.snapshot_id, "count": len(recs)},
            )
        )
        return overview, recs

    def get_portfolio_snapshot(self) -> TFSAAccountSnapshot:
        """Return Wealthsimple TFSA snapshot."""
        return self.broker.get_account_snapshot()

    def create_order_proposal(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        requires_new_contribution: bool = False,
        user_note: str = "",
    ) -> OrderProposal:
        """Create a PENDING_APPROVAL order proposal after running TFSA guardrails."""
        clean_symbol = symbol.strip().upper()
        quote = self.market_provider.get_quote(clean_symbol)
        if quote is None:
            raise ProposalError(404, f"지원 유니버스에서 종목을 찾을 수 없습니다: {clean_symbol}")

        if order_type == OrderType.LIMIT and limit_price is None:
            raise ProposalError(400, "지정가(LIMIT) 주문에는 limit_price가 필요합니다.")

        overview, recs = self.ensure_seeded_intelligence()
        rec = next((r for r in recs if r.symbol == clean_symbol), None)
        rec_score = rec.score if rec else 0.0
        rationale = rec.rationale if rec else f"{clean_symbol} 수동 주문 제안"

        ps = self.repo.get_portfolio_settings()
        account = self.broker.get_account_snapshot()
        est_price = limit_price if (order_type == OrderType.LIMIT and limit_price is not None) else quote.price

        today = utc_now().date()
        same_day_opposite = any(
            p.symbol == quote.symbol
            and p.status == ProposalStatus.EXECUTED
            and p.side != side
            and ((p.executed_at or p.created_at).date() == today)
            for p in self.repo.list_proposals()
        )

        guardrail_result, total_cad, fx_fee_cad = self.guardrails.evaluate(
            quote=quote,
            side=side,
            quantity=quantity,
            estimated_price=est_price,
            usd_cad_rate=account.usd_cad_rate,
            account=account,
            settings=ps,
            requires_new_contribution=requires_new_contribution,
            same_day_opposite_trade=same_day_opposite,
            cycle_signal=overview.cycle_signal,
        )

        proposal = OrderProposal(
            symbol=quote.symbol,
            name=quote.name,
            asset_type=quote.asset_type,
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=limit_price,
            estimated_price=est_price,
            currency=quote.currency,
            usd_cad_rate=account.usd_cad_rate,
            estimated_total_cad=total_cad,
            estimated_fx_fee_cad=fx_fee_cad,
            recommendation_score=rec_score,
            rationale=rationale,
            user_note=user_note.strip(),
            requires_new_contribution=requires_new_contribution,
            guardrail=guardrail_result,
            status=ProposalStatus.PENDING_APPROVAL,
        )
        proposal.fingerprint = compute_proposal_fingerprint(proposal)
        self.repo.save_proposal(proposal)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="PROPOSAL_CREATED",
                proposal_id=proposal.proposal_id,
                symbol=proposal.symbol,
                summary=(
                    f"{proposal.symbol} {proposal.side.value} {proposal.quantity:g}주 제안 생성 "
                    f"(가드레일: {proposal.guardrail.status.value})"
                ),
                details={
                    "estimated_total_cad": proposal.estimated_total_cad,
                    "fingerprint": proposal.fingerprint,
                },
            )
        )
        return proposal

    def decide_proposal(
        self,
        proposal_id: str,
        decision: str,
        note: str = "",
    ) -> OrderProposal:
        """Approve or reject a PENDING_APPROVAL proposal, recording an immutable ApprovalEvent."""
        proposal = self.repo.get_proposal(proposal_id)
        if proposal is None:
            raise ProposalError(404, f"주문 제안을 찾을 수 없습니다: {proposal_id}")

        if proposal.status != ProposalStatus.PENDING_APPROVAL:
            raise ProposalError(
                409,
                f"이미 처리된 제안입니다 (현재 상태: {proposal.status.value}).",
            )

        norm_decision = decision.strip().upper()
        if norm_decision not in {"APPROVE", "REJECT"}:
            raise ProposalError(400, "decision은 APPROVE 또는 REJECT 여야 합니다.")

        if utc_now() > proposal.expires_at:
            proposal.status = ProposalStatus.EXPIRED
            self.repo.save_proposal(proposal)
            raise ProposalError(409, "만료된 주문 제안입니다. 새 제안을 생성하세요.")

        current_fp = compute_proposal_fingerprint(proposal)
        if current_fp != proposal.fingerprint:
            raise ProposalError(409, "주문 제안 무결성 지문이 일치하지 않습니다.")

        if norm_decision == "APPROVE":
            if proposal.guardrail.status == GuardrailStatus.BLOCK:
                raise ProposalError(
                    400,
                    "TFSA 가드레일 BLOCK 항목이 있는 제안은 승인할 수 없습니다.",
                )
            proposal.status = ProposalStatus.APPROVED
            proposal.approved_fingerprint = current_fp
        else:
            proposal.status = ProposalStatus.REJECTED

        proposal.decided_at = utc_now()
        event = ApprovalEvent(
            proposal_id=proposal.proposal_id,
            symbol=proposal.symbol,
            side=proposal.side,
            decision=norm_decision,
            note=note.strip(),
            fingerprint=current_fp,
        )
        self.repo.record_approval_and_update_proposal(proposal, event)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type=f"PROPOSAL_{norm_decision}D",
                proposal_id=proposal.proposal_id,
                symbol=proposal.symbol,
                summary=f"{proposal.symbol} 주문 제안 {norm_decision} 처리",
                details={"event_id": event.event_id, "fingerprint": current_fp, "note": note.strip()},
            )
        )
        return proposal

    def execute_proposal(self, proposal_id: str) -> OrderProposal:
        """Execute an explicitly APPROVED order after verifying its immutable fingerprint."""
        proposal = self.repo.get_proposal(proposal_id)
        if proposal is None:
            raise ProposalError(404, f"주문 제안을 찾을 수 없습니다: {proposal_id}")

        if proposal.status == ProposalStatus.EXECUTED:
            raise ProposalError(409, "이미 실행 완료된 주문입니다 (중복 실행 차단).")

        if proposal.status != ProposalStatus.APPROVED:
            raise ProposalError(
                409,
                f"최종 승인(APPROVED)된 주문만 실행할 수 있습니다 (현재 상태: {proposal.status.value}).",
            )

        if utc_now() > proposal.expires_at:
            proposal.status = ProposalStatus.EXPIRED
            self.repo.save_proposal(proposal)
            raise ProposalError(409, "승인 유효기간이 만료되었습니다. 새 제안을 생성하세요.")

        current_fp = compute_proposal_fingerprint(proposal)
        if not proposal.approved_fingerprint or proposal.approved_fingerprint != current_fp:
            raise ProposalError(
                409,
                "승인 시점과 현재 주문 지문이 일치하지 않아 실행이 차단되었습니다.",
            )

        if proposal.guardrail.status == GuardrailStatus.BLOCK:
            raise ProposalError(400, "TFSA 가드레일 BLOCK 상태 주문은 실행할 수 없습니다.")

        if self.repo.get_portfolio_settings().emergency_stop:
            raise ProposalError(423, "비상 종료(Emergency Kill Switch) 발동 중에는 주문을 실행할 수 없습니다.")

        try:
            result = self.broker.place_order(proposal)
        except Exception as exc:
            proposal.status = ProposalStatus.FAILED
            proposal.execution_message = str(exc)
            self.repo.save_proposal(proposal)
            self.repo.append_audit_log(
                AuditLogEntry(
                    event_type="ORDER_EXECUTION_FAILED",
                    proposal_id=proposal.proposal_id,
                    symbol=proposal.symbol,
                    summary=f"{proposal.symbol} 주문 실행 실패: {exc}",
                )
            )
            raise ProposalError(502, str(exc)) from exc

        proposal.status = ProposalStatus.EXECUTED
        proposal.broker_order_id = str(result.get("broker_order_id", ""))
        proposal.execution_mode = str(result.get("execution_mode", "DRY_RUN_SIMULATED"))
        proposal.execution_message = str(result.get("message", ""))
        proposal.executed_at = utc_now()
        self.repo.save_proposal(proposal)

        self.repo.append_audit_log(
            AuditLogEntry(
                event_type="ORDER_EXECUTED",
                proposal_id=proposal.proposal_id,
                symbol=proposal.symbol,
                summary=proposal.execution_message or f"{proposal.symbol} 주문 실행 완료",
                details={
                    "broker_order_id": proposal.broker_order_id,
                    "execution_mode": proposal.execution_mode,
                    "fingerprint": current_fp,
                },
            )
        )
        return proposal

    def update_settings(self, new_settings: PortfolioSettings) -> PortfolioSettings:
        """Persist updated TFSA guardrails and refresh recommendation scores."""
        saved = self.repo.save_portfolio_settings(new_settings)
        self.refresh_market_and_recommendations()
        return saved

    def status_summary(self) -> dict[str, Any]:
        """Return aggregated dashboard metadata."""
        ps = self.repo.get_portfolio_settings()
        proposals = self.repo.list_proposals()
        return {
            "dry_run": ps.dry_run,
            "live_trading_enabled": ps.live_trading_enabled,
            "emergency_stop": ps.emergency_stop,
            "emergency_stop_reason": ps.emergency_stop_reason,
            "pending_approvals": sum(1 for p in proposals if p.status == ProposalStatus.PENDING_APPROVAL),
            "approved_ready": sum(1 for p in proposals if p.status == ProposalStatus.APPROVED),
            "executed_count": sum(1 for p in proposals if p.status == ProposalStatus.EXECUTED),
        }
