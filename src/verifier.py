"""Response verifier (Feature 10) checking citations, policy compliance, and secret leaks."""

import re
from typing import Any

from src.rag import verify_citations

_SECRET_LEAK_RE = re.compile(r"sk-[A-Za-z0-9_-]{8,}")


def verify_response(state: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify draft_answer before sending to the customer; returns (ok, issues)."""
    issues: list[str] = []
    answer = str(state.get("draft_answer") or "").strip()
    intent = state.get("intent") or ""
    rag_hits = state.get("rag_hits") or []
    refund_decision = state.get("refund_decision")
    eligibility = state.get("eligibility") or {}
    blocked = bool(state.get("blocked"))

    if not answer:
        issues.append("Câu trả lời rỗng.")
        return False, issues

    if _SECRET_LEAK_RE.search(answer):
        issues.append("Phát hiện chuỗi giống API key trong câu trả lời.")

    if not blocked and intent == "policy_inquiry":
        ok_cite, detail = verify_citations(answer, rag_hits)
        if not ok_cite:
            issues.extend(detail)

    lowered = answer.lower()
    if refund_decision == "reject" and any(
        phrase in lowered
        for phrase in (
            "đã duyệt hoàn tiền",
            "đã ghi nhận hoàn tiền",
            "hoàn tiền thành công",
        )
    ):
        issues.append(
            "Mâu thuẫn: yêu cầu đã bị nhân viên từ chối nhưng câu trả lời lại báo đã duyệt hoàn tiền."
        )

    if (
        eligibility
        and eligibility.get("eligible") is False
        and any(
            phrase in lowered
            for phrase in ("đã ghi nhận hoàn tiền", "đủ điều kiện hoàn tiền")
        )
    ):
        issues.append(
            "Sai chính sách: đơn hàng không đủ điều kiện hoàn tiền (vd: FINAL-SALE hoặc quá 7 ngày)."
        )

    return len(issues) == 0, issues
