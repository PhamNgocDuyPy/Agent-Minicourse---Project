"""Deterministic return/refund eligibility checker for KeyCraft orders."""

from datetime import date
from typing import Any


def check_return_eligibility(
    order: dict[str, Any],
    reference_date: str | None = None,
    max_days: int = 7,
) -> dict[str, Any]:
    """Check whether a KeyCraft order satisfies the 7-day return & refund policy."""
    reasons: list[str] = []

    if not order:
        return {
            "eligible": False,
            "reasons": ["Không có thông tin đơn hàng để kiểm tra."],
            "policy_ref": "return_refund_policy#0",
        }

    status = str(order.get("status") or "").lower()
    if status != "delivered":
        reasons.append(
            f"Đơn hàng hiện ở trạng thái '{order.get('status_label', status)}', chưa giao thành công nên chưa áp dụng quy trình đổi trả sau nhận hàng."
        )

    if order.get("final_sale") is True:
        reasons.append(
            "Sản phẩm thuộc danh mục xả kho FINAL-SALE nên không áp dụng đổi trả/hoàn tiền."
        )

    delivered_at = order.get("delivered_at")
    if status == "delivered":
        if not delivered_at:
            reasons.append("Thiếu ngày giao hàng thực tế để đối chiếu thời hạn 7 ngày.")
        else:
            ref = date.fromisoformat(reference_date) if reference_date else date.today()
            deliv = date.fromisoformat(str(delivered_at))
            days_elapsed = (ref - deliv).days
            if days_elapsed > max_days:
                reasons.append(
                    f"Đơn hàng đã giao được {days_elapsed} ngày (từ {delivered_at} đến {ref.isoformat()}), vượt quá thời hạn {max_days} ngày."
                )

    eligible = len(reasons) == 0
    policy_ref = "return_refund_policy#4" if order.get("final_sale") else "return_refund_policy#0"
    return {
        "eligible": eligible,
        "reasons": reasons,
        "policy_ref": policy_ref,
    }
