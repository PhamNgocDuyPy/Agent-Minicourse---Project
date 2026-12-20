"""Pydantic schemas for intent classification, tool contracts, and retry logic."""

import inspect
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

IntentType = Literal[
    "order_status",
    "inventory_check",
    "policy_inquiry",
    "return_refund",
    "create_ticket",
    "out_of_scope",
]


class IntentClassification(BaseModel):
    """Structured classification of a KeyCraft customer support message."""

    intent: IntentType = Field(
        description=(
            "Nhóm ý định của khách hàng: 'order_status' (tra đơn hàng), "
            "'inventory_check' (kiểm tra tồn kho/giá/review), 'policy_inquiry' (hỏi chính sách), "
            "'return_refund' (đổi trả/hoàn tiền), 'create_ticket' (khiếu nại/tạo ticket), "
            "hoặc 'out_of_scope' (ngoài phạm vi KeyCraft)."
        )
    )
    order_id: str | None = Field(
        default=None,
        description=(
            "Mã đơn hàng KeyCraft theo định dạng KC + 4 chữ số, ví dụ: KC1024. "
            "Trả về null nếu khách hàng không cung cấp mã đơn."
        ),
    )
    phone: str | None = Field(
        default=None,
        description=(
            "Số điện thoại khách hàng cung cấp trong tin nhắn, ví dụ: 0901234567. "
            "Trả về null nếu khách hàng không cung cấp số điện thoại."
        ),
    )


class OrderStatusInput(BaseModel):
    """Input schema for looking up a KeyCraft order."""

    order_id: str = Field(
        description="Mã đơn hàng KeyCraft dạng KC + 4 chữ số, ví dụ: KC1024."
    )


class InventoryCheckInput(BaseModel):
    """Input schema for searching KeyCraft product inventory."""

    keyword: str = Field(
        description="Tên sản phẩm hoặc mã SKU cần kiểm tra, ví dụ: KeyCraft Pro 75 hoặc KC-KB-PRO75."
    )


class ProductReviewsInput(BaseModel):
    """Input schema for reading customer reviews of a KeyCraft SKU."""

    sku: str = Field(
        description="Mã SKU sản phẩm cần đọc đánh giá, ví dụ: KC-KB-PRO75."
    )


class CreateTicketInput(BaseModel):
    """Input schema for creating a KeyCraft customer support ticket."""

    customer_phone: str = Field(
        description="Số điện thoại khách hàng (10-11 chữ số bắt đầu bằng 0, ví dụ: 0901234567)."
    )
    issue_summary: str = Field(
        description="Tóm tắt ngắn gọn vấn đề cần hỗ trợ hoặc khiếu nại."
    )
    order_id: str | None = Field(
        default=None,
        description="Mã đơn hàng KeyCraft liên quan nếu có, dạng KC + 4 chữ số, ví dụ: KC1024.",
    )
    priority: Literal["low", "normal", "high"] = Field(
        default="normal",
        description="Mức độ ưu tiên xử lý: low, normal, hoặc high.",
    )
    idempotency_key: str | None = Field(
        default=None,
        description="Khóa chống tạo trùng ticket khi retry.",
    )


CLASSIFY_SYSTEM_PROMPT = (
    "Bạn là bộ phân loại ý định cho cửa hàng bàn phím cơ KeyCraft.\n"
    "Hãy phân loại tin nhắn khách hàng và trích xuất thông tin ra JSON hợp lệ.\n"
    "Các giá trị intent hợp lệ gồm đúng 6 nhãn:\n"
    "- order_status: Tra cứu trạng thái đơn hàng\n"
    "- inventory_check: Kiểm tra tồn kho, giá hoặc đánh giá sản phẩm\n"
    "- policy_inquiry: Hỏi chính sách bảo hành, đổi trả, giao hàng, thanh toán, FAQ, khuyến mãi\n"
    "- return_refund: Yêu cầu đổi trả hoặc hoàn tiền\n"
    "- create_ticket: Khiếu nại hoặc yêu cầu tạo ticket hỗ trợ\n"
    "- out_of_scope: Câu hỏi ngoài phạm vi hỗ trợ của KeyCraft\n"
    "Chỉ trả về duy nhất một JSON object khớp schema: "
    '{"intent": ..., "order_id": ..., "phone": ...}.'
)


def _strip_code_fence(text: str) -> str:
    """Strip optional outer markdown code fences (e.g. ```json ... ```)."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError into a concise message for retry feedback."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "json"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)


def _invoke_llm(
    call_llm: Callable[..., Any],
    messages: list[dict[str, Any]],
    json_schema: dict[str, Any],
) -> str:
    """Invoke call_llm passing json_schema if supported, and normalize output to str."""
    sig = inspect.signature(call_llm)
    accepts_schema = "json_schema" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_schema:
        reply = call_llm(messages, json_schema=json_schema)
    else:
        reply = call_llm(messages)

    if isinstance(reply, dict):
        return reply.get("content") or ""
    if isinstance(reply, str):
        return reply
    return str(reply)


def classify_intent(
    user_message: str,
    call_llm: Callable[..., Any],
    max_retries: int = 2,
) -> IntentClassification:
    """Classify a customer message into IntentClassification with Pydantic retry logic."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    schema = IntentClassification.model_json_schema()

    for attempt in range(max_retries + 1):
        raw_text = _invoke_llm(call_llm, messages, schema)
        cleaned = _strip_code_fence(raw_text)
        try:
            return IntentClassification.model_validate_json(cleaned)
        except ValidationError as exc:
            error_summary = _format_validation_error(exc)
            if attempt >= max_retries:
                raise ValueError(
                    f"Intent classification failed after {max_retries} retries: {error_summary}"
                ) from exc
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Validation error: {error_summary}. "
                        "Return ONLY valid JSON matching the schema."
                    ),
                }
            )

    raise ValueError("Intent classification failed unexpectedly.")
