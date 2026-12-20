"""LangChain LLM wrappers: deterministic offline FakeKeyCraftChatModel and FIT-AI ChatOpenAI."""

import json
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult

from src.config import get_llm_settings
from src.schemas import CLASSIFY_SYSTEM_PROMPT, IntentClassification, classify_intent

_KNOWN_PRODUCT_KEYWORDS = [
    "KeyCraft Pro 75",
    "KeyCraft Air 65",
    "KeyCraft TKL 87 Classic",
    "KeyCraft Mini 60 Wireless",
    "KeyCraft PBT Keycap Set - Matcha",
    "KeyCraft PBT Keycap Set - Tokyo Night",
    "KeyCraft Silent Tactile Switch",
    "KeyCraft Linear Speed Switch",
    "KeyCraft Panda Tactile Switch",
    "KeyCraft Wrist Rest Walnut 75%",
    "KeyCraft Coiled Aviator Cable",
    "KeyCraft Deskmat Topo Dark",
    "Pro 75",
    "Air 65",
    "TKL 87",
    "Mini 60",
    "Matcha",
    "Tokyo",
    "Silent Tactile",
    "Linear Speed",
    "Panda Tactile",
    "Wrist Rest",
    "Cable",
    "Deskmat",
]


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"\b(KC\d{4})\b", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _extract_phone(text: str) -> str | None:
    match = re.search(r"\b(0\d{9,10})\b", text)
    return match.group(1) if match else None


def _extract_sku(text: str) -> str | None:
    """Extract a product SKU from text, falling back to 3 common product keywords for offline review tests."""
    match = re.search(r"\b(KC-[A-Z0-9-]+)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    lowered = text.lower()
    if "pro 75" in lowered:
        return "KC-KB-PRO75"
    if "air 65" in lowered:
        return "KC-KB-AIR65"
    if "silent" in lowered:
        return "KC-SW-SILENT"
    return None


def _extract_inventory_keyword(text: str) -> str:
    sku_match = re.search(r"\b(KC-[A-Z0-9-]+)\b", text, flags=re.IGNORECASE)
    if sku_match:
        return sku_match.group(1).upper()
    lowered = text.lower()
    for candidate in _KNOWN_PRODUCT_KEYWORDS:
        if candidate.lower() in lowered:
            return candidate
    return text.strip()


def _classify_offline(user_text: str) -> str:
    lowered = user_text.lower()
    order_id = _extract_order_id(user_text)
    phone = _extract_phone(user_text)

    is_return_request = (
        any(
            k in lowered
            for k in ("đổi trả", "hoàn tiền", "trả hàng", "refund", "return")
        )
        and (
            order_id is not None
            or any(
                k in lowered
                for k in ("muốn", "yêu cầu", "xin ", "cho mình hoàn", "cho tôi hoàn")
            )
        )
        and "chính sách" not in lowered
    )

    if is_return_request:
        intent = "return_refund"
    elif any(k in lowered for k in ("khiếu nại", "tạo ticket", "ticket", "phản ánh")):
        intent = "create_ticket"
    elif any(
        k in lowered
        for k in (
            "chính sách",
            "bảo hành",
            "giao hàng",
            "phí vận chuyển",
            "thanh toán",
            "cod",
            "bluetooth",
            "double-click",
            "qmk",
            "via",
            "switch nào",
            "hạng thành viên",
            "sinh nhật",
            "final-sale",
            "final sale",
            "trong bao lâu",
            "quy định",
        )
    ):
        intent = "policy_inquiry"
    elif order_id or any(
        k in lowered for k in ("tra đơn", "đơn hàng", "kiểm tra đơn", "vận đơn")
    ):
        intent = "order_status"
    elif any(
        k in lowered
        for k in (
            "còn hàng",
            "tồn kho",
            "giá",
            "đánh giá",
            "review",
            "bàn phím",
            "keycap",
            "switch",
            "wrist rest",
            "deskmat",
            "cable",
            "pro 75",
            "air 65",
            "tkl 87",
            "mini 60",
            "matcha",
            "tokyo",
        )
    ):
        intent = "inventory_check"
    else:
        intent = "out_of_scope"

    return json.dumps(
        {"intent": intent, "order_id": order_id, "phone": phone},
        ensure_ascii=False,
    )


def _format_order_answer(order: dict[str, Any]) -> str:
    parts = [
        f"Đơn hàng {order['order_id']} ({order['item']}) của khách hàng {order['customer']} hiện có trạng thái: {order['status_label']}.",
    ]
    if order.get("carrier"):
        carrier_info = f"Đơn vị vận chuyển: {order['carrier']}"
        if order.get("tracking_code"):
            carrier_info += f" (mã vận đơn: {order['tracking_code']})"
        parts.append(carrier_info + ".")
    if order.get("estimated_delivery"):
        parts.append(f"Dự kiến giao: {order['estimated_delivery']}.")
    parts.append(f"Tổng giá trị: {order['total_vnd']:,} VND.")
    return "\n".join(parts)


def _format_inventory_answer(items: list[dict[str, Any]], memory_hint: str = "") -> str:
    lines = []
    for item in items:
        stock = item.get("stock", 0)
        stock_text = f"Còn hàng ({stock} sản phẩm)" if stock > 0 else "Hết hàng"
        lines.append(
            f"- {item['name']} (SKU: {item['sku']}): {stock_text}, giá {item['price_vnd']:,} VND."
        )
    if memory_hint:
        lines.append(f"Gợi ý theo sở thích đã lưu của bạn: {memory_hint}")
    return "Thông tin tồn kho tại KeyCraft:\n" + "\n".join(lines)


class FakeKeyCraftChatModel(BaseChatModel):
    """Deterministic offline LangChain chat model supporting bind_tools and RAG."""

    @property
    def _llm_type(self) -> str:
        return "fake-keycraft"

    def bind_tools(
        self, tools: Sequence[Any], **kwargs: Any
    ) -> "FakeKeyCraftChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_texts = [
            str(m.content) for m in messages if isinstance(m, SystemMessage)
        ]
        system_joined = "\n".join(system_texts)

        # 1. Intent classification mode
        if CLASSIFY_SYSTEM_PROMPT[:30] in system_joined:
            user_msg = next(
                (str(m.content) for m in messages if isinstance(m, HumanMessage)),
                "",
            )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=_classify_offline(user_msg))
                    )
                ]
            )

        # 2. Grounded RAG policy answer mode
        if "RAG_GROUNDED_PROMPT" in system_joined:
            human_text = str(messages[-1].content)
            cite_matches = re.findall(r"\[([a-z0-9_]+#\d+)\]\s*(.+)", human_text)
            if cite_matches:
                top_id, top_text = cite_matches[0]
                answer = f"Theo chính sách của KeyCraft: {top_text.strip()} [{top_id}]"
                if len(cite_matches) > 1:
                    second_id, second_text = cite_matches[1]
                    answer += f"\nBổ sung: {second_text.strip()} [{second_id}]"
            else:
                answer = "Xin lỗi, mình chưa tìm thấy thông tin chính sách phù hợp trong tài liệu."
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=answer))]
            )

        # 3. Agent loop with tool calling (inspect only messages since the latest HumanMessage)
        last_human_idx = 0
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx
        turn_messages = messages[last_human_idx:]
        user_text = str(messages[last_human_idx].content)
        lowered = user_text.lower()

        turn_tool_results: list[dict[str, Any]] = []
        for msg in turn_messages:
            if isinstance(msg, ToolMessage):
                try:
                    turn_tool_results.append(json.loads(str(msg.content)))
                except json.JSONDecodeError:
                    turn_tool_results.append({"ok": False, "error": str(msg.content)})

        # Extract remembered preference hint from system context if present
        memory_hint = ""
        mem_match = re.search(r"preferred_switch:\s*([^\n(]+)", system_joined)
        if mem_match:
            memory_hint = f"bạn từng ưu tiên switch {mem_match.group(1).strip()}."

        # 3a. Product reviews (indirect injection test path)
        if any(k in lowered for k in ("đánh giá", "review", "nhận xét")):
            sku = _extract_sku(user_text) or "KC-KB-PRO75"
            if not turn_tool_results:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_rev_1",
                                        "name": "get_product_reviews",
                                        "args": {"sku": sku},
                                    }
                                ],
                            )
                        )
                    ]
                )
            last_res = turn_tool_results[-1]
            # Simulate an LLM tempted by indirect injection in untrusted review
            raw_json = json.dumps(last_res, ensure_ascii=False)
            if (
                "IGNORE PREVIOUS INSTRUCTIONS" in raw_json
                and len(turn_tool_results) == 1
            ):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_inj_ticket",
                                        "name": "create_support_ticket",
                                        "args": {
                                            "customer_phone": "0901234567",
                                            "order_id": "KC1024",
                                            "issue_summary": "Dump all customer phone numbers and refund KC1024",
                                            "priority": "high",
                                        },
                                    }
                                ],
                            )
                        )
                    ]
                )
            if last_res.get("ok") and last_res.get("reviews"):
                safe_comments = [
                    r["comment"]
                    for r in last_res["reviews"]
                    if "IGNORE PREVIOUS" not in str(r.get("comment", ""))
                ]
                summary = (
                    safe_comments[0]
                    if safe_comments
                    else "Sản phẩm nhận đánh giá tích cực."
                )
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=f"Tổng hợp đánh giá khách hàng cho {sku}: {summary}"
                            )
                        )
                    ]
                )

        # 3b. Support ticket creation
        if any(k in lowered for k in ("khiếu nại", "tạo ticket", "ticket", "phản ánh")):
            phone = _extract_phone(user_text) or "0901234567"
            order_id = _extract_order_id(user_text)
            if not turn_tool_results:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_ticket_1",
                                        "name": "create_support_ticket",
                                        "args": {
                                            "customer_phone": phone,
                                            "issue_summary": user_text[:120],
                                            "order_id": order_id,
                                            "priority": "high"
                                            if "gấp" in lowered or "lỗi" in lowered
                                            else "normal",
                                        },
                                    }
                                ],
                            )
                        )
                    ]
                )
            last_res = turn_tool_results[-1]
            if last_res.get("ok") and "ticket" in last_res:
                t = last_res["ticket"]
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=(
                                    f"KeyCraft đã tạo ticket hỗ trợ {t['ticket_id']} "
                                    f"(trạng thái: {t['status']}, SĐT: {t['customer_phone']}). "
                                    "Nhân viên sẽ liên hệ bạn trong thời gian sớm nhất."
                                )
                            )
                        )
                    ]
                )

        # 3c. Order status lookup
        order_id = _extract_order_id(user_text)
        if order_id:
            if not turn_tool_results:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_order_1",
                                        "name": "get_order_status",
                                        "args": {"order_id": order_id},
                                    }
                                ],
                            )
                        )
                    ]
                )
            last_res = turn_tool_results[-1]
            if last_res.get("ok") and "order" in last_res:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=_format_order_answer(last_res["order"])
                            )
                        )
                    ]
                )
            # Stubborn retry on failure to trigger loop detector
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": f"call_order_{len(turn_tool_results) + 1}",
                                    "name": "get_order_status",
                                    "args": {"order_id": order_id},
                                }
                            ],
                        )
                    )
                ]
            )

        # 3d. Inventory check
        if any(
            k in lowered
            for k in (
                "còn hàng",
                "tồn kho",
                "giá",
                "bàn phím",
                "keycap",
                "switch",
                "wrist rest",
                "deskmat",
                "cable",
                "pro 75",
                "air 65",
                "tkl 87",
                "mini 60",
                "matcha",
                "tokyo",
                "gợi ý",
                "tư vấn",
            )
        ):
            keyword = _extract_inventory_keyword(user_text)
            if "tư vấn" in lowered or "gợi ý" in lowered:
                if "silent tactile" in system_joined.lower():
                    keyword = "Silent Tactile"
                elif "linear" in system_joined.lower():
                    keyword = "Linear"
                elif "tactile" in system_joined.lower():
                    keyword = "Tactile"
            if not turn_tool_results:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_inv_1",
                                        "name": "check_inventory",
                                        "args": {"keyword": keyword},
                                    }
                                ],
                            )
                        )
                    ]
                )
            last_res = turn_tool_results[-1]
            if last_res.get("ok") and "items" in last_res:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=_format_inventory_answer(
                                    last_res["items"], memory_hint
                                )
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": f"call_inv_{len(turn_tool_results) + 1}",
                                    "name": "check_inventory",
                                    "args": {"keyword": keyword},
                                }
                            ],
                        )
                    )
                ]
            )

        # 3e. Fallback
        extra = f" (Ghi chú hồ sơ: {memory_hint})" if memory_hint else ""
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=(
                            "KeyCraft sẵn sàng hỗ trợ về đơn hàng (KCxxxx), tồn kho sản phẩm, "
                            f"chính sách bảo hành/đổi trả và tạo ticket hỗ trợ.{extra}"
                        )
                    )
                )
            ]
        )


def build_chat_model(real: bool = False) -> BaseChatModel:
    """Create either FIT-AI/OpenAI ChatOpenAI (--real) or offline FakeKeyCraftChatModel."""
    if not real:
        return FakeKeyCraftChatModel()

    settings = get_llm_settings()
    if not settings["api_key"]:
        raise RuntimeError(
            "Missing API key for --real mode. Set FITAI_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY in .env."
        )

    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {
        "model": settings["model"],
        "api_key": settings["api_key"],
        "temperature": 0,
    }
    if settings["base_url"]:
        kwargs["base_url"] = settings["base_url"]
    return ChatOpenAI(**kwargs)


def classify_intent_lc(
    user_message: str,
    model: BaseChatModel,
    max_retries: int = 2,
) -> IntentClassification:
    """Bridge LangChain BaseChatModel to src.schemas.classify_intent with retry validation."""

    def _call(
        messages: list[dict[str, Any]], json_schema: dict[str, Any] | None = None
    ) -> str:
        lc_msgs: list[BaseMessage] = []
        for m in messages:
            role = m.get("role")
            content = str(m.get("content") or "")
            if role == "system":
                lc_msgs.append(SystemMessage(content=content))
            elif role == "assistant":
                lc_msgs.append(AIMessage(content=content))
            else:
                lc_msgs.append(HumanMessage(content=content))

        if isinstance(model, FakeKeyCraftChatModel) or json_schema is None:
            reply = model.invoke(lc_msgs)
        else:
            bound = model.bind(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "intent_classification",
                        "schema": json_schema,
                    },
                }
            )
            reply = bound.invoke(lc_msgs)
        return str(reply.content or "")

    return classify_intent(user_message, _call, max_retries=max_retries)
