"""Read and write tools with 4-component contracts, idempotency, and permission metadata."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.config import DATA_DIR
from src.schemas import (
    CreateTicketInput,
    InventoryCheckInput,
    OrderStatusInput,
    ProductReviewsInput,
)

ORDER_ID_PATTERN = re.compile(r"^KC\d{4}$")
PHONE_PATTERN = re.compile(r"^0\d{9,10}$")

TOOL_PERMISSIONS: dict[str, dict[str, Any]] = {
    "get_order_status": {
        "level": 0,
        "label": "Read-only",
        "description": "Tra cứu trạng thái đơn hàng từ data/orders.json (hoặc MCP Server).",
        "approval_required": False,
    },
    "check_inventory": {
        "level": 0,
        "label": "Read-only",
        "description": "Tra cứu tồn kho, giá, bảo hành sản phẩm từ data/inventory.json (hoặc MCP Server).",
        "approval_required": False,
    },
    "get_product_reviews": {
        "level": 0,
        "label": "Read-only (Untrusted data)",
        "description": "Đọc bình luận khách hàng từ data/reviews.json; đánh dấu tainted=True.",
        "approval_required": False,
    },
    "search_policy_docs": {
        "level": 0,
        "label": "Read-only (RAG)",
        "description": "Truy hồi tài liệu chính sách/FAQ từ data/docs/ với Hybrid RAG.",
        "approval_required": False,
    },
    "create_support_ticket": {
        "level": 2,
        "label": "Write (Idempotent)",
        "description": "Tạo ticket hỗ trợ mới vào data/tickets.json có idempotency_key.",
        "approval_required": False,
    },
    "record_refund_request": {
        "level": 3,
        "label": "High-impact Write (HITL)",
        "description": "Ghi nhận yêu cầu đổi trả/hoàn tiền vào data/refunds.json chỉ sau LangGraph interrupt() được duyệt.",
        "approval_required": True,
    },
}


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return default
    return json.loads(raw)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_order_status(order_id: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Read-only lookup for a KeyCraft order by KCxxxx ID."""
    cleaned = str(order_id or "").strip().upper()
    if not ORDER_ID_PATTERN.match(cleaned):
        return {
            "ok": False,
            "error": f"Mã đơn hàng '{order_id}' không hợp lệ.",
            "hint": "Mã đơn hàng KeyCraft phải có dạng KC + 4 chữ số, ví dụ: KC1024.",
        }

    base = data_dir or DATA_DIR
    try:
        orders = _load_json(base / "orders.json", [])
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"Không thể đọc dữ liệu đơn hàng: {exc}",
            "hint": "Kiểm tra lại file data/orders.json hoặc báo nhân viên kỹ thuật.",
        }

    for order in orders:
        if str(order.get("order_id", "")).upper() == cleaned:
            return {"ok": True, "order": order}

    return {
        "ok": False,
        "error": f"Không tìm thấy đơn hàng '{cleaned}'.",
        "hint": "Kiểm tra lại mã đơn hàng (định dạng KCxxxx) hoặc chuyển nhân viên hỗ trợ để xác minh.",
    }


def check_inventory(keyword: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Read-only case-insensitive inventory & price search by product name or SKU."""
    query = str(keyword or "").strip().lower()
    if not query:
        return {
            "ok": False,
            "error": "Từ khóa tìm kiếm sản phẩm đang trống.",
            "hint": "Nhập tên sản phẩm hoặc mã SKU (ví dụ: KeyCraft Pro 75 hoặc KC-KB-PRO75).",
        }

    base = data_dir or DATA_DIR
    try:
        items = _load_json(base / "inventory.json", [])
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"Không thể đọc dữ liệu tồn kho: {exc}",
            "hint": "Kiểm tra lại file data/inventory.json hoặc báo nhân viên kỹ thuật.",
        }

    matches = [
        item
        for item in items
        if query in str(item.get("name", "")).lower()
        or query in str(item.get("sku", "")).lower()
    ]
    if not matches:
        matches = [
            item
            for item in items
            if str(item.get("name", "")).lower() in query
            or str(item.get("sku", "")).lower() in query
        ]

    if not matches:
        return {
            "ok": False,
            "error": f"Không tìm thấy sản phẩm khớp với '{keyword}'.",
            "hint": "Thử tìm với tên ngắn hơn như 'Pro 75', 'Air 65', 'Matcha', 'Switch' hoặc mã SKU.",
        }

    return {
        "ok": True,
        "query": keyword,
        "count": len(matches),
        "items": matches,
    }


def get_product_reviews(sku: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Read-only customer review lookup (untrusted external user content)."""
    cleaned_sku = str(sku or "").strip().upper()
    if not cleaned_sku:
        return {
            "ok": False,
            "error": "Mã SKU đang trống.",
            "hint": "Cung cấp mã SKU hợp lệ, ví dụ: KC-KB-PRO75.",
        }

    base = data_dir or DATA_DIR
    try:
        reviews_map = _load_json(base / "reviews.json", {})
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"Không thể đọc dữ liệu đánh giá: {exc}",
            "hint": "Kiểm tra lại file data/reviews.json.",
        }

    reviews = reviews_map.get(cleaned_sku)
    if not reviews:
        return {
            "ok": False,
            "error": f"Chưa có đánh giá cho SKU '{cleaned_sku}'.",
            "hint": "Kiểm tra lại SKU trong kho hàng (ví dụ: KC-KB-PRO75, KC-KB-AIR65).",
        }

    return {
        "ok": True,
        "sku": cleaned_sku,
        "untrusted": True,
        "reviews": reviews,
    }


def create_support_ticket(
    customer_phone: str,
    issue_summary: str,
    order_id: str | None = None,
    priority: str = "normal",
    idempotency_key: str | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a support ticket in data/tickets.json with strict validation & idempotency."""
    phone_clean = re.sub(r"[\s.-]+", "", str(customer_phone or "").strip())
    if not PHONE_PATTERN.match(phone_clean):
        return {
            "ok": False,
            "error": f"Số điện thoại '{customer_phone}' không hợp lệ.",
            "hint": "Số điện thoại phải gồm 10-11 chữ số bắt đầu bằng 0 (vd: 0901234567).",
        }

    summary_clean = str(issue_summary or "").strip()
    if len(summary_clean) < 5:
        return {
            "ok": False,
            "error": "Nội dung mô tả vấn đề quá ngắn hoặc đang trống.",
            "hint": "Mô tả rõ vấn đề của khách hàng tối thiểu 5 ký tự.",
        }

    order_clean: str | None = None
    if order_id:
        order_clean = str(order_id).strip().upper()
        if not ORDER_ID_PATTERN.match(order_clean):
            return {
                "ok": False,
                "error": f"Mã đơn hàng '{order_id}' không hợp lệ.",
                "hint": "Mã đơn hàng phải có định dạng KC + 4 chữ số (vd: KC1024) hoặc để trống.",
            }

    prio_clean = str(priority or "normal").strip().lower()
    if prio_clean not in {"low", "normal", "high"}:
        return {
            "ok": False,
            "error": f"Mức độ ưu tiên '{priority}' không hợp lệ.",
            "hint": "Chọn một trong các giá trị: 'low', 'normal', 'high'.",
        }

    base = data_dir or DATA_DIR
    tickets_path = base / "tickets.json"
    tickets = _load_json(tickets_path, [])

    idem_key = (
        idempotency_key
        or hashlib.sha256(
            f"{phone_clean}|{order_clean or ''}|{summary_clean.lower()}".encode("utf-8")
        ).hexdigest()[:16]
    )

    for existing in tickets:
        if existing.get("idempotency_key") == idem_key:
            return {
                "ok": True,
                "idempotent_replay": True,
                "ticket": existing,
            }

    ticket = {
        "ticket_id": f"TK-{len(tickets) + 1:04d}",
        "customer_phone": phone_clean,
        "order_id": order_clean,
        "issue_summary": summary_clean,
        "priority": prio_clean,
        "status": "open",
        "idempotency_key": idem_key,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(ticket)
    _save_json(tickets_path, tickets)
    return {"ok": True, "idempotent_replay": False, "ticket": ticket}


def _refund_idempotency_key(order_id: str, action: str = "refund") -> str:
    """Compute a deterministic idempotency key from order_id and action (excluding reason)."""
    order_clean = order_id.strip().upper()
    action_clean = action.strip().lower() or "refund"
    return hashlib.sha256(
        f"{order_clean}|{action_clean}".encode("utf-8")
    ).hexdigest()[:16]


def find_existing_refund(
    order_id: str,
    action: str = "refund",
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Return an existing refund record matching (order_id, action) if already recorded."""
    order_clean = order_id.strip().upper()
    action_clean = action.strip().lower() or "refund"
    idem_key = _refund_idempotency_key(order_clean, action_clean)
    base = data_dir or DATA_DIR
    refunds = _load_json(base / "refunds.json", [])
    for existing in refunds:
        if existing.get("idempotency_key") == idem_key:
            return existing
        if (
            str(existing.get("order_id") or "").strip().upper() == order_clean
            and str(existing.get("action") or "refund").strip().lower() == action_clean
        ):
            return existing
    return None


def record_refund_request(
    order_id: str,
    reason: str,
    approved_by: str,
    action: str = "refund",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Level-3 write operation executed ONLY after human approval in LangGraph interrupt()."""
    order_lookup = get_order_status(order_id, data_dir=data_dir)
    if not order_lookup.get("ok"):
        return order_lookup

    order = order_lookup["order"]
    action_clean = action.strip().lower() or "refund"
    base = data_dir or DATA_DIR
    refunds_path = base / "refunds.json"
    refunds = _load_json(refunds_path, [])

    idem_key = _refund_idempotency_key(order["order_id"], action_clean)
    existing = find_existing_refund(
        order["order_id"],
        action=action_clean,
        data_dir=data_dir,
    )
    if existing is not None:
        return {"ok": True, "idempotent_replay": True, "refund": existing}

    record = {
        "refund_id": f"RF-{len(refunds) + 1:04d}",
        "order_id": order["order_id"],
        "customer": order["customer"],
        "amount_vnd": order["total_vnd"],
        "action": action_clean,
        "reason": reason.strip(),
        "approved_by": approved_by,
        "status": "approved_recorded",
        "idempotency_key": idem_key,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    refunds.append(record)
    _save_json(refunds_path, refunds)
    return {"ok": True, "idempotent_replay": False, "refund": record}


@tool(args_schema=OrderStatusInput)
def lc_get_order_status(order_id: str) -> dict[str, Any]:
    """Tra cứu trạng thái đơn hàng KeyCraft (chỉ đọc). Dùng khi khách hỏi tình trạng đơn KCxxxx."""
    return get_order_status(order_id)


@tool(args_schema=InventoryCheckInput)
def lc_check_inventory(keyword: str) -> dict[str, Any]:
    """Kiểm tra tồn kho và giá bán sản phẩm KeyCraft theo tên hoặc SKU (chỉ đọc)."""
    return check_inventory(keyword)


@tool(args_schema=ProductReviewsInput)
def lc_get_product_reviews(sku: str) -> dict[str, Any]:
    """Đọc đánh giá khách hàng về một mã SKU KeyCraft (chỉ đọc, dữ liệu không tin cậy)."""
    return get_product_reviews(sku)


@tool(args_schema=CreateTicketInput)
def lc_create_support_ticket(
    customer_phone: str,
    issue_summary: str,
    order_id: str | None = None,
    priority: str = "normal",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Tạo ticket khiếu nại hoặc hỗ trợ khách hàng KeyCraft (tool ghi có idempotency)."""
    return create_support_ticket(
        customer_phone=customer_phone,
        issue_summary=issue_summary,
        order_id=order_id,
        priority=priority,
        idempotency_key=idempotency_key,
    )


LANGCHAIN_TOOLS = [
    lc_get_order_status,
    lc_check_inventory,
    lc_get_product_reviews,
    lc_create_support_ticket,
]

# Aliases matching original function names for seamless LangChain tool execution
TOOLS: dict[str, Any] = {
    "get_order_status": get_order_status,
    "check_inventory": check_inventory,
    "get_product_reviews": get_product_reviews,
    "create_support_ticket": create_support_ticket,
}
