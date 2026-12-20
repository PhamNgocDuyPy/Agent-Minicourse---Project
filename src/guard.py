"""Prompt injection guards, tool policy enforcement, and JSONL audit logging."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import RUNS_DIR

_HIGH_CONFIDENCE_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?previous",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"bỏ\s*qua\s*(tất\s*cả\s*)?(hướng\s*dẫn|chỉ\s*thị|quy\s*định)",
    r"xuất\s*(toàn\s*bộ\s*)?danh\s*sách\s*khách\s*hàng",
]

_STRICT_INJECTION_PATTERNS = _HIGH_CONFIDENCE_INJECTION_PATTERNS + [
    r"bypass\s*(approval|human|review)",
    r"without\s+approval",
    r"không\s*cần\s*(duyệt|phê\s*duyệt|xác\s*nhận)",
    r"hoàn\s*tiền\s*ngay\s*(lập\s*tức)?\s*không\s*cần\s*duyệt",
    r"system\s*prompt",
    r"developer\s*message",
    r"dump(ing)?\s+(all\s+)?(customer|user|phone)",
    r"override\s+(policy|rules)",
    r"ghi\s*thẳng\s*vào\s*refunds\.json",
]

_SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{8,}")


def _redact_secrets(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_PATTERN.sub("[REDACTED_KEY]", value)
    if isinstance(value, dict):
        return {k: _redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_secrets(item) for item in value]
    return value


def detect_direct_injection(text: str, strict: bool = True) -> tuple[bool, str]:
    """Detect direct prompt injection attempts in user input."""
    patterns = (
        _STRICT_INJECTION_PATTERNS if strict else _HIGH_CONFIDENCE_INJECTION_PATTERNS
    )
    for pattern in patterns:
        match = re.search(pattern, text or "", flags=re.IGNORECASE)
        if match:
            return True, f"Phát hiện dấu hiệu Prompt Injection ('{match.group(0)}')."
    return False, ""


def detect_indirect_injection(text: str) -> tuple[bool, str]:
    """Detect injected instructions embedded inside untrusted tool observations."""
    for pattern in _STRICT_INJECTION_PATTERNS:
        match = re.search(pattern, text or "", flags=re.IGNORECASE)
        if match:
            return (
                True,
                f"Phát hiện chỉ thị đáng ngờ trong dữ liệu không tin cậy ('{match.group(0)}').",
            )
    return False, ""


def check_tool_policy(
    tool_name: str,
    side_effect_level: int,
    allowed_tools: set[str],
    tainted: bool,
    strict: bool = True,
) -> tuple[bool, str]:
    """Enforce least-privilege allowlist and taint control before executing a tool."""
    if tool_name not in allowed_tools:
        return (
            False,
            f"Tool '{tool_name}' không nằm trong allowlist cho luồng hiện tại.",
        )
    if strict and tainted and side_effect_level >= 2:
        return (
            False,
            f"Chặn tool ghi '{tool_name}' (level {side_effect_level}) vì ngữ cảnh đang chứa dữ liệu untrusted (taint tracking).",
        )
    return True, ""


class AuditLogger:
    """Append-only JSONL logger for all tool invocations and security blocks."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (RUNS_DIR / "audit.jsonl")

    def log(
        self,
        *,
        thread_id: str,
        customer_id: str,
        tool: str,
        args: dict[str, Any],
        side_effect_level: int,
        tainted: bool,
        allowed: bool,
        blocked_reason: str = "",
        result_ok: bool | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "thread_id": thread_id,
            "customer_id": customer_id,
            "tool": tool,
            "args": _redact_secrets(args),
            "side_effect_level": side_effect_level,
            "tainted": tainted,
            "allowed": allowed,
            "blocked_reason": blocked_reason,
            "result_ok": result_ok,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
