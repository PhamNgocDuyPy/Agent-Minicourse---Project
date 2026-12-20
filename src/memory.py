"""Long-term customer memory (with source & date) and context compaction."""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from src.config import DATA_DIR


class CustomerMemory:
    """Persistent JSON-backed memory keyed by customer_id with source/date metadata."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (DATA_DIR / "memory.json")
        self.data: dict[str, dict[str, dict[str, str]]] = self._load()

    def _load(self) -> dict[str, dict[str, dict[str, str]]]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def remember(
        self,
        customer_id: str,
        key: str,
        value: str,
        source: str,
        fact_date: str | None = None,
    ) -> str:
        """Write or update a customer fact with explicit source and ISO date."""
        cid = str(customer_id or "guest").strip()
        bucket = self.data.setdefault(cid, {})
        old = bucket.get(key)
        bucket[key] = {
            "value": str(value),
            "source": str(source),
            "date": fact_date or date.today().isoformat(),
        }
        self._save()
        if old:
            return f"updated (was: {old.get('value')})"
        return "added"

    def forget(self, customer_id: str, key: str) -> None:
        """Remove a short-lived fact for a customer."""
        cid = str(customer_id or "guest").strip()
        if cid in self.data:
            self.data[cid].pop(key, None)
            self._save()

    def get_customer_facts(self, customer_id: str) -> dict[str, dict[str, str]]:
        """Reload from disk and return all stored facts for a customer."""
        self.data = self._load()
        cid = str(customer_id or "guest").strip()
        return dict(self.data.get(cid, {}))

    def recall(self, customer_id: str, keys: list[str] | None = None) -> str:
        """Format relevant customer facts (with source and date) for prompt injection."""
        facts = self.get_customer_facts(customer_id)
        if not facts:
            return ""
        selected = facts if keys is None else {k: facts[k] for k in keys if k in facts}
        if not selected:
            return ""
        return "\n".join(
            f"- {k}: {v['value']} (source: {v['source']}, date: {v['date']})"
            for k, v in selected.items()
        )


def extract_facts_from_message(text: str) -> dict[str, str]:
    """Extract durable KeyCraft customer preferences and identifiers from a message."""
    facts: dict[str, str] = {}
    lowered = text.lower()

    if "silent tactile" in lowered:
        facts["preferred_switch"] = "Silent Tactile"
    elif "tactile" in lowered:
        facts["preferred_switch"] = "Tactile"
    elif "linear" in lowered:
        facts["preferred_switch"] = "Linear"

    if "65%" in lowered or "air 65" in lowered:
        facts["preferred_layout"] = "65%"
    elif "75%" in lowered or "pro 75" in lowered:
        facts["preferred_layout"] = "75%"
    elif "tkl" in lowered or "87%" in lowered:
        facts["preferred_layout"] = "TKL 87%"
    elif "60%" in lowered or "mini 60" in lowered:
        facts["preferred_layout"] = "60%"

    phone_match = re.search(r"\b(0\d{9,10})\b", text)
    if phone_match:
        facts["phone"] = phone_match.group(1)

    order_match = re.search(r"\b(KC\d{4})\b", text, flags=re.IGNORECASE)
    if order_match:
        facts["last_order_id"] = order_match.group(1).upper()

    return facts


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 chars/token)."""
    return max(1, len(text) // 4)


def compact_messages(
    messages: list[dict[str, Any]],
    max_tokens: int = 2000,
    keep_last: int = 6,
) -> list[dict[str, Any]]:
    """Compact older conversation messages into a structured checkpoint when over budget."""
    total = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
    if total <= max_tokens or len(messages) <= keep_last:
        return messages

    old = messages[:-keep_last]
    recent = messages[-keep_last:]
    orders = sorted(
        {
            match.upper()
            for m in old
            for match in re.findall(
                r"\bKC\d{4}\b", str(m.get("content") or ""), flags=re.IGNORECASE
            )
        }
    )
    checkpoint = {
        "role": "system",
        "content": json.dumps(
            {
                "checkpoint": True,
                "summarized_turns": len(old),
                "orders_discussed": orders,
            },
            ensure_ascii=False,
        ),
    }
    return [checkpoint] + recent
