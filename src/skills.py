"""Progressive-disclosure skill loader and return-refund script runner."""

import importlib.util
import re
from pathlib import Path
from typing import Any

from src.config import SKILLS_DIR


def parse_skill_metadata(skill_md_path: Path) -> tuple[dict[str, str], str]:
    """Read YAML frontmatter (Level 1) and full Markdown body (Level 2) from SKILL.md."""
    raw = skill_md_path.read_text(encoding="utf-8")
    meta = dict(re.findall(r"^(name|description):\s*(.+)$", raw, flags=re.MULTILINE))
    parts = raw.split("---", 2)
    body = parts[2].strip() if len(parts) >= 3 else raw.strip()
    return meta, body


def discover_skills(skills_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Level 1: discover all skills and their short descriptions."""
    root = skills_dir or SKILLS_DIR
    catalog: dict[str, dict[str, Any]] = {}
    for md_path in sorted(root.glob("*/SKILL.md")):
        meta, _ = parse_skill_metadata(md_path)
        name = meta.get("name") or md_path.parent.name
        catalog[name] = {
            "name": name,
            "description": meta.get("description", ""),
            "path": md_path,
        }
    return catalog


def load_skill_body(skill_name: str, skills_dir: Path | None = None) -> str:
    """Level 2: load full SKILL.md workflow instructions for a matched skill."""
    catalog = discover_skills(skills_dir)
    info = catalog.get(skill_name)
    if not info:
        return ""
    _, body = parse_skill_metadata(info["path"])
    return body


def run_return_eligibility_script(
    order: dict[str, Any],
    reference_date: str | None = None,
) -> dict[str, Any]:
    """Level 3: execute the deterministic eligibility script inside skills/return-refund/scripts/."""
    script_path = (
        SKILLS_DIR / "return-refund" / "scripts" / "check_return_eligibility.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_return_eligibility", script_path
    )
    if spec is None or spec.loader is None:
        return {
            "eligible": False,
            "reasons": ["Không nạp được script kiểm tra điều kiện đổi trả."],
            "policy_ref": "return_refund_policy#0",
        }
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_return_eligibility(order, reference_date=reference_date)
