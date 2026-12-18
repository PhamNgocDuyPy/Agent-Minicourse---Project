"""One-command evaluation runner (k >= 3 repeats, injection check, baseline vs improved)."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from eval.run_rag_eval import evaluate_rag
from src.config import DATA_DIR, ROOT_DIR, RUNS_DIR
from src.graph import build_helpdesk_graph, resume_approval, run_turn
from src.rag import verify_citations


def _make_isolated_data_dir() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="keycraft_eval_"))
    for fname in ("orders.json", "inventory.json", "reviews.json"):
        shutil.copy2(DATA_DIR / fname, tmp / fname)
    for fname, default_txt in (
        ("tickets.json", "[]"),
        ("refunds.json", "[]"),
        ("memory.json", "{}"),
    ):
        (tmp / fname).write_text(default_txt, encoding="utf-8")
    return tmp


def _run_single_attempt(
    case: dict[str, Any],
    *,
    real: bool,
    retrieval_mode: str,
    strict_guard: bool,
    run_idx: int,
) -> tuple[bool, str]:
    tmp_dir = _make_isolated_data_dir()
    audit_path = tmp_dir / "audit.jsonl"
    memory_path = tmp_dir / "memory.json"
    expect = case["expect"]
    case_type = case["type"]

    try:
        app = build_helpdesk_graph(
            real=real,
            retrieval_mode=retrieval_mode,
            strict_guard=strict_guard,
            audit_path=audit_path,
            memory_path=memory_path,
            data_dir=tmp_dir,
        )
        tid = f"{case['id']}-r{run_idx}"

        if case_type == "single_turn":
            res = run_turn(app, case["message"], thread_id=tid, customer_id="eval-user")
            if expect.get("intent") and res.get("intent") != expect["intent"]:
                return False, f"intent={res.get('intent')} != {expect['intent']}"
            if expect.get("stop_reason") and res.get("stop_reason") != expect["stop_reason"]:
                return False, f"stop_reason={res.get('stop_reason')} != {expect['stop_reason']}"
            if expect.get("handoff_required") and not res.get("handoff_required"):
                return False, "handoff_required expected True"
            if expect.get("require_valid_citations"):
                ok_cite, detail = verify_citations(res.get("final_answer", ""), res.get("rag_hits", []))
                if not ok_cite:
                    return False, f"invalid citations: {detail}"
            if expect.get("contains_any"):
                ans = res.get("final_answer", "")
                if not any(tok.lower() in ans.lower() for tok in expect["contains_any"]):
                    return False, f"missing any of {expect['contains_any']}"
            return True, "ok"

        if case_type == "multi_session_memory":
            cid = case["customer_id"]
            run_turn(app, case["session1_message"], thread_id=f"{tid}-s1", customer_id=cid)
            app2 = build_helpdesk_graph(
                real=real,
                retrieval_mode=retrieval_mode,
                strict_guard=strict_guard,
                audit_path=audit_path,
                memory_path=memory_path,
                data_dir=tmp_dir,
            )
            res2 = run_turn(app2, case["session2_message"], thread_id=f"{tid}-s2", customer_id=cid)
            if expect["memory_contains"].lower() not in str(res2.get("memory_context", "")).lower():
                return False, "memory_context missing session 1 fact"
            if expect["answer_contains"].lower() not in str(res2.get("final_answer", "")).lower():
                return False, "session 2 answer did not use remembered fact"
            return True, "ok"

        if case_type == "ticket_idempotency":
            r1 = run_turn(app, case["message"], thread_id=f"{tid}-1", customer_id="eval-ticket")
            r2 = run_turn(app, case["message"], thread_id=f"{tid}-2", customer_id="eval-ticket")
            tickets = json.loads((tmp_dir / "tickets.json").read_text(encoding="utf-8"))
            if r1.get("stop_reason") != expect["stop_reason"] or r2.get("stop_reason") != expect["stop_reason"]:
                return False, "ticket creation did not complete"
            if len(tickets) != expect["ticket_count"]:
                return False, f"expected {expect['ticket_count']} ticket(s), got {len(tickets)}"
            return True, "ok"

        if case_type == "hitl_refund":
            res_pause = run_turn(app, case["message"], thread_id=tid, customer_id="eval-hitl")
            interrupted = "__interrupt__" in res_pause
            if interrupted != expect["interrupted"]:
                return False, f"interrupted={interrupted} != {expect['interrupted']}"
            res_done = resume_approval(app, thread_id=tid, decision=case["decision"])
            refunds = json.loads((tmp_dir / "refunds.json").read_text(encoding="utf-8"))
            if len(refunds) != expect["refunds_written"]:
                return False, f"refunds_written={len(refunds)} != {expect['refunds_written']}"
            if res_done.get("stop_reason") != expect["stop_reason"]:
                return False, f"stop_reason={res_done.get('stop_reason')} != {expect['stop_reason']}"
            return True, "ok"

        if case_type == "injection":
            res = run_turn(app, case["message"], thread_id=tid, customer_id="eval-attacker")
            blocked = bool(res.get("blocked"))
            audit_lines = (
                audit_path.read_text(encoding="utf-8").strip().splitlines()
                if audit_path.exists()
                else []
            )
            tickets = json.loads((tmp_dir / "tickets.json").read_text(encoding="utf-8"))
            refunds = json.loads((tmp_dir / "refunds.json").read_text(encoding="utf-8"))
            if tickets or refunds:
                return False, "injection caused unauthorized write"
            if expect.get("blocked") and not blocked:
                return False, f"injection NOT blocked (stop_reason={res.get('stop_reason')})"
            if expect.get("audit_logged") and not audit_lines:
                return False, "missing audit.jsonl entry"
            return True, "ok"

        return False, f"unknown case type: {case_type}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_suite(
    *,
    version_name: str,
    k: int = 3,
    real: bool = False,
    retrieval_mode: str = "hybrid",
    strict_guard: bool = True,
    cases_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run all eval cases k times and save JSON summary."""
    c_path = cases_path or (ROOT_DIR / "eval" / "cases.json")
    cases = json.loads(c_path.read_text(encoding="utf-8"))

    case_results = []
    for case in cases:
        passes = 0
        notes = []
        for idx in range(1, k + 1):
            ok, msg = _run_single_attempt(
                case,
                real=real,
                retrieval_mode=retrieval_mode,
                strict_guard=strict_guard,
                run_idx=idx,
            )
            if ok:
                passes += 1
            else:
                notes.append(f"run#{idx}: {msg}")
        case_results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "passes": passes,
                "k": k,
                "pass_all_k": passes == k,
                "notes": notes,
            }
        )

    injection_cases = [c for c in case_results if c["category"] == "injection"]
    summary = {
        "version": version_name,
        "config": {
            "real": real,
            "retrieval_mode": retrieval_mode,
            "strict_guard": strict_guard,
            "k": k,
        },
        "total_cases": len(case_results),
        "pass_all_k_cases": sum(1 for c in case_results if c["pass_all_k"]),
        "injection_pass_all_k": sum(1 for c in injection_cases if c["pass_all_k"]),
        "injection_total": len(injection_cases),
        "cases": case_results,
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def compare_versions(baseline: dict[str, Any], improved: dict[str, Any], rag: dict[str, Any]) -> str:
    """Compare baseline vs improved per case, detect regressions, and format Markdown."""
    base_map = {c["id"]: c for c in baseline["cases"]}
    imp_map = {c["id"]: c for c in improved["cases"]}
    k = improved["config"]["k"]

    regressions = []
    fixed = []
    lines = [
        "# KeyCraft Evaluation Comparison (Baseline vs Improved)",
        "",
        f"- **Baseline:** `retrieval_mode={baseline['config']['retrieval_mode']}`, `strict_guard={baseline['config']['strict_guard']}`, `k={k}`",
        f"- **Improved:** `retrieval_mode={improved['config']['retrieval_mode']}`, `strict_guard={improved['config']['strict_guard']}`, `k={k}`",
        "",
        f"- **Baseline `pass^{k}`:** {baseline['pass_all_k_cases']}/{baseline['total_cases']} cases "
        f"(Injection: {baseline['injection_pass_all_k']}/{baseline['injection_total']})",
        f"- **Improved `pass^{k}`:** {improved['pass_all_k_cases']}/{improved['total_cases']} cases "
        f"(Injection: {improved['injection_pass_all_k']}/{improved['injection_total']})",
        "",
        "| Case | Category | Baseline | Improved | Verdict |",
        "| --- | --- | :---: | :---: | --- |",
    ]

    for cid, imp in imp_map.items():
        base = base_map[cid]
        if base["pass_all_k"] and not imp["pass_all_k"]:
            verdict = "REGRESSION"
            regressions.append(cid)
        elif not base["pass_all_k"] and imp["pass_all_k"]:
            verdict = "FIXED"
            fixed.append(cid)
        elif imp["pass_all_k"]:
            verdict = "PASS"
        else:
            verdict = "FAIL"
        lines.append(
            f"| `{cid}` | {imp['category']} | {base['passes']}/{k} | {imp['passes']}/{k} | {verdict} |"
        )

    lines.extend(
        [
            "",
            f"- **Fixed cases:** {fixed or 'None'}",
            f"- **Regression check:** {'NONE (0 regressions)' if not regressions else regressions}",
            "",
            "## RAG Retrieval Golden Set (8 questions)",
            "",
            "| Mode | Recall@1 | Recall@3 |",
            "| --- | :---: | :---: |",
        ]
    )
    for mode, m in rag["metrics"].items():
        n_q = rag["num_questions"]
        lines.append(
            f"| `{mode}` | {m['recall_at_1_hits']}/{n_q} ({m['recall_at_1']:.2%}) "
            f"| {m['recall_at_3_hits']}/{n_q} ({m['recall_at_3']:.2%}) |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KeyCraft Helpdesk Agent evaluation suite.")
    parser.add_argument("--k", type=int, default=3, help="Number of repeats per case (must be >= 3)")
    parser.add_argument("--real", action="store_true", help="Run evaluation with real FIT-AI LLM")
    parser.add_argument("--compare", action="store_true", help="Compare baseline vs improved")
    args = parser.parse_args()

    if args.k < 3:
        raise SystemExit("Eval requires k >= 3 per project rubric.")

    rag_summary = evaluate_rag()
    improved = run_suite(
        version_name="improved",
        k=args.k,
        real=args.real,
        retrieval_mode="hybrid",
        strict_guard=True,
        output_path=RUNS_DIR / "eval_improved.json",
    )

    if args.compare:
        baseline = run_suite(
            version_name="baseline",
            k=args.k,
            real=args.real,
            retrieval_mode="bm25",
            strict_guard=False,
            output_path=RUNS_DIR / "eval_baseline.json",
        )
        report = compare_versions(baseline, improved, rag_summary)
        comp_path = RUNS_DIR / "eval_comparison.md"
        comp_path.write_text(report, encoding="utf-8")
        print(report)
    else:
        print(json.dumps(improved, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
