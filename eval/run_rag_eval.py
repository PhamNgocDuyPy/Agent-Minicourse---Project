"""Evaluate RAG retrieval Recall@1 and Recall@3 across bm25, dense, and hybrid."""

import json
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, RUNS_DIR
from src.rag import load_chunks, search_docs


def evaluate_rag(
    golden_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compute Recall@1 and Recall@3 on the 8-question golden set."""
    g_path = golden_path or (ROOT_DIR / "eval" / "rag_golden.json")
    out_path = output_path or (RUNS_DIR / "rag_eval.json")
    golden = json.loads(g_path.read_text(encoding="utf-8"))
    chunks = load_chunks()

    results: dict[str, Any] = {
        "num_questions": len(golden),
        "num_chunks": len(chunks),
        "metrics": {},
        "details": [],
    }

    for mode in ("bm25", "dense", "hybrid"):
        hit_at_1 = 0
        hit_at_3 = 0
        for row in golden:
            hits = search_docs(row["question"], mode=mode, top_k=3, chunks=chunks)
            hit_ids = [h["id"] for h in hits]
            if hit_ids and hit_ids[0] == row["gold_chunk"]:
                hit_at_1 += 1
            if row["gold_chunk"] in hit_ids:
                hit_at_3 += 1
        results["metrics"][mode] = {
            "recall_at_1_hits": hit_at_1,
            "recall_at_1": round(hit_at_1 / len(golden), 4),
            "recall_at_3_hits": hit_at_3,
            "recall_at_3": round(hit_at_3 / len(golden), 4),
        }

    for row in golden:
        row_detail = {"id": row["id"], "gold_chunk": row["gold_chunk"]}
        for mode in ("bm25", "dense", "hybrid"):
            hits = search_docs(row["question"], mode=mode, top_k=3, chunks=chunks)
            row_detail[mode] = [h["id"] for h in hits]
        results["details"].append(row_detail)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = evaluate_rag()
    print(f"RAG Golden Set ({summary['num_questions']} questions, {summary['num_chunks']} chunks):")
    for mode, m in summary["metrics"].items():
        print(
            f"  {mode:6} | Recall@1 = {m['recall_at_1_hits']}/{summary['num_questions']} ({m['recall_at_1']:.2%}) "
            f"| Recall@3 = {m['recall_at_3_hits']}/{summary['num_questions']} ({m['recall_at_3']:.2%})"
        )
