"""Hybrid RAG retriever (BM25 + char 3-gram dense + RRF) and citation verifier."""

import math
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import DOCS_DIR

_VN_STOPWORDS = {
    "là",
    "và",
    "của",
    "cho",
    "với",
    "trong",
    "các",
    "được",
    "có",
    "không",
    "khi",
    "nếu",
    "từ",
    "đến",
    "về",
    "này",
    "hoặc",
    "the",
    "a",
    "an",
    "is",
    "are",
    "for",
    "to",
    "of",
    "in",
    "on",
}

CITATION_PATTERN = re.compile(r"\[([a-z0-9_]+#\d+)\]")


def tokenize(text: str) -> list[str]:
    """Tokenize Vietnamese/English text into lowercase word tokens."""
    tokens = re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower())
    return [t for t in tokens if t not in _VN_STOPWORDS and len(t) > 1]


def chunk_document(text: str, size: int = 2, overlap: int = 1) -> list[str]:
    """Split markdown body into overlapping sentence chunks (ignoring # headings)."""
    body = " ".join(
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    if not sentences:
        return []
    if len(sentences) <= size:
        return [" ".join(sentences)]
    step = max(1, size - overlap)
    chunks: list[str] = []
    for i in range(0, len(sentences), step):
        piece = " ".join(sentences[i : i + size])
        if piece:
            chunks.append(piece)
        if i + size >= len(sentences):
            break
    return chunks


def load_chunks(docs_dir: Path | None = None) -> list[dict[str, str]]:
    """Load and chunk all policy/FAQ markdown documents from data/docs/."""
    target = docs_dir or DOCS_DIR
    chunks: list[dict[str, str]] = []
    for path in sorted(target.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        for idx, piece in enumerate(chunk_document(raw)):
            chunks.append(
                {
                    "id": f"{path.stem}#{idx}",
                    "doc": path.stem,
                    "text": piece,
                }
            )
    return chunks


def _bm25_scores(
    query: str, chunks: list[dict[str, str]], k1: float = 1.5, b: float = 0.75
) -> list[float]:
    docs = [tokenize(c["text"]) for c in chunks]
    if not docs:
        return []
    avg_len = sum(len(d) for d in docs) / max(1, len(docs))
    df = Counter(tok for d in docs for tok in set(d))
    q_tokens = tokenize(query)
    scores: list[float] = []
    n_docs = len(docs)
    for d in docs:
        tf = Counter(d)
        score = 0.0
        for tok in q_tokens:
            if tok not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
            denom = tf[tok] + k1 * (1.0 - b + b * len(d) / max(1.0, avg_len))
            score += idf * (tf[tok] * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _char_ngram_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic hashed character 3-gram embedding (offline, Vietnamese-compatible)."""
    vec = [0.0] * dim
    for tok in tokenize(text):
        padded = f"#{tok}#"
        for i in range(max(1, len(padded) - 2)):
            ngram = padded[i : i + 3]
            idx = zlib.crc32(ngram.encode("utf-8")) % dim
            vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _dense_scores(query: str, chunks: list[dict[str, str]]) -> list[float]:
    q_vec = _char_ngram_embed(query)
    return [
        sum(a * b for a, b in zip(q_vec, _char_ngram_embed(c["text"]))) for c in chunks
    ]


def _rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def _rrf_fuse(*rankings: list[int], k: int = 60) -> list[int]:
    fused: Counter[int] = Counter()
    for ranking in rankings:
        for pos, idx in enumerate(ranking):
            fused[idx] += 1.0 / (k + pos + 1)
    return [idx for idx, _ in fused.most_common()]


def search_docs(
    query: str,
    mode: str = "hybrid",
    top_k: int = 3,
    chunks: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top_k policy chunks using bm25, dense, or hybrid (RRF) search."""
    corpus = chunks if chunks is not None else load_chunks()
    if not corpus:
        return []

    if mode == "bm25":
        order = _rank_indices(_bm25_scores(query, corpus))
    elif mode == "dense":
        order = _rank_indices(_dense_scores(query, corpus))
    else:
        bm25_order = _rank_indices(_bm25_scores(query, corpus))
        dense_order = _rank_indices(_dense_scores(query, corpus))
        order = _rrf_fuse(bm25_order, dense_order)

    return [dict(corpus[idx]) for idx in order[:top_k]]


def verify_citations(
    answer_text: str, retrieved_hits: list[dict[str, Any]]
) -> tuple[bool, list[str]]:
    """Verify answer contains [doc#n] citations and every cited ID came from retrieved_hits."""
    cited = CITATION_PATTERN.findall(answer_text or "")
    if not cited:
        return False, [
            "Thiếu trích dẫn nguồn dạng [doc#n] trong câu trả lời chính sách."
        ]

    valid_ids = {str(hit["id"]) for hit in retrieved_hits}
    invalid = [cid for cid in cited if cid not in valid_ids]
    if invalid:
        return False, [f"Trích dẫn không nằm trong ngữ cảnh truy hồi: {invalid}"]
    return True, cited
