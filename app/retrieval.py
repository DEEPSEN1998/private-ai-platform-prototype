"""
app/retrieval.py

Hybrid retrieval for the NEET counselling corpus using Reciprocal Rank
Fusion (RRF) of:
  1. BM25 sparse scores (rank-bm25)
  2. Dense cosine similarity (sentence-transformers embeddings)

RRF formula:  score(doc) = Σ  1 / (k + rank_i(doc))
              where k=60 is the standard smoothing constant.

This approach works well for a 25-document corpus and requires no
vector database.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from app.ingestion import CounsellingIndex, _tokenise

logger = logging.getLogger(__name__)

# RRF smoothing constant (standard choice from Cormack et al., 2009)
_RRF_K = 60

# Session tags such as 2025-26, 2026/27, 2025-2026, or a bare year plus "session"
_SESSION_SPAN_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|\d{4})\b")
_BARE_YEAR_SESSION_RE = re.compile(r"\b(20\d{2})\s+session\b", re.IGNORECASE)
_GENERIC_COLLEGE_TOKENS = {
    "college", "medical", "institute", "government", "research", "clinical",
    "studies", "plains", "rural", "and", "of", "the",
}


def extract_session_years(query: str) -> set[str]:
    """Return canonical session labels mentioned in *query* (e.g. {'2025-26'})."""
    years: set[str] = set()
    for match in _SESSION_SPAN_RE.finditer(query):
        start = match.group(1)
        end = match.group(2)
        if len(end) == 4:                      # 2025-2026 → 2025-26
            end = end[-2:]
        years.add(f"{start}-{end}")
    if years:
        return years
    for match in _BARE_YEAR_SESSION_RE.finditer(query):
        start = int(match.group(1))
        years.add(f"{start}-{str(start + 1)[-2:]}")
    return years


def _apply_session_year_filter(
    index: CounsellingIndex,
    ranked_indices: list[int],
    query: str,
) -> list[int]:
    """
    Keep undated documents and those whose session_year is mentioned in the query.

    Documents tagged with a different session year are dropped. If the filter
    would remove every candidate, the original ranking is kept.
    """
    wanted = extract_session_years(query)
    if not wanted:
        return ranked_indices

    kept: list[int] = []
    for idx in ranked_indices:
        session = index.docs[idx].get("session_year")
        if not session or session in wanted:
            kept.append(idx)
    return kept or ranked_indices


def college_mentioned_in_query(query: str, college_name: str | None) -> bool:
    """True if a distinctive token of *college_name* appears in *query*."""
    if not college_name:
        return False
    q = query.lower()
    name = college_name.lower()
    if name in q:
        return True
    tokens = [
        t for t in re.split(r"\W+", name)
        if len(t) > 4 and t not in _GENERIC_COLLEGE_TOKENS
    ]
    return any(t in q for t in tokens)


def _apply_college_filter(
    index: CounsellingIndex,
    ranked_indices: list[int],
    query: str,
) -> list[int]:
    """If the query names a college, keep only documents for that college.

    If the query names a college that is NOT present in the corpus at all,
    return an empty list (unsupported question → refusal) rather than
    citing documents from a different college.
    """
    mentioned = [
        idx for idx in ranked_indices
        if college_mentioned_in_query(query, index.docs[idx].get("college_name"))
    ]
    if mentioned:
        return mentioned
    # Nothing retrieved matches a named college — check the whole corpus.
    if _query_names_unknown_college(index, query):
        return []
    return ranked_indices


# A college-like phrase: capitalized name tokens followed by a college keyword.
_COLLEGE_PHRASE_RE = re.compile(
    r"((?:[A-Z][A-Za-z&.'-]*\s+){0,5}[A-Z][A-Za-z&.'-]*)\s*"
    r"(?:[Cc]ollege|[Uu]niversity|[Ii]nstitute|[Ii]nstitution)\b"
)


_COLLEGE_STOPWORDS = _GENERIC_COLLEGE_TOKENS | {
    "which", "what", "who", "whose", "where", "named", "called", "said",
    "this", "that", "these", "those", "any", "some", "every", "each",
    "another", "other", "private", "deemed", "public", "central", "state",
    "national", "regional", "university", "institution", "dental",
    "nursing", "pharmacy", "ayurveda", "homeopathy", "known", "unknown",
    "first", "best", "top", "highest", "lowest", "nearest",
}


def _corpus_text(index: CounsellingIndex) -> str:
    parts: list[str] = []
    for d in index.docs:
        for field in ("title", "content", "college_name", "state", "doc_id"):
            parts.append(str(d.get(field, "") or ""))
    return " ".join(parts).lower()


def _query_names_unknown_college(index: CounsellingIndex, query: str) -> bool:
    """
    True if the query names a college-like institution with a distinctive
    name token that matches NOTHING in the corpus.
    """
    full = _corpus_text(index)
    for match in _COLLEGE_PHRASE_RE.finditer(query):
        phrase = match.group(0).strip().lower()
        tokens = [
            t for t in re.split(r"\W+", phrase)
            if len(t) > 2 and t not in _COLLEGE_STOPWORDS
        ]
        if not tokens:
            continue  # generic phrase e.g. 'which college', 'private deemed college'
        known_by_name = any(
            college_mentioned_in_query(phrase, d.get("college_name"))
            for d in index.docs
        )
        known_by_text = any(t in full for t in tokens)
        if not known_by_name and not known_by_text:
            return True
    return False


def _bm25_ranked(index: CounsellingIndex, query: str) -> list[int]:
    """
    Return document indices sorted by BM25 score (descending).
    """
    tokens = _tokenise(query)
    scores = index.bm25.get_scores(tokens)
    return list(np.argsort(scores)[::-1])


def _dense_ranked(index: CounsellingIndex, query: str) -> list[int]:
    """
    Return document indices sorted by cosine similarity (descending).
    Embeddings are pre-normalised so dot-product == cosine similarity.
    """
    q_emb = index.model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)                   # shape (1, dim)
    sims: np.ndarray = index.embeddings @ q_emb.T   # shape (n_docs, 1)
    sims = sims.squeeze()
    return list(np.argsort(sims)[::-1])


def _rrf_fuse(
    ranked_lists: list[list[int]], k: int = _RRF_K
) -> tuple[list[int], dict[int, float]]:
    """
    Fuse multiple ranked lists via Reciprocal Rank Fusion.

    Returns
    -------
    (sorted_indices, scores_dict)  — scores_dict maps doc_idx → fused RRF score.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    sorted_indices = sorted(scores, key=lambda d: scores[d], reverse=True)
    return sorted_indices, scores


def retrieve(
    index: CounsellingIndex,
    query: str,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-k counselling documents for *query* using hybrid RRF.

    min_score is kept for API compatibility but defaults to 0.0.
    In a 25-document corpus the RRF scores of relevant and off-topic docs
    are indistinguishable (all cluster around 0.032), so relevance filtering
    is handled upstream in counselling.py via intent classification.
    """
    top_k = min(top_k, len(index))

    bm25_ranks = _bm25_ranked(index, query)
    dense_ranks = _dense_ranked(index, query)

    fused, scores = _rrf_fuse([bm25_ranks, dense_ranks])
    fused = _apply_session_year_filter(index, fused, query)
    fused = _apply_college_filter(index, fused, query)
    # Drop explicit 'noise' distractor documents — they are never valid answers.
    fused = [idx for idx in fused if index.docs[idx].get("document_type") != "noise"]

    # Gentle document-type priority: bond queries surface bond rules first
    # (stable — relative order within each group is preserved).
    if _is_bond_query(query):
        bond_idx = [i for i in fused if index.docs[i].get("document_type") in ("bond_rule", "bond_policy")]
        other_idx = [i for i in fused if index.docs[i].get("document_type") not in ("bond_rule", "bond_policy")]
        fused = bond_idx + other_idx

    # Keep only docs that clear the relevance threshold, then trim to top_k
    relevant = [idx for idx in fused if scores[idx] >= min_score]
    top_indices = relevant[:top_k]

    results = [index.docs[i] for i in top_indices]
    logger.debug(
        "Query: %r  →  retrieved doc_ids: %s (threshold %.4f, kept %d/%d)",
        query,
        [d.get("doc_id") for d in results],
        min_score,
        len(results),
        top_k,
    )
    return results


_BOND_QUERY_RE = re.compile(r"\bbond(s|ing|ed)?\b|rural\s+service", re.IGNORECASE)


def _is_bond_query(query: str) -> bool:
    """Heuristic: query concerns service bonds / rural obligations."""
    return bool(_BOND_QUERY_RE.search(query))
