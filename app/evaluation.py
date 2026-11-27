"""
app/evaluation.py

Offline evaluation for the NEET counselling retrieval system.

Metrics computed over data/evaluation/questions.json (40 questions):

  recall@k         — fraction of expected doc_ids found in top-k retrieved
  mrr              — mean reciprocal rank of the first expected doc
  citation_precision — fraction of retrieved docs that are expected/relevant
  numeric_faithfulness — fraction of answers whose fee-like numbers appear
                          in the cited document text
  refusal_accuracy — unanswerable questions must refuse; answerable must not

Design note: since we use template responses rather than a generative LLM,
"refusal" is detected by checking whether the FALLBACK_RESPONSE string
appears in the response (or the retrieved set is empty).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.counselling import answer, _FALLBACK_RESPONSE, _NUMERIC_WARNING_PREFIX
from app.ingestion import CounsellingIndex, _doc_to_text
from app.numeric_guard import answer_numbers_supported
from app.retrieval import retrieve

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_PATH = (
    Path(__file__).parent.parent / "data" / "evaluation" / "questions.json"
)

# Questions that have no expected_doc_ids are unanswerable from the corpus
def _is_unanswerable(q: dict[str, Any]) -> bool:
    return not q.get("expected_doc_ids")


# ---------------------------------------------------------------------------
# Individual metric helpers
# ---------------------------------------------------------------------------

def _recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    """Fraction of expected doc_ids found in the top-k retrieved list."""
    if not expected:
        return 1.0  # nothing to find → trivially recalled
    hit = set(retrieved[:k]) & set(expected)
    return len(hit) / len(expected)


def _reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """Reciprocal rank of the first expected doc in the retrieved list."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def _citation_precision(retrieved: list[str], expected: list[str]) -> float:
    """Fraction of retrieved docs that are expected/relevant."""
    if not retrieved:
        return 0.0
    if not expected:
        return 1.0  # no ground truth → all retrieved are acceptable
    hit = set(retrieved) & set(expected)
    return len(hit) / len(retrieved)


def _is_refusal(response: str) -> bool:
    """True if the response is a fallback / 'could not find' response."""
    return _FALLBACK_RESPONSE[:60] in response


def _answer_numbers_supported(response: str, retrieved_text: str) -> bool:
    """
    Numeric faithfulness against cited text: every fee-like number in the
    answer body (excluding guard warnings and document IDs) must appear
    in the actual cited document text. Uses the numeric-guard verifier
    (handles Indian/Western comma formats, optional decimals).
    """
    body = response.replace(_NUMERIC_WARNING_PREFIX, "")
    return answer_numbers_supported(body, retrieved_text)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(
    index: CounsellingIndex,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Run all evaluation questions and compute metrics.

    Parameters
    ----------
    index : CounsellingIndex
    questions_path : path to questions.json
    top_k : retrieval depth for recall@k

    Returns
    -------
    dict with keys: metrics, results, failure_example
    """
    questions_path = Path(questions_path)
    with open(questions_path, encoding="utf-8") as fh:
        questions: list[dict[str, Any]] = json.load(fh)

    results: list[dict[str, Any]] = []
    recall_scores: list[float] = []
    rr_scores: list[float] = []
    cit_precision_scores: list[float] = []
    numeric_faithful: list[bool] = []
    refusal_correct: list[bool] = []

    failure_example: dict[str, Any] | None = None

    for q in questions:
        qid       = q["question_id"]
        query     = q["query"]
        expected  = q.get("expected_doc_ids", [])
        category  = q.get("category", "general")
        is_unanswerable = _is_unanswerable(q)

        ranked = retrieve(index, query, top_k=top_k)
        ranked_ids = [d.get("doc_id", "?") for d in ranked]

        result = answer(query, index, top_k=top_k)
        retrieved = result["retrieved_docs"]
        retrieved_text = " ".join(
            _doc_to_text(d)
            for d in index.docs
            if d.get("doc_id") in set(retrieved)
        )

        rec  = _recall_at_k(ranked_ids, expected, k=top_k)
        rr   = _reciprocal_rank(ranked_ids, expected)
        cp   = _citation_precision(retrieved, expected)

        # Retrieval metrics only on questions that have gold documents
        if expected:
            recall_scores.append(rec)
            rr_scores.append(rr)
            cit_precision_scores.append(cp)

        numeric_faithful.append(
            _answer_numbers_supported(result["response"], retrieved_text)
        )

        refused = _is_refusal(result["response"])
        # Unanswerable must refuse; answerable must not refuse
        refusal_correct.append(refused if is_unanswerable else not refused)

        row = {
            "question_id": qid,
            "category": category,
            "query": query,
            "expected_doc_ids": expected,
            "retrieved_doc_ids": ranked_ids,
            "cited_doc_ids": retrieved,
            "recall_at_k": round(rec, 3),
            "reciprocal_rank": round(rr, 3),
            "citation_precision": round(cp, 3),
            "is_unanswerable": is_unanswerable,
            "refusal": _is_refusal(result["response"]),
            "numeric_safe": result["numeric_safe"],
            "numeric_faithful": numeric_faithful[-1],
        }
        results.append(row)

        # Collect first failure for display
        if failure_example is None and expected and rec < 1.0:
            failure_example = {
                "question_id": qid,
                "query": query,
                "expected": expected,
                "retrieved": ranked_ids,
                "recall_at_k": round(rec, 3),
                "note": "First recall failure — expected doc(s) not in top-k",
            }

    n = len(results)
    unanswerable_qs = [r for r in results if r["is_unanswerable"]]

    metrics = {
        "total_questions": n,
        # Retrieval metrics are computed only on questions that have gold
        # documents; denominators match the number of scored questions.
        "recall_at_5": (
            round(sum(recall_scores) / len(recall_scores), 3)
            if recall_scores else 0.0
        ),
        "mrr": round(sum(rr_scores) / len(rr_scores), 3) if rr_scores else 0.0,
        "citation_precision": (
            round(sum(cit_precision_scores) / len(cit_precision_scores), 3)
            if cit_precision_scores else 0.0
        ),
        "numeric_faithfulness": (
            round(sum(numeric_faithful) / len(numeric_faithful), 3)
            if numeric_faithful else "N/A"
        ),
        "refusal_accuracy": (
            round(sum(refusal_correct) / len(refusal_correct), 3)
            if refusal_correct else "N/A"
        ),
        "unanswerable_questions": len(unanswerable_qs),
        "correct_refusals": sum(r["refusal"] for r in unanswerable_qs),
    }

    return {
        "metrics": metrics,
        "results": results,
        "failure_example": failure_example,
    }


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def format_metrics_table(metrics: dict[str, Any]) -> str:
    lines = [
        "",
        "=" * 55,
        "  COUNSELLING EVALUATION METRICS",
        "=" * 55,
        f"  Total questions          : {metrics['total_questions']}",
        f"  Recall@5                 : {metrics['recall_at_5']}",
        f"  MRR                      : {metrics['mrr']}",
        f"  Citation Precision       : {metrics['citation_precision']}",
        f"  Numeric Faithfulness     : {metrics['numeric_faithfulness']}",
        f"  Refusal Accuracy         : {metrics['refusal_accuracy']}",
        f"  Unanswerable questions   : {metrics['unanswerable_questions']}",
        f"  Correct refusals         : {metrics['correct_refusals']}",
        "=" * 55,
    ]
    return "\n".join(lines)
