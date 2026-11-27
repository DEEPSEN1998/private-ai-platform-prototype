"""
app/counselling.py

NEET.info Counselling Assistant — retrieval-grounded template responses.

IMPORTANT: This module does NOT use a generative LLM.
Responses are produced by filling hand-crafted templates with text
extracted directly from the top-k retrieved documents.  This is
intentional: the prototype runs on a CPU-only machine with no access to
paid AI APIs.  Accuracy depends entirely on retrieval quality, not on
language-model generation.

Numeric guard
-------------
A rule-based numeric guard checks that
  * any numeric value asserted in the QUERY, and
  * every fee-like number in the FINAL answer
is verifiable against the *actual cited document contents*.  Unsupported
figures produce a warning and `numeric_safe = False`.  False numeric
assertions are answered with an explicit negative.

Indian number formats (₹2,50,000, Rs 2,50,000, INR 2,50,000, 1,20,000,
2 lakh, 1 crore) are handled.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.ingestion import CounsellingIndex
from app.numeric_guard import (
    answer_numeric_guard,
    evaluate_numeric_assertion,
    extract_query_numbers,
    numeric_guard,
    verify_numbers_in_text,
)
from app.retrieval import retrieve

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Template selection helpers
# ---------------------------------------------------------------------------

_FALLBACK_RESPONSE = (
    "I could not find specific information in the available counselling "
    "documents to answer your question. Please consult the official NEET "
    "counselling portal or the respective college's admission office for "
    "accurate details."
)

_NUMERIC_WARNING_PREFIX = (
    "⚠️  Note: numeric value(s) could not be verified against the actual "
    "cited documents. The answer below is based on retrieved document "
    "content only.\n\n"
)

_NUMERIC_ASSERTION_YES = (
    "**Yes.** The numeric value asserted in your question is supported by "
    "the actual cited document(s); see the figures below.\n\n"
)

_NUMERIC_ASSERTION_NO = (
    "**No.** The numeric value asserted in your question is NOT supported "
    "by the actual cited document(s); the figure in your question could "
    "not be verified. The correct figure according to the cited documents "
    "is shown below.\n\n"
)

_FEE_TYPES = {"fee_notice", "fee_structure"}
_BOND_TYPES = {"bond_rule", "bond_policy"}


def _classify_query(query: str) -> str:
    """
    Keyword-based intent classifier using whole-word matching.
    Returns one of: 'fee', 'bond', 'general'.

    'general' is treated as out-of-corpus: no documents in the corpus
    cover generic NEET eligibility, process, refund, NRI quota, etc.

    NOTE: keyword classification alone does not decide refusal — 'fee' and
    'bond' intents still fall back if no relevant document is retrieved,
    and retrieval uses hybrid BM25 + dense RRF, not keyword matching only.
    """
    q_lower = query.lower()

    def _matches(keywords: list[str]) -> bool:
        return any(
            re.search(r"\b" + re.escape(kw) + r"\b", q_lower)
            for kw in keywords
        )

    # Out-of-scope topics that must refuse even if they mention "fee"/"bond"
    oos_keywords = [
        "refund", "withdrawal", "eligible", "eligibility", "nri",
        "reservation", "direct admission", "course duration",
        "documents are needed", "documents needed",
    ]
    if _matches(oos_keywords):
        return "general"

    # Strong bond signals take precedence over currency/fee keywords
    # (e.g. a bond question that mentions INR 40,00,000 is still a bond query).
    if _matches(["bond", "bonds", "surety", "obligation"]):
        return "bond"

    fee_keywords = [
        "fee", "fees", "tuition", "charge", "charges", "cost", "costs",
        "price", "hostel", "rupees", "rs", "inr", "lakh", "lakhs",
        "seat", "seats", "allot", "allotment", "cutoff", "cut-off",
        "rank", "quota", "merit", "allocation", "round",
    ]
    bond_keywords = [
        "bond", "rural", "service", "penalty", "penalties",
        "mandatory posting", "surety", "obligation", "compulsory",
    ]

    if _matches(fee_keywords):
        return "fee"
    if _matches(bond_keywords):
        return "bond"
    return "general"


# ---------------------------------------------------------------------------
# Template fillers — return (rendered_text, rendered_docs)
# ---------------------------------------------------------------------------

def _build_fee_response(docs: list[dict[str, Any]], query: str) -> tuple[str, list[dict[str, Any]]]:
    """Build a fee-related template response from retrieved docs."""
    fee_docs = [d for d in docs if d.get("document_type") in _FEE_TYPES]
    if not fee_docs:
        return _FALLBACK_RESPONSE, []

    lines = ["**Fee information from retrieved documents:**\n"]
    for doc in fee_docs:
        college = doc.get("college_name", "Unknown institution")
        session = doc.get("session_year") or "N/A"
        doc_id = doc.get("doc_id", "?")
        content_snippet = doc.get("content", "").strip()
        lines.append(
            f"**{college}** (Session: {session}; citation: `{doc_id}`)\n"
            f"{content_snippet}\n"
        )

    lines.append(
        "\n*These figures are from synthetic documents for demonstration "
        "purposes only.  Always verify fees with the official college website "
        "or the NEET counselling authority.*"
    )
    return "\n".join(lines), fee_docs


def _build_bond_response(docs: list[dict[str, Any]], query: str) -> tuple[str, list[dict[str, Any]]]:
    """Build a bond/rural-service template response from retrieved docs."""
    bond_docs = [d for d in docs if d.get("document_type") in _BOND_TYPES]
    if not bond_docs:
        return _FALLBACK_RESPONSE, []

    lines = ["**Rural service bond information from retrieved documents:**\n"]
    for doc in bond_docs:
        state = doc.get("state") or "Unknown state"
        doc_id = doc.get("doc_id", "?")
        content_snippet = doc.get("content", "").strip()
        lines.append(f"**{state}** (citation: `{doc_id}`)\n{content_snippet}\n")

    lines.append(
        "\n*Bond rules vary by state and academic year. Consult the relevant "
        "State Medical Council for binding details.*"
    )
    return "\n".join(lines), bond_docs


def _build_general_response(docs: list[dict[str, Any]], query: str) -> tuple[str, list[dict[str, Any]]]:
    """
    Fallback for queries that don't match fee or bond intent.

    The corpus contains only fee notices, bond rules, seat matrices and
    cutoff lists.  Queries about general NEET process, eligibility, NRI
    quota, refund policy, MBBS duration etc. are out of scope and should
    receive a refusal rather than a hallucinated answer.
    """
    return _FALLBACK_RESPONSE, []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def answer(
    query: str,
    index: CounsellingIndex,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Answer a NEET counselling query using retrieval-grounded templates.

    Parameters
    ----------
    query : str
        User's natural-language query (English or Hindi/Bengali Roman-script).
    index : CounsellingIndex
        Built by app.ingestion.load_and_index().
    top_k : int
        Number of documents to retrieve.

    Returns
    -------
    dict with keys:
        query          : original query
        intent         : detected intent ('fee' | 'bond' | 'general')
        retrieved_docs : list of doc_id strings actually CITED in the answer
        response       : formatted text response
        numeric_safe   : bool — False if numeric guard fired
        warning        : warning string (empty if safe)
    """
    top_docs = retrieve(index, query, top_k=top_k)
    intent = _classify_query(query)

    # If no documents retrieved, return fallback immediately
    if not top_docs:
        return {
            "query": query,
            "intent": intent,
            "retrieved_docs": [],
            "response": _FALLBACK_RESPONSE,
            "numeric_safe": _numeric_safe_for_refusal(query, ""),
            "warning": "",
        }

    # Build response; rendered docs are exactly those cited in the response
    if intent == "fee":
        response, rendered_docs = _build_fee_response(top_docs, query)
    elif intent == "bond":
        response, rendered_docs = _build_bond_response(top_docs, query)
    else:
        response, rendered_docs = _build_general_response(top_docs, query)

    retrieved_ids = [d.get("doc_id", "?") for d in rendered_docs]

    # Actual cited document contents (all fields, incl. title/session/college)
    cited_text = " ".join(_doc_full_text(d) for d in rendered_docs)

    # ---- Numeric guard -------------------------------------------------
    # 1) query-embedded numeric assertions vs actual cited documents
    safe_query, warn_query = numeric_guard(query, cited_text)
    # 2) every fee-like number in the FINAL answer vs actual cited documents
    safe_answer, warn_answer = answer_numeric_guard(response, cited_text)
    numeric_safe = safe_query and safe_answer
    warnings = [w for w in (warn_query, warn_answer) if w]
    warning = " ".join(warnings)

    body = response

    # Explicit affirmation/negation for numeric assertions (not for refusal)
    asserted = extract_query_numbers(query)
    if response != _FALLBACK_RESPONSE and asserted:
        truth = evaluate_numeric_assertion(query, cited_text)
        if truth is None:
            # fall back to presence check
            verification = verify_numbers_in_text(asserted, cited_text)
            truth = all(verification.values())
        if truth and numeric_safe:
            body = _NUMERIC_ASSERTION_YES + body
        else:
            body = _NUMERIC_ASSERTION_NO + body

    # Prepend numeric warning if guard fired
    if not numeric_safe:
        body = _NUMERIC_WARNING_PREFIX + body

    return {
        "query": query,
        "intent": intent,
        "retrieved_docs": retrieved_ids,
        "response": body,
        "numeric_safe": numeric_safe,
        "warning": warning,
    }


def _numeric_safe_for_refusal(query: str, cited_text: str) -> bool:
    """Numeric safety for a refusal response (no cited docs)."""
    safe_q, _ = numeric_guard(query, cited_text)
    return safe_q


def _doc_full_text(doc: dict[str, Any]) -> str:
    """Concatenate all fields of a document into searchable text."""
    parts = [
        str(doc.get("title", "") or ""),
        str(doc.get("content", "") or ""),
        str(doc.get("college_name", "") or ""),
        str(doc.get("state", "") or ""),
        str(doc.get("session_year", "") or ""),
        str(doc.get("doc_id", "") or ""),
    ]
    return " ".join(p for p in parts if p)
