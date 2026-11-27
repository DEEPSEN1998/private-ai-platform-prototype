"""
app/numeric_guard.py

Numeric guard for retrieval-grounded, template responses.

Goal: prevent unsupported fee/bond figures.

Two checks are performed against the *actual cited document contents*:

1. QUERY assertion check — if the user query asserts a specific numeric
   value (e.g. "Is the fee ₹2,50,000?", "fee is Rs 85000", "more than
   INR 1,00,000"), every asserted number must be verifiable in the cited
   documents, otherwise a warning is returned (numeric_safe = False).

2. ANSWER check — every fee-like number in the FINAL answer must appear
   in the actual cited document text (numeric faithfulness).

Indian number formats are supported:
  - ₹2,50,000 / Rs 2,50,000 / INR 2,50,000
  - Indian comma grouping  2,50,000  1,20,000  40,00,000
  - Western comma grouping 250,000
  - 'X lakh' / 'X lakhs' → X * 100,000
  - 'X crore' / 'X crores' → X * 10,000,000

Design note: purely heuristic rule-based module — no ML needed.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Regex building blocks
# ---------------------------------------------------------------------------

# A number token, plain or comma-formatted (Indian 2-3 digit grouping or
# Western 3-digit grouping), optional decimal part.
_NUM_STR = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"

# Currency markers — note '₹' is NOT a regex word character.
_CURRENCY = r"(?:₹|\brs\b\.?|\binr\b|\brupees?\b)"

# Patterns that indicate a query/answer carries a specific numeric assertion
_NUMERIC_ASSERTION_PATTERNS = [
    # number followed by currency word: 1,20,000 rupees / 85000 Rs / 2 lakhs
    re.compile(r"(?:" + _NUM_STR + r")\s*" + _CURRENCY, re.IGNORECASE),
    # currency word followed by number: Rs 85000 / INR 150000 / ₹2,50,000
    re.compile(_CURRENCY + r"\s*(?:" + _NUM_STR + r")", re.IGNORECASE),
    # number followed by lakh/crore (with optional currency prefix)
    re.compile(r"(?:" + _NUM_STR + r")\s*(?:lakhs?|crores?)\b", re.IGNORECASE),
    # rupee symbol + number (no word boundary before '₹')
    re.compile(r"₹\s*(?:" + _NUM_STR + r")"),
    re.compile(r"\bfee\s+(?:is|was|will\s+be|of)\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
    re.compile(r"\bcharges?\s+(?:is|are|was|were|of)\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
    re.compile(r"\bmore\s+than\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
    re.compile(r"\bless\s+than\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
    re.compile(r"\bgreater\s+than\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
    re.compile(r"\bat\s+least\s+(?:(?:rs\.?|inr|₹)\s*)?\d", re.IGNORECASE),
]

# Pattern to extract comma-formatted Indian/Western numbers or plain >= 4 digits.
# Boundaries avoid matching inside longer digit runs (e.g. inside '2025-26').
_COMMA_NUMBER_PATTERN = re.compile(
    r"(?<![\d,])((?:\d{1,3}(?:,\d{2,3})+)|\d{4,})(?![\d,])"
)

# 'X lakh(s)' / 'X crore(s)' multipliers (X may itself be comma-formatted)
_LAKH_CRORE_PATTERN = re.compile(
    r"(?<![\d,])((?:\d{1,3}(?:,\d{2,3})+)|\d+(?:\.\d+)?)\s*(lakhs?|crores?)\b",
    re.IGNORECASE,
)

# Session-year span e.g. 2025-26 / 2026-27 (must NOT count as a fee number)
_SESSION_YEAR_PATTERN = re.compile(r"\b(20\d{2})\s*[-–/]\s*(?:\d{2}|\d{4})\b")


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def contains_numeric_assertion(query: str) -> bool:
    """
    Return True if *query* appears to assert a specific numeric value
    (e.g. "Is the fee 1,20,000 rupees?", "fee is ₹2,50,000") rather than
    merely asking for a number ("What is the fee?").

    Session years alone (2025-26 / 2026-27) do NOT count as assertions.
    """
    if not query:
        return False
    for pattern in _NUMERIC_ASSERTION_PATTERNS:
        if pattern.search(query):
            return True
    return False


def _strip_session_years(text: str) -> str:
    """Remove session-year spans so '2025-26' is not read as numbers."""
    return _SESSION_YEAR_PATTERN.sub(" ", text)


def extract_query_numbers(query: str) -> list[int]:
    """
    Extract integers (plain or comma-formatted Indian/Western style) from
    *query*. Returns values >= 1000 only (plausible fee/bond amounts).

    Session years (2020–2035) are skipped. 'X lakh(s)'/'X crore(s)' are
    converted to absolute amounts. Indian number format such as ₹2,50,000
    is handled.
    """
    if not query:
        return []

    results: list[int] = []

    # First handle lakh/crore multipliers on a scrubbed copy.
    scrubbed = _strip_session_years(query)
    lakh_spans: list[tuple[int, int]] = []
    for m in _LAKH_CRORE_PATTERN.finditer(scrubbed):
        try:
            base = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        multiplier = 100_000 if m.group(2).lower().startswith("lakh") else 10_000_000
        value = int(round(base * multiplier))
        if value >= 1000 and not (2020 <= value <= 2035):
            results.append(value)
        lakh_spans.append(m.span())

    # Remove matched lakh/crore spans so base number is not double counted.
    def _in_span(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in lakh_spans)

    for m in _COMMA_NUMBER_PATTERN.finditer(scrubbed):
        if _in_span(m.start(1), m.end(1)):
            continue
        try:
            value = int(m.group(1).replace(",", ""))
        except ValueError:
            continue
        # Skip session years (2020–2035); keep plausible fee / bond amounts
        if value >= 1000 and not (2020 <= value <= 2035):
            results.append(value)

    return results


def _number_present(n: int, text_no_commas: str) -> bool:
    """
    Check whether integer *n* appears as a standalone number in
    *text_no_commas* (commas already stripped). Optional trailing decimals
    (e.g. '.00', '.50') are tolerated. 'n' inside a longer digit run does
    not count.
    """
    # Word boundary before; not inside a longer digit run. Trailing
    # sentence punctuation / optional decimals are tolerated.
    pattern = re.compile(r"\b" + str(n) + r"(?![\d])")
    return bool(pattern.search(text_no_commas))


def verify_numbers_in_text(numbers: list[int], text: str) -> dict[int, bool]:
    """
    For each number in *numbers*, check whether it appears in *text*
    (commas in *text* are ignored; Indian/Western grouping accepted;
    optional trailing decimals tolerated).
    """
    text_no_commas = text.replace(",", "")
    result: dict[int, bool] = {}
    for n in numbers:
        result[n] = _number_present(int(n), text_no_commas)
    return result


# ---------------------------------------------------------------------------
# Final-answer numeric validation
# ---------------------------------------------------------------------------

_CITATION_SPAN_RE = re.compile(r"`[^`]*`")
_CITATION_LABEL_RE = re.compile(r"citation:\s*\S+", re.IGNORECASE)


def _strip_citations(answer_text: str) -> str:
    """Remove backticked citation spans and 'citation: X' labels."""
    body = _CITATION_SPAN_RE.sub(" ", answer_text)
    body = _CITATION_LABEL_RE.sub(" ", body)
    return body


def answer_numbers_supported(answer_text: str, cited_text: str) -> bool:
    """
    Numeric faithfulness: every fee-like number in *answer_text* (excluding
    citation spans) must appear in *cited_text* (actual cited documents).
    """
    body = _strip_citations(answer_text)
    numbers = extract_query_numbers(body)
    if not numbers:
        return True
    verification = verify_numbers_in_text(numbers, cited_text)
    return all(verification.values())


def answer_numeric_guard(answer_text: str, cited_text: str) -> tuple[bool, str]:
    """
    Validate numbers in the FINAL answer against the actual cited document
    contents. Returns (safe, warning).
    """
    body = _strip_citations(answer_text)
    numbers = extract_query_numbers(body)
    if not numbers:
        return True, ""
    verification = verify_numbers_in_text(numbers, cited_text)
    unverified = [n for n, found in verification.items() if not found]
    if unverified:
        warn = (
            "⚠️  The following figure(s) in the answer could not be verified "
            f"against the cited documents: {unverified}. "
            "Please check the official notice for the exact amount."
        )
        return False, warn
    return True, ""


# ---------------------------------------------------------------------------
# High-level guard
# ---------------------------------------------------------------------------

def numeric_guard(query_or_answer: str, retrieved_text: str) -> tuple[bool, str]:
    """
    High-level guard.

    Two usage modes (identical mechanics):

    * ``numeric_guard(query, cited_text)`` — if the query asserts a numeric
      value NOT found in the cited document text → (False, warning).
    * ``numeric_guard(final_answer, cited_text)`` — if a fee-like number in
      the final answer is NOT found in the actual cited document contents
      → (False, warning).

    Parameters
    ----------
    query_or_answer : str
        Raw user query OR final answer text.
    retrieved_text : str
        Concatenated text of the actual cited documents.

    Returns
    -------
    (safe: bool, warning_message: str)
    """
    text = query_or_answer or ""

    # Numbers in the text itself must be verifiable against cited contents.
    # For a bare query that merely asks for a number ("What is the fee?")
    # nothing needs verifying.
    numbers = extract_query_numbers(_strip_citations(text))

    if not numbers:
        # Fall back to assertion-pattern detection for cases like '1 lakh'
        # where extraction returned nothing but an assertion is present.
        if contains_numeric_assertion(text):
            # asserted value below extraction threshold — cannot verify a
            # specific figure; only flag if a number can actually be found
            return True, ""
        return True, ""

    verification = verify_numbers_in_text(numbers, retrieved_text)
    unverified = [n for n, found in verification.items() if not found]

    if unverified:
        warn = (
            "⚠️  The following figure(s) could not be verified in the "
            f"cited documents: {unverified}. "
            "Please check the official notice for the exact amount."
        )
        return False, warn

    return True, ""


# ---------------------------------------------------------------------------
# Numeric assertion truth evaluation (for negative/positive answers)
# ---------------------------------------------------------------------------

_MORE_THAN_RE = re.compile(
    r"(?:more\s+than|greater\s+than|higher\s+than|at\s+least|≥|>)", re.IGNORECASE
)
_LESS_THAN_RE = re.compile(
    r"(?:less\s+than|lower\s+than|at\s+most|≤|<)", re.IGNORECASE
)
_TUITION_RE = re.compile(
    r"tuition\s+fee[^.\d₹]{0,30}(?:₹|rs\.?|inr)?\s*((?:\d{1,3}(?:,\d{2,3})+)|\d+)",
    re.IGNORECASE,
)


def _clean_num(s: str) -> int | None:
    try:
        return int(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def _asserted_number_near(text: str, start: int, end: int) -> int | None:
    """Find the numeric value in *text* associated with a comparison span."""
    # number immediately following the comparator phrase
    tail = text[end:end + 40]
    m = re.search(r"(?:₹|rs\.?|inr)?\s*((?:\d{1,3}(?:,\d{2,3})+)|\d+)", tail, re.IGNORECASE)
    if m:
        return _clean_num(m.group(1))
    # number immediately preceding
    head = text[max(0, start - 40):start]
    ms = list(re.finditer(r"((?:\d{1,3}(?:,\d{2,3})+)|\d+)", head))
    if ms:
        return _clean_num(ms[-1].group(1))
    return None


def evaluate_numeric_assertion(query: str, cited_text: str) -> bool | None:
    """
    Best-effort truth evaluation of a numeric assertion against cited text.

    Returns True (supported/true), False (contradicted/false), or None
    (cannot be determined reliably).

    Handles:
      * equality-style assertions of a specific figure (number must appear
        in cited text), and
      * simple 'more than' / 'less than' / 'at least' / 'at most'
        comparisons against the tuition fee stated in cited text.
    """
    if not query or not cited_text:
        return None

    # --- comparison assertions (more than / less than ...) ---
    for comp_re, want_greater in ((_MORE_THAN_RE, True), (_LESS_THAN_RE, False)):
        m = comp_re.search(query)
        if m:
            asserted = _asserted_number_near(query, m.start(), m.end())
            if asserted is None:
                continue
            # referent: tuition fee amount in cited text
            tm = _TUITION_RE.search(cited_text.replace("₹", ""))
            actual = _clean_num(tm.group(1)) if tm else None
            if actual is None:
                continue
            return (actual > asserted) if want_greater else (actual < asserted)

    # --- equality-style assertion of a specific figure ---
    numbers = extract_query_numbers(query)
    if numbers:
        verification = verify_numbers_in_text(numbers, cited_text)
        if all(verification.values()):
            return True
        return False

    return None
