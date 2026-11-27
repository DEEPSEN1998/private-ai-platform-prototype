"""
tests/test_numeric_guard.py

Unit tests for app.numeric_guard.

Tests cover:
- Queries with explicit currency assertions → contains_numeric_assertion = True
- Pure question queries               → contains_numeric_assertion = False
- Decimal and comma-formatted amounts
- extract_query_numbers accuracy
- verify_numbers_in_text: number present / absent in document text
- numeric_guard high-level: safe path and warning path
"""

import pytest

from app.numeric_guard import (
    contains_numeric_assertion,
    extract_query_numbers,
    numeric_guard,
    verify_numbers_in_text,
)


# ---------------------------------------------------------------------------
# contains_numeric_assertion
# ---------------------------------------------------------------------------

class TestContainsNumericAssertion:
    def test_rupees_assertion(self):
        assert contains_numeric_assertion("Is the fee 1,20,000 rupees?") is True

    def test_rs_abbreviation(self):
        assert contains_numeric_assertion("Fee is Rs. 85000 per year.") is True

    def test_inr_uppercase(self):
        assert contains_numeric_assertion("Fee of INR 150000") is True

    def test_lakh_word(self):
        assert contains_numeric_assertion("More than 2 lakhs?") is True

    def test_more_than_pattern(self):
        assert contains_numeric_assertion("Is it more than Rs 50000?") is True

    def test_less_than_pattern(self):
        assert contains_numeric_assertion("less than 90000 rupees") is True

    def test_pure_question_no_assertion(self):
        """'What is the fee?' — no specific number asserted."""
        assert contains_numeric_assertion("What is the tuition fee for 2025-26?") is False

    def test_year_alone_not_assertion(self):
        """Years like 2025-26 should not trigger numeric assertion."""
        assert contains_numeric_assertion("Tell me about 2025-26 fees.") is False

    def test_empty_string(self):
        assert contains_numeric_assertion("") is False

    def test_decimal_rupees(self):
        assert contains_numeric_assertion("Fee is Rs. 1,20,000.50 per annum") is True


# ---------------------------------------------------------------------------
# extract_query_numbers
# ---------------------------------------------------------------------------

class TestExtractQueryNumbers:
    def test_single_number(self):
        result = extract_query_numbers("fee is 85000 per year")
        assert 85000 in result

    def test_multiple_numbers(self):
        result = extract_query_numbers("min 50000 max 150000")
        assert 50000 in result
        assert 150000 in result

    def test_year_not_extracted_as_fee(self):
        result = extract_query_numbers("fees for 2025-26 session")
        assert 2025 not in result
        assert 2026 not in result

    def test_no_numbers(self):
        result = extract_query_numbers("What is the fee?")
        assert result == []

    def test_comma_formatted_number(self):
        # Comma-formatted numbers are tricky; we capture bare digits
        result = extract_query_numbers("Rs 1,20,000")
        # After stripping commas: 120000 or individual segments; at minimum 120000
        assert any(n >= 1000 for n in result)


# ---------------------------------------------------------------------------
# verify_numbers_in_text
# ---------------------------------------------------------------------------

class TestVerifyNumbersInText:
    DOC_TEXT = "The tuition fee for 2025-26 is Rs. 1,20,000 per year including hostel."

    def test_number_present(self):
        result = verify_numbers_in_text([120000], self.DOC_TEXT)
        assert result[120000] is True

    def test_number_absent(self):
        result = verify_numbers_in_text([999999], self.DOC_TEXT)
        assert result[999999] is False

    def test_multiple_numbers_mixed(self):
        result = verify_numbers_in_text([120000, 500000], self.DOC_TEXT)
        assert result[120000] is True
        assert result[500000] is False

    def test_empty_numbers_list(self):
        result = verify_numbers_in_text([], self.DOC_TEXT)
        assert result == {}


# ---------------------------------------------------------------------------
# numeric_guard (high-level)
# ---------------------------------------------------------------------------

class TestNumericGuard:
    def test_safe_query_no_assertion(self):
        safe, warning = numeric_guard("What is the tuition fee?", "fee is 50000 rupees")
        assert safe is True
        assert warning == ""

    def test_asserted_number_found_in_docs(self):
        safe, warning = numeric_guard(
            "Is the fee Rs 50000?",
            "The annual fee is 50000 rupees",
        )
        # Number is present in doc → safe
        assert safe is True

    def test_asserted_number_not_in_docs(self):
        safe, warning = numeric_guard(
            "Is the fee 2,50,000 rupees?",
            "The annual fee is 85000 rupees",
        )
        # 250000 is NOT in the doc text
        assert safe is False
        assert "could not be verified" in warning

    def test_warning_mentions_unverified_number(self):
        _, warning = numeric_guard(
            "More than 300000 rupees?",
            "fee is 85000 rupees",
        )
        assert "300000" in warning or "300" in warning or "could not be verified" in warning
