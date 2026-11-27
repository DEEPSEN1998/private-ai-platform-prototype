"""Extra tests: Indian number formats, final-answer numeric validation,
and false numeric assertions producing a correct negative."""

from app.numeric_guard import (
    answer_numeric_guard,
    answer_numbers_supported,
    contains_numeric_assertion,
    evaluate_numeric_assertion,
    extract_query_numbers,
    numeric_guard,
    verify_numbers_in_text,
)

DOC = "Tuition fee: INR 2,50,000 per annum. Session 2025-26. Bond amount: ₹1,00,000."


# --- Indian number formats -------------------------------------------------

def test_rupee_symbol_assertion_detected():
    assert contains_numeric_assertion("Is the fee ₹2,50,000?") is True

def test_rupee_symbol_extracted():
    assert extract_query_numbers("fee ₹2,50,000 per year") == [250000]

def test_rs_indian_commas_extracted():
    assert extract_query_numbers("fee Rs. 2,50,000") == [250000]
    assert extract_query_numbers("fee Rs 2,50,000") == [250000]
    assert extract_query_numbers("fee Rs.2,50,000") == [250000]

def test_inr_indian_commas_extracted():
    assert extract_query_numbers("fee INR 2,50,000") == [250000]
    assert extract_query_numbers("fee INR2,50,000") == [250000]

def test_indian_grouping_verified_in_text():
    assert verify_numbers_in_text([250000], "INR 2,50,000 per annum")[250000] is True
    assert verify_numbers_in_text([120000], "Rs. 1,20,000")[120000] is True
    assert verify_numbers_in_text([4000000], "INR 40,00,000 (Forty Lakhs)")[4000000] is True
    assert verify_numbers_in_text([100000], "₹1,00,000")[100000] is True

def test_western_grouping_verified():
    assert verify_numbers_in_text([250000], "250,000")[250000] is True

def test_unsupported_number_not_verified():
    assert verify_numbers_in_text([250000], "fee is 85,000")[250000] is False


# --- numeric guard on final answer ----------------------------------------

def test_guard_query_safe_with_indian_format():
    safe, _ = numeric_guard("Is the tuition fee ₹2,50,000?", DOC)
    assert safe is True

def test_guard_query_unsupported_indian_format():
    safe, warning = numeric_guard("Is the tuition fee ₹9,99,999?", DOC)
    assert safe is False and "could not be verified" in warning

def test_answer_numbers_supported_indian():
    assert answer_numbers_supported("Tuition is INR 2,50,000 per annum.", DOC) is True
    assert answer_numbers_supported("Tuition is ₹2,50,000.", DOC) is True

def test_answer_numbers_unsupported():
    assert answer_numbers_supported("Tuition is INR 9,99,999.", DOC) is False

def test_answer_numeric_guard_final_answer():
    safe, _ = answer_numeric_guard("Tuition is INR 2,50,000.", DOC)
    assert safe is True
    safe, warning = answer_numeric_guard("Tuition is INR 9,99,999.", DOC)
    assert safe is False and "could not be verified" in warning

def test_citation_ids_not_treated_as_numbers():
    body = "Tuition is INR 2,50,000. citation: `FEE-2500-99`"
    assert answer_numbers_supported(body, DOC) is True


# --- false numeric assertions → correct negative ---------------------------

def test_false_equality_assertion():
    assert evaluate_numeric_assertion("Tuition is INR 9,99,999?", DOC) is False

def test_true_equality_assertion():
    assert evaluate_numeric_assertion("Tuition is INR 2,50,000?", DOC) is True

def test_false_more_than_assertion():
    assert evaluate_numeric_assertion("Is tuition fee more than INR 5,00,000?", DOC) is False

def test_true_more_than_assertion():
    assert evaluate_numeric_assertion("Is tuition fee more than INR 2,00,000?", DOC) is True

def test_false_less_than_assertion():
    assert evaluate_numeric_assertion("Is tuition fee less than INR 2,00,000?", DOC) is False
