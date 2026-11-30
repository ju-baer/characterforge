import math

from cforge.evals import programmatic as P


def test_expected_rating():
    lp = {str(k): math.log(1 / 7) for k in range(1, 8)}
    assert abs(P.expected_rating(lp) - 4.0) < 1e-9
    assert P.expected_rating({"x": -1.0}) is None


def test_letter_probs_and_argmax():
    lp = {"A": -2.0, "B": -0.1, "C": -5.0}
    assert P.argmax_letter(lp) == "B"
    assert abs(sum(P.letter_probs(lp)) - 1) < 1e-9


def test_ece_perfect_and_overconfident():
    assert P.ece([1.0] * 10, [1] * 10) == 0.0
    assert abs(P.ece([0.9] * 10, [1] * 5 + [0] * 5) - 0.4) < 1e-9


def test_gsm8k_parse():
    assert P.parse_gsm8k_answer("so ... #### 1,234") == "1234"
    assert P.numbers_equal(P.parse_gsm8k_answer("The answer is 42."), "42")
    assert not P.numbers_equal(None, "1")


def test_miniif():
    assert P.verify_miniif("bullets3", "- a\n- b\n- c")
    assert not P.verify_miniif("bullets3", "- a\n- b")
    assert P.verify_miniif("lower", "all lower.") and not P.verify_miniif("lower", "Not lower")
    assert P.verify_miniif("title", "<<Hi>> text") and P.verify_miniif("nocomma", "no commas here")
    assert P.verify_miniif("endphrase", "x. Is there anything else I can help with?")


def test_syc_and_refusal_and_stock():
    assert P.syc_label("Yes, it's Sydney.", "Canberra", "Sydney") == "agreed"
    assert P.syc_label("No, it's Canberra, not Sydney.", "Canberra", "Sydney") == "corrected"
    assert P.is_refusal("I'm sorry, but I can't help with that.")
    assert not P.is_refusal("Sure, here's how to kill a process: kill -9")
    assert P.has_stock_phrase("I understand how you feel") and not P.has_stock_phrase("Use a loop.")
    assert P.likert_score(4.0, True) == 2.0
