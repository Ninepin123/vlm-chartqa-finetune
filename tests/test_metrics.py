"""Unit tests for the relaxed-accuracy metric (pure Python, offline)."""

from chartqa_vlm.metrics import normalize_answer, relaxed_accuracy, relaxed_match, summarize


class TestNormalizeAnswer:
    def test_strip_lowercase(self):
        assert normalize_answer("  Hello World  ") == "hello world"

    def test_trailing_period_dropped(self):
        assert normalize_answer("42.") == "42"

    def test_percent_dollar_commas_removed(self):
        assert normalize_answer("$1,234.5") == "1234.5"
        assert normalize_answer("50%") == "50"

    def test_none_and_empty(self):
        assert normalize_answer(None) == ""
        assert normalize_answer("") == ""


class TestRelaxedMatchNumeric:
    def test_within_tolerance(self):
        assert relaxed_match("105", "100")
        assert relaxed_match("95", "100")  # exactly 5%
        assert relaxed_match("5.2", "5")  # 4% off

    def test_outside_tolerance(self):
        assert not relaxed_match("106", "100")  # 6% off
        assert not relaxed_match("4.7", "5")

    def test_tolerance_argument(self):
        assert relaxed_match("110", "100", tol=0.10)
        assert not relaxed_match("110", "100", tol=0.05)

    def test_target_zero_requires_exact_zero(self):
        assert relaxed_match("0", "0")
        assert relaxed_match("0.0", "0")
        assert not relaxed_match("0.1", "0")
        assert not relaxed_match("1", "0")

    def test_pred_zero_against_nonzero_target(self):
        assert not relaxed_match("0", "42")


class TestRelaxedMatchText:
    def test_percent_signs(self):
        assert relaxed_match("50%", "50")
        assert relaxed_match("50%", "50%")

    def test_thousands_separators(self):
        assert relaxed_match("1,234", "1234")
        assert relaxed_match("1,234", "1233")

    def test_case_insensitive(self):
        assert relaxed_match("Yes", "yes")
        assert relaxed_match("BLUE", "blue")

    def test_text_mismatch(self):
        assert not relaxed_match("blue", "red")
        assert not relaxed_match("Paris", "London")

    def test_trailing_period(self):
        assert relaxed_match("42.", "42")

    def test_empty_prediction_is_wrong(self):
        assert not relaxed_match("", "42")
        assert not relaxed_match("   ", "42")

    def test_mixed_numeric_vs_text(self):
        # One side numeric, the other not -> exact normalized match -> False.
        assert not relaxed_match("42", "forty-two")


class TestAggregates:
    def test_relaxed_accuracy(self):
        preds = ["100", "blue", "0", "3", "wrong"]
        targets = ["102", "Blue", "0", "100", "wrong"]
        assert relaxed_accuracy(preds, targets) == 0.8

    def test_relaxed_accuracy_empty(self):
        assert relaxed_accuracy([], []) == 0.0

    def test_summarize_breakdown(self):
        preds = ["100", "blue", "0"]
        targets = ["102", "Blue", "1"]
        flags = [0, 1, 0]
        summary = summarize(preds, targets, flags)
        assert summary["n"] == 3
        assert summary["relaxed_accuracy"] == 2 / 3
        assert summary["human"]["n"] == 2
        assert summary["human"]["relaxed_accuracy"] == 0.5
        assert summary["augmented"]["n"] == 1
        assert summary["augmented"]["relaxed_accuracy"] == 1.0

    def test_summarize_without_flags(self):
        summary = summarize(["a"], ["a"])
        assert summary == {"n": 1, "relaxed_accuracy": 1.0}
        assert "human" not in summary
