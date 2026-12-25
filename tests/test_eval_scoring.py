import pytest

from app.evals.dataset import LABELS, ticket_triage
from app.evals.scoring import is_exact, is_lenient, normalise, percentile, summarise


@pytest.mark.parametrize("out", ["refund", "Refund", " refund. ", '"refund"', "`refund`", "**Refund**", "refund\n"])
def test_exact_accepts_formatting_noise_only(out):
    assert is_exact(out, "refund")


@pytest.mark.parametrize("out", ["I think this is a refund issue.", "refund or billing", "refunds", "", None, "not refund"])
def test_exact_rejects_anything_else(out):
    assert not is_exact(out, "refund")


def test_lenient_needs_exactly_the_expected_label_as_a_whole_word():
    L = LABELS
    assert is_lenient("I think this is a refund issue.", "refund", L)
    assert not is_lenient("refund or billing", "refund", L)  # hedging is not an answer
    assert not is_lenient("This is about refunds", "refund", L)  # 'refunds' is not the word 'refund'
    assert not is_lenient("shipping", "refund", L) and not is_lenient("", "refund", L)


def test_normalise_collapses_whitespace_and_case():
    assert normalise("  A \n  B ") == "a b" and normalise(None) == ""


def test_percentile_matches_postgres_definition():
    assert percentile([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 0.5) == 55
    assert percentile([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 0.95) == pytest.approx(95.5)
    assert percentile([5], 0.95) == 5 and percentile([], 0.5) is None


def rec(v, m, exact, lenient=None, error=None, lat=10.0, cost=0.5, fallback=False):
    return {"version": v, "model": m, "exact": exact, "lenient": exact if lenient is None else lenient, "error": error,
            "latency_ms": lat, "tokens": 10, "cost_inr": cost, "fallback": fallback}


def test_summary_counts_errors_as_wrong_and_excludes_them_from_latency():
    rows = summarise([rec(1, "a", True, lat=10), rec(1, "a", False, error="http_503", lat=9999), rec(1, "a", True, lat=30)])["rows"]
    (row,) = rows
    assert row["n"] == 3 and row["errors"] == 1 and row["exact_accuracy"] == round(2 / 3, 4)
    assert row["latency_p50_ms"] == 20.0 and row["tokens"] == 30 and row["cost_inr"] == 1.5


def test_winner_prefers_accuracy_then_cost_and_reports_ties():
    s = summarise([rec(1, "a", True, cost=2), rec(2, "a", True, cost=1), rec(2, "b", False, cost=0)])
    assert s["winner"] == {"version": 2, "model": "a", "exact_accuracy": 1.0, "tie": False}
    tie = summarise([rec(1, "a", True), rec(2, "a", True)])
    assert tie["winner"]["tie"] is True and tie["winner"]["version"] == 1
    assert s["exact_accuracy_by_version"] == {"1": 1.0, "2": 0.5}


def test_dataset_is_25_balanced_unique_and_prefix_balanced():
    items = ticket_triage()
    assert len(items) == 25 and len({i.id for i in items}) == 25 and len({i.input for i in items}) == 25
    assert {i.expected for i in items} == set(LABELS)
    assert [i.expected for i in items[:5]] == LABELS  # any prefix of 5 covers every label
    assert sum(1 for i in items if any("\u0900" <= c <= "\u097f" for c in i.input)) >= 2  # includes Hindi
