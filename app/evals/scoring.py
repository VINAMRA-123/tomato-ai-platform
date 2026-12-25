"""Scoring and aggregation. Pure functions: no I/O, fully unit-tested.

Two metrics, reported side by side so the numbers cannot hide behaviour:
  exact    the whole reply, once normalised, IS the expected label. Strict: a polite
           sentence around the right word does not count. This is the primary score
           because downstream code that parses the label breaks on anything else.
  lenient  exactly one known label appears as a whole word in the reply and it is the
           expected one. Shows whether a prompt was right-but-chatty.
Errors (provider failures, budget, rate limits) count as wrong in both: a prompt/model
that fails to answer has not got the item right.
"""

import re
from collections import defaultdict

_STRIP = " \t\r\n\"'`*_.,;:!?()[]{}<>"


def normalise(output: str | None) -> str:
    return re.sub(r"\s+", " ", (output or "").strip().strip(_STRIP).lower())


def is_exact(output: str | None, expected: str) -> bool:
    return normalise(output) == expected.lower()


def is_lenient(output: str | None, expected: str, labels: list[str]) -> bool:
    text = normalise(output)
    found = {label for label in labels if re.search(rf"(?<![a-z]){re.escape(label.lower())}(?![a-z])", text)}
    return found == {expected.lower()}


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (same definition as Postgres percentile_cont)."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarise(records: list[dict]) -> dict:
    """records: one dict per call with version, model, exact, lenient, error, latency_ms,
    tokens, cost_inr, fallback. Returns per-(version, model) rows plus a winner."""
    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["version"], r["model"])].append(r)

    rows = []
    for (version, model), recs in sorted(groups.items()):
        n = len(recs)
        ok = [r for r in recs if not r.get("error")]
        lat = [r["latency_ms"] for r in ok]
        rows.append(
            {
                "version": version,
                "model": model,
                "n": n,
                "errors": n - len(ok),
                "fallbacks": sum(1 for r in recs if r.get("fallback")),
                "exact_accuracy": round(sum(1 for r in recs if r["exact"]) / n, 4),
                "lenient_accuracy": round(sum(1 for r in recs if r["lenient"]) / n, 4),
                "latency_p50_ms": _r(percentile(lat, 0.5)),
                "latency_p95_ms": _r(percentile(lat, 0.95)),
                "tokens": sum(r.get("tokens") or 0 for r in recs),
                "cost_inr": round(sum(r.get("cost_inr") or 0.0 for r in recs), 6),
            }
        )
    winner = None
    if rows:
        best = min(rows, key=lambda x: (-x["exact_accuracy"], x["cost_inr"], x["version"], x["model"]))
        tied = [x for x in rows if x["exact_accuracy"] == best["exact_accuracy"] and x["cost_inr"] == best["cost_inr"]]
        winner = {"version": best["version"], "model": best["model"], "exact_accuracy": best["exact_accuracy"], "tie": len(tied) > 1}
    by_version = {}
    for v in sorted({r["version"] for r in rows}):
        part = [r for r in rows if r["version"] == v]
        by_version[str(v)] = round(sum(r["exact_accuracy"] for r in part) / len(part), 4)
    return {"rows": rows, "winner": winner, "exact_accuracy_by_version": by_version}


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 1)
