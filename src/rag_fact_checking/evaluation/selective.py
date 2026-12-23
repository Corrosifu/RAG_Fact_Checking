"""Offline analysis of the decision rule: precision at a given coverage, not just accuracy.

``run_scifact(..., records=[...])`` stores, for every claim, the evidence windows and their NLI
probabilities. Everything here works on those records, so a decision rule or a threshold can be
compared on the same model outputs without running the model again.

Vocabulary:

* a claim is **answered** when the system returns SUPPORTED or REFUTED, and **abstains** when it
  returns NOT_ENOUGH_INFO;
* **coverage** is the share of claims answered;
* **precision** is the share of answered claims whose verdict is right (a gold NOT_ENOUGH_INFO
  claim that gets an answer counts as wrong).

Sweeping the threshold traces a precision-coverage curve. Reading a precision off that curve at a
coverage chosen on the *same* claims is optimistic: the threshold must be picked on held-out
claims before the number is reported as a result.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rag_fact_checking.evaluation.scifact import classification_report
from rag_fact_checking.schemas import Verdict
from rag_fact_checking.verifier import aggregate_verdict

S, R, N = Verdict.SUPPORTED, Verdict.REFUTED, Verdict.NOT_ENOUGH_INFO

# current   : the shipped rule (a conflict between windows means NOT_ENOUGH_INFO)
# strongest : the class with the highest probability over all windows wins, no conflict rule
# margin    : like strongest, but the score is the gap between the two classes
# top1      : only the single most decisive window is considered
RULES = ("current", "strongest", "margin", "top1")
DEFAULT_THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 20))

Probs = dict[str, float]


def save_records(records: Sequence[dict[str, Any]], path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_records(path: Path | str, experiment: str | None = None) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if experiment is None or r["experiment"] == experiment]


def window_probs(record: dict[str, Any]) -> list[Probs]:
    return [
        {k: w[k] for k in ("entailment", "contradiction", "neutral")} for w in record["windows"]
    ]


def decide(probs: Sequence[Probs], rule: str, threshold: float) -> Verdict:
    """The verdict a rule gives from the per-window probabilities."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")
    if not probs:
        return N
    if rule == "current":
        return aggregate_verdict(probs, threshold)[0]
    ent = max(p["entailment"] for p in probs)
    con = max(p["contradiction"] for p in probs)
    if rule == "strongest":
        side, score = (S, ent) if ent >= con else (R, con)
    elif rule == "margin":
        side, score = (S if ent >= con else R), abs(ent - con)
    else:  # top1
        best = max(probs, key=lambda p: max(p["entailment"], p["contradiction"]))
        side, score = (
            (S, best["entailment"])
            if best["entailment"] >= best["contradiction"]
            else (R, best["contradiction"])
        )
    return side if score >= threshold else N


def predictions(
    probs: Sequence[Sequence[Probs]], rule: str, thresholds: Sequence[float]
) -> dict[float, list[Verdict]]:
    """Verdicts of every claim at every threshold, computed once and reused by the bootstrap."""
    return {t: [decide(p, rule, t) for p in probs] for t in thresholds}


def curve_point(
    gold: Sequence[Verdict],
    pred: Sequence[Verdict],
    threshold: float,
    idx: Sequence[int] | None = None,
    full: bool = True,
) -> dict[str, Any]:
    """Coverage, precision of the answered claims, accuracy and macro-F1 at one threshold.

    ``full=False`` skips accuracy and macro-F1, which the bootstrap does not need.
    """
    ids = range(len(gold)) if idx is None else idx
    g = [gold[i] for i in ids]
    p = [pred[i] for i in ids]
    answered = [(a, b) for a, b in zip(g, p, strict=True) if b != N]
    right = sum(a == b for a, b in answered)
    report = classification_report(g, p) if full else {"accuracy": None, "macro_f1": None}
    return {
        "threshold": threshold,
        "answered": len(answered),
        "coverage": len(answered) / len(g) if g else 0.0,
        "precision": right / len(answered) if answered else None,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
    }


def curve(
    gold: Sequence[Verdict],
    preds: dict[float, list[Verdict]],
    idx: Sequence[int] | None = None,
    full: bool = True,
) -> list[dict[str, Any]]:
    return [curve_point(gold, p, t, idx, full) for t, p in preds.items()]


def precision_at_coverage(points: Sequence[dict[str, Any]], target: float) -> float | None:
    """Best precision among the operating points that answer at least ``target`` of the claims."""
    ok = [p["precision"] for p in points if p["coverage"] >= target and p["precision"] is not None]
    return max(ok) if ok else None


def area_under_precision_coverage(points: Sequence[dict[str, Any]]) -> float:
    """Trapezoid area under precision vs coverage (points without an answer are ignored)."""
    pts = sorted(
        ((p["coverage"], p["precision"]) for p in points if p["precision"] is not None),
        key=lambda x: x[0],
    )
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False))


def ece(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error: gap between stated confidence and observed accuracy."""
    if not confidences:
        return 0.0
    total, n = 0.0, len(confidences)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [
            i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)
        ]
        if members:
            acc = sum(correct[i] for i in members) / len(members)
            conf = sum(confidences[i] for i in members) / len(members)
            total += len(members) / n * abs(acc - conf)
    return total


def bootstrap_ci(
    stat: Callable[[Sequence[int]], float | None],
    n: int,
    reps: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Percentile interval of ``stat`` over claims resampled with replacement.

    ``stat`` receives the resampled claim indices, so a difference between two rules is
    ``lambda idx: stat_a(idx) - stat_b(idx)``: both are computed on the same resample (paired).
    """
    rng = random.Random(seed)
    values = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        v = stat(idx)
        if v is not None:
            values.append(v)
    if len(values) < reps // 2:
        return None
    values.sort()
    lo = values[int(alpha / 2 * len(values))]
    hi = values[min(len(values) - 1, int((1 - alpha / 2) * len(values)))]
    return round(lo, 4), round(hi, 4)


def analyse(
    records: Sequence[dict[str, Any]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    targets: Sequence[float] = (0.3, 0.5),
    reference_threshold: float = 0.6,
    reps: int = 500,
) -> dict[str, Any]:
    """Compare every rule on the same records: operating point, area and precision at coverage."""
    gold = [Verdict(r["gold"]) for r in records]
    probs = [window_probs(r) for r in records]
    n = len(records)
    thresholds = sorted({*thresholds, reference_threshold})
    all_preds = {rule: predictions(probs, rule, thresholds) for rule in RULES}
    out: dict[str, Any] = {"claims": n, "thresholds": list(thresholds), "rules": {}}
    for rule, preds in all_preds.items():
        points = curve(gold, preds)
        ref = curve_point(gold, preds[reference_threshold], reference_threshold)
        entry: dict[str, Any] = {
            "at_reference": {k: _r(v) for k, v in ref.items()},
            "area_precision_coverage": round(area_under_precision_coverage(points), 4),
            "precision_at_coverage": {},
            "curve": [{k: _r(v) for k, v in p.items()} for p in points],
        }
        for target in targets:

            def stat(idx, preds=preds, target=target):
                return precision_at_coverage(curve(gold, preds, idx, False), target)

            def diff(idx, preds=preds, target=target):
                a = precision_at_coverage(curve(gold, preds, idx, False), target)
                b = precision_at_coverage(curve(gold, all_preds["current"], idx, False), target)
                return None if a is None or b is None else a - b

            entry["precision_at_coverage"][str(target)] = {
                "value": _r(precision_at_coverage(points, target)),
                "ci95": bootstrap_ci(stat, n, reps),
                "minus_current_ci95": None if rule == "current" else bootstrap_ci(diff, n, reps),
            }
        out["rules"][rule] = entry
    return out


def _r(v: Any) -> Any:
    return round(v, 4) if isinstance(v, float) else v
