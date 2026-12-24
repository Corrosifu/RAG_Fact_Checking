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
from rag_fact_checking.textutils import content_terms
from rag_fact_checking.verifier import aggregate_verdict

S, R, N = Verdict.SUPPORTED, Verdict.REFUTED, Verdict.NOT_ENOUGH_INFO

# current   : the shipped rule (a conflict between windows means NOT_ENOUGH_INFO)
# strongest : the class with the highest probability over all windows wins, no conflict rule
# margin    : like strongest, but the score is the gap between the two classes
# top1      : only the first stored window counts, i.e. the one sharing most terms with the claim
#             (windows are stored in that order). This is NOT a reranker's top-1: for that, use
#             the ``rerank1`` window filter.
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


# --------------------------------------------------------------------------- window filters
#
# The shipped evidence selection keeps any window sharing two content terms with the claim. These
# filters re-select among the windows a run already recorded, so they can only *remove* windows:
# they say whether a stricter selection helps, not whether a different retrieval or chunking would.

FILTERS = ("none", "top1doc", "overlap40", "top1doc+overlap40", "rerank1", "rerank2", "rerank3")
MIN_OVERLAP_FRACTION = 0.4


def filter_record(record: dict[str, Any], name: str) -> dict[str, Any]:
    """A copy of the record keeping only the windows the filter accepts."""
    if name not in FILTERS:
        raise ValueError(f"unknown filter {name!r}; use one of {FILTERS}")
    windows = record["windows"]
    if name.startswith("rerank"):
        keep = int(name.removeprefix("rerank"))
        if windows and "rerank" not in windows[0]:
            raise ValueError("records carry no rerank scores; run `rerank-records` first")
        windows = sorted(windows, key=lambda w: -w["rerank"])[:keep]
    if "top1doc" in name:
        top = (record.get("retrieved") or [None])[0]
        windows = [w for w in windows if w["doc_id"] == top]
    if "overlap40" in name:
        terms = content_terms(record["claim"])
        windows = [
            w
            for w in windows
            if terms and len(terms & content_terms(w["text"])) / len(terms) >= MIN_OVERLAP_FRACTION
        ]
    return {**record, "windows": windows}


def apply_filter(records: Sequence[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [filter_record(r, name) for r in records] if name != "none" else list(records)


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
    else:  # top1: the first window only
        first = probs[0]
        side, score = (
            (S, first["entailment"])
            if first["entailment"] >= first["contradiction"]
            else (R, first["contradiction"])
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


def mean_precision_at_coverage(
    points: Sequence[dict[str, Any]], targets: Sequence[float]
) -> float | None:
    """Mean of the precision at each coverage target; ``None`` if a target cannot be reached.

    Unlike the area under the curve, it is computed on the same coverage values for every rule,
    so rules that reach different coverage ranges stay comparable.
    """
    values = [precision_at_coverage(points, t) for t in targets]
    return None if any(v is None for v in values) else sum(values) / len(values)  # type: ignore[arg-type]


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
    """Compare every rule on the same records: operating point and precision at coverage."""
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
            "mean_precision_cov_0.2_0.4": _r(mean_precision_at_coverage(points, (0.2, 0.3, 0.4))),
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


# --------------------------------------------------------------------------- calibration
#
# A threshold read off the curve of the claims it is evaluated on is optimistic. The protocol
# below keeps the two apart: the operating point is chosen on one set of claims (the SciFact
# *train* split, which the zero-shot verifiers have never seen) and applied unchanged to another
# (the validation split), where coverage and precision are then measured.

STRATEGIES = ("current", "strongest", "classwise")


def claim_scores(probs: Sequence[Probs]) -> tuple[float, float]:
    """Highest entailment and highest contradiction probability over a claim's windows."""
    if not probs:
        return 0.0, 0.0
    return max(p["entailment"] for p in probs), max(p["contradiction"] for p in probs)


def classwise_verdict(ent: float, con: float, t_support: float, t_refute: float) -> Verdict:
    """The stronger class wins, but only if it clears *its own* threshold."""
    side, score, threshold = (S, ent, t_support) if ent >= con else (R, con, t_refute)
    return side if score >= threshold else N


def candidate_predictions(
    strategy: str, probs: Sequence[Sequence[Probs]], grid: Sequence[float] = DEFAULT_THRESHOLDS
) -> dict[tuple[float, ...], list[Verdict]]:
    """Verdicts of every claim for every threshold setting a strategy can take."""
    if strategy == "current":
        return {(t,): [decide(p, "current", t) for p in probs] for t in grid}
    scores = [claim_scores(p) for p in probs]
    if strategy == "strongest":
        return {(t, t): [classwise_verdict(e, c, t, t) for e, c in scores] for t in grid}
    if strategy == "classwise":
        return {
            (ts, tr): [classwise_verdict(e, c, ts, tr) for e, c in scores]
            for ts in grid
            for tr in grid
        }
    raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")


def select_params(
    gold: Sequence[Verdict],
    candidates: dict[tuple[float, ...], list[Verdict]],
    target_coverage: float,
) -> tuple[tuple[float, ...], dict[str, Any]] | None:
    """The setting with the best precision among those that answer at least the target share.

    Ties go to the higher coverage, then to the first setting in grid order, i.e. the lowest
    thresholds of a plateau of equivalent settings: that lands on the edge of the plateau, so a
    threshold chosen this way is fragile for claims whose score sits right on it.
    ``None`` when no setting reaches the target.
    """
    best = None
    for params, pred in candidates.items():
        point = curve_point(gold, pred, 0.0, full=False)
        if point["precision"] is None or point["coverage"] < target_coverage:
            continue
        key = (point["precision"], point["coverage"])
        if best is None or key > best[0]:
            best = (key, params, point)
    return None if best is None else (best[1], best[2])


def predict_with(
    strategy: str, params: tuple[float, ...], probs: Sequence[Sequence[Probs]]
) -> list[Verdict]:
    """Apply a threshold setting chosen elsewhere."""
    if strategy == "current":
        return [decide(p, "current", params[0]) for p in probs]
    return [classwise_verdict(*claim_scores(p), *params) for p in probs]


def _reject_shared_claims(
    train: Sequence[dict[str, Any]], validation: Sequence[dict[str, Any]]
) -> None:
    """Thresholds chosen on claims that are also reported on would make the result optimistic."""
    ids_tr = {r["claim_id"] for r in train if "claim_id" in r}
    shared = ids_tr & {r["claim_id"] for r in validation if "claim_id" in r}
    if shared:
        raise ValueError(
            f"{len(shared)} claim ids appear in both the selection and the reporting records "
            f"(e.g. {sorted(shared)[:3]}): choose thresholds on claims that are not reported on"
        )


def transfer(
    train: Sequence[dict[str, Any]],
    validation: Sequence[dict[str, Any]],
    targets: Sequence[float] = (0.3, 0.5),
    reps: int = 500,
    grid: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Choose thresholds on ``train`` for a coverage target, report them on ``validation``."""
    _reject_shared_claims(train, validation)
    g_tr = [Verdict(r["gold"]) for r in train]
    g_va = [Verdict(r["gold"]) for r in validation]
    p_tr = [window_probs(r) for r in train]
    p_va = [window_probs(r) for r in validation]
    n = len(validation)
    candidates = {st: candidate_predictions(st, p_tr, grid) for st in STRATEGIES}
    out: dict[str, Any] = {"train_claims": len(train), "validation_claims": n, "targets": {}}
    for target in targets:
        rows: dict[str, Any] = {}
        val_preds: dict[str, list[Verdict]] = {}
        for st in STRATEGIES:
            chosen = select_params(g_tr, candidates[st], target)
            if chosen is None:
                rows[st] = None
                continue
            params, train_point = chosen
            pred = predict_with(st, params, p_va)
            val_preds[st] = pred
            point = curve_point(g_va, pred, 0.0)

            def stat(idx, pred=pred):
                return curve_point(g_va, pred, 0.0, idx, False)["precision"]

            rows[st] = {
                "params": list(params),
                "train": {k: _r(train_point[k]) for k in ("coverage", "precision")},
                "validation": {
                    k: _r(point[k]) for k in ("coverage", "precision", "accuracy", "macro_f1")
                },
                "precision_ci95": bootstrap_ci(stat, n, reps),
            }
        base = val_preds.get("current")
        for st, row in rows.items():
            if row is None or st == "current" or base is None:
                continue

            def diff(idx, pred=val_preds[st], base=base):
                a = curve_point(g_va, pred, 0.0, idx, False)["precision"]
                b = curve_point(g_va, base, 0.0, idx, False)["precision"]
                return None if a is None or b is None else a - b

            row["precision_minus_current_ci95"] = bootstrap_ci(diff, n, reps)
        out["targets"][str(target)] = rows
    return out


def compare_filters(
    train: Sequence[dict[str, Any]],
    validation: Sequence[dict[str, Any]],
    filters: Sequence[str] = FILTERS,
    strategies: Sequence[str] = ("current", "classwise"),
    targets: Sequence[float] = (0.3, 0.5),
    reps: int = 500,
    grid: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """For each window filter and strategy: thresholds chosen on train, precision on validation.

    The difference to the ``none`` filter (same strategy, same target) is a paired bootstrap on
    the validation claims. Windows are also counted, since fewer windows is also less compute.
    """
    _reject_shared_claims(train, validation)
    g_tr = [Verdict(r["gold"]) for r in train]
    g_va = [Verdict(r["gold"]) for r in validation]
    n = len(validation)
    preds: dict[tuple[str, str, float], list[Verdict]] = {}
    out: dict[str, Any] = {"validation_claims": n, "filters": {}}
    for f in filters:
        tr, va = apply_filter(train, f), apply_filter(validation, f)
        p_tr = [window_probs(r) for r in tr]
        p_va = [window_probs(r) for r in va]
        entry: dict[str, Any] = {
            "mean_windows": round(sum(len(p) for p in p_va) / n, 2),
            "no_window": sum(1 for p in p_va if not p),
            "results": {},
        }
        for st in strategies:
            cands = candidate_predictions(st, p_tr, grid)
            for target in targets:
                chosen = select_params(g_tr, cands, target)
                if chosen is None:
                    entry["results"][f"{st}@{target}"] = None
                    continue
                params, _ = chosen
                pred = predict_with(st, params, p_va)
                preds[(f, st, target)] = pred
                pt = curve_point(g_va, pred, 0.0)
                entry["results"][f"{st}@{target}"] = {
                    "params": list(params),
                    "coverage": _r(pt["coverage"]),
                    "precision": _r(pt["precision"]),
                    "accuracy": _r(pt["accuracy"]),
                    "macro_f1": _r(pt["macro_f1"]),
                }
        out["filters"][f] = entry
    for f in filters:
        if f == "none":
            continue
        for key, res in out["filters"][f]["results"].items():
            st, target = key.split("@")
            base = preds.get(("none", st, float(target)))
            mine = preds.get((f, st, float(target)))
            if res is None or base is None or mine is None:
                continue

            def diff(idx, a=mine, b=base):
                x = curve_point(g_va, a, 0.0, idx, False)["precision"]
                y = curve_point(g_va, b, 0.0, idx, False)["precision"]
                return None if x is None or y is None else x - y

            res["precision_minus_none_ci95"] = bootstrap_ci(diff, n, reps)
    return out


def _r(v: Any) -> Any:
    return round(v, 4) if isinstance(v, float) else v
