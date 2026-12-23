import pytest

from rag_fact_checking.evaluation import selective
from rag_fact_checking.schemas import Verdict

S, R, N = Verdict.SUPPORTED, Verdict.REFUTED, Verdict.NOT_ENOUGH_INFO


def p(ent, con):
    return {"entailment": ent, "contradiction": con, "neutral": round(1 - ent - con, 6)}


def test_current_rule_is_the_shipped_aggregation_conflict_means_abstain():
    assert selective.decide([p(0.9, 0.05)], "current", 0.6) == S
    assert selective.decide([p(0.9, 0.05), p(0.05, 0.9)], "current", 0.6) == N


def test_strongest_rule_has_no_conflict_rule():
    # same windows: the shipped rule abstains, "strongest" lets the larger probability win
    windows = [p(0.9, 0.05), p(0.05, 0.8)]
    assert selective.decide(windows, "current", 0.6) == N
    assert selective.decide(windows, "strongest", 0.6) == S


def test_margin_rule_scores_the_gap_between_classes():
    assert selective.decide([p(0.7, 0.25)], "margin", 0.6) == N  # gap 0.45 < 0.6
    assert selective.decide([p(0.95, 0.02)], "margin", 0.6) == S


def test_top1_rule_uses_only_the_most_decisive_window():
    windows = [p(0.65, 0.1), p(0.1, 0.9)]
    assert selective.decide(windows, "top1", 0.6) == R


def test_no_window_and_unknown_rule():
    assert selective.decide([], "strongest", 0.5) == N
    with pytest.raises(ValueError):
        selective.decide([p(0.9, 0.0)], "nope", 0.5)


GOLD = [S, S, R, N]
PROBS = [[p(0.95, 0.0)], [p(0.7, 0.1)], [p(0.0, 0.9)], [p(0.8, 0.0)]]  # last one answered wrongly


def test_curve_precision_rises_and_coverage_falls_with_the_threshold():
    preds = selective.predictions(PROBS, "strongest", [0.5, 0.9])
    low, high = selective.curve(GOLD, preds)
    assert low["coverage"] == 1.0 and low["precision"] == 0.75  # 3 of 4 answers right
    assert high["coverage"] == 0.5 and high["precision"] == 1.0  # only the two surest answers


def test_precision_at_coverage_and_area():
    preds = selective.predictions(PROBS, "strongest", [0.5, 0.9])
    pts = selective.curve(GOLD, preds)
    assert selective.precision_at_coverage(pts, 0.5) == 1.0
    assert selective.precision_at_coverage(pts, 1.0) == 0.75
    assert selective.precision_at_coverage(pts, 1.1) is None
    assert selective.area_under_precision_coverage(pts) == pytest.approx(0.5 * (1.0 + 0.75) / 2)


def test_a_threshold_that_answers_nothing_has_no_precision():
    point = selective.curve_point(GOLD, [N] * 4, 0.99)
    assert point["coverage"] == 0.0 and point["precision"] is None


def test_ece_is_zero_when_confidence_matches_accuracy():
    assert selective.ece([0.5, 0.5, 0.5, 0.5], [True, True, False, False]) == 0.0
    assert selective.ece([1.0, 1.0], [False, False]) == 1.0
    assert selective.ece([], []) == 0.0


def test_bootstrap_is_deterministic_and_paired_difference_of_equal_stats_is_zero():
    def stat(idx):
        return sum(i % 2 for i in idx) / len(idx)

    assert selective.bootstrap_ci(stat, 20, 200, seed=3) == selective.bootstrap_ci(
        stat, 20, 200, seed=3
    )
    assert selective.bootstrap_ci(lambda idx: stat(idx) - stat(idx), 20, 50) == (0.0, 0.0)


def test_analyse_and_records_roundtrip(tmp_path):
    records = [
        {
            "experiment": "end_to_end",
            "gold": g.value,
            "windows": [
                {
                    "entailment": pr["entailment"],
                    "contradiction": pr["contradiction"],
                    "neutral": pr["neutral"],
                    "text": "w",
                    "doc_id": "d",
                    "chunk_id": "d#0",
                }
                for pr in probs
            ],
        }
        for g, probs in zip(GOLD, PROBS, strict=True)
    ] + [{"experiment": "oracle", "gold": "SUPPORTED", "windows": []}]
    path = tmp_path / "r.jsonl"
    selective.save_records(records, path)
    loaded = selective.load_records(path, "end_to_end")
    assert len(loaded) == 4
    out = selective.analyse(loaded, targets=(0.5,), reps=20)
    assert set(out["rules"]) == set(selective.RULES)
    assert out["rules"]["current"]["precision_at_coverage"]["0.5"]["minus_current_ci95"] is None
    # at 0.6 all four scores clear the threshold: everything is answered, one answer is wrong
    ref = out["rules"]["strongest"]["at_reference"]
    assert ref["coverage"] == 1.0 and ref["precision"] == 0.75
