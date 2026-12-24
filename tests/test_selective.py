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


def test_top1_rule_uses_only_the_first_window_unlike_strongest():
    # windows are stored most relevant first; the second one is more decisive but is ignored
    windows = [p(0.65, 0.1), p(0.1, 0.9)]
    assert selective.decide(windows, "top1", 0.6) == S
    assert selective.decide(windows, "strongest", 0.6) == R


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


def test_precision_at_coverage_and_its_mean_over_fixed_targets():
    preds = selective.predictions(PROBS, "strongest", [0.5, 0.9])
    pts = selective.curve(GOLD, preds)
    assert selective.precision_at_coverage(pts, 0.5) == 1.0
    assert selective.precision_at_coverage(pts, 1.0) == 0.75
    assert selective.precision_at_coverage(pts, 1.1) is None
    assert selective.mean_precision_at_coverage(pts, (0.5, 1.0)) == pytest.approx((1.0 + 0.75) / 2)
    assert selective.mean_precision_at_coverage(pts, (0.5, 1.1)) is None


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


def test_classwise_verdict_applies_the_threshold_of_the_winning_class():
    assert selective.classwise_verdict(0.7, 0.1, 0.6, 0.9) == S
    assert selective.classwise_verdict(0.1, 0.8, 0.6, 0.9) == N  # refuting needs 0.9
    assert selective.classwise_verdict(0.1, 0.95, 0.6, 0.9) == R
    assert selective.classwise_verdict(0.0, 0.0, 0.1, 0.1) == N


def test_select_params_takes_the_most_precise_setting_that_meets_the_coverage():
    gold = [S, S, R, N]
    cands = {
        (0.5,): [S, S, R, S],  # coverage 1.0, precision 0.75
        (0.9,): [S, N, N, N],  # coverage 0.25, precision 1.0
        (0.7,): [S, S, N, N],  # coverage 0.5, precision 1.0
    }
    assert selective.select_params(gold, cands, 0.5)[0] == (0.7,)
    assert selective.select_params(gold, cands, 0.2)[0] == (0.7,)  # tie on precision: more coverage
    assert selective.select_params(gold, cands, 1.1) is None


def test_transfer_picks_thresholds_on_train_and_reports_them_on_validation():
    def rec(gold, ent, con):
        return {
            "experiment": "end_to_end",
            "gold": gold,
            "windows": [
                {
                    "entailment": ent,
                    "contradiction": con,
                    "neutral": 1 - ent - con,
                    "text": "w",
                    "doc_id": "d",
                    "chunk_id": "d#0",
                }
            ],
        }

    train = [
        rec("SUPPORTED", 0.9, 0.0),
        rec("SUPPORTED", 0.8, 0.1),
        rec("NOT_ENOUGH_INFO", 0.0, 0.7),
        rec("REFUTED", 0.0, 0.95),
    ]
    val = [
        rec("SUPPORTED", 0.85, 0.0),
        rec("NOT_ENOUGH_INFO", 0.0, 0.6),
        rec("REFUTED", 0.0, 0.97),
        rec("SUPPORTED", 0.7, 0.2),
    ]
    out = selective.transfer(train, val, targets=(0.5,), reps=20)
    row = out["targets"]["0.5"]
    assert out["train_claims"] == 4 and out["validation_claims"] == 4
    # on train the wrong answer is the 0.7 refutation: a refute threshold above it is chosen
    assert row["classwise"]["params"][1] > 0.7
    assert row["classwise"]["validation"]["precision"] == 1.0
    assert "precision_minus_current_ci95" in row["classwise"]


def _rec(claim, windows, retrieved):
    return {"claim": claim, "gold": "SUPPORTED", "retrieved": retrieved, "windows": windows}


def _win(doc, text):
    return {
        "doc_id": doc,
        "chunk_id": doc + "#0",
        "text": text,
        "entailment": 0.9,
        "contradiction": 0.0,
        "neutral": 0.1,
    }


def test_window_filters_keep_top_document_and_enough_claim_terms():
    rec = _rec(
        "Quantization reduces transformer memory footprint",
        [
            _win("a", "Quantization reduces transformer memory footprint considerably."),
            _win("a", "Unrelated sentence about cooking."),
            _win("b", "Quantization of transformer weights."),
        ],
        ["a", "b"],
    )
    assert len(selective.filter_record(rec, "none")["windows"]) == 3
    top = selective.filter_record(rec, "top1doc")["windows"]
    assert {w["doc_id"] for w in top} == {"a"} and len(top) == 2
    ov = selective.filter_record(rec, "overlap40")["windows"]
    assert [w["doc_id"] for w in ov] == [
        "a",
        "b",
    ]  # the cooking sentence goes, "b" keeps 2 of 4 terms
    both = selective.filter_record(rec, "top1doc+overlap40")["windows"]
    assert len(both) == 1
    with pytest.raises(ValueError):
        selective.filter_record(rec, "nope")


def test_compare_filters_reports_difference_to_no_filter():
    good = _rec("alpha beta gamma delta", [_win("a", "alpha beta gamma delta holds")], ["a"])
    train = [good] * 4
    val = [good] * 4
    out = selective.compare_filters(
        train, val, filters=("none", "top1doc"), targets=(0.5,), strategies=("strongest",), reps=20
    )
    assert out["filters"]["none"]["mean_windows"] == 1.0
    assert "precision_minus_none_ci95" in out["filters"]["top1doc"]["results"]["strongest@0.5"]


def test_rerank_scores_are_added_once_per_pair_and_filter_keeps_the_best():
    from rag_fact_checking.evaluation import rerank

    calls = []

    def score(pairs):
        calls.extend(pairs)
        return [float(len(text)) for _, text in pairs]  # longer window = "more relevant"

    rec = _rec("claim", [_win("a", "short"), _win("a", "a much longer window")], ["a"])
    out = rerank.add_rerank_scores([rec, rec], score)
    assert len(calls) == 2  # the shared pairs are scored once
    assert [w["rerank"] for w in out[0]["windows"]] == [5.0, 20.0]
    best = selective.filter_record(out[0], "rerank1")["windows"]
    assert [w["text"] for w in best] == ["a much longer window"]
    with pytest.raises(ValueError):
        selective.filter_record(rec, "rerank1")
