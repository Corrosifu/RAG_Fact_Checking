"""Fine-tuning loop: micro-batches must give the same update as the whole batch."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from rag_fact_checking.training.finetune import finetune  # noqa: E402
from rag_fact_checking.training.pairs import Pair  # noqa: E402

WORDS = [
    "the",
    "cat",
    "sat",
    "on",
    "mat",
    "dog",
    "ran",
    "in",
    "park",
    "a",
    "is",
    "not",
    "and",
    "big",
    "small",
    "red",
    "blue",
]


def _tiny_model(path):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    path.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
    labels = {0: "contradiction", 1: "entailment", 2: "neutral"}
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        hidden_dropout_prob=0.0,  # dropout would draw different masks per micro-batch
        attention_probs_dropout_prob=0.0,
        classifier_dropout=0.0,
        id2label=labels,
        label2id={v: k for k, v in labels.items()},
    )
    import torch

    torch.manual_seed(0)
    BertForSequenceClassification(config).save_pretrained(path)


def _pairs():
    labels = ["entailment", "neutral", "neutral", "contradiction", "neutral", "entailment"]
    texts = [
        ("the cat sat on the mat", "a cat is on the mat"),
        ("the dog ran in the park", "a big dog is red"),
        ("a red cat and a blue dog", "the cat is small"),
        ("the cat is not big", "a big cat sat"),
        ("the mat is blue", "a dog ran"),
        ("a small dog ran in the park", "a dog ran in a park"),
        ("the cat sat", "a cat sat"),
    ]
    return [Pair(p, c, labels[i % len(labels)]) for i, (p, c) in enumerate(texts)]


def _weights(model_dir):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _train(tmp_path, name, micro):
    out = tmp_path / name
    # batch of 4 on 7 pairs: a full batch, then a short one (3 pairs) with its own weights
    finetune(
        str(tmp_path / "base"),
        _pairs(),
        out,
        lambda ckpt: 0.0,
        epochs=2,
        batch_size=4,
        micro_batch_size=micro,
        max_len=32,
        seed=0,
        log=lambda m: None,
    )
    return _weights(out / "epoch-2")


def test_micro_batches_give_the_same_update_as_the_whole_batch(tmp_path):
    _tiny_model(tmp_path / "base")
    whole = _train(tmp_path, "whole", None)
    for micro in (2, 1):
        parts = _train(tmp_path, f"micro{micro}", micro)
        for key, value in whole.items():
            assert parts[key].allclose(value, atol=1e-5), (micro, key)


def test_micro_batch_size_must_fit_in_the_batch(tmp_path):
    _tiny_model(tmp_path / "base")
    with pytest.raises(ValueError, match="micro_batch_size"):
        _train(tmp_path, "bad", 8)
