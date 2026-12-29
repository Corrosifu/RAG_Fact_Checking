"""Claim verification against retrieved evidence using an NLI model.

The decision rule (:func:`aggregate_verdict`) is pure and model-free so it can be
unit-tested; :class:`NLIVerifier` supplies per-passage entailment probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from rag_fact_checking.config import Settings
from rag_fact_checking.schemas import EvidenceSentence, Hit, Premise, Reason, Verdict
from rag_fact_checking.textutils import (
    clean_text,
    content_terms,
    drop_reference_neighbourhood,
    is_prose,
    split_sentences,
    strip_title,
)

Probs = Mapping[str, float]  # keys: "entailment", "contradiction", "neutral"


class Verifier(Protocol):
    def entailment_probs(self, claim: str, premises: Sequence[Premise]) -> list[Probs]: ...


def select_premises(
    claim: str,
    hits: Sequence[Hit],
    max_premises: int = 8,
    window_words: int = 60,
    min_overlap: int = 2,
) -> list[Premise]:
    """Pick short evidence windows (a few sentences) that actually talk about the claim.

    NLI models are trained on short premises: feeding a whole 200-word PDF chunk (with
    references and headings) makes them hallucinate contradictions. Windows that share
    fewer than ``min_overlap`` content terms with the claim are dropped, so unrelated
    passages can neither support nor refute it.
    """
    claim_terms = content_terms(claim)
    need = min(min_overlap, len(claim_terms))
    if need == 0:
        return []
    scored: list[tuple[int, int, int, Premise]] = []
    seen: set[str] = set()
    for h_idx, hit in enumerate(hits):
        text = strip_title(clean_text(hit.chunk.text), hit.chunk.title)
        window: list[str] = []
        sentences = [s for s in drop_reference_neighbourhood(split_sentences(text)) if is_prose(s)]
        sentences.append("")
        for sent in sentences:
            if window and (
                not sent or sum(len(w.split()) for w in window) + len(sent.split()) > window_words
            ):
                premise = " ".join(window)
                overlap = len(claim_terms & content_terms(premise))
                if overlap >= need and premise.lower() not in seen:
                    seen.add(premise.lower())
                    origin = Premise(premise, hit.chunk.doc_id, hit.chunk.title, hit.chunk.id)
                    scored.append((overlap, -h_idx, -len(scored), origin))
                window = []
            if sent:
                window.append(sent)
    scored.sort(reverse=True)
    return [p for *_, p in scored[:max_premises]]


def aggregate_verdict(
    per_passage: Sequence[Probs], threshold: float = 0.6
) -> tuple[Verdict, float]:
    """Combine per-passage NLI probabilities into one verdict.

    Decision rule:

    * only entailment clears ``threshold``  -> SUPPORTED
    * only contradiction clears it          -> REFUTED
    * both clear it (conflicting evidence)  -> NOT_ENOUGH_INFO: a small NLI model often
      attributes a sentence about *another* method to the claim, so refusing to pick a
      side beats refuting a true claim on a 0.01 margin.
    * neither clears it                     -> NOT_ENOUGH_INFO
    """
    if not per_passage:
        return Verdict.NOT_ENOUGH_INFO, 0.0
    ent = max(p.get("entailment", 0.0) for p in per_passage)
    con = max(p.get("contradiction", 0.0) for p in per_passage)
    if ent >= threshold and con >= threshold:
        return Verdict.NOT_ENOUGH_INFO, 1.0 - abs(ent - con)
    if ent >= threshold:
        return Verdict.SUPPORTED, ent
    if con >= threshold:
        return Verdict.REFUTED, con
    return Verdict.NOT_ENOUGH_INFO, 1.0 - max(ent, con)


def explain_verdict(verdict: Verdict, per_passage: Sequence[Probs], threshold: float) -> Reason:
    """Why :func:`aggregate_verdict` answered ``verdict`` on these probabilities."""
    if verdict is Verdict.SUPPORTED:
        return Reason.SUPPORTING_EVIDENCE
    if verdict is Verdict.REFUTED:
        return Reason.CONTRADICTING_EVIDENCE
    if not per_passage:
        return Reason.NO_RELATED_PASSAGE
    if max(p.get("entailment", 0.0) for p in per_passage) >= threshold:
        return Reason.CONFLICTING_EVIDENCE  # entailment alone would have been SUPPORTED
    return Reason.INCONCLUSIVE_EVIDENCE


# Models fine-tuned on fact-checking data name their classes after the verdict, not after NLI.
LABEL_ALIASES = {
    "support": "entailment",
    "supports": "entailment",
    "supported": "entailment",
    "refute": "contradiction",
    "refutes": "contradiction",
    "refuted": "contradiction",
    "contradict": "contradiction",
    "contradicts": "contradiction",
    "nei": "neutral",
    "not_enough_info": "neutral",
    "not enough info": "neutral",
}


def normalise_labels(id2label: dict[Any, Any]) -> list[str]:
    """Class names in id order, mapped onto entailment / contradiction / neutral.

    Raises when the classes cannot be recognised: ``aggregate_verdict`` reads probabilities by
    these names, so a model with ``LABEL_0``-style classes would otherwise answer NOT_ENOUGH_INFO
    to everything without any error.
    """
    labels = []
    for _, v in sorted(id2label.items(), key=lambda kv: int(kv[0])):
        name = str(v).lower()
        labels.append(LABEL_ALIASES.get(name, name))
    if len(set(labels)) != len(labels):
        # Two classes mapped onto one name would overwrite each other's probability.
        raise ValueError(f"two classes map to the same NLI name: {labels}")
    if "entailment" not in labels or "contradiction" not in labels:
        raise ValueError(
            f"cannot tell which class is entailment/contradiction in {labels}; "
            f"add the names to LABEL_ALIASES"
        )
    return labels


class NLIVerifier:
    def __init__(self, model_name: str, token: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "transformers/torch are not installed. Run: pip install 'rag-fact-checking[ml]'"
            ) from exc
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        # Some checkpoints are stored in half precision and recent transformers keep that dtype;
        # float32 keeps every verifier on the same numerical footing (and CPU kernels support it).
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_name, token=token)
            .float()
            .eval()
        )
        self._labels = normalise_labels(self.model.config.id2label)

    def entailment_probs(  # pragma: no cover - needs model
        self, claim: str, premises: Sequence[Premise]
    ) -> list[Probs]:
        if not premises:
            return []
        enc = self.tokenizer(
            [p.text for p in premises],
            [claim] * len(premises),
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(**enc).logits, dim=-1).tolist()
        return [dict(zip(self._labels, row, strict=True)) for row in probs]


def verify_claim(
    claim: str, hits: Sequence[Hit], verifier: Verifier, threshold: float = 0.6
) -> tuple[Verdict, float, list[Premise], list[Probs]]:
    """Claim + retrieved passages -> verdict, confidence, evidence windows and their probabilities.

    The single code path shared by ``RAGPipeline.fact_check`` and the SciFact benchmark, so the
    benchmark measures exactly what the product does.
    """
    premises = select_premises(claim, hits)
    probs = verifier.entailment_probs(claim, premises) if premises else []
    verdict, confidence = aggregate_verdict(probs, threshold)
    return verdict, confidence, premises, probs


def to_evidence_sentences(
    premises: Sequence[Premise], probs: Sequence[Probs], threshold: float = 0.6
) -> list[EvidenceSentence]:
    """Attach NLI probabilities to premises, strongest signal first.

    A sentence "supports" (or "contradicts") only when its own probability clears the
    threshold; everything else is "neutral" and sorted last.
    """
    out = []
    for prem, pr in zip(premises, probs, strict=True):
        ent, con, neu = (pr.get(k, 0.0) for k in ("entailment", "contradiction", "neutral"))
        stance = "neutral"
        if ent >= threshold and ent >= con:
            stance = "supports"
        elif con >= threshold:
            stance = "contradicts"
        out.append(
            EvidenceSentence(
                prem.text,
                prem.doc_id,
                prem.title,
                prem.chunk_id,
                round(ent, 4),
                round(con, 4),
                round(neu, 4),
                stance,
            )
        )
    return sorted(out, key=lambda e: (e.stance == "neutral", -max(e.entailment, e.contradiction)))


def build_verifier(settings: Settings) -> Verifier | None:
    if settings.verifier == "none":
        return None
    if settings.verifier == "nli":
        return NLIVerifier(settings.verifier_model, settings.hf_token)
    raise ValueError(f"Unknown verifier {settings.verifier!r} (use 'none' or 'nli')")
