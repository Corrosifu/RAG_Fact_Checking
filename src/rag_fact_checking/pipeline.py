"""High-level entry point tying retrieval, generation and verification together."""

from __future__ import annotations

from time import perf_counter

from rag_fact_checking.answer_check import check_answer
from rag_fact_checking.config import Settings
from rag_fact_checking.embeddings import build_embedder
from rag_fact_checking.generation import NO_EVIDENCE, Generator, build_generator
from rag_fact_checking.retriever import HybridRetriever
from rag_fact_checking.schemas import Answer, FactCheckResult, Hit, Source
from rag_fact_checking.verifier import (
    Verifier,
    build_verifier,
    explain_verdict,
    to_evidence_sentences,
    verify_claim,
)


class VerifierNotConfigured(RuntimeError):
    """Fact-checking requested but RAGFC_VERIFIER is 'none'."""


class NotAClaim(ValueError):
    """The text to fact-check is a question: nothing can support or contradict it."""


def to_source(hit: Hit, snippet_chars: int = 240) -> Source:
    text = " ".join(hit.chunk.text.split())
    snippet = text if len(text) <= snippet_chars else text[: snippet_chars - 1].rstrip() + "…"
    return Source(hit.chunk.doc_id, hit.chunk.title, hit.chunk.id, round(hit.score, 4), snippet)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: Generator,
        verifier: Verifier | None = None,
        top_k: int = 5,
        max_new_tokens: int = 256,
        nli_threshold: float = 0.6,
        verify_answers: bool = True,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.verifier = verifier
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.nli_threshold = nli_threshold
        self.verify_answers = verify_answers

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGPipeline":
        settings = settings or Settings.from_env()
        retriever = HybridRetriever.from_settings(settings, build_embedder(settings))
        return cls(
            retriever,
            build_generator(settings),
            build_verifier(settings),
            top_k=settings.top_k,
            max_new_tokens=settings.max_new_tokens,
            nli_threshold=settings.nli_threshold,
            verify_answers=settings.verify_answers,
        )

    def ask(self, query: str, top_k: int | None = None, verify: bool | None = None) -> Answer:
        """Answer ``query``; when a verifier is configured, also check each answer sentence.

        ``verify`` overrides the ``verify_answers`` setting for this call. Verification is
        skipped when there is no verifier or the answer is the "no evidence" fallback.
        """
        return self.ask_timed(query, top_k, verify)[0]

    def ask_timed(
        self, query: str, top_k: int | None = None, verify: bool | None = None
    ) -> tuple[Answer, dict[str, float]]:
        """Like :meth:`ask`, also returning the seconds spent in each stage.

        The keys are ``retrieve``, ``generate`` and ``verify`` (0.0 when verification is skipped).
        """
        start = perf_counter()
        hits = self.retriever.retrieve(query, top_k or self.top_k)
        retrieved = perf_counter()
        text = self.generator.generate(query, hits, max_new_tokens=self.max_new_tokens)
        generated = perf_counter()
        should_verify = self.verify_answers if verify is None else verify
        checks = []
        verify_seconds = 0.0
        if should_verify and self.verifier is not None and text != NO_EVIDENCE:
            checks = check_answer(text, hits, self.verifier, self.nli_threshold)
            verify_seconds = perf_counter() - generated
        timings = {
            "retrieve": retrieved - start,
            "generate": generated - retrieved,
            "verify": verify_seconds,
        }
        return Answer(text, [to_source(h) for h in hits], checks), timings

    def fact_check(self, claim: str, top_k: int | None = None) -> FactCheckResult:
        return self.fact_check_timed(claim, top_k)[0]

    def fact_check_timed(
        self, claim: str, top_k: int | None = None
    ) -> tuple[FactCheckResult, dict[str, float]]:
        """Like :meth:`fact_check`, also returning the seconds of ``retrieve`` and ``verify``."""
        if self.verifier is None:
            raise VerifierNotConfigured(
                "Fact-checking needs an NLI model: set RAGFC_VERIFIER=nli "
                "(requires the 'ml' extra)."
            )
        # The NLI model would score a question, but badly (HealthFC macro-F1: 0.33 instead of 0.71).
        if claim.rstrip().endswith("?"):
            raise NotAClaim("Fact-checking needs a statement, not a question: rephrase it.")
        start = perf_counter()
        hits = self.retriever.retrieve(claim, top_k or self.top_k)
        retrieved = perf_counter()
        verdict, confidence, premises, probs = verify_claim(
            claim, hits, self.verifier, self.nli_threshold
        )
        result = FactCheckResult(
            claim,
            verdict,
            explain_verdict(verdict, probs, self.nli_threshold),
            round(confidence, 4),
            [to_source(h) for h in hits],
            to_evidence_sentences(premises, probs, self.nli_threshold),
        )
        return result, {"retrieve": retrieved - start, "verify": perf_counter() - retrieved}
