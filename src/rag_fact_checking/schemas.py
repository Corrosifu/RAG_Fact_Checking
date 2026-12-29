"""Plain data containers shared across the package."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Document:
    """A source document (e.g. one arXiv paper) before chunking."""

    id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A contiguous passage of a document."""

    id: str  # "<doc_id>#<position>"
    doc_id: str
    position: int
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its score and provenance."""

    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


@dataclass(frozen=True)
class Source:
    """Citation-friendly view of a hit, safe to serialise."""

    doc_id: str
    title: str
    chunk_id: str
    score: float
    snippet: str


@dataclass(frozen=True)
class Premise:
    """A short evidence window (a few sentences) extracted from a retrieved chunk."""

    text: str
    doc_id: str
    title: str
    chunk_id: str


@dataclass(frozen=True)
class EvidenceSentence:
    """A premise with the NLI probabilities it received against the claim."""

    text: str
    doc_id: str
    title: str
    chunk_id: str
    entailment: float
    contradiction: float
    neutral: float
    stance: str  # "supports" | "contradicts" | "neutral"


@dataclass(frozen=True)
class SentenceCheck:
    """Verification of one sentence of a generated answer against the retrieved evidence."""

    sentence: str
    status: str  # "supported" | "contradicted" | "unsupported"
    confidence: float
    evidence: EvidenceSentence | None = None  # strongest sentence behind the status


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source]
    checks: list[SentenceCheck] = field(default_factory=list)  # empty = not verified

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"


class Reason(str, Enum):
    """Why a verdict was given; tells the three kinds of NOT_ENOUGH_INFO apart."""

    SUPPORTING_EVIDENCE = "supporting_evidence"
    CONTRADICTING_EVIDENCE = "contradicting_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"  # strong passages on both sides
    INCONCLUSIVE_EVIDENCE = "inconclusive_evidence"  # related passages, none strong enough
    NO_RELATED_PASSAGE = "no_related_passage"  # no retrieved passage was worth judging


@dataclass(frozen=True)
class FactCheckResult:
    claim: str
    verdict: Verdict
    reason: Reason
    confidence: float
    evidence: list[Source]
    evidence_sentences: list[EvidenceSentence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["verdict"] = self.verdict.value
        out["reason"] = self.reason.value
        return out
