"""Component-level metrics attached to individual spans.

Each metric targets one span of the RAG trace and returns a score in
[0, 1] plus a pass/fail against its threshold. This is what makes the
difference between "the answer was bad" and "retrieval pulled the wrong
chunks" observable.
"""

import re
from dataclasses import dataclass

from tracing import Trace


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class MetricResult:
    metric: str
    span: str
    score: float
    threshold: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.score >= self.threshold


class Metric:
    """Base class. Subclasses declare a target span and a threshold."""

    name = "metric"
    span = "span"
    threshold = 0.5

    def evaluate(self, trace: Trace, case: dict) -> MetricResult:
        raise NotImplementedError


class RetrievalRelevance(Metric):
    """Fraction of retrieved chunks sharing vocabulary with the query."""

    name = "retrieval-relevance"
    span = "retrieval"
    threshold = 0.65

    def evaluate(self, trace, case):
        hits = trace.span("retrieval").output or []
        q = _tokens(case["query"])
        overlaps = [len(q & _tokens(h["chunk"])) / max(len(q), 1) for h in hits]
        score = sum(1 for o in overlaps if o > 0.15) / max(len(overlaps), 1)
        return MetricResult(self.name, self.span, score, self.threshold,
                            detail=f"chunk overlaps={[round(o, 2) for o in overlaps]}")


class ContextRecall(Metric):
    """Did the assembled context contain the expected evidence terms?"""

    name = "context-recall"
    span = "context"
    threshold = 0.6

    def evaluate(self, trace, case):
        prompt = trace.span("context").output or ""
        expected = _tokens(" ".join(case["expected_terms"]))
        found = expected & _tokens(prompt)
        score = len(found) / max(len(expected), 1)
        return MetricResult(self.name, self.span, score, self.threshold,
                            detail=f"{len(found)}/{len(expected)} expected terms in context")


class AnswerFaithfulness(Metric):
    """Fraction of answer vocabulary grounded in the assembled context."""

    name = "answer-faithfulness"
    span = "generation"
    threshold = 0.9

    def evaluate(self, trace, case):
        answer = trace.span("generation").output or ""
        context = trace.span("context").output or ""
        a, c = _tokens(answer), _tokens(context)
        score = len(a & c) / max(len(a), 1)
        return MetricResult(self.name, self.span, score, self.threshold,
                            detail=f"{len(a & c)}/{len(a)} answer tokens grounded")


class AnswerRelevance(Metric):
    """Does the final answer carry the expected terms for the query?"""

    name = "answer-relevance"
    span = "generation"
    threshold = 0.5

    def evaluate(self, trace, case):
        answer = _tokens(trace.span("generation").output or "")
        expected = _tokens(" ".join(case["expected_terms"]))
        score = len(answer & expected) / max(len(expected), 1)
        return MetricResult(self.name, self.span, score, self.threshold,
                            detail=f"{len(answer & expected)}/{len(expected)} expected terms in answer")


DEFAULT_METRICS = [RetrievalRelevance(), ContextRecall(),
                   AnswerFaithfulness(), AnswerRelevance()]
