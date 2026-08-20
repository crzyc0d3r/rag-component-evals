"""Minimal trace/span instrumentation with an @observe decorator.

A Trace captures the entire journey of one request; Spans are the
individual operations inside it (embedding, retrieval, context assembly,
generation). Every span carries the same trace ID, its own timings, and
arbitrary metadata (token counts, scores, model names).

Inspired by the component-level tracing model of DeepEval
(https://github.com/confident-ai/deepeval).
"""

import contextvars
import functools
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Span:
    name: str
    trace_id: str
    start: float
    end: float | None = None
    metadata: dict = field(default_factory=dict)
    output: object = None

    @property
    def duration_ms(self) -> float:
        return ((self.end or time.perf_counter()) - self.start) * 1000


@dataclass
class Trace:
    trace_id: str
    spans: list = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) * 1000

    def span(self, name: str) -> Span | None:
        for s in self.spans:
            if s.name == name:
                return s
        return None


_current_trace: contextvars.ContextVar = contextvars.ContextVar(
    "current_trace", default=None)


def observe(name: str | None = None):
    """Decorator: record the wrapped call as a span in the active trace.

    If no trace is active, a new one is started for the duration of the
    call (so components remain runnable in isolation).
    """
    def wrap(fn):
        span_name = name or fn.__name__

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            trace = _current_trace.get()
            owns_trace = trace is None
            if owns_trace:
                trace = Trace(trace_id=uuid.uuid4().hex[:12],
                              start=time.perf_counter())
                _current_trace.set(trace)
            span = Span(name=span_name, trace_id=trace.trace_id,
                        start=time.perf_counter())
            trace.spans.append(span)
            try:
                result = fn(*args, **kwargs)
                span.output = result
                return result
            finally:
                span.end = time.perf_counter()
                if owns_trace:
                    trace.end = time.perf_counter()
                    _current_trace.set(None)
        inner.__wrapped_span_name__ = span_name
        return inner
    return wrap


def start_trace() -> Trace:
    trace = Trace(trace_id=uuid.uuid4().hex[:12], start=time.perf_counter())
    _current_trace.set(trace)
    return trace


def end_trace() -> Trace:
    trace = _current_trace.get()
    if trace is None:
        raise RuntimeError("no active trace")
    trace.end = time.perf_counter()
    _current_trace.set(None)
    return trace


def render_waterfall(trace: Trace, width: int = 48) -> str:
    """ASCII waterfall: one continuous trace bar with nested spans."""
    lines = [f"Trace {trace.trace_id}  ({trace.duration_ms:.1f} ms)"]
    total = max(trace.end - trace.start, 1e-9)
    for span in trace.spans:
        offset = int((span.start - trace.start) / total * width)
        length = max(int(((span.end or trace.end) - span.start) / total * width), 1)
        bar = " " * offset + "#" * length
        lines.append(f"  {span.name:<12} |{bar:<{width}}| {span.duration_ms:7.2f} ms")
    return "\n".join(lines)
