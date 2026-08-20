"""A tiny, dependency-free RAG pipeline instrumented span by span.

The five spans of a RAG trace:
  query -> embedding -> retrieval -> context -> generation

The embedding model is a deterministic bag-of-words hasher and the
"LLM" is an extractive generator, so the pipeline runs offline and the
observability layer — not model quality — stays the focus. Swap real
models in behind the same @observe boundaries.
"""

import hashlib
import math
import re
from tracing import observe, _current_trace

CORPUS = [
    "Prompt caching stores the key and value vectors from prefill so that "
    "a repeated prefix is billed at roughly ten percent of the input rate.",
    "A trace captures the entire journey of a request while spans are the "
    "individual operations inside it, all linked by one trace id.",
    "Retrieval quality problems usually come from bad chunking, low "
    "relevance scores, or a wrong top-k setting in the vector database.",
    "The generation step is usually the longest and most expensive span, "
    "so log input tokens, output tokens, and latency for cost tracking.",
    "Component-level evaluation attaches different metrics to the "
    "retriever, the context builder, and the generator separately.",
    "Drift means an AI system degrades over time; span-level metrics let "
    "you catch it early and tune each component independently.",
]

_DIM = 64


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _embed(text: str) -> list[float]:
    vec = [0.0] * _DIM
    for tok in _tokenize(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@observe("embedding")
def embed_query(query: str) -> list[float]:
    vec = _embed(query)
    trace = _current_trace.get()
    if trace:
        trace.span("embedding").metadata.update(
            tokens=len(_tokenize(query)), dim=_DIM)
    return vec


@observe("retrieval")
def retrieve(query_vec: list[float], top_k: int = 3) -> list[dict]:
    scored = sorted(
        ({"chunk": c, "score": _cosine(query_vec, _embed(c))} for c in CORPUS),
        key=lambda d: d["score"], reverse=True)[:top_k]
    trace = _current_trace.get()
    if trace:
        trace.span("retrieval").metadata.update(
            top_k=top_k, scores=[round(d["score"], 3) for d in scored])
    return scored


@observe("context")
def build_context(query: str, hits: list[dict]) -> str:
    context = "\n".join(h["chunk"] for h in hits)
    prompt = (f"Answer using only the context.\n<context>\n{context}\n"
              f"</context>\nQuestion: {query}")
    trace = _current_trace.get()
    if trace:
        trace.span("context").metadata.update(
            context_tokens=len(_tokenize(context)))
    return prompt


@observe("generation")
def generate(prompt: str, query: str) -> str:
    # Extractive "LLM": return the context sentence most similar to the query.
    context_part = prompt.split("<context>\n")[1].split("\n</context>")[0]
    sentences = context_part.split("\n")
    qv = _embed(query)
    best = max(sentences, key=lambda s: _cosine(qv, _embed(s)))
    trace = _current_trace.get()
    if trace:
        trace.span("generation").metadata.update(
            input_tokens=len(_tokenize(prompt)),
            output_tokens=len(_tokenize(best)))
    return best


def answer(query: str, top_k: int = 3) -> str:
    """Full pipeline: embed -> retrieve -> assemble context -> generate."""
    vec = embed_query(query)
    hits = retrieve(vec, top_k=top_k)
    prompt = build_context(query, hits)
    return generate(prompt, query)
