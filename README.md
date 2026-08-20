# rag-component-evals

Component-level tracing and evaluation for a RAG pipeline — see inside the
black box instead of judging only the final answer.

Most LLM evals treat an app as input → output and score the whole thing
end-to-end. When a response is bad, that tells you nothing about whether the
cause was bad retrieval, a bloated context, or a hallucinating generator.
This project instruments each component of a small RAG pipeline with an
`@observe` decorator that records spans — embedding, retrieval, context
assembly, generation — inside a single trace (one trace ID per request),
then attaches a different metric to each component and prints a
span-waterfall plus a per-component pass/fail report.

The pipeline itself is deliberately tiny and dependency-free (hash-based
embeddings, an extractive "generator") so it runs offline and the
observability layer stays the focus. The tracing/eval pattern mirrors the
open-source [DeepEval](https://github.com/confident-ai/deepeval) framework's
component-level evals (see the
[DeepEval docs](https://deepeval.com/docs/evaluation-component-level-llm-evals));
swap real embedding/LLM calls in behind the same `@observe` boundaries.

## Code map

| File | Responsibility |
|---|---|
| `tracing.py` | `Trace`/`Span` data model, the `@observe` decorator (contextvar-scoped), trace lifecycle helpers, ASCII waterfall renderer |
| `rag_pipeline.py` | The instrumented pipeline: `embedding` → `retrieval` → `context` → `generation` spans over a toy corpus, each recording metadata (token counts, top-k scores) |
| `metrics.py` | Component-level metrics, each targeting one span: retrieval relevance, context recall, answer faithfulness, answer relevance |
| `run_evals.py` | Entry point: runs test cases through the pipeline, renders each trace, evaluates all metrics per component, prints the report |

`run_evals.py` starts a trace, calls `rag_pipeline.answer()` (whose
decorated components append spans to the active trace), then hands the
finished trace plus the test case to every metric in `metrics.py`.

## Architecture

```mermaid
flowchart LR
    Q[User query] --> E[embedding span]
    E --> R[retrieval span<br/>top-k over corpus]
    R --> C[context span<br/>prompt assembly]
    C --> G[generation span]
    G --> A[Answer]
    subgraph Trace [one trace ID]
        E; R; C; G
    end
    Trace --> M[Per-component metrics]
    M --> Rep[Component-level report<br/>+ span waterfall]
```

## Run

```bash
python run_evals.py
```

No dependencies beyond the Python 3.10+ standard library.

Note: with the sample corpus, some `retrieval-relevance` checks fail on
purpose — the final answers still look correct while retrieval quietly
pulls marginal chunks. That failure being attributed to the retrieval span
(not the answer) is exactly what component-level evals buy you.
