"""Run component-level evals over the instrumented RAG pipeline.

For each test case: start a trace, run the pipeline, render the span
waterfall, then evaluate every metric against its target span and print
a component-level pass/fail report.

Usage:
    python run_evals.py
"""

from tracing import start_trace, end_trace, render_waterfall
from rag_pipeline import answer
from metrics import DEFAULT_METRICS

TEST_CASES = [
    {
        "name": "prompt-caching-billing",
        "query": "How are cached prefix tokens billed with prompt caching?",
        "expected_terms": ["prompt", "caching", "prefix", "billed",
                           "ten", "percent", "input", "rate"],
    },
    {
        "name": "trace-vs-span",
        "query": "What is the difference between a trace and a span?",
        "expected_terms": ["trace", "journey", "spans", "operations",
                           "trace", "id"],
    },
    {
        "name": "retrieval-failures",
        "query": "Why does retrieval quality degrade in a RAG system?",
        "expected_terms": ["chunking", "relevance", "scores", "top",
                           "vector", "database"],
    },
    {
        "name": "generation-cost",
        "query": "Which span is the most expensive and what should it log?",
        "expected_terms": ["generation", "expensive", "input", "output",
                           "tokens", "latency"],
    },
]


def run() -> int:
    total_pass = total = 0
    for case in TEST_CASES:
        trace = start_trace()
        result = answer(case["query"])
        trace = end_trace()

        print("=" * 72)
        print(f"Case: {case['name']}")
        print(f"  Q: {case['query']}")
        print(f"  A: {result}")
        print()
        print("  " + render_waterfall(trace).replace("\n", "\n  "))
        print()
        print(f"  {'metric':<20} {'span':<11} {'score':>6} {'thresh':>6}  verdict")
        for metric in DEFAULT_METRICS:
            res = metric.evaluate(trace, case)
            total += 1
            total_pass += res.passed
            verdict = "PASS" if res.passed else "FAIL"
            print(f"  {res.metric:<20} {res.span:<11} {res.score:>6.2f} "
                  f"{res.threshold:>6.2f}  {verdict}  ({res.detail})")
        print()
    print("=" * 72)
    print(f"Component-level results: {total_pass}/{total} metric checks passed")
    if total_pass < total:
        print("Failing checks localize the fault to a specific span — that "
              "is the point of component-level evals: the final answer can "
              "look fine while retrieval is quietly pulling marginal chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
