# Retrieval Evaluation Report (Step 10.5)

**Status:** complete · **Scope:** Stage F (advanced RAG) · **Labelled set:** `tests/fixtures/queries.jsonl`

This report compares the dense baseline with every opt-in retrieval strategy added in
Phase 10: hybrid BM25 + dense fusion, cross-encoder reranking, multi-query rewriting and
parent-child expansion. It records the measured Stage B comparison, the rationale for
keeping each strategy opt-in, and how to repeat the run on a real corpus.

---

## Method

- **Cases:** the three labelled queries in `tests/fixtures/queries.jsonl` (setup, chunking
  and embedding-model questions).
- **Metrics:** recall@k, precision@k and MRR, computed by
  `src/airag/retrieval/evaluation.py`. `k = 3` exposes ranking changes that `k = 5`
  would hide on a three-case fixture.
- **Comparison:** `src/airag/retrieval/benchmark.py` evaluates every named retriever on
  the same cases, stores the baseline first and reports metric deltas plus an MRR
  verdict (`gain`, `neutral`, `regression`).
- **Determinism:** the committed numbers come from
  `tests/unit/test_retrieval_benchmark.py::TestStageBAblation`. Each strategy is
  composed from its production class with injected fixture rankings, an in-memory BM25
  corpus, a fake relevance scorer or a scripted rewriter. No model is downloaded and no
  ChromaDB/Ollama process is required.
- **What these numbers mean:** they verify that each strategy's ordering/fusion/
  reranking/expansion wiring produces the intended effect on the labelled set. They are
  not a claim about cross-encoder quality or BM25 quality on a real document corpus;
  that requires the live command below.

### Precision caveat

The fixture records only two candidates for two of its three queries. The baseline
therefore returns two results for those queries, while hybrid fusion fills the full
`top_k`. Precision@k divides by the number of results actually returned, so hybrid's
longer list is penalised when it adds distractors. MRR is the primary comparison metric;
recall is identical (1.000) for every strategy.

---

## Stage B results (deterministic, model-free)

| Strategy | Recall@3 | Precision@3 | MRR | Delta MRR | Verdict |
|----------|---------:|------------:|----:|----------:|---------|
| baseline (dense) | 1.000 | 0.556 | 0.833 | - | baseline |
| hybrid | 1.000 | 0.500 | 1.000 | +0.167 | gain |
| reranking | 1.000 | 0.556 | 1.000 | +0.167 | gain |
| multi-query | 1.000 | 0.556 | 1.000 | +0.167 | gain |
| parent-child | 1.000 | 0.556 | 0.833 | +0.000 | neutral |

Raw benchmark output:

```text
Retrieval Strategy Benchmark
  k: 3
  Cases: 3
  Baseline: baseline
  baseline: recall@3=1.000 precision@3=0.556 MRR=0.833
  parent_child: recall@3=1.000 precision@3=0.556 MRR=0.833 (delta MRR +0.000, neutral)
  multi_query: recall@3=1.000 precision@3=0.556 MRR=1.000 (delta MRR +0.167, gain)
  reranking: recall@3=1.000 precision@3=0.556 MRR=1.000 (delta MRR +0.167, gain)
  hybrid: recall@3=1.000 precision@3=0.500 MRR=1.000 (delta MRR +0.167, gain)
```

---

## Findings and default decisions

### Hybrid retrieval (10.1) - measured gain, stays opt-in

Hybrid fusion moves MRR from 0.833 to 1.000 by lifting the labelled chunk above the
distractor in the chunking query. It remains opt-in (`retrieval_strategy: dense` is the
default): fused scores are normalized per query rather than dense cosine similarities,
so `score_threshold` and `GroundingGate.similarity_threshold` need recalibration before
it can be enabled safely.

### Cross-encoder reranking (10.2) - measured gain, stays opt-in

The fake relevance scorer moves the relevant chunk to rank 1 and MRR to 1.000. The
production cross-encoder emits sigmoid relevance probabilities, not cosine similarity,
so the same threshold recalibration applies. Reranking also adds a model download and
per-query latency; it remains behind `enable_reranking: false`.

### Multi-query rewriting (10.3) - measured gain, stays opt-in

The scripted rewriter promotes the relevant chunk in the distractor-first query and MRR
reaches 1.000. The strategy is a no-op until `query_rewrites` contains phrase
alternatives for the corpus, so it remains opt-in (`enable_multi_query: false`).

### Parent-child chunking (10.4) - neutral ranking, disabled with rationale

Parent expansion replaces child text with parent text after ranking but deliberately
preserves child-level order and scores. MRR is therefore unchanged (0.833), which is the
expected outcome: the strategy improves the context handed to the generator, not the
ranking metric. It remains opt-in via `chunker: parent_child` because it requires
re-ingestion and duplicates parent text in child metadata; it is not a retrieval-quality
gain on its own.

### Baseline default

Dense retrieval remains the default for all five configurations. No advanced strategy
regresses baseline tests or the committed labelled-set MRR, and three strategies show a
measurable gain. Stage F acceptance is therefore satisfied: each strategy either shows a
gain or is disabled with a documented rationale.

---

## Reproduce

Deterministic checks:

```bash
PYTHONPATH=src python -m pytest tests/unit/test_retrieval_benchmark.py -q
PYTHONPATH=src python -m pytest tests/unit -q \
  --cov=src.airag.retrieval.benchmark --cov-report=term-missing
```

Live corpus comparison (requires a populated ChromaDB collection, the embedding model,
and - for reranking - a one-time cross-encoder download):

```bash
PYTHONPATH=src python -m src.airag.retrieval.benchmark \
  --fixture tests/fixtures/queries.jsonl \
  --baseline-config config/benchmark/baseline.yaml \
  --strategy hybrid=config/benchmark/hybrid.yaml \
  --strategy reranking=config/benchmark/reranking.yaml \
  --strategy multi_query=config/benchmark/multi-query.yaml \
  --strategy parent_child=config/benchmark/parent-child.yaml \
  --k 5 --markdown
```

The overlays in `config/benchmark/` inherit embedding model, collection and persist
directory from the baseline config and `Settings`/`.env`. Replace `query_rewrites` in
`multi-query.yaml` with phrases from the target corpus, and ingest the collection with
`chunker: parent_child` before evaluating `parent-child.yaml`. Use `--k 5` for the
production default, `--json` for machine-readable output, or omit `--markdown` for a
compact text table.

> **Note:** the live command was not executed as part of this step because the local
> environment has no cached embedding model and model downloads are intentionally
> disabled in tests. The deterministic Stage B comparison is the committed evidence;
> rerun the command above on a real corpus to replace these wiring-level numbers.
