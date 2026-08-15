# Ask My Docs — Production RAG for EU AI Act & GDPR

A domain-specific "ask your documents" system over the EU AI Act and GDPR, built to demonstrate
a production-grade RAG (Retrieval-Augmented Generation) pattern end to end: hybrid retrieval,
cross-encoder reranking, citation enforcement, and a CI-gated evaluation pipeline.

## Why this project

Most RAG tutorials stop at "embed some text, ask an LLM about it." This project instead treats
retrieval as something to be *measured*, not assumed — every architectural decision below is
backed by a benchmark, not a hunch.

## Architecture

```
data/raw/*.md              →  chunker.py           →  data/processed/chunks.jsonl
                                                              │
                        ┌─────────────────────────────────────┼─────────────────────────────────────┐
                        │                                     │                                     │
                  bm25_search.py                       vector_search.py                              │
                  (keyword search,                     (semantic search,                             │
                   hand-rolled BM25)                    sentence-transformers)                        │
                        │                                     │                                     │
                        └──────────────────┬──────────────────┘                                     │
                                    hybrid_search.py                                                 │
                                 (Reciprocal Rank Fusion)                                             │
                                           │                                                          │
                                    reranker.py                                                       │
                                (cross-encoder rerank)                                                │
                                                                                                        │
                              eval/run_eval.py + eval/golden_set.jsonl  ◄──────── benchmarks all 4 ────┘
                                           │
                              eval/ci_gate.py  →  .github/workflows/eval.yml (CI)
                                           │
                              generate_answer.py  →  VectorOnlyPipeline + Ollama (local LLM)
                                                    + citation enforcement
```

## The benchmark, and why the "obvious" architecture lost

Four retrieval strategies were built and evaluated against a 27-question golden set
(`eval/golden_set.jsonl`), each with a known-correct source article:

| Method              | Hit@1 | Hit@3 | MRR  |
|---------------------|-------|-------|------|
| BM25 only           | 63%   | 78%   | 0.71 |
| Vector search only  | 93%   | 100%  | 0.96 |
| Hybrid (RRF)         | 74%   | 96%   | 0.85 |
| Hybrid + reranking  | 85%   | 100%  | 0.91 |

Conventional wisdom says hybrid + reranking should win. On this corpus, it doesn't: vector
search alone is both the strongest and the simplest option. Likely cause: a small (94-chunk),
lexically homogeneous corpus of formal legal text, where BM25's keyword overlap on common terms
("personal", "data") adds noise rather than signal, and RRF fusion drags good vector rankings
down with it. **Production retrieval in this repo (`VectorOnlyPipeline` in `src/vector_search.py`)
uses vector search alone as a result** — the BM25/hybrid/reranker code stays in the repo as an
evaluated, benchmarked alternative, not dead code.

This is the point of the eval pipeline: architecture decisions here are falsifiable, not
aesthetic.

## Pipeline stages

1. **Chunking** (`src/chunker.py`) — structure-aware chunking (splits on paragraph boundaries,
   merges undersized fragments) rather than naive fixed-size windows, because the source
   documents are already organised into self-contained legal sub-points.
2. **BM25 keyword search** (`src/bm25_search.py`) — hand-rolled Okapi BM25 (no external
   dependency), evaluated as a baseline.
3. **Vector search** (`src/vector_search.py`) — `sentence-transformers/all-MiniLM-L6-v2`
   embeddings + cosine similarity. This is the production retrieval path.
4. **Hybrid retrieval** (`src/hybrid_search.py`) — Reciprocal Rank Fusion of BM25 + vector
   results. Kept for comparison; not used in production (see benchmark above).
5. **Cross-encoder reranking** (`src/reranker.py`) — `cross-encoder/ms-marco-MiniLM-L-6-v2`,
   two-stage retrieve-then-rerank. Kept for comparison; not used in production.
6. **Answer generation with citation enforcement** (`src/generate_answer.py`) — local LLM via
   Ollama, prompted to cite `[n]` per claim, with a code-level verifier that checks every
   citation actually exists in the retrieved context (not just trusting the model's claim).
7. **Evaluation** (`eval/run_eval.py`, `eval/golden_set.jsonl`) — Hit@1, Hit@3 and MRR across
   all four retrieval strategies against a hand-labeled question set.
8. **CI gate** (`eval/ci_gate.py`, `.github/workflows/eval.yml`) — runs the production retrieval
   path against the golden set on every push, and fails the build if Hit@3 drops below 90% or
   MRR drops below 0.85.

## Running it locally

```bash
pip install -r requirements.txt

# 1. Build the chunk corpus
python src/chunker.py

# 2. Try each retrieval strategy
python src/bm25_search.py
python src/vector_search.py
python src/hybrid_search.py
python src/reranker.py

# 3. Run the full benchmark
python eval/run_eval.py

# 4. Ask questions with citation-checked answers (requires Ollama running locally
#    with a pulled model, e.g. `ollama pull llama3`)
python src/generate_answer.py
```

## Data

The corpus (`data/raw/gdpr/`, `data/raw/ai_act/`) is a compact, accuracy-checked reference set
covering 17 key articles of the GDPR and EU AI Act — written to be faithful to the source
regulations while remaining freely reproducible (the primary legal texts are behind reproduction
restrictions on most public mirrors).
