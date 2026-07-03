# Enterprise Hybrid RAG Engine — Build Plan for Agent

## Purpose of this document

This is a build specification for an autonomous coding agent (e.g. Claude Code) to implement the Enterprise Hybrid RAG Engine project. It describes the architecture, the responsibilities of each component, the order of implementation, and the behavior each piece must have. It intentionally avoids prescribing exact code — the agent should make sound implementation choices within these constraints.

---

## 1. Project summary

Build a FastAPI-based backend service that answers natural language questions over a corpus of RBI/NBFC regulatory PDF documents. The system combines dense (ChromaDB) and sparse (BM25) retrieval, fuses their results with Reciprocal Rank Fusion, reranks the fused candidates with a cross-encoder, generates a grounded answer with citations using Groq-served Llama 3.1, and verifies those citations against source text before returning the answer.

Data source: two RBI PDF documents already provided (NBFC Master Direction 2023, ~328 pages; a broader RBI functions reference, ~305 pages).

---

## 2. High-level architecture

The system is a linear pipeline with one branch and one merge, wrapped by a FastAPI service layer:

1. Document ingestion (offline, run once or on-demand) — parses PDFs into clean text, splits into chunks, attaches metadata.
2. Dual indexing (offline) — same chunks loaded into a dense vector index (ChromaDB) and a sparse keyword index (BM25).
3. Query-time retrieval (online, per request) — a user query is embedded and searched against both indexes independently.
4. Fusion — the two ranked result lists are merged using Reciprocal Rank Fusion.
5. Reranking — the fused shortlist is reordered by a cross-encoder for higher precision.
6. Generation — the top reranked chunks are passed to Groq's Llama 3.1 with a prompt that enforces citation of sources.
7. Citation verification — each claim/citation pair in the generated answer is checked against the actual source chunk.
8. Response — the final answer, citations, and verification results are returned as JSON.

There is also a separate, non-request-path component:

9. Evaluation harness — an offline script that runs a fixed set of test questions through the pipeline and scores recall, faithfulness, and citation integrity using an LLM-as-a-Judge approach, comparing against a naive (dense-only) baseline.

---

## 3. Components in detail

### 3.1 Document ingestion module

Responsibility: convert the two source PDFs into clean, chunked, metadata-tagged text ready for indexing.

Requirements:
- Extract text from each PDF, handling multi-column layouts and tables as gracefully as possible.
- Preserve document structure where possible (chapter/section headings) so it can be captured as metadata rather than lost.
- Chunk using a structure-aware strategy — split along paragraph or section boundaries rather than a fixed character count. Target chunk size should be a few hundred tokens, tuned later based on retrieval quality, not fixed permanently.
- Every chunk must carry metadata: source document name, chapter/section if identifiable, page number, and a unique chunk ID.
- Output should be a persisted, structured format (chunks with their metadata) that both indexing steps can consume without re-parsing the PDFs.
- Include a manual inspection step or report (e.g. a sample of chunks written out) so chunk quality can be sanity-checked before indexing.

### 3.2 Dense index module (ChromaDB)

Responsibility: embed all chunks and make them searchable by semantic similarity.

Requirements:
- Use a documented, reasonable choice of embedding model (open-source local model or hosted API — agent should pick one and state the reasoning).
- Store each chunk's vector in ChromaDB along with its metadata so results can be traced back to source.
- Expose a retrieval function that takes a query string and returns the top-K chunks by similarity, each with a score and metadata.
- This module must work and be testable independently of the sparse index.

### 3.3 Sparse index module (BM25)

Responsibility: index the same chunks for exact keyword/term matching.

Requirements:
- Build a BM25 index over the same chunk set used for the dense index, so chunk IDs line up between the two.
- Expose a retrieval function with the same shape as the dense one: query in, top-K chunk IDs with scores and metadata out.
- Must work and be testable independently of the dense index.

### 3.4 Fusion module (RRF)

Responsibility: combine the two ranked lists into a single ranked list without needing to calibrate scores across systems.

Requirements:
- Implement Reciprocal Rank Fusion: each chunk's fused score is the sum of 1/(k + rank) across whichever lists it appears in, where k is a constant (commonly 60, should be configurable).
- Output a single merged, ranked list of chunk IDs.
- Should be tested with at least one query that should favor dense retrieval and one that should favor sparse retrieval, confirming the fused result reasonably reflects both.

### 3.5 Reranking module (cross-encoder)

Responsibility: improve precision on the top fused candidates before they reach the LLM.

Requirements:
- Take the top ~20-30 fused candidates (full chunk text, not just IDs).
- Score each (query, chunk) pair using a cross-encoder model.
- Return the top 5-8 chunks by cross-encoder score, in order.
- This step is expected to be the highest-latency component after generation — should be isolated so its cost is easy to measure separately.

### 3.6 Generation module (Groq + Llama 3.1)

Responsibility: produce a grounded, cited answer from the reranked chunks.

Requirements:
- Construct a prompt that includes the user's question and each retrieved chunk labeled clearly (e.g. numbered sources), with explicit instruction that the model must only answer from provided sources and must cite the source number for every factual claim.
- The model must be instructed to say it doesn't know if the answer isn't supported by the provided chunks, rather than answering from general knowledge.
- Output format for citations must be consistent and parseable by the next stage (e.g. a predictable marker per claim).
- Call Groq's API with Llama 3.1 for generation.

### 3.7 Citation verifier module

Responsibility: independently check whether each cited claim in the generated answer is actually supported by its cited source chunk.

Requirements:
- Parse the generated answer into individual claims paired with their cited source.
- For each claim/source pair, make a separate verification call (can reuse the same LLM or a smaller/faster one) asking whether the source text supports the claim — expect a clear pass/fail-style output.
- Aggregate a citation trace integrity score for the response (percentage of claims verified as supported).
- Decide and implement a policy for failed verifications (flag in the response, strip the unsupported claim, or trigger a regeneration) — flagging is the simplest and recommended default for v1.

### 3.8 FastAPI service layer

Responsibility: expose the pipeline as an HTTP API and tie all modules together.

Requirements:
- A query endpoint that accepts a natural language question and returns the generated answer, its citations, and citation verification results.
- Async execution where independent work can run concurrently (notably, dense and sparse retrieval calls).
- Basic error handling: empty/irrelevant retrieval results, upstream API failures (Groq), malformed requests.
- Structured logging across the pipeline stages so a single request's path (and per-stage latency) can be traced end to end.
- A health check endpoint.
- Optionally, an ingestion/reindex endpoint or script to rebuild the indexes if source documents change.

### 3.9 Evaluation harness

Responsibility: produce defensible, reproducible metrics for recall, faithfulness, and citation integrity, compared against a naive baseline.

Requirements:
- A fixed test set of representative questions (aim for around 50) covering both documents, with a mix of narrative/semantic questions and exact-term/clause-lookup questions, since this mix is what demonstrates the value of hybrid retrieval.
- A naive baseline pipeline variant: dense retrieval only, no fusion, no reranking, no citation verification — used strictly as a comparison point, not part of the production path.
- An LLM-as-a-Judge scoring approach for context recall and faithfulness — using an LLM to compare the pipeline's retrieved context and generated answer against expected ground truth/reference answers.
- Latency measurement broken down by pipeline stage, not just end-to-end, so bottlenecks are identifiable.
- Output a results report (numbers per metric, hybrid vs baseline) that can be referenced directly in documentation.

---

## 4. Build order (phased)

The agent should implement in this order, validating each phase before moving to the next:

1. Project scaffolding — FastAPI skeleton, project structure, environment/config setup, dependency management.
2. Ingestion module — parse both PDFs, chunk them, attach metadata, persist output. Validate chunk quality manually before proceeding.
3. Dense indexing — embed and load chunks into ChromaDB. Validate with a few manual test queries.
4. Sparse indexing — build BM25 index over the same chunks. Validate independently with a few manual test queries.
5. Fusion — implement RRF over both retrieval outputs. Validate fused results make sense relative to each individual method.
6. Reranking — add cross-encoder reranking on top of fused results. Validate reranked order improves over fused order on inspection.
7. Generation — wire up Groq/Llama 3.1 with the citation-enforcing prompt. Validate the model refuses to answer when the corpus doesn't cover the question.
8. Citation verifier — implement claim/citation parsing and verification calls. Validate against deliberately broken examples (a citation that doesn't support its claim) to confirm it actually catches failures.
9. API layer polish — error handling, logging, health check.
10. Evaluation harness — build the test set, implement the naive baseline, implement LLM-as-a-Judge scoring, run hybrid vs baseline, and produce the final metrics report.

## 5. Definition of done

- A query endpoint that reliably answers NBFC/RBI regulatory questions using only the two provided PDFs, with visible citations.
- A measurable, reproducible gap between the hybrid pipeline and the naive baseline on the eval harness (recall, faithfulness, citation integrity).
- Per-stage latency logging showing where time is spent in a typical request.
- A README (separate from this document) explaining setup, how to reindex documents, how to run the eval harness, and how to reproduce the reported metrics.

## 6. CLI chat frontend

Responsibility: give you a simple terminal-based chat interface to talk to the pipeline directly, instead of only hitting the API with Postman or curl.

Why this matters: for demoing the project (interviews, your own testing) a back-and-forth terminal chat is much faster to use than firing raw HTTP requests, and it still looks legitimate as a "client" for the API — plenty of real internal tools work exactly this way.

Requirements:
- A small standalone script, separate from the FastAPI service, that runs in a loop: prompt you for a question, send it to the query endpoint, print the answer.
- The response printed back should include the generated answer, the list of sources/citations it used, and ideally the citation verification result (so you can visually see the guardrail working, not just the answer).
- Keep it simple for v1 — one question in, one answer out, no conversation memory between turns (matches the non-goal already listed for multi-turn support). If you want, this can be revisited later once the core pipeline is solid.
- Nice-to-have, not required for v1: color-coded output (e.g. answer in one color, sources in another) and a simple loading indicator while waiting for a response, since generation + verification will take a noticeable moment.
- This talks to the FastAPI service over HTTP like any other client — it doesn't call the pipeline modules directly. That keeps the CLI decoupled from the backend and means anyone could build a different frontend (web, Slack bot, etc.) against the same API later without changes to the pipeline itself.
- Should live in its own small folder/module in the project (e.g. `cli/` or similar) so it's clearly separate from the core service code.

Build order placement: this should come after step 9 (API layer polish) in the phased build order, since it depends on the API being stable and returning a consistent response shape. Treat it as step 9.5 — quick to build, but only once the endpoint it talks to isn't still changing shape.

## 7. Explicit non-goals for v1

- No multi-turn conversation memory (applies to both the API and the CLI).
- No streaming responses.
- No authentication/authorization layer.
- No web frontend UI — the CLI chat interface described above is the only client beyond raw API access for v1.
- No support for documents beyond the two provided PDFs at this stage — ingestion should be written generally enough to extend later, but scope of v1 is these two documents only.
