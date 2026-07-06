# Enterprise Hybrid RAG Engine

FastAPI-based hybrid RAG service for answering questions over the provided RBI/NBFC regulatory PDFs.

The target pipeline is:

1. Parse PDFs into structured chunks.
2. Build dense and sparse indexes over the same chunks.
3. Retrieve with ChromaDB and BM25.
4. Fuse results with Reciprocal Rank Fusion.
5. Rerank with a cross-encoder.
6. Generate grounded answers through Gemini.
7. Verify citations against source chunks.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Add your Gemini key to `.env` before using generation or verification:

```bash
GEMINI_API_KEY=your_key_here
```

## Ingest PDFs

The ingestion script reads PDFs from the project root by default and writes chunk output plus a manual inspection sample.

```bash
python -m scripts.ingest
```

Outputs:

- `data/processed/chunks.jsonl`
- `data/samples/chunk_samples.md`

You can also pass explicit PDF paths:

```bash
python -m scripts.ingest "RBI-MASTER-DIRECTION-NBFC-19-10-2023.pdf" "RFW120220264DD88BB0CAC44B8F99284152F5952836.pdf"
```

## Run API

Build both retrieval indexes before starting the API:

```bash
python -m scripts.build_all_indexes
```

You can also build them independently:

```bash
python -m scripts.build_dense_index
python -m scripts.build_sparse_index
```

The first dense-index run downloads the configured SentenceTransformers model. The first query run downloads the configured cross-encoder reranker model.

Start the service:

```bash
uvicorn app.main:app --reload
```

Endpoints:

- `GET /health`
- `POST /query`

Example query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the layers under scale based regulation for NBFCs?"}'
```

`POST /query` runs:

1. Dense retrieval from ChromaDB.
2. Sparse retrieval from BM25.
3. Reciprocal Rank Fusion.
4. Cross-encoder reranking.
5. Sentence-level source extraction from the top reranked chunks.
6. Gemini generation with claim-by-claim citation instructions.
7. Batched LLM citation verification against the exact cited source sentence.

Generation and verification require `GEMINI_API_KEY` in `.env`, or `GOOGLE_API_KEY` in the shell environment. The default Gemini model is `gemini-3.5-flash`; override `GEMINI_MODEL` if your account uses a different supported model.

## CLI Chat

Start the API first, then run:

```bash
python -m cli.chat
```

The CLI sends each question to the FastAPI `/query` endpoint and prints the answer, sources, verification status, and latency.

Obvious small-talk inputs such as `hello`, `hi`, and `thanks` are handled locally by the API without running retrieval, reranking, generation, or verification.

## Evaluation

The seed evaluation set lives at `eval/questions.jsonl`.

Run:

```bash
python -m scripts.eval
```

Outputs:

- `eval/reports/latest.json`
- `eval/reports/latest.md`

The harness compares dense-only retrieval term coverage against the full hybrid answer path and records citation integrity when Gemini generation is available.

## Configuration

Environment variables are documented in `.env.example`:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `EMBEDDING_MODEL`
- `RERANKER_MODEL`
- `CHUNKS_PATH`
- `CHUNK_SAMPLES_PATH`
- `CHROMA_DIR`
- `SPARSE_INDEX_PATH`
- `RRF_K`

## Current Milestone

Implemented:

- Project structure
- Environment/config setup
- Shared schemas
- PDF ingestion and structure-aware chunking
- Chunk JSONL persistence
- Manual chunk sample report
- Dense ChromaDB indexing/retrieval
- Sparse BM25 indexing/retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Sentence-level citation sources
- Gemini answer generation
- One-citation-per-claim prompting
- Batched citation parsing and verification
- Small-talk query routing
- FastAPI `/query` pipeline
- CLI chat client
- Evaluation harness
