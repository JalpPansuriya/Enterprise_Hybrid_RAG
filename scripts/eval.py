from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT, get_settings
from app.generation.gemini_client import GeminiTextClient
from app.pipeline import RagPipeline
from app.retrieval.dense import DenseRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small offline evaluation suite.")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "eval/questions.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of questions.")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "eval/reports")
    args = parser.parse_args()

    report = asyncio.run(run_eval(args.questions, args.limit))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "latest.json"
    md_path = args.report_dir / "latest.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_markdown_report(report), encoding="utf-8")
    print(f"Wrote JSON report: {json_path}")
    print(f"Wrote Markdown report: {md_path}")


async def eval_single_question(
    sem: asyncio.Semaphore,
    pipeline: RagPipeline,
    dense: DenseRetriever,
    judge: GeminiTextClient | None,
    row_number: int,
    total: int,
    item: dict[str, Any],
) -> dict[str, Any]:
    question = item["question"]
    expected_terms = item.get("expected_terms", [])
    async with sem:
        print(f"[{row_number}/{total}] Starting: {question}", flush=True)
        dense_start = time.perf_counter()
        dense_results = await asyncio.to_thread(dense.retrieve, question, top_k=8)
        dense_latency = _elapsed_ms(dense_start)
        dense_context = "\n".join(chunk.text for chunk in dense_results)

        hybrid_payload: dict[str, Any]
        hybrid_start = time.perf_counter()
        try:
            response = await pipeline.answer(question, top_k=5)
            hybrid_payload = response.model_dump()
        except Exception as exc:
            hybrid_payload = {"error": str(exc), "answer": "", "verification": None, "latency_ms": {}}
        hybrid_latency = _elapsed_ms(hybrid_start)
        judge_scores = (
            await asyncio.to_thread(_judge_answer, judge, question, expected_terms, hybrid_payload)
            if judge
            else None
        )

        print(f"[{row_number}/{total}] Finished: {question}", flush=True)
        return {
            "question": question,
            "expected_terms": expected_terms,
            "dense_term_coverage": _term_coverage(dense_context, expected_terms),
            "hybrid_answer_term_coverage": _term_coverage(hybrid_payload.get("answer", ""), expected_terms),
            "llm_judge": judge_scores,
            "dense_latency_ms": dense_latency,
            "hybrid_latency_ms": hybrid_latency,
            "hybrid_integrity_score": _integrity_score(hybrid_payload),
            "hybrid_error": hybrid_payload.get("error"),
        }


async def run_eval(questions_path: Path, limit: int = 0) -> dict[str, Any]:
    questions = _load_questions(questions_path)
    if limit:
        questions = questions[:limit]

    settings = get_settings()
    dense = DenseRetriever(
        settings.resolve_path(settings.chroma_dir),
        settings.embedding_model,
        settings.resolve_path(settings.model_cache_dir),
    )
    pipeline = RagPipeline(settings)
    judge = GeminiTextClient(settings.llm_api_key, settings.gemini_model) if settings.llm_api_key else None

    # Warm up models to avoid race conditions during concurrent loading
    _ = dense.model
    _ = pipeline.dense.model
    _ = pipeline.reranker.model

    sem = asyncio.Semaphore(5)
    tasks = []
    for row_number, item in enumerate(questions, start=1):
        tasks.append(eval_single_question(sem, pipeline, dense, judge, row_number, len(questions), item))

    rows = await asyncio.gather(*tasks)

    return {
        "question_count": len(rows),
        "summary": {
            "dense_term_coverage_avg": _avg(row["dense_term_coverage"] for row in rows),
            "hybrid_answer_term_coverage_avg": _avg(row["hybrid_answer_term_coverage"] for row in rows),
            "hybrid_integrity_score_avg": _avg(row["hybrid_integrity_score"] for row in rows if row["hybrid_integrity_score"] is not None),
            "llm_judge_faithfulness_avg": _avg(
                row["llm_judge"].get("faithfulness", 0.0)
                for row in rows
                if row["llm_judge"] is not None
            ),
            "llm_judge_answer_relevance_avg": _avg(
                row["llm_judge"].get("answer_relevance", 0.0)
                for row in rows
                if row["llm_judge"] is not None
            ),
            "llm_judge_citation_quality_avg": _avg(
                row["llm_judge"].get("citation_quality", 0.0)
                for row in rows
                if row["llm_judge"] is not None
            ),
            "dense_latency_ms_median": _median(row["dense_latency_ms"] for row in rows),
            "hybrid_latency_ms_median": _median(row["hybrid_latency_ms"] for row in rows),
            "hybrid_error_count": sum(1 for row in rows if row["hybrid_error"]),
        },
        "rows": rows,
    }


def _load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Question set not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _term_coverage(text: str, terms: list[str]) -> float:
    if not terms:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for term in terms if term.lower() in lowered)
    return hits / len(terms)


def _integrity_score(payload: dict[str, Any]) -> float | None:
    verification = payload.get("verification")
    if not verification:
        return None
    return float(verification.get("integrity_score", 0.0))


def _judge_answer(
    judge: GeminiTextClient | None,
    question: str,
    expected_terms: list[str],
    hybrid_payload: dict[str, Any],
) -> dict[str, Any] | None:
    if judge is None or hybrid_payload.get("error"):
        return None

    citations = hybrid_payload.get("citations") or []
    source_summaries = "\n".join(
        f"{citation.get('source_id')}: {citation.get('excerpt')}" for citation in citations
    )
    prompt = f"""You are evaluating a RAG answer.

Return exactly one JSON object with numeric scores from 0.0 to 1.0:
{{"faithfulness": 0.0, "answer_relevance": 0.0, "citation_quality": 0.0, "reason": "short reason"}}

Question: {question}
Expected terms or concepts: {expected_terms}
Answer: {hybrid_payload.get('answer', '')}
Sources cited by the answer:
{source_summaries}
"""
    raw = judge.complete(prompt, temperature=0.0, max_tokens=400, response_mime_type="application/json")
    payload = _parse_json_object(raw)
    return {
        "faithfulness": _clamp_score(payload.get("faithfulness")),
        "answer_relevance": _clamp_score(payload.get("answer_relevance")),
        "citation_quality": _clamp_score(payload.get("citation_quality")),
        "reason": str(payload.get("reason", ""))[:500],
    }


def _parse_json_object(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def _avg(values: Any) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return round(sum(materialized) / len(materialized), 4)


def _median(values: Any) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return round(float(statistics.median(materialized)), 2)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _markdown_report(report: dict[str, Any]) -> str:
    lines = ["# Evaluation Report", "", f"Questions: {report['question_count']}", "", "## Summary", ""]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Per Question", ""])
    for row in report["rows"]:
        lines.append(f"### {row['question']}")
        lines.append(f"- Dense term coverage: {row['dense_term_coverage']}")
        lines.append(f"- Hybrid answer term coverage: {row['hybrid_answer_term_coverage']}")
        lines.append(f"- Hybrid integrity score: {row['hybrid_integrity_score']}")
        if row["llm_judge"]:
            lines.append(f"- LLM judge: {row['llm_judge']}")
        if row["hybrid_error"]:
            lines.append(f"- Hybrid error: `{row['hybrid_error']}`")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
