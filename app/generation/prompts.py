from typing import Any

from app.schemas import SourceSentence


def build_answer_prompt(question: str, sources: list[SourceSentence]) -> str:
    source_blocks = []
    for source in sources:
        page_label = _page_label(source)
        source_blocks.append(
            f"[{source.source_id}] {source.source_document}, {page_label}, section: {source.section or 'Unknown'}\n"
            f"{source.text}"
        )

    return f"""You are an RBI/NBFC regulatory research assistant.

Answer the user's question using only the sources below. Do not use outside knowledge.

Rules:
- If the sources do not support an answer, say: "I don't know based on the provided RBI/NBFC documents."
- Every individual factual claim must have its own citation marker immediately after that claim.
- Cite at sentence-source granularity using markers like [S1] or [S2].
- Use exactly one citation marker per factual claim.
- Choose the single best-matching source sentence for each claim.
- Do not stack multiple citation markers on one claim, such as [S1][S2].
- Do not cite a source unless that exact source sentence directly supports the claim.
- Do not combine multiple factual claims under one citation.
- If one answer sentence contains multiple facts from different sources, split it into separate sentences.
- Never write comma-separated citations such as [S1, S2].
- Keep the answer concise and direct.
- Do not invent page numbers, section names, obligations, definitions, thresholds, or dates.

Correct citation format examples:
- NBFCs are classified into four layers under scale-based regulation [S1].
- The Top Layer is expected to remain empty unless systemic risk increases [S2].

Bad citation format examples:
- NBFCs have several categories and capital rules [S1].
- NBFCs are classified into four layers and the Top Layer is expected to remain empty [S1].
- Gold can be auctioned after notice and reserve price requirements are met [S1, S2].

Question:
{question}

Sources:
{chr(10).join(source_blocks)}

Answer:"""


def build_verification_prompt(claim: str, source_text: str) -> str:
    return f"""Decide whether the source text supports the claim.

Return exactly one JSON object with this shape:
{{"supported": true, "reason": "short reason"}}

Use false if the source is unrelated, contradicts the claim, or is insufficient.

Claim:
{claim}

Source text:
{source_text}
"""


def build_batch_verification_prompt(items: list[dict[str, Any]]) -> str:
    item_blocks = []
    for item in items:
        item_blocks.append(
            f"Index: {item['index']}\n"
            f"Claim: {item['claim']}\n"
            f"Source ID: {item['source_id']}\n"
            f"Source sentence: {item['source_text']}"
        )

    return f"""Decide whether each source sentence supports its paired claim.

Return exactly one JSON object with this shape:
{{
  "results": [
    {{"index": 1, "supported": true, "reason": "short reason"}}
  ]
}}

Rules:
- Return one result for every provided item.
- Use the same index values provided below.
- Mark supported as false if the source sentence is unrelated, contradicts the claim, or is insufficient by itself.
- Judge each item independently.
- Keep each reason under 40 words.

Items:
{chr(10).join(item_blocks)}
"""


def _page_label(source: SourceSentence) -> str:
    end_page = source.metadata.get("end_page")
    if end_page and end_page != source.page_number:
        return f"pages {source.page_number}-{end_page}"
    return f"page {source.page_number}"
