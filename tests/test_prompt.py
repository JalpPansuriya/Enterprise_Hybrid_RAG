from app.generation.prompts import build_answer_prompt
from app.schemas import SourceSentence


def test_answer_prompt_uses_sentence_source_ids_and_claim_instructions() -> None:
    prompt = build_answer_prompt(
        "What are NBFC layers?",
        [
            SourceSentence(
                source_id="S1",
                chunk_id="c1",
                text="NBFCs are classified into four layers.",
                source_document="doc.pdf",
                page_number=1,
                section="Intro",
                sentence_index=1,
                metadata={},
            )
        ],
    )

    assert "[S1] doc.pdf" in prompt
    assert "Every individual factual claim must have its own citation marker" in prompt
    assert "Use exactly one citation marker per factual claim." in prompt
    assert "Do not stack multiple citation markers" in prompt
    assert "Never write comma-separated citations" in prompt
    assert "NBFCs are classified into four layers under scale-based regulation [S1]." in prompt
