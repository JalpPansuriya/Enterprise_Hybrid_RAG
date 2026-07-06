import json
from typing import Optional

from app.generation.verifier import CitationVerifier
from app.schemas import SourceSentence


class FakeGeminiClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        response_mime_type: Optional[str] = None,
    ) -> str:
        self.calls.append(prompt)
        indexes = []
        for line in prompt.splitlines():
            if line.startswith("Index: "):
                indexes.append(int(line.replace("Index: ", "")))
        return json.dumps(
            {
                "results": [
                    {"index": index, "supported": True, "reason": "supported by source sentence"}
                    for index in indexes
                ]
            }
        )


class SelectiveGeminiClient:
    def __init__(self, supported_phrase: str) -> None:
        self.supported_phrase = supported_phrase
        self.calls: list[str] = []

    def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        response_mime_type: Optional[str] = None,
    ) -> str:
        self.calls.append(prompt)
        items = []
        current: dict[str, object] = {}
        for line in prompt.splitlines():
            if line.startswith("Index: "):
                if current:
                    items.append(current)
                current = {"index": int(line.replace("Index: ", ""))}
                continue
            if line.startswith("Source sentence: "):
                sentence = line.replace("Source sentence: ", "")
                current["supported"] = self.supported_phrase in sentence
        if current:
            items.append(current)

        return json.dumps(
            {
                "results": [
                    {
                        "index": int(item["index"]),
                        "supported": bool(item.get("supported", False)),
                        "reason": "supported by source sentence"
                        if bool(item.get("supported", False))
                        else "source sentence does not support the claim",
                    }
                    for item in items
                ]
            }
        )


def test_verifier_batches_claims_in_fixed_size_groups() -> None:
    client = FakeGeminiClient()
    answer = "\n".join(f"Claim {index} [S{index}]." for index in range(1, 31))
    sources = [_source(index) for index in range(1, 31)]

    result = CitationVerifier(client).verify(answer, sources)  # type: ignore[arg-type]

    assert len(client.calls) == 2
    assert len(result.claims) == 30
    assert result.integrity_score == 1.0


def test_verifier_handles_unknown_source_without_llm_call() -> None:
    client = FakeGeminiClient()
    result = CitationVerifier(client).verify("Unsupported source [S99].", [_source(1)])  # type: ignore[arg-type]

    assert client.calls == []
    assert result.integrity_score == 0.0
    assert result.claims[0].reason == "Cited source was not present in retrieved context."


def test_verifier_collapses_multi_citation_claims_when_any_source_supports() -> None:
    client = SelectiveGeminiClient("fully supports the claim")
    answer = "Claim text [S1, S2]."
    sources = [
        _source(1, "This sentence is unrelated."),
        _source(2, "This sentence fully supports the claim."),
    ]

    result = CitationVerifier(client).verify(answer, sources)  # type: ignore[arg-type]

    assert len(client.calls) == 1
    assert len(result.claims) == 1
    assert result.claims[0].supported is True
    assert result.claims[0].source_id == "S2"
    assert result.integrity_score == 1.0


def test_verifier_collapses_multi_citation_claims_when_no_source_supports() -> None:
    client = SelectiveGeminiClient("fully supports the claim")
    answer = "Claim text [S1, S2]."
    sources = [
        _source(1, "This sentence is unrelated."),
        _source(2, "This sentence is also unrelated."),
    ]

    result = CitationVerifier(client).verify(answer, sources)  # type: ignore[arg-type]

    assert len(result.claims) == 1
    assert result.claims[0].supported is False
    assert result.integrity_score == 0.0


def _source(index: int, text: Optional[str] = None) -> SourceSentence:
    return SourceSentence(
        source_id=f"S{index}",
        chunk_id=f"c{index}",
        text=text or f"Claim {index}.",
        source_document="doc.pdf",
        page_number=1,
        section=None,
        sentence_index=index,
        metadata={},
    )
