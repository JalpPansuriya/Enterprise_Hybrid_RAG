from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.generation.gemini_client import GeminiTextClient
from app.generation.prompts import build_verification_prompt
from app.schemas import ClaimVerification, SourceSentence, VerificationResult


SOURCE_MARKER_RE = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True)
class ClaimCitation:
    claim: str
    source_id: str


class CitationVerifier:
    def __init__(self, client: GeminiTextClient | None) -> None:
        self.client = client

    def verify(self, answer: str, sources: list[SourceSentence]) -> VerificationResult:
        claim_citations = parse_claim_citations(answer)
        if not claim_citations:
            return VerificationResult(integrity_score=0.0, claims=[])

        source_map = {source.source_id: source for source in sources}
        verified_claims: list[ClaimVerification] = []

        for claim_citation in claim_citations:
            source = source_map.get(claim_citation.source_id)
            if source is None:
                verified_claims.append(
                    ClaimVerification(
                        claim=claim_citation.claim,
                        source_id=claim_citation.source_id,
                        supported=False,
                        reason="Cited source was not present in retrieved context.",
                    )
                )
                continue

            if self.client is None:
                verified_claims.append(
                    ClaimVerification(
                        claim=claim_citation.claim,
                        source_id=claim_citation.source_id,
                        supported=False,
                        reason="Verification skipped because GEMINI_API_KEY or GOOGLE_API_KEY is not configured.",
                    )
                )
                continue

            verified_claims.append(self._verify_one(claim_citation, source.text))

        supported_count = sum(1 for claim in verified_claims if claim.supported)
        integrity_score = supported_count / len(verified_claims) if verified_claims else 0.0
        return VerificationResult(integrity_score=integrity_score, claims=verified_claims)

    def _verify_one(self, claim_citation: ClaimCitation, source_text: str) -> ClaimVerification:
        prompt = build_verification_prompt(claim_citation.claim, source_text)
        raw = (
            self.client.complete(prompt, temperature=0.0, max_tokens=300, response_mime_type="application/json")
            if self.client
            else ""
        )
        payload = _parse_json_object(raw)
        return ClaimVerification(
            claim=claim_citation.claim,
            source_id=claim_citation.source_id,
            supported=bool(payload.get("supported", False)),
            reason=str(payload.get("reason", ""))[:500],
        )


def parse_claim_citations(answer: str) -> list[ClaimCitation]:
    claims: list[ClaimCitation] = []
    for sentence in _split_sentences(answer):
        source_ids = SOURCE_MARKER_RE.findall(sentence)
        if not source_ids:
            continue
        claim = SOURCE_MARKER_RE.sub("", sentence).strip(" -\n\t.")
        if not claim:
            continue
        for source_id in dict.fromkeys(source_ids):
            claims.append(ClaimCitation(claim=claim, source_id=source_id))
    return claims


def _split_sentences(text: str) -> list[str]:
    if not text.strip():
        return []

    candidates: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s+", "", line).strip()
        if not line:
            continue
        candidates.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line))

    return [" ".join(part.split()).strip() for part in candidates if part.strip()]


def _parse_json_object(text: str) -> dict[str, object]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {"supported": False, "reason": "Verifier returned malformed JSON."}
