from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.generation.gemini_client import GeminiTextClient
from app.generation.prompts import build_batch_verification_prompt
from app.schemas import ClaimVerification, SourceSentence, VerificationResult


SOURCE_MARKER_RE = re.compile(r"\[((?:S\d+\s*,?\s*)+)\]")
SOURCE_ID_RE = re.compile(r"S\d+")
BATCH_SIZE = 25


@dataclass(frozen=True)
class ClaimCitation:
    claim: str
    source_id: str


@dataclass(frozen=True)
class VerificationItem:
    index: int
    claim: str
    source_id: str
    source_text: str


class CitationVerifier:
    def __init__(self, client: GeminiTextClient | None) -> None:
        self.client = client

    def verify(self, answer: str, sources: list[SourceSentence]) -> VerificationResult:
        claim_citations = parse_claim_citations(answer)
        if not claim_citations:
            return VerificationResult(integrity_score=0.0, claims=[])

        claim_groups = _group_consecutive_claim_citations(claim_citations)
        source_map = {source.source_id: source for source in sources}
        resolved_claims: list[ClaimVerification | None] = [None] * len(claim_citations)
        verification_items: list[VerificationItem] = []
        verification_positions: list[int] = []

        for position, claim_citation in enumerate(claim_citations):
            source = source_map.get(claim_citation.source_id)
            if source is None:
                resolved_claims[position] = ClaimVerification(
                    claim=claim_citation.claim,
                    source_id=claim_citation.source_id,
                    supported=False,
                    reason="Cited source was not present in retrieved context.",
                )
                continue

            if self.client is None:
                resolved_claims[position] = ClaimVerification(
                    claim=claim_citation.claim,
                    source_id=claim_citation.source_id,
                    supported=False,
                    reason="Verification skipped because GEMINI_API_KEY or GOOGLE_API_KEY is not configured.",
                )
                continue

            verification_positions.append(position)
            verification_items.append(
                VerificationItem(
                    index=len(verification_items) + 1,
                    claim=claim_citation.claim,
                    source_id=claim_citation.source_id,
                    source_text=source.text,
                )
            )

        for position, result in zip(verification_positions, self._verify_batches(verification_items)):
            resolved_claims[position] = result

        verified_claims = _collapse_claim_verifications(claim_groups, resolved_claims)

        supported_count = sum(1 for claim in verified_claims if claim.supported)
        integrity_score = supported_count / len(verified_claims) if verified_claims else 0.0
        return VerificationResult(integrity_score=integrity_score, claims=verified_claims)

    def _verify_batches(self, items: list[VerificationItem]) -> list[ClaimVerification]:
        verified: list[ClaimVerification] = []
        for start in range(0, len(items), BATCH_SIZE):
            batch = items[start : start + BATCH_SIZE]
            verified.extend(self._verify_batch(batch))
        return verified

    def _verify_batch(self, items: list[VerificationItem]) -> list[ClaimVerification]:
        if not items:
            return []
        if self.client is None:
            return [
                ClaimVerification(
                    claim=item.claim,
                    source_id=item.source_id,
                    supported=False,
                    reason="Verification skipped because GEMINI_API_KEY or GOOGLE_API_KEY is not configured.",
                )
                for item in items
            ]

        prompt = build_batch_verification_prompt(
            [
                {
                    "index": item.index,
                    "claim": item.claim,
                    "source_id": item.source_id,
                    "source_text": item.source_text,
                }
                for item in items
            ]
        )
        raw = self.client.complete(prompt, temperature=0.0, max_tokens=1200, response_mime_type="application/json")
        payload = _parse_json_object(raw)
        results_by_index = _parse_batch_results(payload)

        verified: list[ClaimVerification] = []
        for item in items:
            result = results_by_index.get(item.index)
            if result is None:
                verified.append(
                    ClaimVerification(
                        claim=item.claim,
                        source_id=item.source_id,
                        supported=False,
                        reason="Verifier did not return a result for this claim.",
                    )
                )
                continue

            verified.append(
                ClaimVerification(
                    claim=item.claim,
                    source_id=item.source_id,
                    supported=bool(result.get("supported", False)),
                    reason=str(result.get("reason", ""))[:500],
                )
            )
        return verified


def parse_claim_citations(answer: str) -> list[ClaimCitation]:
    claims: list[ClaimCitation] = []
    for sentence in _split_sentences(answer):
        source_ids = []
        for citation_block in SOURCE_MARKER_RE.findall(sentence):
            source_ids.extend(SOURCE_ID_RE.findall(citation_block))
        if not source_ids:
            continue
        claim = SOURCE_MARKER_RE.sub("", sentence).strip(" -\n\t.")
        if not claim:
            continue
        for source_id in dict.fromkeys(source_ids):
            claims.append(ClaimCitation(claim=claim, source_id=source_id))
    return claims


def _group_consecutive_claim_citations(claim_citations: list[ClaimCitation]) -> list[list[ClaimCitation]]:
    groups: list[list[ClaimCitation]] = []
    for claim_citation in claim_citations:
        if groups and groups[-1][0].claim == claim_citation.claim:
            groups[-1].append(claim_citation)
        else:
            groups.append([claim_citation])
    return groups


def _collapse_claim_verifications(
    claim_groups: list[list[ClaimCitation]],
    resolved_claims: list[ClaimVerification | None],
) -> list[ClaimVerification]:
    collapsed: list[ClaimVerification] = []
    cursor = 0

    for group in claim_groups:
        group_results = resolved_claims[cursor : cursor + len(group)]
        cursor += len(group)

        concrete_results = [result for result in group_results if result is not None]
        if not concrete_results:
            collapsed.append(
                ClaimVerification(
                    claim=group[0].claim,
                    source_id=group[0].source_id,
                    supported=False,
                    reason="Verifier did not return a result for this claim.",
                )
            )
            continue

        if len(concrete_results) == 1:
            collapsed.append(concrete_results[0])
            continue

        supported_results = [result for result in concrete_results if result.supported]
        if supported_results:
            chosen = supported_results[0]
            collapsed.append(
                ClaimVerification(
                    claim=chosen.claim,
                    source_id=chosen.source_id,
                    supported=True,
                    reason=chosen.reason or "At least one cited source supports the claim.",
                )
            )
            continue

        chosen = concrete_results[0]
        collapsed.append(
            ClaimVerification(
                claim=chosen.claim,
                source_id=chosen.source_id,
                supported=False,
                reason=chosen.reason or "None of the cited sources supported the claim.",
            )
        )

    return collapsed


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


def _parse_batch_results(payload: dict[str, object]) -> dict[int, dict[str, object]]:
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return {}

    results: dict[int, dict[str, object]] = {}
    for raw_result in raw_results:
        if not isinstance(raw_result, dict):
            continue
        try:
            index = int(raw_result.get("index"))
        except (TypeError, ValueError):
            continue
        results[index] = raw_result
    return results
