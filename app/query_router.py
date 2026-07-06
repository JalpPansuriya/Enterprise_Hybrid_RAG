from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoutedResponse:
    answer: str
    route: str


SMALL_TALK_RESPONSES = {
    "hello": "Hello. Ask me a question about the RBI/NBFC documents.",
    "hi": "Hello. Ask me a question about the RBI/NBFC documents.",
    "hey": "Hello. Ask me a question about the RBI/NBFC documents.",
    "thanks": "You're welcome. Ask another RBI/NBFC question whenever you're ready.",
    "thank you": "You're welcome. Ask another RBI/NBFC question whenever you're ready.",
    "bye": "Goodbye.",
    "goodbye": "Goodbye.",
}


def route_query(question: str) -> RoutedResponse | None:
    normalized = _normalize(question)
    if not normalized:
        return None
    if normalized in SMALL_TALK_RESPONSES:
        return RoutedResponse(answer=SMALL_TALK_RESPONSES[normalized], route="small_talk")
    return None


def _normalize(text: str) -> str:
    normalized = text.strip().lower()
    normalized = normalized.strip(".!? ")
    return " ".join(normalized.split())
