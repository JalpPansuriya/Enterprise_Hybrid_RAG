from __future__ import annotations

from google import genai
from google.genai import types


class GeminiTextClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is required for generation and citation verification.")
        self.model = model
        self.client = genai.Client(api_key=api_key)

    def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        response_mime_type: str | None = None,
    ) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                system_instruction="You are careful, precise, and source-grounded.",
                response_mime_type=response_mime_type,
                thinking_config=types.ThinkingConfig(include_thoughts=False, thinking_budget=0),
            ),
        )
        return (response.text or "").strip()
