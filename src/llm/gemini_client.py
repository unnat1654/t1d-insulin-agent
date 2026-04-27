"""Gemini API client for structured lifestyle parsing."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests


class GeminiClient:
    """Small REST client for Gemini text parsing."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-1.5-flash",
        timeout_sec: float = 15.0,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model
        self.timeout_sec = timeout_sec
        self.base_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )

    def is_configured(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _extract_json(raw_text: str) -> dict[str, Any]:
        text = raw_text.strip()

        # Handle fenced JSON blocks first.
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        # Fall back to first object span.
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                text = text[start : end + 1]

        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Gemini output JSON must be an object.")
        return data

    def _request(self, prompt: str) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        url = f"{self.base_url}?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
            },
        }
        response = requests.post(url, json=payload, timeout=self.timeout_sec)
        response.raise_for_status()
        return response.json()

    def parse_user_input(self, user_text: str, context_summary: str = "") -> dict[str, Any]:
        """
        Parse meal/exercise user text into structured JSON.

        Returns keys:
          has_meal, meal_description, meal_time_min, has_exercise, exercise_type,
          exercise_intensity, exercise_duration_min, recommendation
        """
        schema_prompt = (
            "Return JSON only with keys: "
            "has_meal (bool), meal_description (string), meal_time_min (number), "
            "has_exercise (bool), exercise_type (string: none|aerobic|anaerobic|mixed), "
            "exercise_intensity (number 0-1), exercise_duration_min (number), "
            "recommendation (string). "
            "If unknown, use safe defaults."
        )
        prompt = (
            f"{schema_prompt}\n\n"
            f"Current diabetes context:\n{context_summary}\n\n"
            f"User message:\n{user_text}"
        )
        raw = self._request(prompt)
        try:
            text = (
                raw["candidates"][0]["content"]["parts"][0]["text"]
                if raw.get("candidates")
                else "{}"
            )
            return self._extract_json(text)
        except Exception as exc:  # pragma: no cover - exercised in error paths
            raise ValueError(f"Failed to parse Gemini response: {exc}") from exc
