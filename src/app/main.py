"""Simple CLI entry point for Phase 3 LLM integration testing."""

from __future__ import annotations

import os

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None

from src.llm.lifestyle_agent import LLMLifestyleAgent
from src.shared.context import SharedContext


def run_demo():
    if load_dotenv is not None:
        load_dotenv()

    context = SharedContext()
    agent = LLMLifestyleAgent()

    print("Phase 3 LLM demo (Gemini-backed with fallback parser).")
    print("Set GEMINI_API_KEY in .env to enable Gemini API calls.")
    print("Type 'exit' to quit.\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        response = agent.process_user_input(user_text, context)
        print(f"Recommendation: {response.recommendation}")
        print(
            "Context => "
            f"meal_cho={context.planned_meal_cho:.1f}, "
            f"meal_gi={context.planned_meal_gi:.2f}, "
            f"meal_time_min={context.planned_meal_time:.1f}, "
            f"exercise={context.exercise_type.value}, "
            f"intensity={context.exercise_intensity:.2f}, "
            f"duration={context.exercise_duration_min:.1f} min"
        )
        if response.used_fallback:
            print("(Fallback parser used; Gemini unavailable or parse failed.)")
        print()


if __name__ == "__main__":
    run_demo()
