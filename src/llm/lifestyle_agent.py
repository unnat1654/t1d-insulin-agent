"""Lifestyle agent bridging user text, Gemini, and SharedContext."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.llm.gemini_client import GeminiClient
from src.llm.rag_pipeline import NutritionRAG
from src.llm.safety_filter import LLMSafetyFilter
from src.llm.trend_analyzer import (
    compute_glucose_trends,
    generate_meal_prompt_context,
)
from src.shared.context import SharedContext
import logging

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    recommendation: str
    parsed_payload: dict[str, Any]
    used_fallback: bool


class LLMLifestyleAgent:
    """Low-frequency advisor using Gemini with deterministic fallback parsing."""

    def __init__(
        self,
        gemini_client: GeminiClient | None = None,
        rag_pipeline: NutritionRAG | None = None,
        safety_filter: LLMSafetyFilter | None = None,
    ):
        self.gemini = gemini_client or GeminiClient()
        self.rag = rag_pipeline or NutritionRAG()
        self.safety = safety_filter or LLMSafetyFilter()

    @staticmethod
    def _context_summary(context: SharedContext) -> str:
        return (
            f"bg={context.current_bg:.1f}, trend={context.bg_trend.value}, "
            f"iob={context.iob:.2f}, tir24h={context.time_in_range_24h:.2f}"
        )

    @staticmethod
    def _safe_float(data: dict[str, Any], key: str, default: float) -> float:
        try:
            return float(data.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _extract_relative_time_min(text: str) -> float:
        lower = (text or "").lower()

        combined = re.search(
            r"\b(?:in|after)\s+(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\s*(?:and\s+)?(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)\b",
            lower,
        )
        if combined:
            hours = float(combined.group(1))
            minutes = float(combined.group(2))
            return max(hours * 60.0 + minutes, 0.0)

        mins = re.search(
            r"\b(?:in|after)\s+(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)\b",
            lower,
        )
        if mins:
            return max(float(mins.group(1)), 0.0)

        hours = re.search(
            r"\b(?:in|after)\s+(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b",
            lower,
        )
        if hours:
            return max(float(hours.group(1)) * 60.0, 0.0)

        return 0.0

    @staticmethod
    def _extract_cho_grams(text: str) -> float | None:
        lower = (text or "").lower()
        m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:g|gram|grams)\b", lower)
        if not m:
            return None
        value = float(m.group(1))
        return max(value, 0.0)

    @staticmethod
    def _extract_exercise_duration_min(text: str) -> float | None:
        lower = (text or "").lower()
        mins = re.search(r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)\b", lower)
        if mins:
            return max(float(mins.group(1)), 0.0)
        hours = re.search(r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b", lower)
        if hours:
            return max(float(hours.group(1)) * 60.0, 0.0)
        return None

    def _fallback_parse(self, user_text: str) -> dict[str, Any]:
        lower = user_text.lower()
        has_meal = any(k in lower for k in ["eat", "meal", "lunch", "dinner", "breakfast", "snack"])
        has_exercise = any(k in lower for k in ["run", "jog", "walk", "exercise", "gym", "hiit", "cycling", "swim"])
        meal_time_min = self._extract_relative_time_min(user_text) if has_meal else 0.0
        cho_grams = self._extract_cho_grams(user_text)

        exercise_type = "none"
        exercise_intensity = 0.0
        if has_exercise:
            exercise_type = "aerobic"
            exercise_intensity = 0.5
            if any(k in lower for k in ["lift", "weights", "hiit", "sprint", "resistance"]):
                exercise_type = "anaerobic"
                exercise_intensity = 0.85
            elif any(k in lower for k in ["sports", "soccer", "basketball", "tennis", "crossfit"]):
                exercise_type = "mixed"
                exercise_intensity = 0.65
            elif any(k in lower for k in ["light", "easy"]):
                exercise_intensity = 0.2
        exercise_duration_min = self._extract_exercise_duration_min(user_text)

        return {
            "has_meal": has_meal,
            "meal_description": user_text if has_meal else "",
            "meal_time_min": meal_time_min,
            "meal_cho_grams": cho_grams,
            "has_exercise": has_exercise,
            "exercise_type": exercise_type,
            "exercise_intensity": exercise_intensity,
            "exercise_duration_min": 30.0 if exercise_duration_min is None else exercise_duration_min,
            "recommendation": "Monitor CGM closely after meal/exercise updates.",
        }

    def process_user_input(self, user_text: str, context: SharedContext) -> LLMResponse:
        """
        Parse user text and update SharedContext.

        If Gemini is unavailable or response parsing fails, this falls back to
        deterministic parsing + local RAG heuristics.
        """
        used_fallback = False
        try:
            parsed = self.gemini.parse_user_input(
                user_text=user_text,
                context_summary=self._context_summary(context),
            )
        except Exception:
            parsed = self._fallback_parse(user_text)
            used_fallback = True

        meal_desc = str(parsed.get("meal_description", user_text))
        nutrition = self.rag.query_nutrition(meal_desc)

        has_meal = bool(parsed.get("has_meal", False))
        if has_meal:
            cho, gi, meal_time = self.safety.sanitize_meal(
                cho_grams=self._safe_float(parsed, "meal_cho_grams", nutrition.cho_grams),
                gi_score=self._safe_float(parsed, "meal_gi_score", nutrition.gi_score),
                meal_time_min=self._safe_float(parsed, "meal_time_min", 0.0),
            )
            context.planned_meal_cho = cho
            context.planned_meal_gi = gi
            context.planned_meal_time = meal_time

        has_exercise = bool(parsed.get("has_exercise", False))
        ex_info = self.rag.parse_exercise(user_text)
        planned, ex_type, ex_intensity, ex_duration = self.safety.sanitize_exercise(
            exercise_planned=has_exercise,
            exercise_type=str(parsed.get("exercise_type", ex_info.exercise_type.value)),
            intensity=self._safe_float(parsed, "exercise_intensity", ex_info.intensity),
            duration_min=self._safe_float(parsed, "exercise_duration_min", ex_info.duration_min),
        )
        context.exercise_planned = planned
        context.exercise_type = ex_type
        context.exercise_intensity = ex_intensity
        context.exercise_duration_min = ex_duration

        if not self.safety.validate_context(context):
            # Final fail-safe: clear unsafe updates.
            context.reset_meal_context()
            context.reset_exercise_context()
            recommendation = "Input rejected by safety filter. Please provide safer values."
        else:
            recommendation = str(
                parsed.get(
                    "recommendation",
                    "Meal and exercise context applied. Follow CGM trends and safety limits.",
                )
            )

        print(
            f"Parsed LLM output for text '{user_text}': "
            f"Meal Context (CHO={context.planned_meal_cho}, GI={context.planned_meal_gi}, Time={context.planned_meal_time} min) | "
            f"Exercise Context (Planned={context.exercise_planned}, Type={context.exercise_type}, Intensity={context.exercise_intensity}, Duration={context.exercise_duration_min} min)"
        )

        return LLMResponse(
            recommendation=recommendation,
            parsed_payload=parsed,
            used_fallback=used_fallback,
        )

    def generate_daily_meal_suggestion(
        self, trends: dict[str, Any], context: SharedContext
    ) -> str:
        """
        Generate daily meal suggestion based on glucose trends.

        Args:
            trends: Computed trend metrics from compute_glucose_trends
            context: SharedContext with current patient data

        Returns:
            Meal suggestion string
        """
        # Hardcoded meal suggestions fallback (used when LLM is unavailable)
        HARDCODE_MEAL_SUGGESTIONS = """Based on your glucose trends, here is a balanced North Indian meal plan for tomorrow:

**Breakfast (7:00 - 8:00 AM)**
- Carbohydrate target: 30-45 grams
- Suggestions: 
  - Poha (flattened rice) with vegetables and peanuts
  - Whole wheat roti with paneer or aloo
  - Oatmeal or dalia (broken wheat) with milk
  - Idli with sambar and coconut chutney
- Timing: Eat within 30 minutes of waking up

**Lunch (12:00 - 1:00 PM)**
- Carbohydrate target: 45-60 grams
- Suggestions:
  - 2-3 whole wheat rotis with dal (lentils) and vegetable curry
  - Brown rice with dal tadka and raita
  - Vegetable pulao or biryani with curd
  - Chapati with chana masala
- Timing: Keep meals consistent with your usual schedule

**Dinner (6:00 - 7:00 PM)**
- Carbohydrate target: 45-60 grams
- Suggestions:
  - 2-3 whole wheat rotis with dal, mixed vegetable sabzi
  - Brown rice with fish curry or chicken curry and salad
  - Vegetable soup with multigrain roti
  - Moong dal khichdi with ghee-free vegetables
- Timing: Finish eating at least 3 hours before bedtime

**Snacks (if needed between meals)**
- Roasted chana (chickpeas)
- Handful of nuts (almonds, walnuts)
- Fresh fruit (apple, pear, orange)
- Buttermilk (chaas) without added sugar

**Precautions:**
- Monitor your glucose levels before and after meals
- Use whole wheat flour (atta) instead of refined flour (maida)
- Include fiber-rich foods like dal, vegetables, and whole grains
- Avoid excessive ghee and oil; use minimal amounts
- Stay hydrated throughout the day
- If you notice patterns of high or low glucose, adjust carbohydrate portions accordingly"""

        # Check if we should generate proactive suggestion
        prompt_context = generate_meal_prompt_context(trends, context)

        prompt = f"""{prompt_context}

Based on the glucose trends above, provide a detailed three-meal diet plan for tomorrow:
1. **Breakfast** - Timing, carbohydrate target (grams), specific food suggestions
2. **Lunch** - Timing, carbohydrate target (grams), specific food suggestions
3. **Dinner** - Timing, carbohydrate target (grams), specific food suggestions
4. Any precautions based on recent patterns

Format as a friendly, actionable meal plan with clear sections for each meal."""

        try:
            # Check if Gemini is configured
            if not self.gemini.is_configured():
                logger.warning("Gemini API key not configured")
                return HARDCODE_MEAL_SUGGESTIONS
            
            raw = self.gemini._request(prompt)
            text = (
                raw["candidates"][0]["content"]["parts"][0]["text"]
                if raw.get("candidates")
                else ""
            )
            # Return the text directly since the prompt asks for plain text, not JSON
            if text:
                return text
            return HARDCODE_MEAL_SUGGESTIONS
        except Exception as e:
            logger.warning(f"LLM meal suggestion failed: {e}")
            return HARDCODE_MEAL_SUGGESTIONS

    def _fallback_parse_meal_suggestion(self, user_text: str) -> bool:
        """
        Check if user is requesting meal suggestions via chat.

        Args:
            user_text: User input text

        Returns:
            True if user is requesting meal suggestions
        """
        lower = user_text.lower()
        meal_keywords = [
            "meal suggestion",
            "meal plan",
            "what should i eat",
            "daily meal",
            "give me meal",
            "food suggestion",
            "eat tomorrow",
        ]
        return any(kw in lower for kw in meal_keywords)
