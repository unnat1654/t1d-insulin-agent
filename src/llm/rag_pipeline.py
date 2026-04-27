"""Lightweight nutrition/exercise lookup used by the LLM agent."""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.shared.types import ExerciseType


@dataclass
class NutritionInfo:
    cho_grams: float
    gi_score: float
    fat_grams: float
    protein_grams: float


@dataclass
class ExerciseInfo:
    exercise_type: ExerciseType
    intensity: float
    duration_min: float


class NutritionRAG:
    """
    Keyword-based fallback RAG.

    This is intentionally simple for now and can be replaced by a vector DB
    backed by USDA/GI sources later.
    """

    _FOOD_DB = {
        "pasta": NutritionInfo(cho_grams=45.0, gi_score=0.65, fat_grams=2.0, protein_grams=8.0),
        "rice": NutritionInfo(cho_grams=50.0, gi_score=0.72, fat_grams=1.0, protein_grams=4.0),
        "bread": NutritionInfo(cho_grams=25.0, gi_score=0.75, fat_grams=2.0, protein_grams=4.0),
        "banana": NutritionInfo(cho_grams=27.0, gi_score=0.52, fat_grams=0.3, protein_grams=1.3),
        "apple": NutritionInfo(cho_grams=20.0, gi_score=0.38, fat_grams=0.2, protein_grams=0.5),
        "chicken": NutritionInfo(cho_grams=0.0, gi_score=0.10, fat_grams=8.0, protein_grams=25.0),
        "pizza": NutritionInfo(cho_grams=36.0, gi_score=0.80, fat_grams=12.0, protein_grams=15.0),
        "oatmeal": NutritionInfo(cho_grams=27.0, gi_score=0.55, fat_grams=3.0, protein_grams=5.0),
    }

    _EXERCISE_KEYWORDS = {
        ExerciseType.AEROBIC: ["run", "jog", "cycling", "cycle", "swim", "walk", "cardio"],
        ExerciseType.ANAEROBIC: ["lift", "weights", "hiit", "sprint", "resistance"],
        ExerciseType.MIXED: ["sports", "soccer", "basketball", "tennis", "crossfit"],
    }

    def query_nutrition(self, meal_text: str) -> NutritionInfo:
        text = (meal_text or "").lower()
        matched = [info for key, info in self._FOOD_DB.items() if key in text]

        if not matched:
            return NutritionInfo(cho_grams=40.0, gi_score=0.60, fat_grams=10.0, protein_grams=15.0)

        cho = sum(x.cho_grams for x in matched)
        fat = sum(x.fat_grams for x in matched)
        protein = sum(x.protein_grams for x in matched)
        gi = sum(x.gi_score for x in matched) / len(matched)
        return NutritionInfo(cho_grams=cho, gi_score=gi, fat_grams=fat, protein_grams=protein)

    def parse_exercise(self, exercise_text: str) -> ExerciseInfo:
        text = (exercise_text or "").lower()
        etype = ExerciseType.NONE
        for candidate_type, keywords in self._EXERCISE_KEYWORDS.items():
            if any(k in text for k in keywords):
                etype = candidate_type
                break

        intensity = 0.5
        if any(k in text for k in ["light", "easy", "walk"]):
            intensity = 0.2
        elif any(k in text for k in ["moderate", "jog"]):
            intensity = 0.5
        elif any(k in text for k in ["hard", "vigorous", "hiit", "sprint"]):
            intensity = 0.85

        duration_min = 30.0
        duration_match = re.search(r"(\d+)\s*(min|mins|minutes)", text)
        if duration_match:
            duration_min = float(duration_match.group(1))

        return ExerciseInfo(
            exercise_type=etype,
            intensity=float(max(0.0, min(1.0, intensity))),
            duration_min=max(0.0, duration_min),
        )
