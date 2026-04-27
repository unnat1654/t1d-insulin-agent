"""Safety filter for LLM-produced meal/exercise context."""

from __future__ import annotations

from dataclasses import dataclass

from src.shared.context import SharedContext
from src.shared.types import ExerciseType


@dataclass
class LLMConstraints:
    max_meal_cho: float = 150.0
    max_meal_gi: float = 1.0
    max_exercise_intensity: float = 1.0
    max_exercise_duration_min: float = 180.0


class LLMSafetyFilter:
    """Clamp and validate context updates from LLM outputs."""

    def __init__(self, constraints: LLMConstraints | None = None):
        self.constraints = constraints or LLMConstraints()

    def sanitize_meal(self, cho_grams: float, gi_score: float, meal_time_min: float) -> tuple[float, float, float]:
        cho = min(max(float(cho_grams), 0.0), self.constraints.max_meal_cho)
        gi = min(max(float(gi_score), 0.0), self.constraints.max_meal_gi)
        meal_time = max(float(meal_time_min), 0.0)
        return cho, gi, meal_time

    def sanitize_exercise(
        self,
        exercise_planned: bool,
        exercise_type: str,
        intensity: float,
        duration_min: float,
    ) -> tuple[bool, ExerciseType, float, float]:
        planned = bool(exercise_planned)
        try:
            etype = ExerciseType(exercise_type)
        except Exception:
            etype = ExerciseType.NONE

        if not planned:
            return False, ExerciseType.NONE, 0.0, 0.0

        intensity = min(max(float(intensity), 0.0), self.constraints.max_exercise_intensity)
        duration = min(max(float(duration_min), 0.0), self.constraints.max_exercise_duration_min)
        if etype == ExerciseType.NONE:
            etype = ExerciseType.AEROBIC
        return planned, etype, intensity, duration

    def validate_context(self, context: SharedContext) -> bool:
        if context.planned_meal_cho < 0 or context.planned_meal_gi < 0:
            return False
        if context.exercise_intensity < 0 or context.exercise_intensity > 1:
            return False
        if context.exercise_duration_min < 0:
            return False
        return True
