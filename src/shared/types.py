"""Shared type definitions for the insulin delivery RL agent."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class BGTrend(Enum):
    """Blood glucose trend direction."""
    RISING = "rising"
    STABLE = "stable"
    FALLING = "falling"


class ExerciseType(Enum):
    """Exercise classification by physiological effect."""
    NONE = "none"
    AEROBIC = "aerobic"       # running, cycling, swimming
    ANAEROBIC = "anaerobic"   # weight training, HIIT
    MIXED = "mixed"           # combination


@dataclass
class MealContext:
    """Structured meal information for the RL observation."""
    cho_grams: float = 0.0        # Carbohydrate content in grams
    gi_score: float = 0.5         # Glycemic index (0–1 scale)
    time_since_meal_min: float = 0.0  # Minutes since last meal
    is_announced: bool = False    # Whether meal was pre-announced

    def to_features(self) -> list[float]:
        """Convert to flat feature vector for RL observation."""
        return [
            self.cho_grams / 100.0,       # normalize to ~[0, 1]
            self.gi_score,
            self.time_since_meal_min / 360.0,  # normalize by 6 hours
            float(self.is_announced),
        ]


@dataclass
class ExerciseContext:
    """Structured exercise information for the RL observation."""
    is_exercising: bool = False
    intensity: float = 0.0           # 0–1 scale
    exercise_type: ExerciseType = ExerciseType.NONE
    minutes_remaining: float = 0.0
    sensitivity_modifier: float = 1.0  # insulin sensitivity multiplier

    def to_features(self) -> list[float]:
        """Convert to flat feature vector for RL observation."""
        return [
            float(self.is_exercising),
            self.intensity,
            self.minutes_remaining / 120.0,  # normalize by 2 hours
        ]


@dataclass
class PatientProfile:
    """
    Low-frequency patient-state/profile features for the RL observation.

    These features provide additional context beyond short-horizon CGM history.
    """

    icr: float = 12.0  # insulin-to-carb ratio (g/U)
    isf: float = 50.0  # insulin sensitivity factor (mg/dL per U)
    basal_rate_u_hr: float = 1.0
    hours_since_exercise: float = 24.0

    def to_features(self) -> list[float]:
        return [
            self.icr / 30.0,
            self.isf / 120.0,
            self.basal_rate_u_hr / 5.0,
            min(max(self.hours_since_exercise, 0.0), 48.0) / 48.0,
        ]


# Patient name lists for simglucose
ADOLESCENT_PATIENTS = [f"adolescent#{i:03d}" for i in range(1, 11)]
ADULT_PATIENTS = [f"adult#{i:03d}" for i in range(1, 11)]
CHILD_PATIENTS = [f"child#{i:03d}" for i in range(1, 11)]
ALL_PATIENTS = ADOLESCENT_PATIENTS + ADULT_PATIENTS + CHILD_PATIENTS
