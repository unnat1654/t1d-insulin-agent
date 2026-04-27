"""SharedContext: the data bus between RL and LLM agents."""

from dataclasses import dataclass, field
from src.shared.types import BGTrend, ExerciseType


@dataclass
class SharedContext:
    """
    Shared state between the RL agent (high-frequency loop) and the
    LLM lifestyle agent (low-frequency loop).

    Updated by both loops at different cadences:
    - RL agent updates RL→LLM fields every step (3–5 min)
    - LLM agent updates LLM→RL fields on user interaction (hourly+)
    """

    # ──── RL → LLM (updated every RL step) ────
    current_bg: float = 120.0                  # Latest CGM reading (mg/dL)
    bg_trend: BGTrend = BGTrend.STABLE         # Current glucose trend
    insulin_sensitivity_estimate: float = 1.0  # Learned sensitivity
    time_in_range_24h: float = 0.0             # % TIR over last 24h
    recent_hypo_events: int = 0                # Hypo count in last 24h
    recent_hyper_events: int = 0               # Hyper count in last 24h
    iob: float = 0.0                           # Current insulin on board (U)

    # ──── LLM → RL (updated on user interaction) ────
    planned_meal_cho: float = 0.0              # Grams of CHO for next meal
    planned_meal_gi: float = 0.5               # Glycemic index (0–1)
    planned_meal_time: float = 0.0             # Minutes until planned meal
    exercise_planned: bool = False             # Is exercise imminent?
    exercise_intensity: float = 0.0            # 0–1 scale
    exercise_type: ExerciseType = ExerciseType.NONE
    exercise_duration_min: float = 0.0         # Expected duration (min)

    # ──── Patient profile (static, set once) ────
    age: int = 30
    weight_kg: float = 70.0
    diabetes_duration_years: float = 10.0
    total_daily_dose: float = 40.0             # Total daily insulin dose (U)

    def reset_meal_context(self):
        """Clear meal context after meal has been processed."""
        self.planned_meal_cho = 0.0
        self.planned_meal_gi = 0.5
        self.planned_meal_time = 0.0

    def reset_exercise_context(self):
        """Clear exercise context after exercise ends."""
        self.exercise_planned = False
        self.exercise_intensity = 0.0
        self.exercise_type = ExerciseType.NONE
        self.exercise_duration_min = 0.0
