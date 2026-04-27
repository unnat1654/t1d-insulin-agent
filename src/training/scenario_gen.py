"""
Enhanced scenario generator for RL training.

Extends simglucose's RandomScenario to produce more diverse and
realistic daily meal/exercise scenarios for robust agent training.
"""

import numpy as np
from scipy.stats import truncnorm
from datetime import datetime
from simglucose.simulation.scenario import Action, Scenario


class EnhancedScenarioGenerator(Scenario):
    """
    Generate realistic daily scenarios with meals and optional snacks.

    Compared to simglucose's built-in RandomScenario, this generator:
    - Supports configurable CHO ranges per meal
    - Generates varied snacking patterns
    - Provides a structured scenario dict for logging
    - Will support exercise events in Phase 2
    """

    def __init__(
        self,
        start_time: datetime = None,
        seed: int | None = None,
        num_days: int = 2,
        min_exercise_events_per_day: int = 0,
        max_exercise_events_per_day: int = 2,
    ):
        """
        Args:
            start_time: Simulation start time.
            seed: Random seed.
            num_days: Number of days to generate scenarios for.
            min_exercise_events_per_day: Minimum number of exercise events/day.
            max_exercise_events_per_day: Maximum number of exercise events/day.
        """
        if start_time is None:
            start_time = datetime(2018, 1, 1, 0, 0, 0)
        super().__init__(start_time=start_time)
        self._seed = seed
        self.num_days = num_days
        self.min_exercise_events_per_day = max(0, int(min_exercise_events_per_day))
        self.max_exercise_events_per_day = max(
            self.min_exercise_events_per_day, int(max_exercise_events_per_day)
        )
        self.random_gen = np.random.RandomState(seed)
        self._scenario = self._generate_multi_day()

    def get_action(self, t):
        """Return the meal action at time t."""
        delta_t = t - datetime.combine(t.date(), datetime.min.time())
        t_sec = delta_t.total_seconds()
        t_min = int(np.floor(t_sec / 60.0))

        # Check across all days
        day_offset = (t - self.start_time).days
        adjusted_t_min = t_min + day_offset * 1440  # minutes in a day

        if adjusted_t_min in self._meal_times:
            idx = self._meal_times.index(adjusted_t_min)
            return Action(meal=self._meal_amounts[idx])
        return Action(meal=0)

    def _generate_multi_day(self):
        """Generate meal scenarios for multiple days."""
        self._meal_times = []
        self._meal_amounts = []
        self._exercise_events = []

        for day in range(self.num_days):
            day_scenario = self._generate_day()
            for meal in day_scenario["meals"]:
                # Convert time string to minutes from midnight + day offset
                h, m = map(int, meal["time"].split(":"))
                abs_min = h * 60 + m + day * 1440
                self._meal_times.append(abs_min)
                self._meal_amounts.append(meal["cho"])
            for event in day_scenario["exercise"]:
                h, m = map(int, event["time"].split(":"))
                start_abs_min = h * 60 + m + day * 1440
                event_copy = dict(event)
                event_copy["start_min"] = start_abs_min
                event_copy["end_min"] = start_abs_min + event_copy["duration_min"]
                self._exercise_events.append(event_copy)

        self._exercise_events.sort(key=lambda e: e["start_min"])
        return {
            "meal_times": self._meal_times,
            "meal_amounts": self._meal_amounts,
            "exercise_events": self._exercise_events,
        }

    def _generate_day(self) -> dict:
        """Generate a single day's worth of meals."""
        meals = []
        exercise = []

        # Main meals with configurable distributions
        meal_configs = [
            {"name": "breakfast", "time_mu": 7.0, "time_sigma": 0.75,
             "time_lb": 5.5, "time_ub": 9.0,
             "cho_mu": 45, "cho_sigma": 15, "prob": 0.95},
            {"name": "lunch", "time_mu": 12.5, "time_sigma": 0.75,
             "time_lb": 11.0, "time_ub": 14.0,
             "cho_mu": 65, "cho_sigma": 15, "prob": 0.95},
            {"name": "dinner", "time_mu": 19.0, "time_sigma": 1.0,
             "time_lb": 17.0, "time_ub": 21.0,
             "cho_mu": 75, "cho_sigma": 20, "prob": 0.95},
        ]

        for cfg in meal_configs:
            if self.random_gen.rand() < cfg["prob"]:
                t_hr = float(truncnorm.rvs(
                    a=(cfg["time_lb"] - cfg["time_mu"]) / cfg["time_sigma"],
                    b=(cfg["time_ub"] - cfg["time_mu"]) / cfg["time_sigma"],
                    loc=cfg["time_mu"],
                    scale=cfg["time_sigma"],
                    random_state=self.random_gen,
                ))
                cho = max(10, int(self.random_gen.normal(cfg["cho_mu"], cfg["cho_sigma"])))
                h = int(t_hr)
                m = int((t_hr - h) * 60)
                meals.append({
                    "time": f"{h:02d}:{m:02d}",
                    "cho": cho,
                    "name": cfg["name"],
                })

        # Random snacks (1–3 per day)
        n_snacks = self.random_gen.randint(0, 4)
        for _ in range(n_snacks):
            t_hr = self.random_gen.uniform(8, 22)
            cho = max(5, int(self.random_gen.normal(15, 8)))
            h = int(t_hr)
            m = int((t_hr - h) * 60)
            meals.append({
                "time": f"{h:02d}:{m:02d}",
                "cho": cho,
                "name": "snack",
            })

        # Sort by time
        meals.sort(key=lambda x: x["time"])

        n_exercise = self.random_gen.randint(
            self.min_exercise_events_per_day,
            self.max_exercise_events_per_day + 1,
        )
        exercise_types = ["aerobic", "anaerobic", "mixed"]
        for _ in range(n_exercise):
            t_hr = self.random_gen.uniform(6.0, 21.0)
            duration_min = int(self.random_gen.randint(20, 76))
            intensity = float(np.round(self.random_gen.uniform(0.2, 0.95), 2))
            h = int(t_hr)
            m = int((t_hr - h) * 60)
            exercise.append(
                {
                    "time": f"{h:02d}:{m:02d}",
                    "type": str(self.random_gen.choice(exercise_types)),
                    "intensity": intensity,
                    "duration_min": duration_min,
                }
            )

        exercise.sort(key=lambda x: x["time"])
        return {"meals": meals, "exercise": exercise}

    def get_current_exercise(self, t: datetime):
        """Return exercise event active at time t, or None."""
        delta_t = t - self.start_time
        t_min = int(np.floor(delta_t.total_seconds() / 60.0))
        for event in self._exercise_events:
            if event["start_min"] <= t_min < event["end_min"]:
                return event
        return None

    def get_upcoming_exercise(self, t: datetime, lookahead_min: int = 120):
        """Return upcoming exercise events within a lookahead window."""
        delta_t = t - self.start_time
        t_min = int(np.floor(delta_t.total_seconds() / 60.0))
        lookahead = max(int(lookahead_min), 0)
        window_end = t_min + lookahead
        return [
            event
            for event in self._exercise_events
            if t_min <= event["start_min"] <= window_end
        ]

    def reset(self):
        """Reset the scenario generator."""
        self.random_gen = np.random.RandomState(self._seed)
        self._scenario = self._generate_multi_day()

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        self._seed = seed
        self.reset()
