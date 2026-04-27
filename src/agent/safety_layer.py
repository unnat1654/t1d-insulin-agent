"""
Safety layer: hard constraints that override RL actions.

This layer sits between the RL agent's output and the insulin pump.
It is non-negotiable for medical applications — the RL agent cannot
bypass these constraints.
"""

import numpy as np
from src.shared.types import BGTrend


class SafetyLayer:
    """
    Hard safety constraints that override RL-proposed insulin actions.

    Rules (in priority order):
        1. Suspend insulin delivery during hypoglycemia (BG < MIN_BG)
        2. Reduce insulin when glucose is falling and BG is low-normal
        3. Zero insulin when IOB exceeds ceiling (prevent stacking)
        4. Rate-limit: clip action to [0, MAX_BASAL_RATE]
    """

    def __init__(
        self,
        max_basal_rate: float = 5.0,
        max_bolus: float = 15.0,
        min_bg_for_insulin: float = 70.0,
        iob_ceiling: float = 20.0,
        low_bg_threshold: float = 100.0,
    ):
        """
        Args:
            max_basal_rate: Maximum basal insulin rate (U/hr).
            max_bolus: Maximum single bolus dose (U).
            min_bg_for_insulin: BG threshold below which insulin is suspended (mg/dL).
            iob_ceiling: Maximum allowed insulin on board (U).
            low_bg_threshold: BG threshold for the "falling glucose" reduction rule.
        """
        self.max_basal_rate = max_basal_rate
        self.max_bolus = max_bolus
        self.min_bg_for_insulin = min_bg_for_insulin
        self.iob_ceiling = iob_ceiling
        self.low_bg_threshold = low_bg_threshold

    def filter_action(
        self,
        action: float,
        bg: float,
        iob: float,
        bg_trend: BGTrend,
    ) -> float:
        """
        Apply safety constraints to an RL-proposed basal insulin action.

        Args:
            action: Proposed basal rate (U/hr) from the RL agent.
            bg: Current blood glucose (mg/dL).
            iob: Current insulin on board (U).
            bg_trend: Current glucose trend direction.

        Returns:
            Safety-filtered basal rate (U/hr). May be 0 if safety requires
            insulin suspension.
        """
        # Rule 1: Suspend insulin delivery during hypoglycemia
        if bg < self.min_bg_for_insulin:
            return 0.0

        # Rule 2: Reduce insulin on falling glucose when BG is low-normal
        if bg < self.low_bg_threshold and bg_trend == BGTrend.FALLING:
            action = action * 0.5  # halve the dose

        # Rule 3: IOB ceiling — prevent insulin stacking
        if iob > self.iob_ceiling:
            return 0.0

        # Rule 4: Rate limiting — clip to valid range
        action = float(np.clip(action, 0.0, self.max_basal_rate))

        return action

    def filter_bolus(self, bolus: float, bg: float, iob: float) -> float:
        """
        Apply safety constraints to a bolus dose.

        Args:
            bolus: Proposed bolus dose (U).
            bg: Current blood glucose (mg/dL).
            iob: Current insulin on board (U).

        Returns:
            Safety-filtered bolus dose (U).
        """
        # No bolus during hypoglycemia
        if bg < self.min_bg_for_insulin:
            return 0.0

        # No bolus if IOB is too high
        if iob > self.iob_ceiling:
            return 0.0

        # Clip to max bolus
        bolus = float(np.clip(bolus, 0.0, self.max_bolus))

        return bolus
