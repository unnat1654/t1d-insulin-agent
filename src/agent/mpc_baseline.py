"""
Insulin delivery MPC controllers.

ZoneMPCController          — Phase 2 physics-based nominal controller.
                             Uses the Bergman Minimal Model with online EKF
                             state/parameter estimates over a receding horizon.

LegacyMPCBaselineController — original linearised point-tracking MPC retained
                              for benchmarking.  Previously named
                              MPCBaselineController.

MPCBaselineController       — backward-compat alias for the legacy controller.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.agent.glucose_model import BergmanModel


# ---------------------------------------------------------------------------
# ZoneMPCController — Phase 2 physics-based nominal controller
# ---------------------------------------------------------------------------

class ZoneMPCController:
    """
    Zone Model Predictive Controller for basal insulin delivery.

    Objective over a receding horizon of H steps (default H=24, i.e. 2 h at
    5-min sample time):

        min  Σ_{k=1}^H  J_zone(G_k)  +  λ_s · Σ_{k=0}^{H-1} (u_{k+1} − u_k)²

        s.t.  0 ≤ u_k ≤ max_basal_rate   for all k

    Zone cost (asymmetric — hypoglycemia penalised more heavily):

        J_zone(G) = 0                        if zone_low ≤ G ≤ zone_high
                  = w_low  · (G − zone_low)²  if G < zone_low
                  = w_high · (G − zone_high)² if G > zone_high

    Forward simulation uses the Bergman Minimal Model with the EKF's current
    state and parameter estimates so the MPC is implicitly personalised to each
    patient at every step without explicit calibration.

    IOB is propagated with a first-order linear decay approximation:
        IOB_{k+1} = IOB_k · (1 − dt_min / DIA_min)  +  u_k · dt_hr

    The solver is scipy SLSQP.  With warm-starting from the previous solution
    typical convergence is ≤ 10 iterations per call.
    """

    def __init__(
        self,
        ekf,                            # GlucoseEKF — source of current model state
        horizon_steps: int = 24,        # prediction horizon (steps)
        zone_low: float = 80.0,         # mg/dL — lower zone boundary
        zone_high: float = 140.0,       # mg/dL — upper zone boundary
        w_low: float = 4.0,             # hypo penalty weight (heavier than hyper)
        w_high: float = 1.0,            # hyper penalty weight
        smoothness_weight: float = 0.05,
        max_basal_rate: float = 5.0,    # U/hr — hard upper bound on u
        dia_hours: float = 4.0,         # Duration of Insulin Action
        sample_time_min: int = 5,       # CGM/step interval (minutes)
    ) -> None:
        self._ekf = ekf
        self.horizon_steps = max(1, int(horizon_steps))
        self.zone_low = float(zone_low)
        self.zone_high = float(zone_high)
        self.w_low = float(w_low)
        self.w_high = float(w_high)
        self.smoothness_weight = float(smoothness_weight)
        self.max_basal_rate = max(float(max_basal_rate), 0.0)
        self._dia_min = float(dia_hours) * 60.0
        self._sample_time = int(sample_time_min)

        # Local Bergman model used exclusively for MPC rollouts.
        # Gb is synced from the EKF at the start of each compute_action() call.
        self._bergman = BergmanModel(
            basal_glucose=100.0,
            sample_time_min=sample_time_min,
        )

        self._warm_start: np.ndarray | None = None
        self.last_proposal: float = 0.0

    # ── Public interface ────────────────────────────────────────────────────

    def compute_action(self, current_iob: float) -> float:
        """
        Solve the zone-MPC optimisation and return the first-step optimal basal.

        Must be called *after* the EKF has been updated for the current step so
        the optimisation uses the most recent physiological state estimates.

        Args:
            current_iob: Current insulin on board from IOBTracker (U).

        Returns:
            Optimal basal rate for the current step (U/hr) in [0, max_basal_rate].
            Also stored as self.last_proposal for injection into the RL obs vector.
        """
        # Sync Bergman model basal glucose from EKF (updated each episode reset)
        self._bergman.Gb = self._ekf.basal_glucose

        # Reconstruct EKF state from the public last_output so we don't touch _z
        out = self._ekf.last_output
        log_SG = float(np.log(max(out.SG_est, 1e-10)))
        log_SI = float(np.log(max(out.SI_est, 1e-10)))
        log_ka = float(np.log(max(out.ka_est, 1e-10)))
        z0 = np.array([out.G_est, out.X_est, log_SG, log_SI, log_ka],
                      dtype=np.float64)
        cob0 = float(self._ekf.cob)
        iob0 = float(current_iob)

        # Initial guess: shift previous solution (warm start) or use default
        if (self._warm_start is not None
                and self._warm_start.shape[0] == self.horizon_steps):
            u0 = np.roll(self._warm_start, -1)
            u0[-1] = u0[-2]
        else:
            # Moderate flat basal (30 % of max, capped at 1.5 U/hr)
            u0 = np.full(self.horizon_steps,
                         min(0.3 * self.max_basal_rate, 1.5))

        bounds = [(0.0, self.max_basal_rate)] * self.horizon_steps

        result = minimize(
            fun=self._rollout_cost,
            x0=u0,
            args=(z0, cob0, iob0),
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 30, "ftol": 1e-4},
        )

        u_opt = np.clip(result.x, 0.0, self.max_basal_rate)
        self._warm_start = u_opt.copy()
        self.last_proposal = float(u_opt[0])
        return self.last_proposal

    def reset(self) -> None:
        """Clear warm-start cache for a new episode."""
        self._warm_start = None
        self.last_proposal = 0.0

    # ── Private helpers ────────────────────────────────────────────────────

    def _rollout_cost(
        self,
        u_seq: np.ndarray,
        z0: np.ndarray,
        cob0: float,
        iob0: float,
    ) -> float:
        """
        Simulate horizon_steps forward and return total zone cost + smoothness.

        No side effects — BergmanModel.step() is purely functional.

        Args:
            u_seq: Control sequence shape (horizon_steps,) in U/hr.
            z0:    EKF state at current step [G, X, log_SG, log_SI, log_ka].
            cob0:  Carbs on board at current step (g).
            iob0:  Insulin on board at current step (U).
        """
        z = z0.copy()
        cob = float(cob0)
        iob = float(iob0)
        dt_min = float(self._sample_time)
        dt_hr = dt_min / 60.0
        # Linear decay rate per step — first-order approximation of Scheiner curve
        iob_decay = max(0.0, 1.0 - dt_min / max(self._dia_min, dt_min))

        total_cost = 0.0
        prev_u = float(u_seq[0])

        for k in range(self.horizon_steps):
            u = float(u_seq[k])

            # Carb absorption rate from the (invariant) log_ka in the state
            ka = float(np.exp(z[4]))    # z[4] = log_ka, bounded by EKF

            # Advance Bergman model: z_{k+1} = f(z_k, iob_k, cob_k)
            z = self._bergman.step(z, iob, cob)
            G = float(z[0])

            # Zone cost (asymmetric)
            if G < self.zone_low:
                total_cost += self.w_low * (G - self.zone_low) ** 2
            elif G > self.zone_high:
                total_cost += self.w_high * (G - self.zone_high) ** 2

            # Smoothness penalty (skip first step — no prior action yet)
            if k > 0:
                total_cost += self.smoothness_weight * (u - prev_u) ** 2

            # Advance COB: exponential decay with current absorption rate
            cob = max(0.0, cob * np.exp(-ka * dt_min))

            # Advance IOB: linear decay + new basal delivered this step
            iob = iob * iob_decay + u * dt_hr

            prev_u = u

        return float(total_cost)


# ---------------------------------------------------------------------------
# LegacyMPCBaselineController — kept for benchmarking
# ---------------------------------------------------------------------------

class LegacyMPCBaselineController:
    """
    Original linearised point-tracking MPC.

    Retained for benchmarking comparisons only.  Superseded by
    ZoneMPCController in Phase 2.

    Previously named MPCBaselineController (alias preserved below for
    backward compatibility with evaluate.py).
    """

    def __init__(
        self,
        target_bg: float = 120.0,
        horizon_steps: int = 6,
        bg_sensitivity_per_u: float = 12.0,
        smoothness_weight: float = 0.2,
        max_bolus: float = 10.0,
    ):
        self.target_bg = target_bg
        self.horizon_steps = max(1, int(horizon_steps))
        self.bg_sensitivity_per_u = max(float(bg_sensitivity_per_u), 1e-6)
        self.smoothness_weight = max(float(smoothness_weight), 0.0)
        self.max_bolus = max(float(max_bolus), 0.0)
        self._prev_basal = 0.0

    def reset(self):
        self._prev_basal = 0.0

    def _predict_cost(self, bg_now: float, basal: float) -> float:
        bg = float(bg_now)
        total_cost = 0.0
        for _ in range(self.horizon_steps):
            bg = bg - (basal * self.bg_sensitivity_per_u / self.horizon_steps)
            total_cost += (bg - self.target_bg) ** 2
        total_cost += self.smoothness_weight * (basal - self._prev_basal) ** 2
        return float(total_cost)

    def policy(
        self,
        cgm: float,
        iob: float,
        max_basal: float,
        max_bolus: float | None = None,
    ) -> tuple[float, float]:
        """Return (basal, bolus) action proposal."""
        grid = np.linspace(0.0, max(max_basal, 0.0), num=21)
        best_basal = min(
            grid, key=lambda b: self._predict_cost(cgm - 2.0 * iob, float(b))
        )
        best_basal = float(np.clip(best_basal, 0.0, max_basal))

        bolus_cap = (
            self.max_bolus if max_bolus is None else min(self.max_bolus, max_bolus)
        )
        bolus = 0.0
        if cgm > 180:
            bolus = (cgm - self.target_bg) / 60.0
            bolus = float(np.clip(bolus, 0.0, bolus_cap))

        self._prev_basal = best_basal
        return best_basal, bolus


# Backward-compat alias — evaluate.py imports this name directly
MPCBaselineController = LegacyMPCBaselineController
