"""
Feature engineering pipeline for the RL insulin agent — Phase 1–4 redesign.

Observation vector layout:

  Phase 1–3 (22 dimensions, default):
    [EKF features (10)] + [COB (1)] + [IOB (1)] + [MPC proposal (1)]
    + [time_sin, time_cos (2)] + [meal_features (4)] + [exercise_features (3)]

  Phase 4 (28 dimensions, when disaster_memory is provided):
    Phase 1–3 layout (22) + [disaster features (6)]

EKF features:
  G_est, X_est, I_est, SG_est, SI_est, ka_est, pred_error, σ_G, σ_SI, σ_ka

Disaster features (6):
  max_sim_any, max_sim_hypo, max_sim_hyper, recent_flag,
  hypo_fraction, total_events_norm

Removed from previous version:
  - Raw CGM history (48) + ROC (47) — replaced by EKF state
  - Raw insulin history (48) — replaced by IOB + EKF X compartment
  - LongTermMemory (4) — kept as internal diagnostic state, not in obs
  - PatientProfile (4) — kept as internal diagnostic state, not in obs
    (SG_est / SI_est from EKF provide dynamic personalisation instead)
"""

from __future__ import annotations

import numpy as np
from collections import deque
from dataclasses import dataclass
from src.shared.types import MealContext, ExerciseContext, BGTrend, PatientProfile
from src.agent.glucose_model import GlucoseEKF, EKFOutput
from src.agent.disaster_memory import DisasterMemory, DISASTER_OBS_DIM


# ── LongTermMemory kept for diagnostic / info-dict access ──────────────────

@dataclass
class LongTermMemory:
    """
    Rolling 24-hour glucose/insulin summary.

    No longer included in the RL observation vector (replaced by EKF
    parameter estimates), but retained for step_info diagnostics and
    potential use in other components.
    """

    tir_24h: float = 0.0
    tar_24h: float = 0.0
    cgm_variance_24h: float = 0.0
    tbi_24h: float = 0.0

    def to_features(self) -> list[float]:
        return [
            float(np.clip(self.tir_24h, 0.0, 1.0)),
            float(np.clip(self.tar_24h, 0.0, 1.0)),
            float(np.clip(self.cgm_variance_24h, 0.0, 2.0)),
            self.tbi_24h / 80.0,
        ]


# ── IOBTracker — unchanged from original ───────────────────────────────────

class IOBTracker:
    """
    Track Insulin on Board using a Scheiner-style quadratic activity curve.

    The insulin activity model assumes:
        fraction_remaining(t) = max(0, 1 − (t / DIA)²)

    where DIA (Duration of Insulin Action) is typically 3–6 hours.
    """

    def __init__(self, dia_hours: float = 4.0, sample_time_min: int = 5):
        self.dia = dia_hours * 60.0  # convert to minutes
        self.sample_time = sample_time_min
        self._insulin_history: list[tuple[float, float]] = []

    def update(self, time_min: float, dose: float) -> None:
        if dose > 0:
            self._insulin_history.append((time_min, dose))
        cutoff = time_min - self.dia
        self._insulin_history = [
            (t, d) for t, d in self._insulin_history if t > cutoff
        ]

    def get_iob(self, current_time: float) -> float:
        iob = 0.0
        for t, dose in self._insulin_history:
            elapsed = current_time - t
            if 0 < elapsed < self.dia:
                fraction_remaining = 1.0 - (elapsed / self.dia) ** 2
                iob += dose * max(0.0, fraction_remaining)
            elif elapsed == 0:
                iob += dose
        return iob

    def reset(self) -> None:
        self._insulin_history = []


# ── FeatureEngineer ────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Builds the 22-dimensional RL observation vector from raw sensor data.

    Observation layout (Phase 1):
        [EKF (10)] + [COB (1)] + [IOB (1)] + [MPC_proposal (1)]
        + [time_sin, time_cos (2)] + [meal (4)] + [exercise (3)]
        = 22 dimensions

    The EKF runs as an internal component.  Call update() every step to
    advance the EKF and ring buffers, then call build_observation() to
    produce the normalised observation array.
    """

    # Core observation dimensions (Phases 1–3)
    OBS_DIM: int = (
        EKFOutput.N_FEATURES   # 10: EKF state + params + uncertainties + pred_error
        + 1                     # COB
        + 1                     # IOB
        + 1                     # MPC proposal (Phase 2 fills this; 0.0 otherwise)
        + 2                     # time-of-day sin/cos
        + 4                     # meal features
        + 3                     # exercise features
    )  # = 22

    # Phase 4 extended dimension (with disaster memory)
    OBS_DIM_WITH_DISASTER: int = OBS_DIM + DISASTER_OBS_DIM  # = 28

    def __init__(
        self,
        sample_time_min: int = 3,
        ekf_process_noise_scale: float = 1.0,
        ekf_observation_noise_std: float = 15.0,
        # Deprecated — accepted for backward compatibility but not used.
        # Remove from call sites when convenient.
        cgm_history_len: int = 48,
        insulin_history_len: int = 48,
        # Phase 4: optional disaster memory
        disaster_memory: DisasterMemory | None = None,
    ) -> None:
        """
        Args:
            sample_time_min:           CGM sample interval (minutes).
            ekf_process_noise_scale:   Multiplier on EKF process noise Q.
                                       Increase to allow faster parameter
                                       adaptation; decrease for more stability.
            ekf_observation_noise_std: CGM sensor noise std (mg/dL).  Used to
                                       set EKF observation noise R = std².
            cgm_history_len:           Deprecated.  Ignored.
            insulin_history_len:       Deprecated.  Ignored.
            disaster_memory:           If provided, Phase 4 disaster features
                                       are appended to every observation
                                       (obs_dim → 28).  Pass None to retain
                                       the 22-dim Phase 1–3 layout.
        """
        self._sample_time = sample_time_min
        self._disaster_memory = disaster_memory
        self.obs_dim = (
            self.OBS_DIM_WITH_DISASTER if disaster_memory is not None else self.OBS_DIM
        )

        # EKF — core state estimator
        self._ekf = GlucoseEKF(sample_time_min=sample_time_min)
        # Apply configurable noise scaling
        self._ekf._R = ekf_observation_noise_std ** 2
        scale = float(ekf_process_noise_scale)
        self._ekf._Q_G *= scale
        self._ekf._Q_X *= scale
        self._ekf._Q_LOG_SG *= scale
        self._ekf._Q_LOG_SI *= scale
        self._ekf._Q_LOG_KA *= scale

        # Minimal CGM ring buffer — only used for get_bg_trend()
        self._cgm_buffer: deque[float] = deque(maxlen=3)

        # Context (updated externally by env / LLM agent)
        self._meal_context = MealContext()
        self._exercise_context = ExerciseContext()
        self._current_iob: float = 0.0

        # MPC proposal — set by ZoneMPC in Phase 2; always 0.0 here
        self._mpc_proposal: float = 0.0

        # Phase 4: disaster context fingerprint for current step
        # Updated by env via set_disaster_context() before build_observation()
        self._disaster_fp: np.ndarray = np.zeros(5, dtype=np.float32)
        self._current_episode_idx: int = 0

        # Diagnostic state (not in obs, but accessible for step_info)
        self._long_term_memory = LongTermMemory()
        self._patient_profile = PatientProfile()

    # ── Step update ────────────────────────────────────────────────────────

    def update(
        self,
        cgm: float,
        insulin_dose: float,
        iob: float,
        cho_ingested_g: float = 0.0,
        sim_time_min: float = 0.0,
    ) -> EKFOutput:
        """
        Advance internal state with data from the current simulation step.

        Args:
            cgm:           Current CGM reading (mg/dL).
            insulin_dose:  Basal insulin delivered this step (U/hr) — stored
                           for diagnostic access only in Phase 1.
            iob:           Current insulin on board (U) from IOBTracker.
            cho_ingested_g: Carbohydrates ingested this step (g).  Pass 0 for
                           unannounced or unknown meals.
            sim_time_min:  Current simulation time (min) — reserved for future
                           time-dependent features.

        Returns:
            EKFOutput from this step (also stored as _last_ekf_output).
        """
        self._cgm_buffer.append(float(cgm))
        self._current_iob = float(iob)
        ekf_out = self._ekf.update(
            cgm=float(cgm),
            iob=float(iob),
            cho_ingested_g=float(cho_ingested_g),
        )
        return ekf_out

    # ── Context setters (called by env / LLM agent) ────────────────────────

    def set_meal_context(self, context: MealContext) -> None:
        self._meal_context = context

    def set_exercise_context(self, context: ExerciseContext) -> None:
        self._exercise_context = context

    def set_long_term_memory(self, memory: LongTermMemory) -> None:
        """Update diagnostic long-term memory (not included in obs vector)."""
        self._long_term_memory = memory

    def set_patient_profile(self, profile: PatientProfile) -> None:
        """Update diagnostic patient profile (not included in obs vector)."""
        self._patient_profile = profile

    def set_mpc_proposal(self, basal_u_hr: float) -> None:
        """Set the MPC nominal action for Phase 2 injection into obs."""
        self._mpc_proposal = float(basal_u_hr)

    def set_disaster_context(
        self,
        context_fp: np.ndarray,
        episode_idx: int = 0,
    ) -> None:
        """
        Set the current context fingerprint for Phase 4 disaster features.

        Called by the env each step after building the fingerprint from
        current IOB/COB/time/bg_trend.

        Args:
            context_fp:  5-dim fingerprint (from DisasterMemory.make_context_fingerprint).
            episode_idx: Current episode index (0-based, incremented each reset).
        """
        self._disaster_fp = np.asarray(context_fp, dtype=np.float32)
        self._current_episode_idx = int(episode_idx)

    # ── Derived signals ────────────────────────────────────────────────────

    def get_bg_trend(self) -> BGTrend:
        """Blood glucose trend from the last 3 CGM readings."""
        if len(self._cgm_buffer) < 3:
            return BGTrend.STABLE
        recent = list(self._cgm_buffer)
        avg_roc = (recent[-1] - recent[0]) / 2.0
        if avg_roc > 3.0:
            return BGTrend.RISING
        elif avg_roc < -3.0:
            return BGTrend.FALLING
        return BGTrend.STABLE

    # ── Observation builder ────────────────────────────────────────────────

    def build_observation(
        self,
        simulation_time_min: float,
        episode_length_min: float = 2880.0,
    ) -> np.ndarray:
        """
        Build the full normalised observation vector.

        Returns a 22-dim array when disaster_memory is None (Phase 1–3),
        or a 28-dim array when disaster_memory is set (Phase 4).

        Args:
            simulation_time_min: Current simulation time (minutes).
            episode_length_min:  Total episode duration (minutes).

        Returns:
            Float32 array of shape (obs_dim,) = (22,) or (28,).
        """
        features: list[float] = []

        # 1. EKF features (10)
        features.extend(self._ekf.last_output.to_features())

        # 2. COB — carbs on board from EKF's absorption model (1)
        cob_norm = float(np.clip(self._ekf.cob / 100.0, 0.0, 3.0))
        features.append(cob_norm)

        # 3. IOB — from IOBTracker (1)
        features.append(float(np.clip(self._current_iob / 10.0, 0.0, 3.0)))

        # 4. MPC proposal (Phase 2+); 0.0 if not set (1)
        features.append(float(np.clip(self._mpc_proposal / 5.0, 0.0, 2.0)))

        # 5. Time-of-day encoding (cyclical) (2)
        hour = (simulation_time_min / 60.0) % 24.0
        features.append(float(np.sin(2.0 * np.pi * hour / 24.0)))
        features.append(float(np.cos(2.0 * np.pi * hour / 24.0)))

        # 6. Meal features (4)
        features.extend(self._meal_context.to_features())

        # 7. Exercise features (3)
        features.extend(self._exercise_context.to_features())

        # 8. Disaster memory features — Phase 4 only (6)
        if self._disaster_memory is not None:
            disaster_feats = self._disaster_memory.get_obs_features(
                context_fp=self._disaster_fp,
                current_episode_idx=self._current_episode_idx,
            )
            features.extend(disaster_feats.tolist())

        assert len(features) == self.obs_dim, (
            f"Feature count mismatch: got {len(features)}, expected {self.obs_dim}"
        )
        return np.array(features, dtype=np.float32)

    # ── Reset ──────────────────────────────────────────────────────────────

    def reset(self, initial_glucose: float | None = None) -> None:
        """
        Reset for a new episode.

        Args:
            initial_glucose: If provided, seeds the EKF with this glucose value
                             so the initial prediction error is near zero.
        """
        self._cgm_buffer.clear()
        self._current_iob = 0.0
        self._mpc_proposal = 0.0
        self._meal_context = MealContext()
        self._exercise_context = ExerciseContext()
        self._long_term_memory = LongTermMemory()
        self._ekf.reset(initial_glucose=initial_glucose)
