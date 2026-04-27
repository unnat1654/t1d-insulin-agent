"""
Bergman Minimal Model + Extended Kalman Filter for glucose state estimation.

The Bergman model describes glucose-insulin dynamics with three physiological
state variables and patient-specific parameters estimated online by the EKF.

Augmented state vector: z = [G, X, log_SG, log_SI, log_ka]  shape (5,)
  G      — plasma glucose (mg/dL, absolute)
  X      — remote insulin effect (1/min)
  log_SG — log of glucose effectiveness SG (1/min)   [estimated patient param]
  log_SI — log of insulin sensitivity SI              [estimated patient param]
  log_ka — log of carb absorption rate ka (1/min)    [estimated patient param]

Parameters are kept in log-space so they remain strictly positive under the EKF
random-walk update without requiring explicit clamping during the filter step.
Bounds are still enforced after each update to prevent extreme estimates.

Observation model:
  CGM_k  ~  G_k  +  N(0, R)

Inputs at each step (not part of the state — provided externally):
  IOB    — insulin on board from IOBTracker (U)
  COB    — carbs on board from CarbAbsorptionModel (g)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# EKFOutput — the data structure returned by GlucoseEKF.update()
# ---------------------------------------------------------------------------

@dataclass
class EKFOutput:
    """
    Output from one EKF step.

    Forms the first 10 dimensions of the RL observation vector:
      [G_est, X_est, I_est, SG_est, SI_est, ka_est, pred_error,
       sigma_G, sigma_SI, sigma_ka]
    """

    G_est: float        # estimated glucose (mg/dL)
    X_est: float        # remote insulin effect (1/min)
    I_est: float        # IOB passed through as plasma insulin proxy (U)
    SG_est: float       # estimated glucose effectiveness (1/min)
    SI_est: float       # estimated insulin sensitivity (1/min per U)
    ka_est: float       # estimated carb absorption rate (1/min)
    pred_error: float   # CGM - model-predicted glucose (mg/dL)
    sigma_G: float      # std of G estimate (mg/dL)
    sigma_SI: float     # std of SI estimate in linear space
    sigma_ka: float     # std of ka estimate in linear space

    # Number of features produced by to_features()
    N_FEATURES: int = 10

    # Normalization reference values
    _G_MEAN: float = 140.0
    _G_STD: float = 60.0
    _X_SCALE: float = 0.01       # typical max remote effect (1/min)
    _IOB_SCALE: float = 10.0     # typical max IOB (U)
    _SG_SCALE: float = 0.05      # reference SG (~2x prior)
    _SI_SCALE: float = 2e-4      # SI prior
    _KA_SCALE: float = 0.05      # ka prior
    _ERR_SCALE: float = 30.0     # 1 sigma CGM error (mg/dL)
    _SIG_G_SCALE: float = 20.0   # reference G uncertainty
    _SIG_SI_SCALE: float = 4e-4  # reference SI uncertainty (~2x prior)
    _SIG_KA_SCALE: float = 0.10  # reference ka uncertainty (~2x prior)

    def to_features(self) -> list[float]:
        """Return 10 normalized float features for inclusion in RL observation."""
        return [
            (self.G_est - self._G_MEAN) / self._G_STD,
            float(np.clip(self.X_est / self._X_SCALE, -5.0, 5.0)),
            float(np.clip(self.I_est / self._IOB_SCALE, 0.0, 5.0)),
            float(np.clip(self.SG_est / self._SG_SCALE, 0.0, 4.0)),
            float(np.clip(self.SI_est / self._SI_SCALE, 0.0, 4.0)),
            float(np.clip(self.ka_est / self._KA_SCALE, 0.0, 4.0)),
            float(np.clip(self.pred_error / self._ERR_SCALE, -5.0, 5.0)),
            float(np.clip(self.sigma_G / self._SIG_G_SCALE, 0.0, 3.0)),
            float(np.clip(self.sigma_SI / self._SIG_SI_SCALE, 0.0, 3.0)),
            float(np.clip(self.sigma_ka / self._SIG_KA_SCALE, 0.0, 3.0)),
        ]


# ---------------------------------------------------------------------------
# CarbAbsorptionModel — tracks carbs-on-board with exponential decay
# ---------------------------------------------------------------------------

class CarbAbsorptionModel:
    """
    Exponential carb-on-board (COB) tracker.

    COB decays as:   COB_{k+1} = COB_k * exp(-ka * dt)

    New carbs are added instantaneously at ingestion time.  The decayed COB
    is used as input to the Bergman glucose appearance term D(t) = CARB_TO_BG * ka * COB.

    The absorption rate ka is provided externally (typically from the EKF
    estimate) so the model stays consistent with the EKF's parameter state.
    """

    # mg/dL BG rise per gram of carbs absorbed into plasma (population average
    # for T1D: ~4 mg/dL/g without insulin correction).
    CARB_TO_BG: float = 4.0

    def __init__(self, sample_time_min: int = 3) -> None:
        self._sample_time = sample_time_min
        self._cob: float = 0.0

    @property
    def cob(self) -> float:
        """Current carbs on board (g)."""
        return self._cob

    def add_carbs(self, cho_grams: float) -> None:
        """Record newly ingested carbohydrates."""
        self._cob += max(float(cho_grams), 0.0)

    def step(self, ka: float) -> float:
        """
        Advance COB by one sample period using the given absorption rate.

        Args:
            ka: Carb absorption rate (1/min).

        Returns:
            COB remaining after this step (g).
        """
        ka = max(float(ka), 1e-6)
        self._cob = max(self._cob * np.exp(-ka * self._sample_time), 0.0)
        return self._cob

    def glucose_appearance_rate(self, ka: float) -> float:
        """
        Glucose appearance rate D(t) = CARB_TO_BG * ka * COB  (mg/dL/min).

        This is the disturbance input to the Bergman G equation.
        """
        return self.CARB_TO_BG * max(float(ka), 0.0) * self._cob

    def reset(self) -> None:
        """Clear all absorbed carbs."""
        self._cob = 0.0


# ---------------------------------------------------------------------------
# BergmanModel — Euler-discretised ODE + analytic Jacobian
# ---------------------------------------------------------------------------

class BergmanModel:
    """
    Bergman Minimal Model (discrete-time Euler integration).

    State: z = [G, X, log_SG, log_SI, log_ka]

    ODEs (continuous):
        dG/dt = -(SG + X) * G  +  SG * Gb  +  D(t)
        dX/dt = -P2 * X  +  SI * IOB

    Parameters kept in log-space guarantee positivity:
        SG = exp(log_SG),  SI = exp(log_SI),  ka = exp(log_ka)

    Fixed (not estimated):
        P2 = 0.025  (remote compartment decay rate, 1/min)
        Gb = basal glucose (initialised from first CGM; updated on reset)
    """

    P2: float = 0.025  # remote compartment rate (1/min), fixed at population mean

    def __init__(
        self,
        basal_glucose: float = 100.0,
        sample_time_min: int = 3,
    ) -> None:
        self.Gb = float(basal_glucose)
        self.dt = int(sample_time_min)

    def step(
        self,
        z: np.ndarray,
        iob: float,
        cob: float,
        ka: float | None = None,
    ) -> np.ndarray:
        """
        One Euler integration step.

        Args:
            z:   Current augmented state [G, X, log_SG, log_SI, log_ka].
            iob: Insulin on board (U) — external input, not part of state.
            cob: Carbs on board (g)  — external input, not part of state.
            ka:  Carb absorption rate (1/min).  If None, derived from z[4].
                 Passing an explicit value is allowed for external callers but
                 the Jacobian always uses exp(z[4]), so for consistency callers
                 should pass ka=None (the default) or pass exp(z[4]).

        Returns:
            z_new: Next augmented state.
        """
        G, X, log_SG, log_SI, log_ka = z
        SG = float(np.exp(log_SG))
        SI = float(np.exp(log_SI))
        # Always derive ka from the state so step and Jacobian are consistent
        ka_eff = float(np.exp(log_ka)) if ka is None else float(ka)

        D = CarbAbsorptionModel.CARB_TO_BG * ka_eff * cob  # mg/dL/min

        dG = -(SG + X) * G + SG * self.Gb + D
        dX = -self.P2 * X + SI * float(iob)

        G_new = max(G + self.dt * dG, 20.0)   # physiological lower bound
        X_new = X + self.dt * dX

        # Parameters evolve as random walks (deterministic step = identity)
        return np.array([G_new, X_new, log_SG, log_SI, log_ka], dtype=np.float64)

    def jacobian(
        self,
        z: np.ndarray,
        iob: float,
        cob: float,
        ka: float | None = None,
    ) -> np.ndarray:
        """
        Analytic Jacobian F = df/dz of the state-transition function.

        Uses the chain rule for log-space parameters:
          d(f)/d(log_p) = d(f)/d(p) * p

        ka is derived from z[4] so the Jacobian is consistent with step().

        Returns:
            F: 5x5 Jacobian matrix.
        """
        G, X, log_SG, log_SI, log_ka = z
        SG = float(np.exp(log_SG))
        SI = float(np.exp(log_SI))
        ka_eff = float(np.exp(log_ka)) if ka is None else float(ka)
        D = CarbAbsorptionModel.CARB_TO_BG * ka_eff * cob

        F = np.eye(5, dtype=np.float64)

        # ── Row 0: derivatives of G_new ──────────────────────────────────
        # dG_new/dG     = 1 + dt * (-(SG + X))
        F[0, 0] = 1.0 + self.dt * (-(SG + X))
        # dG_new/dX     = dt * (-G)
        F[0, 1] = self.dt * (-G)
        # dG_new/d(logSG)  chain rule: d/d(logSG) = SG * d/d(SG)
        #   dG_new/dSG = dt * (-G + Gb)  →  * SG
        F[0, 2] = self.dt * (-G + self.Gb) * SG
        # dG_new/d(logSI)  = 0  (SI doesn't appear in dG/dt)
        F[0, 3] = 0.0
        # dG_new/d(logka)  chain rule: d(D)/d(logka) = D
        F[0, 4] = self.dt * D

        # ── Row 1: derivatives of X_new ──────────────────────────────────
        # dX_new/dG     = 0
        F[1, 0] = 0.0
        # dX_new/dX     = 1 + dt * (-P2)
        F[1, 1] = 1.0 + self.dt * (-self.P2)
        # dX_new/d(logSG)  = 0
        F[1, 2] = 0.0
        # dX_new/d(logSI)  chain rule: d(SI * iob)/d(logSI) = SI * iob
        F[1, 3] = self.dt * float(iob) * SI
        # dX_new/d(logka)  = 0
        F[1, 4] = 0.0

        # Rows 2-4: parameter random walks → identity (already set by np.eye)

        return F


# ---------------------------------------------------------------------------
# GlucoseEKF — Extended Kalman Filter
# ---------------------------------------------------------------------------

class GlucoseEKF:
    """
    Extended Kalman Filter for simultaneous glucose tracking and
    online estimation of patient-specific physiological parameters.

    Augmented state:  z = [G, X, log_SG, log_SI, log_ka]  (5-dim)
    Observation:      CGM  ~  G  +  N(0, R)

    Estimated parameters (output as natural-space values):
      SG  = exp(log_SG): glucose effectiveness  (typical 0.01–0.05 1/min)
      SI  = exp(log_SI): insulin sensitivity    (typical 5e-5–5e-4 1/min per U)
      ka  = exp(log_ka): carb absorption rate   (typical 0.01–0.2 1/min)

    The EKF is reset at the start of each episode.  In real deployment, it
    should persist across episodes for the same patient so the parameter
    estimates accumulate across days without explicit recalibration.
    """

    # ── Population priors ──────────────────────────────────────────────────
    SG_PRIOR: float = 0.028   # glucose effectiveness (1/min)
    SI_PRIOR: float = 2e-4    # insulin sensitivity  (1/min per U)
    KA_PRIOR: float = 0.05    # carb absorption rate (1/min)

    # ── Initial state covariance (diagonal P0) ─────────────────────────────
    _P0_G: float = 400.0      # 20 mg/dL std in initial glucose estimate
    _P0_X: float = 1e-6       # X near 0 at episode start, low uncertainty
    _P0_LOG_SG: float = 0.5   # ~exp(0.5) = 1.65× uncertainty on SG
    _P0_LOG_SI: float = 1.0   # ~exp(1.0) = 2.72× uncertainty on SI
    _P0_LOG_KA: float = 1.0   # ~exp(1.0) = 2.72× uncertainty on ka

    # ── Process noise (diagonal Q) ─────────────────────────────────────────
    _Q_G: float = 25.0        # 5 mg/dL per step (unmodeled physiology)
    _Q_X: float = 1e-7        # X changes smoothly
    _Q_LOG_SG: float = 5e-6   # SG drifts very slowly
    _Q_LOG_SI: float = 5e-6   # SI drifts very slowly
    _Q_LOG_KA: float = 1e-5   # ka can shift with meal composition

    # ── Observation noise ──────────────────────────────────────────────────
    _R: float = 225.0         # CGM noise variance (15 mg/dL std)²

    # ── Parameter bounds (log-space) ───────────────────────────────────────
    _LOG_SG_LO, _LOG_SG_HI = np.log(0.001), np.log(0.15)
    _LOG_SI_LO, _LOG_SI_HI = np.log(5e-6),  np.log(5e-3)
    _LOG_KA_LO, _LOG_KA_HI = np.log(0.001), np.log(0.5)

    def __init__(
        self,
        sample_time_min: int = 3,
        basal_glucose: float = 100.0,
    ) -> None:
        """
        Args:
            sample_time_min: CGM sample interval in minutes (matches env).
            basal_glucose:   Initial guess for patient's fasting BG (mg/dL).
                             Updated to the first observed CGM on the first
                             update() call after each reset().
        """
        self._sample_time = sample_time_min
        self._model = BergmanModel(
            basal_glucose=basal_glucose,
            sample_time_min=sample_time_min,
        )
        self._cob_model = CarbAbsorptionModel(sample_time_min=sample_time_min)

        self._z: np.ndarray = self._make_initial_state(basal_glucose)
        self._P: np.ndarray = self._make_initial_covariance()
        self._needs_init: bool = True   # reset to True on every reset()

        self._last_output: EKFOutput = self._make_prior_output(basal_glucose)

    # ── Public interface ────────────────────────────────────────────────────

    def update(
        self,
        cgm: float,
        iob: float,
        cho_ingested_g: float = 0.0,
    ) -> EKFOutput:
        """
        Run one EKF predict-update cycle.

        Call once per simulation step, AFTER the IOBTracker has been updated
        for the current step.

        Args:
            cgm:           Current CGM reading (mg/dL).
            iob:           Current insulin on board from IOBTracker (U).
            cho_ingested_g: Carbohydrates ingested this step (g).  Pass 0 if
                           the meal is unannounced or unknown.

        Returns:
            EKFOutput with current state/parameter estimates and uncertainties.
        """
        # On the first call after reset, seed G and Gb from the observation
        if self._needs_init:
            self._model.Gb = float(cgm)
            self._z[0] = float(cgm)
            self._needs_init = False

        # Step 0 — add newly ingested carbs
        self._cob_model.add_carbs(cho_ingested_g)
        cob = self._cob_model.cob

        # ── Prediction ─────────────────────────────────────────────────────
        # ka derived from z[4] inside step/jacobian for consistency
        F = self._model.jacobian(self._z, iob, cob)
        z_pred = self._model.step(self._z, iob, cob)
        P_pred = F @ self._P @ F.T + self._Q_matrix()

        G_predicted = float(z_pred[0])

        # ── Update ─────────────────────────────────────────────────────────
        H = np.array([1.0, 0.0, 0.0, 0.0, 0.0])   # shape (5,) avoids 1×1 matrix
        innovation = float(cgm) - G_predicted
        S = float(H @ P_pred @ H) + self._R        # scalar
        K = (P_pred @ H) / S                        # shape (5,)

        z_upd = z_pred + K * innovation
        P_upd = (np.eye(5) - np.outer(K, H)) @ P_pred  # H is shape (5,) here

        # Symmetrise and add small diagonal regularisation for PD guarantee
        P_upd = 0.5 * (P_upd + P_upd.T) + 1e-8 * np.eye(5)

        # Enforce physiological bounds on parameters
        z_upd[0] = max(z_upd[0], 20.0)
        z_upd[2] = float(np.clip(z_upd[2], self._LOG_SG_LO, self._LOG_SG_HI))
        z_upd[3] = float(np.clip(z_upd[3], self._LOG_SI_LO, self._LOG_SI_HI))
        z_upd[4] = float(np.clip(z_upd[4], self._LOG_KA_LO, self._LOG_KA_HI))

        self._z = z_upd
        self._P = P_upd

        # Advance COB using the updated ka
        ka_upd = float(np.exp(z_upd[4]))
        self._cob_model.step(ka_upd)

        # ── Build output ───────────────────────────────────────────────────
        SG_est = float(np.exp(z_upd[2]))
        SI_est = float(np.exp(z_upd[3]))
        ka_est = float(np.exp(z_upd[4]))

        sigma_G = float(np.sqrt(max(P_upd[0, 0], 0.0)))
        # Delta-method: σ_linear ≈ σ_log * param_value
        sigma_SI = float(np.sqrt(max(P_upd[3, 3], 0.0))) * SI_est
        sigma_ka = float(np.sqrt(max(P_upd[4, 4], 0.0))) * ka_est

        self._last_output = EKFOutput(
            G_est=float(z_upd[0]),
            X_est=float(z_upd[1]),
            I_est=float(iob),
            SG_est=SG_est,
            SI_est=SI_est,
            ka_est=ka_est,
            pred_error=innovation,
            sigma_G=sigma_G,
            sigma_SI=sigma_SI,
            sigma_ka=sigma_ka,
        )
        return self._last_output

    def reset(self, initial_glucose: float | None = None) -> None:
        """
        Reset to population prior.

        Args:
            initial_glucose: If provided, initialises G to this value and sets
                             Gb (basal glucose reference) accordingly.  If None,
                             G is set to the current Gb.  Either way, the first
                             update() call will re-seed from the first CGM
                             observation.
        """
        bg = float(initial_glucose) if initial_glucose is not None else self._model.Gb
        self._z = self._make_initial_state(bg)
        self._P = self._make_initial_covariance()
        self._cob_model.reset()
        self._needs_init = True
        self._last_output = self._make_prior_output(bg)

    @property
    def last_output(self) -> EKFOutput:
        """Most recent EKFOutput (useful before the first update() call)."""
        return self._last_output

    @property
    def cob(self) -> float:
        """Current carbs on board (g) — expose for RL observation."""
        return self._cob_model.cob

    @property
    def basal_glucose(self) -> float:
        """Estimated patient basal glucose reference Gb (mg/dL).

        Seeded from the first observed CGM on each episode and used by
        ZoneMPCController as the setpoint for Bergman ODE rollouts.
        """
        return float(self._model.Gb)

    # ── Private helpers ────────────────────────────────────────────────────

    def _make_initial_state(self, bg: float) -> np.ndarray:
        return np.array([
            float(bg),
            0.0,
            np.log(self.SG_PRIOR),
            np.log(self.SI_PRIOR),
            np.log(self.KA_PRIOR),
        ], dtype=np.float64)

    def _make_initial_covariance(self) -> np.ndarray:
        return np.diag([
            self._P0_G,
            self._P0_X,
            self._P0_LOG_SG,
            self._P0_LOG_SI,
            self._P0_LOG_KA,
        ]).astype(np.float64)

    def _Q_matrix(self) -> np.ndarray:
        return np.diag([
            self._Q_G,
            self._Q_X,
            self._Q_LOG_SG,
            self._Q_LOG_SI,
            self._Q_LOG_KA,
        ]).astype(np.float64)

    def _make_prior_output(self, bg: float) -> EKFOutput:
        return EKFOutput(
            G_est=float(bg),
            X_est=0.0,
            I_est=0.0,
            SG_est=self.SG_PRIOR,
            SI_est=self.SI_PRIOR,
            ka_est=self.KA_PRIOR,
            pred_error=0.0,
            sigma_G=float(np.sqrt(self._P0_G)),
            sigma_SI=float(np.sqrt(self._P0_LOG_SI)) * self.SI_PRIOR,
            sigma_ka=float(np.sqrt(self._P0_LOG_KA)) * self.KA_PRIOR,
        )
