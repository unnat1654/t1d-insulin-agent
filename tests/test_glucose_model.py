"""
Tests for src/agent/glucose_model.py

Covers:
  - CarbAbsorptionModel: add/decay/reset
  - BergmanModel: ODE step and Jacobian correctness
  - GlucoseEKF: tracking, prediction error, parameter adaptation, uncertainty,
    reset behaviour, and output feature shape/range
"""

import numpy as np
import pytest
from src.agent.glucose_model import (
    BergmanModel,
    CarbAbsorptionModel,
    EKFOutput,
    GlucoseEKF,
)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _run_ekf_steps(ekf: GlucoseEKF, cgm_seq, iob_seq=None, cho_seq=None):
    """Drive the EKF through a sequence of CGM readings and return all outputs."""
    n = len(cgm_seq)
    if iob_seq is None:
        iob_seq = [0.0] * n
    if cho_seq is None:
        cho_seq = [0.0] * n
    return [ekf.update(cgm_seq[i], iob_seq[i], cho_seq[i]) for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════════
# CarbAbsorptionModel
# ═══════════════════════════════════════════════════════════════════════════

class TestCarbAbsorptionModel:

    def test_initial_cob_is_zero(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        assert m.cob == pytest.approx(0.0)

    def test_add_carbs_increases_cob(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(50.0)
        assert m.cob == pytest.approx(50.0)

    def test_cob_decays_after_step(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(50.0)
        ka = 0.05
        cob_after = m.step(ka)
        expected = 50.0 * np.exp(-ka * 5)
        assert cob_after == pytest.approx(expected, rel=1e-5)

    def test_cob_decays_to_near_zero(self):
        """After many steps the COB should approach zero."""
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(50.0)
        ka = 0.05
        for _ in range(200):
            m.step(ka)
        assert m.cob < 1e-3

    def test_multiple_meals_accumulate(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(30.0)
        m.add_carbs(20.0)
        assert m.cob == pytest.approx(50.0)

    def test_negative_carbs_ignored(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(-10.0)
        assert m.cob == pytest.approx(0.0)

    def test_reset_clears_cob(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(80.0)
        m.reset()
        assert m.cob == pytest.approx(0.0)

    def test_glucose_appearance_proportional_to_cob_and_ka(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        m.add_carbs(50.0)
        ka = 0.05
        D = m.glucose_appearance_rate(ka)
        expected = CarbAbsorptionModel.CARB_TO_BG * ka * 50.0
        assert D == pytest.approx(expected, rel=1e-6)

    def test_zero_cob_gives_zero_appearance(self):
        m = CarbAbsorptionModel(sample_time_min=5)
        assert m.glucose_appearance_rate(0.05) == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# BergmanModel
# ═══════════════════════════════════════════════════════════════════════════

class TestBergmanModel:

    def _steady_state_z(self, bg: float = 100.0, sg: float = 0.028) -> np.ndarray:
        """Return a state at physiological steady state (X=0, params at prior)."""
        return np.array([
            bg,
            0.0,
            np.log(sg),
            np.log(GlucoseEKF.SI_PRIOR),
            np.log(GlucoseEKF.KA_PRIOR),
        ])

    def test_glucose_stable_at_basal(self):
        """At G=Gb, X=0, IOB=0, COB=0 the model should not change G."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z(bg=100.0)
        z_new = model.step(z, iob=0.0, cob=0.0, ka=GlucoseEKF.KA_PRIOR)
        assert z_new[0] == pytest.approx(100.0, abs=0.1)

    def test_insulin_lowers_glucose_over_time(self):
        """Sustained IOB with G above basal should drive G down."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z(bg=160.0)
        initial_g = z[0]
        for _ in range(60):          # 60 steps = 5 min * 60 = 300 min
            z = model.step(z, iob=2.0, cob=0.0, ka=GlucoseEKF.KA_PRIOR)
        assert z[0] < initial_g, "Glucose should decrease under sustained insulin"

    def test_meal_raises_glucose(self):
        """With COB > 0 and no insulin, glucose should increase."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z(bg=100.0)
        z_new = model.step(z, iob=0.0, cob=50.0, ka=0.05)
        assert z_new[0] > z[0], "Meal should raise glucose"

    def test_glucose_clamped_at_lower_bound(self):
        """Model must not produce glucose below 20 mg/dL."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = np.array([25.0, 5.0, np.log(0.05), np.log(5e-3), np.log(0.1)])
        z_new = model.step(z, iob=100.0, cob=0.0, ka=0.1)
        assert z_new[0] >= 20.0

    def test_parameters_unchanged_by_step(self):
        """The Bergman step must not alter log-parameter elements."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z(bg=120.0)
        z_new = model.step(z, iob=1.0, cob=30.0, ka=0.05)
        np.testing.assert_array_equal(z[2:], z_new[2:])

    def test_jacobian_shape(self):
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z()
        F = model.jacobian(z, iob=1.0, cob=20.0, ka=0.05)
        assert F.shape == (5, 5)

    def test_jacobian_parameter_rows_are_identity(self):
        """Rows 2-4 of the Jacobian should be identity (random walk)."""
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        z = self._steady_state_z()
        F = model.jacobian(z, iob=1.0, cob=0.0, ka=0.05)
        np.testing.assert_array_almost_equal(F[2:, :], np.eye(5)[2:, :])

    def test_jacobian_matches_finite_difference(self):
        """
        Check analytic Jacobian against numeric finite differences.

        ka must NOT be passed explicitly — both step() and jacobian() must
        derive it from z[4] so that perturbing z[4] propagates correctly.
        """
        model = BergmanModel(basal_glucose=100.0, sample_time_min=5)
        # z[4] = log(0.04) so ka = 0.04 is implicitly encoded in the state
        z0 = np.array([130.0, 0.003, np.log(0.03), np.log(1.5e-4), np.log(0.04)])
        iob, cob = 1.5, 30.0

        F_analytic = model.jacobian(z0, iob, cob)   # ka derived from z[4]

        eps = 1e-5
        F_numeric = np.zeros((5, 5))
        f0 = model.step(z0, iob, cob)               # ka derived from z[4]
        for j in range(5):
            dz = np.zeros(5)
            dz[j] = eps
            f_plus = model.step(z0 + dz, iob, cob)  # ka derived from perturbed z[4]
            F_numeric[:, j] = (f_plus - f0) / eps

        np.testing.assert_allclose(F_analytic, F_numeric, atol=1e-3)


# ═══════════════════════════════════════════════════════════════════════════
# GlucoseEKF
# ═══════════════════════════════════════════════════════════════════════════

class TestGlucoseEKF:

    def test_initial_state_at_prior(self):
        """Before any updates, estimates should equal population priors."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        out = ekf.last_output
        assert out.SG_est == pytest.approx(GlucoseEKF.SG_PRIOR, rel=1e-4)
        assert out.SI_est == pytest.approx(GlucoseEKF.SI_PRIOR, rel=1e-4)
        assert out.ka_est == pytest.approx(GlucoseEKF.KA_PRIOR, rel=1e-4)

    def test_output_feature_count(self):
        """to_features() must return exactly N_FEATURES elements."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        out = ekf.update(cgm=120.0, iob=0.0)
        features = out.to_features()
        assert len(features) == EKFOutput.N_FEATURES

    def test_g_est_seeds_from_first_cgm(self):
        """G_est should equal the first CGM observation after initialisation."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        out = ekf.update(cgm=150.0, iob=0.0)
        assert abs(out.G_est - 150.0) < 5.0

    def test_tracks_stable_glucose_sequence(self):
        """After several steps of constant CGM, G_est should track closely."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        target = 120.0
        outputs = _run_ekf_steps(ekf, [target] * 30)
        assert abs(outputs[-1].G_est - target) < 5.0

    def test_prediction_error_near_zero_for_steady_glucose(self):
        """No insulin, no meals, stable CGM → prediction error should be small."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        outputs = _run_ekf_steps(ekf, [120.0] * 40)
        # After warmup, pred_error should be small
        late_errors = [abs(o.pred_error) for o in outputs[10:]]
        assert max(late_errors) < 10.0

    def test_prediction_error_spikes_for_unannounced_meal(self):
        """
        An unannounced 60g meal should produce a large positive prediction
        error because the EKF model doesn't anticipate the glucose rise.
        """
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        # Stabilise EKF
        _run_ekf_steps(ekf, [120.0] * 20)
        # Simulate rising glucose from meal (no cho_ingested_g passed)
        meal_cgm = [120.0 + i * 3.0 for i in range(20)]   # 0→57 mg/dL rise
        outputs = _run_ekf_steps(ekf, meal_cgm, cho_seq=[0.0] * 20)
        max_error = max(o.pred_error for o in outputs)
        assert max_error > 5.0, "Unannounced meal should produce positive pred_error"

    def test_announced_meal_changes_ekf_prediction(self):
        """
        Announcing a meal must change the EKF's predicted glucose (via COB),
        producing a different prediction error than with no announcement.
        This verifies the meal-announcement pathway is wired through to the
        Bergman D(t) term and therefore the Kalman prediction step.
        """
        cgm_seq = [120.0 + i * 2.0 for i in range(15)]

        ekf_no = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        _run_ekf_steps(ekf_no, [120.0] * 15)   # stabilise
        out_no = _run_ekf_steps(ekf_no, cgm_seq)

        ekf_ann = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        _run_ekf_steps(ekf_ann, [120.0] * 15)
        # Announce a modest meal; COB drives D(t) in the Bergman model
        cho_seq = [20.0] + [0.0] * 14
        out_ann = _run_ekf_steps(ekf_ann, cgm_seq, cho_seq=cho_seq)

        # The prediction errors must differ — announcement changes the model
        errors_no = [o.pred_error for o in out_no]
        errors_ann = [o.pred_error for o in out_ann]
        assert errors_no != errors_ann, (
            "Announcing a meal must change EKF prediction errors"
        )

    def test_cob_is_nonzero_after_meal_announcement(self):
        """After adding carbs, ekf.cob should be positive."""
        ekf = GlucoseEKF(sample_time_min=5)
        ekf.update(cgm=120.0, iob=0.0, cho_ingested_g=50.0)
        assert ekf.cob > 0.0

    def test_cob_decays_without_further_meals(self):
        """COB should decrease over time with no new meals."""
        ekf = GlucoseEKF(sample_time_min=5)
        ekf.update(cgm=120.0, iob=0.0, cho_ingested_g=60.0)
        cob_initial = ekf.cob
        for _ in range(20):
            ekf.update(cgm=130.0, iob=0.0, cho_ingested_g=0.0)
        assert ekf.cob < cob_initial

    def test_si_changes_with_repeated_insulin_exposure(self):
        """
        SI_est should adapt when IOB consistently fails to explain BG changes.
        We simulate a patient whose glucose rises despite IOB (high resistance),
        and check that SI_est drifts from its prior.
        """
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        _run_ekf_steps(ekf, [120.0] * 20)
        si_before = ekf.last_output.SI_est

        # High IOB but glucose stays elevated — EKF should adapt SI downward
        high_bg_seq = [200.0] * 60
        iob_seq = [5.0] * 60
        _run_ekf_steps(ekf, high_bg_seq, iob_seq=iob_seq)
        si_after = ekf.last_output.SI_est

        assert si_after != pytest.approx(si_before, rel=0.01), (
            "SI_est should drift when model predictions are consistently wrong"
        )

    def test_reset_returns_to_prior(self):
        """After reset, EKF state should return to population prior."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        _run_ekf_steps(ekf, [150.0 + i for i in range(50)])  # perturb estimates
        ekf.reset()
        out = ekf.last_output
        assert out.SG_est == pytest.approx(GlucoseEKF.SG_PRIOR, rel=1e-4)
        assert out.SI_est == pytest.approx(GlucoseEKF.SI_PRIOR, rel=1e-4)
        assert out.ka_est == pytest.approx(GlucoseEKF.KA_PRIOR, rel=1e-4)

    def test_reset_clears_cob(self):
        ekf = GlucoseEKF(sample_time_min=5)
        ekf.update(cgm=120.0, iob=0.0, cho_ingested_g=80.0)
        ekf.reset()
        assert ekf.cob == pytest.approx(0.0)

    def test_uncertainty_decreases_with_observations(self):
        """
        sigma_G should be lower after 30 consistent observations than at init.
        """
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=120.0)
        sigma_initial = ekf.last_output.sigma_G
        outputs = _run_ekf_steps(ekf, [120.0] * 30)
        sigma_final = outputs[-1].sigma_G
        assert sigma_final < sigma_initial, (
            "EKF uncertainty should decrease as observations accumulate"
        )

    def test_features_all_finite(self):
        """to_features() must never return NaN or Inf."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        outputs = _run_ekf_steps(
            ekf,
            cgm_seq=[80.0, 90.0, 110.0, 140.0, 180.0, 220.0, 150.0, 120.0] * 5,
            iob_seq=[0.5] * 40,
            cho_seq=[50.0] + [0.0] * 39,
        )
        for out in outputs:
            for f in out.to_features():
                assert np.isfinite(f), f"Non-finite feature in {out.to_features()}"

    def test_features_within_clipped_range(self):
        """All to_features() values must stay within their clipping bounds."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        # Stress the EKF with extreme inputs
        extreme_cgm = [400.0] * 20 + [30.0] * 20
        extreme_iob = [20.0] * 20 + [0.0] * 20
        outputs = _run_ekf_steps(ekf, extreme_cgm, iob_seq=extreme_iob)
        for out in outputs:
            features = out.to_features()
            # None should exceed ~5.0 in magnitude (clips are 3–5)
            assert all(abs(f) <= 6.0 for f in features), (
                f"Feature out of expected range: {features}"
            )

    def test_iob_passthrough_in_output(self):
        """I_est must equal the IOB value passed to update()."""
        ekf = GlucoseEKF(sample_time_min=5)
        out = ekf.update(cgm=120.0, iob=3.7)
        assert out.I_est == pytest.approx(3.7)

    def test_g_est_positive_always(self):
        """Glucose estimate must never drop below the physiological clamp."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=80.0)
        # Feed very low CGM values to stress the clamp
        outputs = _run_ekf_steps(ekf, [25.0] * 30, iob_seq=[10.0] * 30)
        for out in outputs:
            assert out.G_est >= 20.0

    def test_parameters_stay_within_bounds(self):
        """EKF parameter estimates must stay inside their declared bounds."""
        ekf = GlucoseEKF(sample_time_min=5, basal_glucose=100.0)
        extreme = [500.0] * 40 + [10.0] * 40
        outputs = _run_ekf_steps(ekf, extreme, iob_seq=[15.0] * 80)
        for out in outputs:
            assert 0.001 <= out.SG_est <= 0.15
            assert 5e-6 <= out.SI_est <= 5e-3
            assert 0.001 <= out.ka_est <= 0.5

    def test_initial_glucose_seeded_from_reset_arg(self):
        """reset(initial_glucose=X) should prime G_est near X."""
        ekf = GlucoseEKF(sample_time_min=5)
        _run_ekf_steps(ekf, [200.0] * 30)   # push G_est high
        ekf.reset(initial_glucose=90.0)
        out = ekf.update(cgm=90.0, iob=0.0)
        assert abs(out.G_est - 90.0) < 10.0
