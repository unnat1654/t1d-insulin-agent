import pytest

from simglucose.patient.exercise_model import ExerciseModel
from simglucose.patient.t1dpatient import T1DPatient


def test_circadian_sensitivity_is_higher_in_afternoon_than_early_morning():
    afternoon = T1DPatient._circadian_sensitivity(t_minutes=14 * 60, amplitude=0.20)
    early_morning = T1DPatient._circadian_sensitivity(t_minutes=6 * 60, amplitude=0.20)

    assert afternoon > early_morning


def test_dawn_phenomenon_peaks_near_center_hour():
    at_peak = T1DPatient._dawn_phenomenon(
        t_minutes=6 * 60,
        amplitude=0.15,
        center_hour=6.0,
        width_hours=1.5,
    )
    far_from_peak = T1DPatient._dawn_phenomenon(
        t_minutes=12 * 60,
        amplitude=0.15,
        center_hour=6.0,
        width_hours=1.5,
    )

    assert at_peak > far_from_peak
    assert at_peak > 1.0


def test_exercise_model_profiles_affect_modifiers_as_expected():
    model = ExerciseModel()
    aerobic = model.get_modifiers(exercise_type="aerobic", intensity=1.0)
    anaerobic = model.get_modifiers(exercise_type="anaerobic", intensity=1.0)

    assert aerobic["vmx"] > 1.0
    assert aerobic["p2u"] > 1.0
    assert aerobic["kp1"] < 1.0
    assert anaerobic["kp1"] > 1.0


def test_post_exercise_effect_decays_over_time():
    model = ExerciseModel(post_exercise_window_min=240)
    early_post = model.get_modifiers(
        exercise_type="none",
        intensity=0.8,
        post_exercise_elapsed_min=10,
    )
    late_post = model.get_modifiers(
        exercise_type="none",
        intensity=0.8,
        post_exercise_elapsed_min=200,
    )

    assert early_post["p2u"] > late_post["p2u"]
    assert early_post["vmx"] > late_post["vmx"]


def test_patient_exercise_hook_changes_modifiers_for_active_and_post_periods():
    patient = T1DPatient.withName("adolescent#001", seed=0)
    patient.set_exercise(
        exercise_type="aerobic",
        intensity=0.8,
        duration_min=30.0,
        start_min=0.0,
    )

    active = patient._get_exercise_modifiers(10.0)
    post = patient._get_exercise_modifiers(90.0)

    assert active["p2u"] > 1.0
    assert active["vmx"] > 1.0
    assert active["kp1"] < 1.0
    assert post["p2u"] > 1.0
    assert post["p2u"] < active["p2u"]
