import pytest

from src.agent.feature_engineer import IOBTracker


def test_iob_is_full_at_delivery_time():
    tracker = IOBTracker(dia_hours=4.0, sample_time_min=5)
    tracker.update(time_min=0.0, dose=2.0)

    assert tracker.get_iob(0.0) == pytest.approx(2.0, rel=1e-6)


def test_iob_decays_to_zero_by_end_of_dia():
    tracker = IOBTracker(dia_hours=4.0, sample_time_min=5)
    tracker.update(time_min=0.0, dose=2.0)

    assert tracker.get_iob(120.0) == pytest.approx(1.5, rel=1e-6)
    assert tracker.get_iob(240.0) == pytest.approx(0.0, abs=1e-9)


def test_old_entries_are_pruned_when_new_updates_arrive():
    tracker = IOBTracker(dia_hours=4.0, sample_time_min=5)
    tracker.update(time_min=0.0, dose=2.0)
    tracker.update(time_min=250.0, dose=1.0)

    assert tracker.get_iob(250.0) == pytest.approx(1.0, rel=1e-6)


def test_reset_clears_iob_state():
    tracker = IOBTracker(dia_hours=4.0, sample_time_min=5)
    tracker.update(time_min=0.0, dose=2.0)
    tracker.reset()

    assert tracker.get_iob(30.0) == pytest.approx(0.0, abs=1e-9)
