from src.agent.safety_layer import SafetyLayer
from src.shared.types import BGTrend


def test_hypoglycemia_suspends_insulin():
    safety = SafetyLayer(min_bg_for_insulin=70.0)
    filtered = safety.filter_action(
        action=2.0,
        bg=65.0,
        iob=0.0,
        bg_trend=BGTrend.STABLE,
    )

    assert filtered == 0.0


def test_falling_glucose_reduces_action_when_bg_is_low_normal():
    safety = SafetyLayer(low_bg_threshold=100.0)
    filtered = safety.filter_action(
        action=4.0,
        bg=95.0,
        iob=0.0,
        bg_trend=BGTrend.FALLING,
    )

    assert filtered == 2.0


def test_iob_ceiling_forces_zero_action():
    safety = SafetyLayer(iob_ceiling=5.0)
    filtered = safety.filter_action(
        action=2.0,
        bg=140.0,
        iob=6.0,
        bg_trend=BGTrend.STABLE,
    )

    assert filtered == 0.0


def test_action_is_clipped_to_safe_range():
    safety = SafetyLayer(max_basal_rate=5.0)
    high = safety.filter_action(
        action=99.0,
        bg=140.0,
        iob=0.0,
        bg_trend=BGTrend.STABLE,
    )
    low = safety.filter_action(
        action=-2.0,
        bg=140.0,
        iob=0.0,
        bg_trend=BGTrend.STABLE,
    )

    assert high == 5.0
    assert low == 0.0
