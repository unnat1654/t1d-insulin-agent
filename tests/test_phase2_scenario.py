from datetime import datetime, timedelta

from src.training.scenario_gen import EnhancedScenarioGenerator


def test_scenario_generator_includes_exercise_events():
    generator = EnhancedScenarioGenerator(
        start_time=datetime(2018, 1, 1, 0, 0, 0),
        seed=123,
        num_days=2,
        min_exercise_events_per_day=1,
        max_exercise_events_per_day=1,
    )

    assert "exercise_events" in generator._scenario
    assert len(generator._scenario["exercise_events"]) == 2


def test_exercise_event_fields_and_ranges_are_valid():
    generator = EnhancedScenarioGenerator(
        start_time=datetime(2018, 1, 1, 0, 0, 0),
        seed=7,
        num_days=1,
        min_exercise_events_per_day=1,
        max_exercise_events_per_day=1,
    )
    event = generator._scenario["exercise_events"][0]

    assert event["type"] in {"aerobic", "anaerobic", "mixed"}
    assert 0.2 <= event["intensity"] <= 0.95
    assert 20 <= event["duration_min"] <= 75
    assert event["end_min"] > event["start_min"]


def test_current_and_upcoming_exercise_queries():
    start = datetime(2018, 1, 1, 0, 0, 0)
    generator = EnhancedScenarioGenerator(
        start_time=start,
        seed=11,
        num_days=1,
        min_exercise_events_per_day=1,
        max_exercise_events_per_day=1,
    )
    event = generator._scenario["exercise_events"][0]
    t_active = start + timedelta(minutes=event["start_min"])
    t_before = start + timedelta(minutes=max(event["start_min"] - 30, 0))

    current = generator.get_current_exercise(t_active)
    upcoming = generator.get_upcoming_exercise(t_before, lookahead_min=60)

    assert current is not None
    assert current["start_min"] == event["start_min"]
    assert any(e["start_min"] == event["start_min"] for e in upcoming)
