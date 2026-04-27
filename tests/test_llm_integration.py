import pytest

from simglucose.envs.rl_insulin_env import RLInsulinEnv
from src.llm.lifestyle_agent import LLMLifestyleAgent
from src.llm.safety_filter import LLMSafetyFilter
from src.llm.rag_pipeline import NutritionRAG
from src.shared.context import SharedContext
from src.shared.types import ExerciseType


class _StubGeminiClient:
    def parse_user_input(self, user_text, context_summary=""):
        _ = context_summary
        return {
            "has_meal": True,
            "meal_description": "pasta with chicken",
            "meal_time_min": 20.0,
            "meal_cho_grams": 65.0,
            "meal_gi_score": 0.68,
            "has_exercise": True,
            "exercise_type": "aerobic",
            "exercise_intensity": 0.5,
            "exercise_duration_min": 30.0,
            "recommendation": "Reduce bolus slightly due to planned exercise.",
        }


class _FailingGeminiClient:
    def parse_user_input(self, user_text, context_summary=""):
        _ = (user_text, context_summary)
        raise RuntimeError("simulated Gemini failure")


def test_lifestyle_agent_updates_shared_context_from_gemini():
    agent = LLMLifestyleAgent(
        gemini_client=_StubGeminiClient(),
        rag_pipeline=NutritionRAG(),
        safety_filter=LLMSafetyFilter(),
    )
    context = SharedContext()
    response = agent.process_user_input(
        "I will eat pasta with chicken and jog for 30 minutes",
        context,
    )

    assert not response.used_fallback
    assert context.planned_meal_cho == pytest.approx(65.0, rel=1e-6)
    assert context.planned_meal_gi == pytest.approx(0.68, rel=1e-6)
    assert context.planned_meal_time == pytest.approx(20.0, rel=1e-6)
    assert context.exercise_planned is True
    assert context.exercise_type == ExerciseType.AEROBIC
    assert context.exercise_intensity == pytest.approx(0.5, rel=1e-6)
    assert context.exercise_duration_min == pytest.approx(30.0, rel=1e-6)


def test_lifestyle_agent_uses_fallback_when_gemini_fails():
    agent = LLMLifestyleAgent(
        gemini_client=_FailingGeminiClient(),
        rag_pipeline=NutritionRAG(),
        safety_filter=LLMSafetyFilter(),
    )
    context = SharedContext()
    response = agent.process_user_input("I will eat rice and go for a run", context)

    assert response.used_fallback is True
    assert context.planned_meal_cho > 0
    assert context.exercise_planned is True


def test_safety_filter_clamps_unsafe_values():
    safety = LLMSafetyFilter()
    cho, gi, meal_time = safety.sanitize_meal(cho_grams=1000.0, gi_score=2.0, meal_time_min=-10)
    planned, ex_type, intensity, duration = safety.sanitize_exercise(
        exercise_planned=True,
        exercise_type="aerobic",
        intensity=5.0,
        duration_min=1000.0,
    )

    assert cho <= 150.0
    assert gi <= 1.0
    assert meal_time == 0.0
    assert planned is True
    assert ex_type == ExerciseType.AEROBIC
    assert intensity <= 1.0
    assert duration <= 180.0


def test_env_applies_shared_context_to_feature_pipeline():
    env = RLInsulinEnv(seed=1, episode_length_hours=0.1)
    try:
        env.reset(seed=1)
        context = SharedContext(
            planned_meal_cho=55.0,
            planned_meal_gi=0.7,
            planned_meal_time=30.0,
            exercise_planned=True,
            exercise_intensity=0.4,
            exercise_type=ExerciseType.AEROBIC,
            exercise_duration_min=25.0,
        )
        env.apply_shared_context(context)
        obs = env.feature_engineer.build_observation(
            simulation_time_min=env._sim_time_min,
            episode_length_min=env.episode_length_min,
        )
        meal_start = 15
        exercise_start = 19

        assert obs[meal_start] == pytest.approx(0.55, rel=1e-6)
        assert obs[meal_start + 1] == pytest.approx(0.7, rel=1e-6)
        assert obs[meal_start + 2] < 0.0  # pre-meal announcement encoding
        assert obs[meal_start + 3] == pytest.approx(1.0, rel=1e-6)
        assert obs[exercise_start] == pytest.approx(1.0, rel=1e-6)
        assert obs[exercise_start + 1] == pytest.approx(0.4, rel=1e-6)
    finally:
        env.close()
