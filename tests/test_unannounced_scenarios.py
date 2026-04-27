from datetime import datetime, timedelta

import numpy as np
import pytest

from simglucose.envs.rl_insulin_env import RLInsulinEnv
from simglucose.simulation.scenario import CustomScenario
from src.agent.feature_engineer import FeatureEngineer
from src.app.orchestrator import HybridClosedLoopOrchestrator
from src.shared.context import SharedContext


class _ReactivePolicyModel:
    def __init__(self):
        pass

    def predict(self, obs, deterministic=True):
        _ = deterministic
        # obs[0] is EKF normalized G_est: (G_est - 140.0) / 60.0
        current_cgm = float(obs[0] * 60.0 + 140.0)
        action = 1.0 if current_cgm > 130.0 else 0.0
        return np.array([action], dtype=np.float32), None


class _ZeroPolicyModel:
    def predict(self, obs, deterministic=True):
        _ = (obs, deterministic)
        return np.array([0.0], dtype=np.float32), None


class _StubLLMAgent:
    def __init__(self, meal_cho: float = 45.0):
        self.calls = 0
        self.meal_cho = meal_cho

    def process_user_input(self, user_text, context):
        _ = user_text
        self.calls += 1
        context.planned_meal_cho = self.meal_cho
        context.planned_meal_gi = 0.62
        context.planned_meal_time = 0.0
        return None


def _meal_scenario(when_min: float, cho_grams: float) -> CustomScenario:
    return CustomScenario(
        start_time=datetime(2018, 1, 1, 0, 0, 0),
        scenario=[(timedelta(minutes=when_min), cho_grams)],
    )


def test_unannounced_meal():
    env = RLInsulinEnv(
        custom_scenario=_meal_scenario(when_min=6.0, cho_grams=70.0),
        seed=41,
        episode_length_hours=0.5,
    )
    context = SharedContext()
    policy = _ReactivePolicyModel()

    try:
        obs, _ = env.reset(seed=41)
        saw_meal = False
        reacted_after_meal = False

        for _ in range(20):
            env.apply_shared_context(context)
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if info["meal"] > 0:
                saw_meal = True
            if saw_meal and float(info["raw_action"]) > 0.0:
                reacted_after_meal = True
            if terminated or truncated:
                break

        assert saw_meal
        assert reacted_after_meal
        assert context.planned_meal_cho == pytest.approx(0.0, abs=1e-9)
        assert env.feature_engineer._meal_context.is_announced is False
    finally:
        env.close()


def test_unannounced_exercise():
    env = RLInsulinEnv(seed=42, episode_length_hours=0.3)
    context = SharedContext()
    saw_active_exercise_modifiers = False

    try:
        obs, _ = env.reset(seed=42)
        patient = env._sim_env.patient
        patient.set_exercise(
            exercise_type="aerobic",
            intensity=0.8,
            duration_min=25.0,
            start_min=patient.t,
        )

        for _ in range(10):
            env.apply_shared_context(context)
            modifiers = patient._get_exercise_modifiers(patient.t)
            if modifiers["p2u"] > 1.0:
                saw_active_exercise_modifiers = True
            obs, _, terminated, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
            if terminated or truncated:
                break

        assert saw_active_exercise_modifiers
        assert context.exercise_planned is False
        assert env.feature_engineer._exercise_context.is_exercising is False
    finally:
        env.close()


def test_late_meal_announcement():
    env = RLInsulinEnv(
        custom_scenario=_meal_scenario(when_min=0.0, cho_grams=65.0),
        seed=43,
        episode_length_hours=0.4,
    )
    llm_agent = _StubLLMAgent(meal_cho=40.0)
    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=_ZeroPolicyModel(),
        llm_agent=llm_agent,
        llm_interval_min=120.0,
    )
    try:
        result = orchestrator.run_episode(
            max_steps=8,
            user_events=[{"time_min": 15.0, "text": "I already ate 15 minutes ago"}],
        )
        assert result["llm_messages_processed"] >= 1
        assert llm_agent.calls >= 1
        assert result["final_context"].planned_meal_cho == pytest.approx(40.0, rel=1e-6)
        assert env.feature_engineer._meal_context.is_announced is True
    finally:
        env.close()


def test_silent_episode():
    env = RLInsulinEnv(seed=44, episode_length_hours=0.2)
    llm_agent = _StubLLMAgent(meal_cho=55.0)
    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=_ZeroPolicyModel(),
        llm_agent=llm_agent,
        llm_interval_min=120.0,
    )
    try:
        result = orchestrator.run_episode(max_steps=5, user_events=[])
        assert len(result["steps"]) > 0
        assert result["llm_messages_processed"] == 0
        assert llm_agent.calls == 0
        assert result["final_context"].planned_meal_cho == pytest.approx(0.0, abs=1e-9)
    finally:
        env.close()


def test_periodic_prompt_fires():
    env = RLInsulinEnv(seed=45, episode_length_hours=0.2)
    llm_agent = _StubLLMAgent()
    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=_ZeroPolicyModel(),
        llm_agent=llm_agent,
        llm_interval_min=6.0,
    )
    callback_count = {"n": 0}

    def periodic_prompt_fn(context, time_min):
        _ = (context, time_min)
        callback_count["n"] += 1
        return "How are you feeling?"

    try:
        result = orchestrator.run_episode(
            max_steps=6,
            user_events=[],
            periodic_prompt_fn=periodic_prompt_fn,
        )
        assert callback_count["n"] > 0
        assert llm_agent.calls > 0
        assert result["llm_messages_processed"] >= llm_agent.calls
    finally:
        env.close()


def test_is_announced_true_when_llm_provides():
    env = RLInsulinEnv(seed=46, episode_length_hours=0.1)
    try:
        env.reset(seed=46)
        context = SharedContext(
            planned_meal_cho=50.0,
            planned_meal_gi=0.7,
            planned_meal_time=20.0,
        )
        env.apply_shared_context(context)

        obs = env.feature_engineer.build_observation(
            simulation_time_min=env._sim_time_min,
            episode_length_min=env.episode_length_min,
        )
        # Meal features start at index 15: [cho, gi, time_since, is_announced]
        is_announced_idx = 15 + 3

        assert env.feature_engineer._meal_context.is_announced is True
        assert obs[is_announced_idx] == pytest.approx(1.0, rel=1e-6)
    finally:
        env.close()


def test_is_announced_false_for_unannounced():
    env = RLInsulinEnv(
        custom_scenario=_meal_scenario(when_min=0.0, cho_grams=60.0),
        seed=47,
        episode_length_hours=0.2,
    )
    try:
        env.reset(seed=47)
        saw_meal = False
        for _ in range(8):
            _, _, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))
            if info["meal"] > 0:
                saw_meal = True
                break
            if terminated or truncated:
                break

        obs = env.feature_engineer.build_observation(
            simulation_time_min=env._sim_time_min,
            episode_length_min=env.episode_length_min,
        )
        # Meal features start at index 15: [cho, gi, time_since, is_announced]
        is_announced_idx = 15 + 3

        assert saw_meal
        assert env.feature_engineer._meal_context.is_announced is False
        assert obs[is_announced_idx] == pytest.approx(0.0, abs=1e-9)
    finally:
        env.close()
