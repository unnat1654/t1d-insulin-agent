import numpy as np
import pytest

from simglucose.envs.rl_insulin_env import RLInsulinEnv
from src.app.orchestrator import HybridClosedLoopOrchestrator
from src.training.evaluate import compare_baselines


class _ZeroPolicyModel:
    def predict(self, obs, deterministic=True):
        _ = (obs, deterministic)
        return np.array([0.0], dtype=np.float32), None


class _StubLLMAgent:
    def __init__(self):
        self.calls = 0

    def process_user_input(self, user_text, context):
        _ = user_text
        self.calls += 1
        context.planned_meal_cho = 50.0
        context.planned_meal_gi = 0.65
        return None


def test_env_supports_basal_bolus_action_mode():
    env = RLInsulinEnv(seed=3, episode_length_hours=0.1, action_mode="basal_bolus")
    try:
        obs, _ = env.reset(seed=3)
        assert env.action_space.shape == (2,)
        assert obs.shape == env.observation_space.shape

        action = np.array([0.4, 0.8], dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert info["action_mode"] == "basal_bolus"
        assert "basal_delivered" in info
        assert "bolus_delivered" in info
        assert info["raw_bolus"] == pytest.approx(0.8, rel=1e-6)
    finally:
        env.close()


def test_orchestrator_runs_both_loops_and_applies_llm_updates():
    env = RLInsulinEnv(seed=4, episode_length_hours=0.1, action_mode="basal")
    llm_agent = _StubLLMAgent()
    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=_ZeroPolicyModel(),
        llm_agent=llm_agent,
        llm_interval_min=30.0,
    )
    try:
        result = orchestrator.run_episode(
            max_steps=5,
            user_events=[{"time_min": 0.0, "text": "I will eat pasta soon"}],
        )
        assert len(result["steps"]) > 0
        assert result["llm_messages_processed"] >= 1
        assert llm_agent.calls >= 1
        assert result["final_context"].planned_meal_cho == 50.0
    finally:
        env.close()


def test_orchestrator_accepts_realtime_events():
    env = RLInsulinEnv(seed=9, episode_length_hours=0.1, action_mode="basal")
    llm_agent = _StubLLMAgent()
    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=_ZeroPolicyModel(),
        llm_agent=llm_agent,
        llm_interval_min=30.0,
    )
    emitted = {"sent": False}

    def realtime_event_fn(_context, current_time):
        if emitted["sent"]:
            return []
        emitted["sent"] = True
        return [{"time_min": current_time, "text": "I am about to eat"}]

    try:
        result = orchestrator.run_episode(
            max_steps=3,
            realtime_event_fn=realtime_event_fn,
        )
        assert emitted["sent"] is True
        assert result["llm_messages_processed"] >= 1
        assert llm_agent.calls >= 1
    finally:
        env.close()


def test_compare_baselines_returns_pid_and_mpc_records():
    def env_factory(_patient):
        return RLInsulinEnv(seed=5, episode_length_hours=0.05, action_mode="basal")

    records = compare_baselines(
        env_factory=env_factory,
        patient_names=["adolescent#001"],
        model=None,
        n_episodes=1,
        include_pid=True,
        include_mpc=True,
    )
    controllers = {r["controller"] for r in records}
    assert controllers == {"pid", "mpc"}
