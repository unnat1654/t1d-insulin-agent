import numpy as np
import pytest

from simglucose.envs.rl_insulin_env import RLInsulinEnv


@pytest.fixture()
def env():
    instance = RLInsulinEnv(
        patient_name="adolescent#001",
        seed=7,
        episode_length_hours=0.2,
    )
    yield instance
    instance.close()


def test_reset_returns_observation_and_info(env):
    observation, info = env.reset(seed=7)

    assert observation.shape == env.observation_space.shape
    assert observation.dtype == np.float32
    assert {"bg", "cgm", "iob", "patient_name"}.issubset(info.keys())


def test_step_returns_gymnasium_contract(env):
    env.reset(seed=7)
    action = np.array([0.5], dtype=np.float32)

    observation, reward, terminated, truncated, info = env.step(action)

    assert observation.shape == env.observation_space.shape
    assert isinstance(float(reward), float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert {"bg", "cgm", "iob", "insulin_delivered", "raw_action", "step"}.issubset(
        info.keys()
    )


def test_hypoglycemia_rule_suspends_action_in_step(env):
    env.reset(seed=7)
    env._prev_bg = 65.0

    _, _, _, _, info = env.step(np.array([3.0], dtype=np.float32))

    assert info["raw_action"] == pytest.approx(3.0, rel=1e-6)
    assert info["insulin_delivered"] == pytest.approx(0.0, abs=1e-9)


def test_episode_truncates_after_max_steps(env):
    env.reset(seed=7)
    max_steps = env._max_steps
    truncated = False
    terminated = False

    for _ in range(max_steps):
        _, _, terminated, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
        if terminated or truncated:
            break

    assert not terminated
    assert truncated


def test_context_setters_are_reflected_in_observation_features(env):
    env.reset(seed=7)
    env.set_meal_context(cho_grams=60.0, gi_score=0.8)
    env.set_exercise_context(intensity=0.5, duration_min=30.0, exercise_type="aerobic")

    observation = env.feature_engineer.build_observation(
        simulation_time_min=env._sim_time_min,
        episode_length_min=env.episode_length_min,
    )

    meal_start = 15
    exercise_start = 19

    assert observation[meal_start] == pytest.approx(0.6, rel=1e-6)
    assert observation[meal_start + 1] == pytest.approx(0.8, rel=1e-6)
    assert observation[meal_start + 3] == pytest.approx(1.0, rel=1e-6)
    assert observation[exercise_start] == pytest.approx(1.0, rel=1e-6)
    assert observation[exercise_start + 1] == pytest.approx(0.5, rel=1e-6)
