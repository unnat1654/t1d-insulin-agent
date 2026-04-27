"""
SAC training script for the insulin delivery RL agent.

Usage:
    python -m src.training.train --config configs/training_config.yaml
    python -m src.training.train --config configs/training_config.yaml --total-timesteps 5000 --patient adolescent#001
"""

import sys
import os
import argparse
import yaml
import numpy as np

# Add project root to path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Add simglucose to path
_SIMGLUCOSE_ROOT = os.path.join(_PROJECT_ROOT, 'simglucose')
if _SIMGLUCOSE_ROOT not in sys.path:
    sys.path.insert(0, _SIMGLUCOSE_ROOT)

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from simglucose.envs.rl_insulin_env import RLInsulinEnv


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_raw_env(config: dict, patient_name: str = None) -> RLInsulinEnv:
    """Create an unwrapped RLInsulinEnv from config."""
    env_cfg = config["environment"]
    patient = patient_name or config["patients"]["default"]

    action_mode = env_cfg.get("action_mode", "basal")
    max_bolus = env_cfg.get("max_bolus", 15.0)

    # EKF config (Phase 1)
    ekf_cfg = env_cfg.get("ekf", {})
    ekf_pn_scale = ekf_cfg.get("process_noise_scale", 1.0)
    ekf_obs_std = ekf_cfg.get("observation_noise_std", 15.0)

    # MPC config (Phase 2)
    mpc_cfg = env_cfg.get("mpc", {})

    # Residual bounds (Phase 3)
    rl_delta_low = env_cfg.get("rl_delta_low", -1.5)
    rl_delta_high = env_cfg.get("rl_delta_high", 2.0)

    # Disaster memory (Phase 4)
    dm_cfg = env_cfg.get("disaster_memory", {})
    enable_dm = dm_cfg.get("enabled", True)
    dm_dir = dm_cfg.get("dir", "checkpoints/disaster_memory")
    dm_max_events = dm_cfg.get("max_events", 500)

    env = RLInsulinEnv(
        patient_name=patient,
        action_mode=action_mode,
        # cgm_history_len / insulin_history_len deprecated in Phase 1;
        # fall back to defaults if absent from config.
        cgm_history_len=env_cfg.get("cgm_history_len", 48),
        insulin_history_len=env_cfg.get("insulin_history_len", 48),
        max_basal_rate=env_cfg["max_basal_rate"],
        max_bolus=max_bolus,
        iob_ceiling=env_cfg["iob_ceiling"],
        dia_hours=env_cfg["dia_hours"],
        target_bg=env_cfg["target_bg"],
        iob_threshold=env_cfg["iob_threshold"],
        episode_length_hours=env_cfg["episode_length_hours"],
        # Phase 3: residual action bounds
        rl_delta_low=rl_delta_low,
        rl_delta_high=rl_delta_high,
        # Phase 4: disaster memory
        enable_disaster_memory=enable_dm,
        disaster_memory_dir=dm_dir,
        disaster_memory_max_events=dm_max_events,
        # EKF config
        ekf_process_noise_scale=ekf_pn_scale,
        ekf_observation_noise_std=ekf_obs_std,
        # MPC config
        mpc_horizon_steps=mpc_cfg.get("horizon_steps", 24),
        mpc_zone_low=mpc_cfg.get("zone_low_bg", 80.0),
        mpc_zone_high=mpc_cfg.get("zone_high_bg", 140.0),
        mpc_w_low=mpc_cfg.get("w_low", 4.0),
        mpc_w_high=mpc_cfg.get("w_high", 1.0),
        mpc_smoothness_weight=mpc_cfg.get("smoothness_weight", 0.05),
    )
    return env


def create_env(config: dict, patient_name: str = None):
    """Create a monitored training env from config."""
    return Monitor(create_raw_env(config, patient_name=patient_name))


def make_env(config: dict, patient_name: str, rank: int, seed: int = 42):
    """Utility function for multiprocess env creation."""
    def _init():
        env = create_raw_env(config, patient_name=patient_name)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def create_vec_env(
    config: dict,
    patient_name: str = None,
    n_envs: int = 1,
    use_subproc: bool = False,
):
    """Create a vectorized environment (DummyVecEnv or SubprocVecEnv)."""
    patient = patient_name or config.get("patients", {}).get("default")
    env_fns = [make_env(config, patient, i) for i in range(n_envs)]

    if use_subproc or n_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def create_population_env(config: dict) -> RLInsulinEnv:
    """Create an environment with a randomly selected patient.

    Phase 5: patients are selected uniformly at random each call rather
    than cycled sequentially.  This prevents the RL agent from learning
    patient-order-specific behaviour during population training.
    """
    patients = list(config["patients"]["population"])
    np.random.shuffle(patients)
    patient = patients[0]
    return create_vec_env(config, patient_name=patient, n_envs=1)


def _scale_callback_freq(freq: int, n_envs: int) -> int:
    """
    Keep callback cadence aligned to environment steps when using VecEnv.
    """
    return max(int(freq) // max(int(n_envs), 1), 1)


def train(
    config: dict,
    total_timesteps: int = None,
    patient_name: str = None,
    resume_from: str = None,
    n_envs: int = 1,
):
    """
    Train a SAC agent for insulin delivery.

    Args:
        config: Training configuration dict.
        total_timesteps: Override total timesteps from config.
        patient_name: Single patient for training (None = use config default).
        resume_from: Path to existing model to continue training.
        n_envs: Number of environment copies to run in parallel.
    """
    sac_cfg = config["sac"]
    train_cfg = config["training"]
    if n_envs < 1:
        raise ValueError("n_envs must be >= 1")

    timesteps = total_timesteps or train_cfg["total_timesteps"]

    # Create directories
    log_dir = train_cfg["log_dir"]
    ckpt_dir = train_cfg["checkpoint_dir"]
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Create training environment
    print(f"Creating training environment for patient: {patient_name or config['patients']['default']} with {n_envs} envs")
    env = create_vec_env(
        config,
        patient_name=patient_name,
        n_envs=n_envs,
        use_subproc=(n_envs > 1),
    )

    # Create evaluation environment.
    # Match VecEnv class with training env to avoid SB3 callback warning.
    eval_env = create_vec_env(
        config,
        patient_name=patient_name,
        n_envs=1,
        use_subproc=(n_envs > 1),
    )

    # Parse policy kwargs
    policy_kwargs = {}
    if "policy_kwargs" in sac_cfg:
        pk = sac_cfg["policy_kwargs"]
        if "net_arch" in pk:
            policy_kwargs["net_arch"] = pk["net_arch"]

    if resume_from:
        print(f"Resuming training from: {resume_from}")
        model = SAC.load(resume_from, env=env)
    else:
        from stable_baselines3.common.buffers import ReplayBuffer
        try:
            from src.training.per import PrioritizedReplayBuffer
            replay_buffer_class = PrioritizedReplayBuffer
        except ImportError:
            replay_buffer_class = ReplayBuffer

        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=sac_cfg["learning_rate"],
            buffer_size=sac_cfg["buffer_size"],
            batch_size=sac_cfg["batch_size"],
            gamma=sac_cfg["gamma"],
            tau=sac_cfg["tau"],
            ent_coef=sac_cfg["ent_coef"],
            train_freq=sac_cfg["train_freq"],
            gradient_steps=sac_cfg["gradient_steps"],
            learning_starts=sac_cfg["learning_starts"],
            policy_kwargs=policy_kwargs,
            replay_buffer_class=replay_buffer_class,
            tensorboard_log=log_dir,
            verbose=1,
        )

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(ckpt_dir, "best"),
        log_path=os.path.join(log_dir, "eval"),
        eval_freq=_scale_callback_freq(train_cfg["eval_freq"], n_envs),
        n_eval_episodes=train_cfg["n_eval_episodes"],
        deterministic=True,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=_scale_callback_freq(train_cfg["save_freq"], n_envs),
        save_path=ckpt_dir,
        name_prefix=train_cfg["model_name"],
    )

    # Train
    print(f"Starting SAC training for {timesteps} timesteps...")
    model.learn(
        total_timesteps=timesteps,
        callback=[eval_callback, checkpoint_callback],
        log_interval=10,
    )

    # Save final model
    final_path = os.path.join(ckpt_dir, f"{train_cfg['model_name']}_final")
    model.save(final_path)
    print(f"Training complete. Final model saved to: {final_path}")

    env.close()
    eval_env.close()

    return model


def fine_tune_from_population(
    config: dict,
    population_model_path: str,
    patient_name: str,
    total_timesteps: int | None = None,
    n_envs: int = 1,
):
    """
    Fine-tune a population-trained model for a specific patient.

    Args:
        config: Training configuration dict.
        population_model_path: Path to population checkpoint.
        patient_name: Target patient id.
        total_timesteps: Optional override for fine-tuning steps.
    """
    if not os.path.exists(population_model_path):
        raise FileNotFoundError(f"Population model not found: {population_model_path}")

    train_cfg = config["training"]
    phase4_cfg = config.get("phase4", {})
    finetune_steps = total_timesteps or phase4_cfg.get("fine_tune_timesteps", 50_000)

    ckpt_dir = train_cfg["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    output_prefix = os.path.join(ckpt_dir, f"patient_{patient_name}_policy")

    model = train(
        config=config,
        total_timesteps=finetune_steps,
        patient_name=patient_name,
        resume_from=population_model_path,
        n_envs=n_envs,
    )
    model.save(output_prefix)
    print(f"Fine-tuned model saved to: {output_prefix}")
    return output_prefix


def main():
    parser = argparse.ArgumentParser(
        description="Train SAC agent for insulin delivery"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total training timesteps",
    )
    parser.add_argument(
        "--patient",
        type=str,
        default=None,
        help="Single patient name (e.g., adolescent#001)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to model to resume training from",
    )
    parser.add_argument(
        "--fine-tune-from",
        type=str,
        default=None,
        help="Path to population model for per-patient fine-tuning",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of parallel environments (uses SubprocVecEnv when > 1).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.fine_tune_from:
        if not args.patient:
            raise ValueError("--patient is required when using --fine-tune-from")
        fine_tune_from_population(
            config=config,
            population_model_path=args.fine_tune_from,
            patient_name=args.patient,
            total_timesteps=args.total_timesteps,
            n_envs=args.n_envs,
        )
    else:
        train(
            config=config,
            total_timesteps=args.total_timesteps,
            patient_name=args.patient,
            resume_from=args.resume,
            n_envs=args.n_envs,
        )


if __name__ == "__main__":
    main()
