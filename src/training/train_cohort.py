"""
Stratified cohort training entrypoint.

Example:
    python -m src.training.train_cohort --n-per-group 5 --seed 42 --timesteps-per-patient 50000
"""

from __future__ import annotations

import argparse
import os
import random

from src.shared.types import ADULT_PATIENTS, ADOLESCENT_PATIENTS, CHILD_PATIENTS
from src.training.train import load_config, train


def _sample_cohort(n_per_group: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    cohort = (
        rng.sample(CHILD_PATIENTS, n_per_group)
        + rng.sample(ADOLESCENT_PATIENTS, n_per_group)
        + rng.sample(ADULT_PATIENTS, n_per_group)
    )
    rng.shuffle(cohort)
    return cohort


def _to_zip_path(model_path: str) -> str:
    return model_path if model_path.endswith(".zip") else f"{model_path}.zip"


def main():
    parser = argparse.ArgumentParser(
        description="Train sequentially on a stratified random cohort."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML.",
    )
    parser.add_argument(
        "--n-per-group",
        type=int,
        default=5,
        help="Patients to sample from each group: child/adolescent/adult.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for cohort sampling and order.",
    )
    parser.add_argument(
        "--timesteps-per-patient",
        type=int,
        default=50_000,
        help="Training timesteps per patient before moving to next sampled patient.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of parallel environments to run.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to start from.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="checkpoints/cohort_15_final",
        help="Final saved model stem ('.zip' will be added by SB3).",
    )
    args = parser.parse_args()

    if args.n_per_group < 1:
        raise ValueError("--n-per-group must be >= 1")
    if args.n_per_group > 10:
        raise ValueError("--n-per-group must be <= 10")

    config = load_config(args.config)
    cohort = _sample_cohort(args.n_per_group, args.seed)
    print("Sampled cohort order:")
    print(", ".join(cohort))

    resume_path = args.resume
    model_name = config["training"]["model_name"]
    ckpt_dir = config["training"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)

    model = None
    for i, patient in enumerate(cohort, start=1):
        print(f"\n[{i}/{len(cohort)}] Training on {patient} ...")
        model = train(
            config=config,
            total_timesteps=args.timesteps_per_patient,
            patient_name=patient,
            resume_from=resume_path,
            n_envs=args.n_envs,
        )
        latest_stem = os.path.join(ckpt_dir, f"{model_name}_final")
        resume_path = _to_zip_path(latest_stem)

    if model is None:
        raise RuntimeError("No training executed.")

    model.save(args.output_stem)
    print(f"\nCohort training complete. Final model saved to: {args.output_stem}")


if __name__ == "__main__":
    main()

