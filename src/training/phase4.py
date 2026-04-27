"""Phase 4 pipeline: fine-tuning, cohort evaluation, and reporting."""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import pandas as pd
from stable_baselines3 import SAC

from src.training.train import load_config, create_raw_env, fine_tune_from_population
from src.training.evaluate import compare_baselines


def fine_tune_all_patients(
    config: dict,
    population_model_path: str,
    output_dir: str,
    total_timesteps: int | None = None,
) -> dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    patient_paths: dict[str, str] = {}
    for patient in config["patients"]["population"]:
        out_path = fine_tune_from_population(
            config=config,
            population_model_path=population_model_path,
            patient_name=patient,
            total_timesteps=total_timesteps,
        )
        patient_paths[patient] = out_path
    return patient_paths


def _write_report(report_path: str, summary_df: pd.DataFrame, detail_df: pd.DataFrame):
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Phase 4 Evaluation Report",
        "",
        f"Generated: {now}",
        "",
        "## Aggregate by Controller",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Patient-Level Results",
        "",
        detail_df.to_markdown(index=False),
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def evaluate_phase4(
    config: dict,
    model_path: str | None,
    output_dir: str,
    n_episodes: int | None = None,
    include_pid: bool = True,
    include_mpc: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(output_dir, exist_ok=True)
    episodes = n_episodes or config.get("phase4", {}).get("evaluation_episodes", 3)

    model = SAC.load(model_path) if model_path else None

    def env_factory(patient: str):
        return create_raw_env(config, patient_name=patient)

    records = compare_baselines(
        env_factory=env_factory,
        patient_names=config["patients"]["population"],
        model=model,
        n_episodes=episodes,
        include_pid=include_pid,
        include_mpc=include_mpc,
    )

    detail_df = pd.DataFrame(records)
    if detail_df.empty:
        summary_df = pd.DataFrame(
            columns=["controller", "tir", "tbr", "tar", "mean_bg", "cv", "total_insulin"]
        )
    else:
        summary_df = (
            detail_df.groupby("controller", as_index=False)[
                ["tir", "tbr", "tar", "mean_bg", "cv", "total_insulin"]
            ]
            .mean()
            .sort_values("controller")
        )

    detail_csv = os.path.join(output_dir, "phase4_patient_results.csv")
    summary_csv = os.path.join(output_dir, "phase4_summary.csv")
    report_md = os.path.join(output_dir, "phase4_report.md")
    detail_df.to_csv(detail_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    _write_report(report_md, summary_df, detail_df)

    print(f"Wrote patient-level results: {detail_csv}")
    print(f"Wrote summary results: {summary_csv}")
    print(f"Wrote markdown report: {report_md}")
    return summary_df, detail_df


def main():
    parser = argparse.ArgumentParser(description="Phase 4 pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--mode",
        choices=["fine-tune", "evaluate"],
        required=True,
        help="Phase 4 mode",
    )
    parser.add_argument(
        "--population-model",
        type=str,
        default=None,
        help="Population model path (required for fine-tune; optional for evaluate)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/phase4",
        help="Output directory for Phase 4 artifacts",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Optional timesteps override (fine-tune mode)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Optional episodes override (evaluate mode)",
    )
    parser.add_argument(
        "--no-pid",
        action="store_true",
        help="Skip PID baseline",
    )
    parser.add_argument(
        "--no-mpc",
        action="store_true",
        help="Skip MPC baseline",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "fine-tune":
        if not args.population_model:
            raise ValueError("--population-model is required for --mode fine-tune")
        fine_tune_all_patients(
            config=config,
            population_model_path=args.population_model,
            output_dir=args.output_dir,
            total_timesteps=args.timesteps,
        )
    else:
        evaluate_phase4(
            config=config,
            model_path=args.population_model,
            output_dir=args.output_dir,
            n_episodes=args.episodes,
            include_pid=not args.no_pid,
            include_mpc=not args.no_mpc,
        )


if __name__ == "__main__":
    main()
