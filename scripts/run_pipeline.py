#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full risk recovery modeling pipeline.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--account-file", default="accounts_raw.txt")
    parser.add_argument("--phone-file", default="phone_activity_raw.txt")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_experiment.json"))
    parser.add_argument("--run-champion", action="store_true", help="Run champion/challenger model experiments.")
    return parser.parse_args()


def run_step(command: list[str]) -> None:
    print("\n$ " + " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main():
    args = parse_args()
    python = sys.executable
    run_step(
        [
            python,
            "scripts/build_features.py",
            "--data-dir",
            args.data_dir,
            "--account-file",
            args.account_file,
        ]
    )
    run_step([python, "scripts/run_baseline.py", "--config", args.config])
    if args.run_champion:
        run_step([python, "scripts/run_champion_challenger.py", "--base-config", args.config])
    run_step(
        [
            python,
            "scripts/run_optimization.py",
            "--config",
            args.config,
            "--data-dir",
            args.data_dir,
            "--phone-file",
            args.phone_file,
        ]
    )
    run_step([python, "scripts/make_report.py"])


if __name__ == "__main__":
    main()
