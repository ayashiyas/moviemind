"""
Train all MovieMind models, evaluate them and write the reports / plots.

Usage (from the project root):
    python train.py
    python train.py --seed 7 --test-size 0.25
"""
import argparse
import sys

import pandas as pd

from src import config
from src.training import run_training


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the MovieMind models.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE, help="random state (default 42)")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE, help="test fraction (default 0.2)")
    parser.add_argument("--no-plots", action="store_true", help="skip creating PNG plots")
    args = parser.parse_args()

    try:
        out = run_training(args.seed, args.test_size, make_plots=not args.no_plots)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}")
        return 1

    pd.set_option("display.width", 200)
    print("\nModel comparison (test set):")
    print(out["comparison"].round(3).to_string(index=False))
    print(f"\nBest model: {out['best_model']}")
    print(f"Full report: {config.EVALUATION_REPORT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
