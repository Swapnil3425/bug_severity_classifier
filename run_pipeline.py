#!/usr/bin/env python3
import argparse

from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run the bug severity modeling pipeline.")
    parser.add_argument("--skip-collection", action="store_true", help="Skip API collection and use the local raw dataset if present.")
    parser.add_argument("--product", default="JDT", help="Eclipse product code to query.")
    parser.add_argument("--max-records", type=int, default=2000, help="Target number of bug records to collect.")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for train/test split and models.")
    args = parser.parse_args()

    results = run_pipeline(
        skip_collection=args.skip_collection,
        product=args.product,
        max_records=args.max_records,
        random_seed=args.random_seed,
    )
    print("Baseline metrics:", results["metrics"]["baseline"])
    print("Quality-aware metrics:", results["metrics"]["quality_aware"])


if __name__ == "__main__":
    main()
