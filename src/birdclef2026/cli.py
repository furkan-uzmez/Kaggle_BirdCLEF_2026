"""Command line entrypoints for BirdCLEF 2026 workflows."""

from __future__ import annotations

import argparse

from birdclef2026.config import InferenceConfig, TrainConfig
from birdclef2026.infer import infer_submission
from birdclef2026.train import run_training


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""
    parser = argparse.ArgumentParser(prog="birdclef2026")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("smoke-train")
    subparsers.add_parser("train")
    subparsers.add_parser("infer")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected BirdCLEF workflow command."""
    args = build_parser().parse_args(argv)
    if args.command == "smoke-train":
        print(run_training(TrainConfig(), smoke=True))
        return 0
    if args.command == "train":
        print(run_training(TrainConfig(), smoke=False))
        return 0
    if args.command == "infer":
        print(infer_submission(InferenceConfig()))
        return 0
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
