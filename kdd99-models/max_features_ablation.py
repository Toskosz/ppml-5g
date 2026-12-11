#!/usr/bin/env python3
"""max_features ablation (bagged trees vs. per-split feature subsampling), NSL-KDD.

Run from this directory on the dataset machine:
    python max_features_ablation.py
    python max_features_ablation.py --bits 5
    python max_features_ablation.py --grid feasible
    python max_features_ablation.py --resume max_features_runs/<timestamp>
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import max_features_ablation_common as common
import screen_feature_sets as screen

PASSING_CIRCUITS = (
    ("core", 2, 2, 5),
    ("core", 2, 3, 5),
    ("core", 3, 2, 5),
    ("core", 3, 3, 5),
    ("core", 4, 2, 5),
    ("core", 5, 2, 5),
    ("core+host", 2, 2, 5),
    ("core+host", 2, 3, 5),
    ("core+host", 3, 2, 5),
    ("core+host", 3, 3, 5),
    ("core+host", 4, 2, 5),
    ("core+host", 5, 2, 5),
    ("core+srcport", 2, 2, 5),
    ("core+srcport", 2, 3, 5),
    ("core+srcport", 3, 2, 5),
    ("core+srcport", 4, 2, 5),
    ("core+srcport", 5, 2, 5),
    ("core+login", 2, 2, 5),
    ("core+login", 2, 3, 5),
    ("core+login", 3, 2, 5),
    ("core+login", 3, 3, 5),
    ("core+login", 4, 2, 5),
    ("core+login", 5, 2, 5),
    ("core+host+srcport", 2, 2, 5),
    ("core+host+srcport", 2, 3, 5),
    ("core+host+srcport", 3, 2, 5),
    ("core+host+srcport", 3, 3, 5),
    ("core+host+srcport", 4, 2, 5),
    ("core+host+srcport", 5, 2, 5),
    ("core+host+login", 2, 2, 5),
    ("core+host+login", 2, 3, 5),
    ("core+host+login", 3, 2, 5),
    ("core+host+login", 3, 3, 5),
    ("core+host+login", 4, 2, 5),
    ("core+host+login", 5, 2, 5),
    ("core+srcport+login", 2, 2, 5),
    ("core+srcport+login", 2, 3, 5),
    ("core+srcport+login", 3, 2, 5),
    ("core+srcport+login", 4, 2, 5),
    ("core+srcport+login", 5, 2, 5),
    ("core+host+srcport+login", 2, 2, 5),
    ("core+host+srcport+login", 2, 3, 5),
    ("core+host+srcport+login", 3, 2, 5),
    ("core+host+srcport+login", 3, 3, 5),
    ("core+host+srcport+login", 4, 2, 5),
    ("core+host+srcport+login", 5, 2, 5),
    ("core", 2, 2, 8),
    ("core", 3, 2, 8),
    ("core+host", 2, 2, 8),
    ("core+host", 3, 2, 8),
    ("core+srcport", 2, 2, 8),
    ("core+srcport", 3, 2, 8),
    ("core+srcport", 4, 2, 8),
    ("core+login", 2, 2, 8),
    ("core+login", 3, 2, 8),
    ("core+login", 4, 2, 8),
    ("core+host+srcport", 2, 2, 8),
    ("core+host+srcport", 3, 2, 8),
    ("core+host+srcport", 4, 2, 8),
    ("core+host+login", 2, 2, 8),
    ("core+host+login", 3, 2, 8),
    ("core+srcport+login", 2, 2, 8),
    ("core+srcport+login", 3, 2, 8),
    ("core+srcport+login", 4, 2, 8),
    ("core+host+srcport+login", 2, 2, 8),
    ("core+host+srcport+login", 3, 2, 8),
    ("core+host+srcport+login", 4, 2, 8),
)


def add_data_args(parser) -> None:
    parser.add_argument("--train-path", type=Path, default=screen.DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=screen.DEFAULT_TEST_PATH)


def load_data(args, log):
    if not args.train_path.is_file() or not args.test_path.is_file():
        raise SystemExit(
            f"run this from kdd99-models so {args.train_path} and {args.test_path} resolve"
        )
    frame, family, n_train = screen.load_frame(
        train_path=args.train_path, test_path=args.test_path, log=log
    )
    y_binary = (family != 0).astype(int)
    splits = screen.split_indices(family, n_train)
    columns = screen.transformed_columns(frame)
    del frame
    return columns, y_binary, family, splits


CONFIG = common.DatasetConfig(
    dataset_name="NSL-KDD",
    dir_name="kdd99-models",
    screen=screen,
    passing_circuits=PASSING_CIRCUITS,
    add_data_args=add_data_args,
    validate_data_args=lambda _args: None,
    load_data=load_data,
    description=__doc__,
)

if __name__ == "__main__":
    sys.exit(common.run_ablation(CONFIG))
