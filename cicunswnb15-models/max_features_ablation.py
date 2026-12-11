#!/usr/bin/env python3
"""max_features ablation (bagged trees vs. per-split feature subsampling), CIC-UNSW-NB15.

Run from this directory on the dataset machine:
    python max_features_ablation.py
    python max_features_ablation.py --grid feasible
    python max_features_ablation.py --max-features 1.0 sqrt 0.5 --seeds 0 1 2 3 4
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
    ("core", 3, 3, 5),
    ("core", 4, 3, 5),
    ("core+length", 3, 3, 5),
    ("core+length", 4, 3, 5),
    ("core+segment", 3, 3, 5),
    ("core+window", 3, 3, 5),
    ("core+window", 4, 3, 5),
    ("core+length+segment", 3, 3, 5),
    ("core+length+segment", 4, 3, 5),
    ("core+length+window", 3, 3, 5),
    ("core+length+window", 4, 3, 5),
    ("core+segment+window", 3, 3, 5),
    ("core+segment+window", 4, 3, 5),
    ("core+length+segment+window", 3, 3, 5),
    ("core+length+segment+window", 4, 3, 5),
)


def load_data(_args, _log):
    if not screen.DATA_PATH.is_file() or not screen.LABEL_PATH.is_file():
        raise SystemExit(
            f"run this from cicunswnb15-models so {screen.DATA_PATH} and {screen.LABEL_PATH} resolve"
        )
    frame, family = screen.load_frame()
    y_binary = (family != 0).astype(int)
    splits = screen.split_indices(family)
    columns = screen.transformed_columns(frame)
    del frame
    return columns, y_binary, family, splits


CONFIG = common.DatasetConfig(
    dataset_name="CIC-UNSW-NB15",
    dir_name="cicunswnb15-models",
    screen=screen,
    passing_circuits=PASSING_CIRCUITS,
    add_data_args=lambda _parser: None,
    validate_data_args=lambda _args: None,
    load_data=load_data,
    description=__doc__,
)

if __name__ == "__main__":
    sys.exit(common.run_ablation(CONFIG))
