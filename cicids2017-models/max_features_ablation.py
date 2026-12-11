#!/usr/bin/env python3
"""max_features ablation (bagged trees vs. per-split feature subsampling), CIC-IDS-2017.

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
    ("core+port", 3, 3, 5),
    ("core+port", 4, 3, 5),
    ("core+segment+port", 3, 3, 5),
    ("core+segment+port", 4, 3, 5),
    ("core+window+port", 3, 3, 5),
    ("core+window+port", 4, 3, 5),
    ("core+segment+window+port", 3, 3, 5),
    ("core+segment+window+port", 4, 3, 5),
)

add_args, validate_args, load_data = common.make_sampled_csv_handlers(
    screen, "cicids2017-models", "**/*.csv"
)

CONFIG = common.DatasetConfig(
    dataset_name="CIC-IDS-2017",
    dir_name="cicids2017-models",
    screen=screen,
    passing_circuits=PASSING_CIRCUITS,
    add_data_args=add_args,
    validate_data_args=validate_args,
    load_data=load_data,
    description=__doc__,
)

if __name__ == "__main__":
    sys.exit(common.run_ablation(CONFIG))
