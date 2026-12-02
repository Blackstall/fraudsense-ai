"""Paths and constants shared by the generator, training pipeline, API and dashboard."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("FRAUDSENSE_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("FRAUDSENSE_MODEL_DIR", ROOT / "models"))
STATE_DIR = Path(os.getenv("FRAUDSENSE_STATE_DIR", DATA_DIR / "state"))
DATASET_PATH = DATA_DIR / "transactions.csv.gz"
SAMPLE_BATCH_PATH = ROOT / "data" / "samples" / "demo_batch.csv"

SEED = 20260101
N_CUSTOMERS = 300

# The generator simulates three months of warm-up history so that behavioural features
# (90-day medians, known beneficiaries) are meaningful from the first modelling month.
HISTORY_START = "2025-10-01"
MODEL_START = "2026-01-01"  # first month used for modelling
TRAIN_END = "2026-05-01"  # train: Jan-Apr
VALID_END = "2026-06-01"  # validation: May
DATA_END = "2026-07-01"  # test: June (exclusive end)

CHANNELS = ("online_banking", "mobile_app", "host_to_host", "branch")

RISK_LEVELS = ("Low", "Medium", "High")
