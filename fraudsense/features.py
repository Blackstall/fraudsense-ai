"""Point-in-time feature engineering.

Every behavioural feature looks only at the same customer's *earlier* transactions
(`closed="left"` windows, cumulative counts), so a transaction's features never use its own
label or anything that happened after it. The same function serves training, batch scoring and
single-transaction scoring, which removes training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CHANNELS

FEATURES: list[str] = [
    "log_amount",
    "amount_vs_median_90d",
    "amount_zscore_90d",
    "is_round_amount",
    "hour",
    "is_night",
    "is_weekend",
    *[f"channel_{c}" for c in CHANNELS],
    "channel_share_prior",
    "log_customer_account_age",
    "log_beneficiary_account_age",
    "is_new_beneficiary",
    "new_beneficiaries_24h",
    "txn_count_1h",
    "txn_count_24h",
    "txn_count_7d",
    "log_hours_since_last_txn",
    "txn_count_90d",
]

RAW_REQUIRED = [
    "transaction_id", "timestamp", "customer_id", "amount_myr", "channel", "beneficiary_id",
    "customer_account_age_days", "beneficiary_account_age_days",
]

MIN_HISTORY = 5  # prior payments needed before amount-vs-history features are trusted


def _rolling(d: pd.DataFrame, col: str, window: str, how: str) -> np.ndarray:
    r = d.groupby("customer_id", sort=False)[col].rolling(window, closed="left")
    return getattr(r, how)().to_numpy()


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return `raw` (sorted by customer and time) with the FEATURES columns added."""
    missing = [c for c in RAW_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    d = raw.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    for col in ("amount_myr", "customer_account_age_days", "beneficiary_account_age_days"):
        d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
    d = d.sort_values(["customer_id", "timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    d = d.set_index("timestamp", drop=False)
    d.index.name = None

    amount = d["amount_myr"].astype(float)
    d["log_amount"] = np.log1p(amount)
    d["is_round_amount"] = (np.isclose(np.mod(amount, 1000), 0) & (amount >= 1000)).astype(int)
    d["hour"] = d["timestamp"].dt.hour
    d["is_night"] = ((d["hour"] < 6) | (d["hour"] >= 22)).astype(int)
    d["is_weekend"] = (d["timestamp"].dt.dayofweek >= 5).astype(int)
    for c in CHANNELS:
        d[f"channel_{c}"] = (d["channel"] == c).astype(int)

    by_customer = d.groupby("customer_id", sort=False)
    prior_txn_count = by_customer.cumcount()
    d["is_new_beneficiary"] = (d.groupby(["customer_id", "beneficiary_id"], sort=False).cumcount() == 0).astype(int)
    prior_same_channel = d.groupby(["customer_id", "channel"], sort=False).cumcount()
    d["channel_share_prior"] = np.where(prior_txn_count > 0, prior_same_channel / prior_txn_count.clip(lower=1), np.nan)

    d["_one"] = 1.0
    d["txn_count_1h"] = np.nan_to_num(_rolling(d, "_one", "1h", "sum"))
    d["txn_count_24h"] = np.nan_to_num(_rolling(d, "_one", "24h", "sum"))
    d["txn_count_7d"] = np.nan_to_num(_rolling(d, "_one", "7D", "sum"))
    d["new_beneficiaries_24h"] = np.nan_to_num(_rolling(d, "is_new_beneficiary", "24h", "sum"))

    n90 = np.nan_to_num(_rolling(d, "_one", "90D", "sum"))
    d["txn_count_90d"] = n90
    median90 = _rolling(d, "amount_myr", "90D", "median")
    mean_log = _rolling(d, "log_amount", "90D", "mean")
    std_log = _rolling(d, "log_amount", "90D", "std")
    enough = n90 >= MIN_HISTORY
    d["amount_vs_median_90d"] = np.where(enough, amount / np.where(median90 > 0, median90, np.nan), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (d["log_amount"].to_numpy() - mean_log) / std_log
    d["amount_zscore_90d"] = np.where(enough & (std_log > 1e-6), z, np.nan)

    gap_h = by_customer["timestamp"].diff().dt.total_seconds() / 3600
    d["log_hours_since_last_txn"] = np.log1p(gap_h)
    d["log_customer_account_age"] = np.log1p(d["customer_account_age_days"].clip(lower=0))
    d["log_beneficiary_account_age"] = np.log1p(d["beneficiary_account_age_days"].clip(lower=0))

    d = d.drop(columns="_one").reset_index(drop=True)
    d[FEATURES] = d[FEATURES].astype(float)
    return d


def features_for(new: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Compute features for `new` rows using the customers' earlier `history` as context.

    Rows of `new` whose transaction_id already exists in `history` replace the stored copy.
    Returns one row per `new` transaction, in the order given.
    """
    customers = set(new["customer_id"])
    context = history[history["customer_id"].isin(customers) & ~history["transaction_id"].isin(set(new["transaction_id"]))]
    cols = [c for c in new.columns if c in context.columns] if len(context) else list(new.columns)
    combined = pd.concat([context[cols], new], ignore_index=True)
    feats = build_features(combined)
    feats = feats[feats["transaction_id"].isin(set(new["transaction_id"]))]
    return feats.set_index("transaction_id").loc[new["transaction_id"]].reset_index()
