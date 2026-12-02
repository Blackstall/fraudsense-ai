"""Serving wrapper: probability, risk level and per-transaction explanations.

Explanations are XGBoost's exact TreeSHAP contributions (`pred_contribs=True`): for each
transaction they split the model's log-odds output into one additive term per feature, so the
listed factors sum (with the base value) to the score that was actually produced.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import MODEL_DIR
from .features import FEATURES

# Features shown to reviewers as one factor.
GROUPS = {
    "channel": [f for f in FEATURES if f.startswith("channel_") and f != "channel_share_prior"],
    "time_of_day": ["hour", "is_night"],
}
_GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}

LABELS = {
    "log_amount": "Payment amount",
    "amount_vs_median_90d": "Amount vs customer's usual",
    "amount_zscore_90d": "Amount unusualness",
    "is_round_amount": "Round amount",
    "time_of_day": "Time of day",
    "is_weekend": "Weekend",
    "channel": "Channel",
    "channel_share_prior": "Channel familiarity",
    "log_customer_account_age": "Customer account age",
    "log_beneficiary_account_age": "Beneficiary account age",
    "is_new_beneficiary": "New beneficiary",
    "new_beneficiaries_24h": "New beneficiaries (24h)",
    "txn_count_1h": "Payments in last hour",
    "txn_count_24h": "Payments in last 24h",
    "txn_count_7d": "Payments in last 7 days",
    "log_hours_since_last_txn": "Time since previous payment",
    "txn_count_90d": "Payments in last 90 days",
}


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def describe(factor: str, row: pd.Series) -> str:
    """Plain-language statement of the transaction's value for one factor."""
    v = row.get(factor)
    if factor == "log_amount":
        return f"Amount RM {row['amount_myr']:,.2f}"
    if factor == "amount_vs_median_90d":
        return "Too little payment history to compare the amount" if _nan(v) else f"Amount is {v:.1f}x the customer's 90-day median payment"
    if factor == "amount_zscore_90d":
        return "Too little payment history to judge the amount" if _nan(v) else f"Amount is {v:+.1f} standard deviations from the customer's usual (log scale)"
    if factor == "is_round_amount":
        return "Round amount (multiple of RM 1,000)" if v else "Not a round amount"
    if factor == "time_of_day":
        h = int(row["hour"])
        return f"Made at {h:02d}:xx" + (" (night, 22:00-06:00)" if row["is_night"] else "")
    if factor == "is_weekend":
        return "Made on a weekend" if v else "Made on a weekday"
    if factor == "channel":
        return f"Channel: {str(row['channel']).replace('_', ' ')}"
    if factor == "channel_share_prior":
        return "No earlier payments to compare channel" if _nan(v) else f"Customer used this channel for {v:.0%} of earlier payments"
    if factor == "log_customer_account_age":
        return f"Customer account is {int(row['customer_account_age_days'])} days old"
    if factor == "log_beneficiary_account_age":
        return f"Beneficiary account is {int(row['beneficiary_account_age_days'])} days old"
    if factor == "is_new_beneficiary":
        return "First payment from this customer to this beneficiary" if v else "Beneficiary has been paid before"
    if factor == "new_beneficiaries_24h":
        return f"{int(v)} new beneficiaries paid in the previous 24 hours"
    if factor in ("txn_count_1h", "txn_count_24h", "txn_count_7d", "txn_count_90d"):
        window = {"txn_count_1h": "hour", "txn_count_24h": "24 hours", "txn_count_7d": "7 days", "txn_count_90d": "90 days"}[factor]
        return f"{int(v)} earlier payments in the previous {window}"
    if factor == "log_hours_since_last_txn":
        return "No earlier payment" if _nan(v) else f"{math.expm1(v):.1f} hours since the previous payment"
    return f"{factor} = {v}"


class FraudModel:
    def __init__(self, booster: xgb.Booster, thresholds: dict, version: str):
        self.booster = booster
        self.thresholds = {"medium": float(thresholds["medium"]), "high": float(thresholds["high"])}
        self.version = version

    @classmethod
    def from_booster(cls, booster: xgb.Booster, thresholds: dict, version: str) -> FraudModel:
        booster.feature_names = list(FEATURES)
        return cls(booster, thresholds, version)

    @classmethod
    def load(cls, directory: Path = MODEL_DIR) -> FraudModel:
        booster = xgb.Booster()
        booster.load_model(str(directory / "model.json"))
        meta = json.loads((directory / "model_meta.json").read_text())
        if meta["features"] != FEATURES:
            raise RuntimeError("model features do not match fraudsense.features.FEATURES; retrain the model")
        return cls.from_booster(booster, meta["thresholds"], meta["version"])

    def save(self, directory: Path) -> None:
        self.booster.save_model(str(directory / "model.json"))

    def _dmatrix(self, X: pd.DataFrame) -> xgb.DMatrix:
        return xgb.DMatrix(X[FEATURES].astype(float), feature_names=list(FEATURES), missing=np.nan)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self._dmatrix(X))

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature log-odds contributions (n_rows x n_features), bias column dropped."""
        return self.booster.predict(self._dmatrix(X), pred_contribs=True)[:, :-1]

    def level(self, p: float) -> str:
        if p >= self.thresholds["high"]:
            return "High"
        if p >= self.thresholds["medium"]:
            return "Medium"
        return "Low"

    def explain(self, feats: pd.DataFrame, top: int = 6) -> list[list[dict]]:
        full = self.booster.predict(self._dmatrix(feats), pred_contribs=True)
        out = []
        for i in range(len(feats)):
            row = feats.iloc[i]
            grouped: dict[str, float] = {}
            for j, f in enumerate(FEATURES):
                key = _GROUP_OF.get(f, f)
                grouped[key] = grouped.get(key, 0.0) + float(full[i, j])
            ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
            out.append([
                {
                    "factor": LABELS.get(k, k),
                    "detail": describe(k, row),
                    "contribution": round(c, 4),
                    "effect": "raises risk" if c > 0 else "lowers risk",
                }
                for k, c in ranked
            ])
        return out

    def score_frame(self, feats: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
        """Return transaction_id, risk_score (0-100), probability, risk_level and reasons."""
        p = self.predict_proba(feats).astype(float)
        res = pd.DataFrame({
            "transaction_id": feats["transaction_id"].to_numpy(),
            "probability": p.round(6),
            "risk_score": (p * 100).round(1),
            "risk_level": [self.level(float(x)) for x in p],
        })
        if explain:
            res["reasons"] = self.explain(feats)
        return res
