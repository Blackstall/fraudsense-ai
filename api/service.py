"""Scoring service: owns the model, the transaction history used for features, and the store."""

from __future__ import annotations

import io
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from fraudsense.config import CHANNELS, DATASET_PATH, MODEL_DIR, STATE_DIR, VALID_END
from fraudsense.data_gen import load_or_generate
from fraudsense.features import FEATURES, RAW_REQUIRED, build_features, features_for
from fraudsense.model import FraudModel
from fraudsense.monitoring import psi

from .store import Store

MAX_BATCH_ROWS = 5_000
SEED_SAMPLE = 1_500  # random test-month transactions: monitoring baseline and initial review queue
LABEL_COLUMNS = ("is_fraud", "fraud_scenario")


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    return v


class InputError(ValueError):
    """Raised for user input that cannot be scored; mapped to HTTP 422."""


class FraudService:
    def __init__(self, state_dir=STATE_DIR, model_dir=MODEL_DIR, dataset_path=DATASET_PATH):
        self.model = FraudModel.load(model_dir)
        self.meta = json.loads((model_dir / "model_meta.json").read_text())
        self.metrics = json.loads((model_dir / "metrics.json").read_text())
        exp = model_dir / "experiments.json"
        self.experiments = json.loads(exp.read_text()) if exp.exists() else []
        self.reference = json.loads((model_dir / "reference_stats.json").read_text())
        self.history = load_or_generate(dataset_path)
        self.history["timestamp"] = pd.to_datetime(self.history["timestamp"])
        ordered = self.history.sort_values("timestamp")
        self._last = {"customer_id": ordered.groupby("customer_id").last(),
                      "beneficiary_id": ordered.groupby("beneficiary_id").last()}
        self.labels = self.history.set_index("transaction_id")[list(LABEL_COLUMNS)]
        self.store = Store(state_dir / "fraudsense.db")
        self._test = self._score_test_month()
        if not self.store.alerts(limit=1):
            self.seed()

    # -- startup ------------------------------------------------------------------------------
    def _score_test_month(self) -> pd.DataFrame:
        feats = build_features(self.history)
        test = feats[feats["timestamp"] >= VALID_END].copy()
        scored = self.model.score_frame(test, explain=False)
        return test.merge(scored, on="transaction_id")

    def seed(self) -> int:
        recent = self._test.sample(min(SEED_SAMPLE, len(self._test)), random_state=11)
        rows = self._rows(recent, self.model.score_frame(recent))
        created = self.store.save_scores(rows, source="seed", model_version=self.model.version)
        self.store.audit("system", "queue.seeded", None, {"transactions": len(rows), "alerts": created})
        return created

    def reset(self) -> int:
        self.store.reset()
        self.store.audit("demo-user", "demo.reset")
        return self.seed()

    # -- scoring ------------------------------------------------------------------------------
    def _rows(self, feats: pd.DataFrame, scored: pd.DataFrame) -> list[dict]:
        merged = feats.drop(columns=[c for c in ("probability", "risk_score", "risk_level") if c in feats]).merge(
            scored, on="transaction_id"
        )
        out = []
        for _, r in merged.iterrows():
            out.append({
                "transaction_id": r["transaction_id"],
                "customer_id": r["customer_id"],
                "timestamp": _clean(r["timestamp"]),
                "amount_myr": float(r["amount_myr"]),
                "channel": r["channel"],
                "beneficiary_id": r["beneficiary_id"],
                "probability": float(r["probability"]),
                "risk_score": float(r["risk_score"]),
                "risk_level": r["risk_level"],
                "reasons": r.get("reasons", []),
                "features": {f: _clean(r[f]) for f in FEATURES},
            })
        return out

    def _complete(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill account ages from history when the caller omitted them; validate the rest."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df["timestamp"].isna().any():
            raise InputError("timestamp must be a valid date-time, e.g. 2026-07-01 10:30:00")
        if ((df["amount_myr"] <= 0) | (df["amount_myr"] > 50_000_000)).any():
            raise InputError("amount_myr must be between 0 and 50,000,000")
        bad = set(df["channel"]) - set(CHANNELS)
        if bad:
            raise InputError(f"unknown channel(s): {', '.join(sorted(map(str, bad)))}; expected one of {', '.join(CHANNELS)}")
        if "transaction_id" not in df or df["transaction_id"].isna().any():
            raise InputError("transaction_id is required")
        for col, key in (("customer_account_age_days", "customer_id"), ("beneficiary_account_age_days", "beneficiary_id")):
            last = self._last[key]
            if col not in df:
                df[col] = np.nan
            need = df[col].isna()
            for i in df.index[need]:
                k = df.at[i, key]
                if k not in last.index:
                    raise InputError(f"{col} is required for {key} {k}, which has no history")
                elapsed = (df.at[i, "timestamp"] - last.at[k, "timestamp"]).days
                df.at[i, col] = max(0, int(last.at[k, col]) + elapsed)
        if "beneficiary_bank" not in df:
            df["beneficiary_bank"] = "unknown"
        return df

    def score(self, records: pd.DataFrame, source: str, actor: str = "demo-user", persist: bool = True) -> dict:
        df = self._complete(records)
        feats = features_for(df, self.history)
        scored = self.model.score_frame(feats)
        rows = self._rows(feats, scored)
        if not persist:  # read-only lookups never create alerts or audit entries
            return {"results": rows, "summary": {"rows": len(rows)}, "model_version": self.model.version}
        alerts = self.store.save_scores(rows, source=source, model_version=self.model.version)
        levels = pd.Series([r["risk_level"] for r in rows]).value_counts().to_dict()
        self.store.audit(actor, f"score.{source}", rows[0]["transaction_id"] if len(rows) == 1 else None,
                         {"rows": len(rows), "levels": levels, "alerts_opened": alerts, "model_version": self.model.version})
        return {"results": rows, "summary": {"rows": len(rows), "by_level": levels, "alerts_opened": alerts},
                "model_version": self.model.version}

    def parse_csv(self, content: bytes) -> pd.DataFrame:
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:  # noqa: BLE001 - any parse failure is a user input problem
            raise InputError(f"could not read CSV: {exc}") from exc
        required = [c for c in RAW_REQUIRED if c not in ("customer_account_age_days", "beneficiary_account_age_days")]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise InputError(f"CSV is missing columns: {', '.join(missing)}")
        if len(df) == 0 or len(df) > MAX_BATCH_ROWS:
            raise InputError(f"CSV must contain between 1 and {MAX_BATCH_ROWS} rows")
        if df["transaction_id"].duplicated().any():
            raise InputError("transaction_id values must be unique")
        keep = [c for c in df.columns if c not in LABEL_COLUMNS]  # never let labels reach the model
        return df[keep]

    # -- read models --------------------------------------------------------------------------
    def transaction(self, transaction_id: str) -> dict | None:
        stored = self.store.scored(transaction_id)
        if stored is None:
            match = self.history[self.history["transaction_id"] == transaction_id]
            if match.empty:
                return None
            scored = self.score(match.drop(columns=list(LABEL_COLUMNS)), source="lookup", persist=False)
            return scored["results"][0] | self._label(transaction_id)
        return stored | self._label(transaction_id)

    def _label(self, transaction_id: str) -> dict:
        if transaction_id in self.labels.index:
            row = self.labels.loc[transaction_id]
            return {"synthetic_label": {"is_fraud": int(row["is_fraud"]), "scenario": row["fraud_scenario"]}}
        return {}

    def samples(self, level: str | None, limit: int) -> list[dict]:
        t = self._test
        if level in ("Low", "Medium", "High"):
            t = t[t["risk_level"] == level]
        t = t.sort_values("risk_score", ascending=False).head(limit) if level != "Low" else t.sample(min(limit, len(t)), random_state=7)
        cols = ["transaction_id", "timestamp", "customer_id", "amount_myr", "channel", "beneficiary_id",
                "risk_score", "risk_level", "is_fraud", "fraud_scenario"]
        return [{k: _clean(v) for k, v in r.items()} for r in t[cols].to_dict(orient="records")]

    def overview(self) -> dict:
        t = self._test
        daily = t.assign(day=t["timestamp"].dt.strftime("%Y-%m-%d")).groupby("day").agg(
            transactions=("transaction_id", "size"), value_myr=("amount_myr", "sum"),
            alerts=("risk_level", lambda s: int((s != "Low").sum())), high=("risk_level", lambda s: int((s == "High").sum())),
            synthetic_frauds=("is_fraud", "sum"),
        ).reset_index()
        by_channel = t.groupby("channel").agg(transactions=("transaction_id", "size"),
                                              alerts=("risk_level", lambda s: int((s != "Low").sum()))).reset_index()
        by_level = t["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).to_dict()
        top = (t[t["risk_level"] != "Low"].groupby("customer_id").agg(alerts=("transaction_id", "size"),
               max_score=("risk_score", "max"), value_myr=("amount_myr", "sum"))
               .sort_values(["alerts", "max_score"], ascending=False).head(10).reset_index())
        return {
            "period": {"from": str(t["timestamp"].min()), "to": str(t["timestamp"].max())},
            "transactions": int(len(t)),
            "value_myr": float(t["amount_myr"].sum()),
            "customers": int(t["customer_id"].nunique()),
            "by_level": {k: int(v) for k, v in by_level.items()},
            "synthetic_frauds": int(t["is_fraud"].sum()),
            "daily": daily.round(2).to_dict(orient="records"),
            "by_channel": by_channel.to_dict(orient="records"),
            "top_customers": top.round(2).to_dict(orient="records"),
        }

    def drift(self, limit: int = 1000) -> dict:
        recent = pd.DataFrame(self.store.recent_features(limit))
        if len(recent) < 30:
            return {"rows": int(len(recent)), "features": [], "note": "need at least 30 scored transactions"}
        out = []
        for col, ref in self.reference.items():
            if col not in recent:
                continue
            x = recent[col].astype(float).dropna().to_numpy()
            counts = np.histogram(x, np.asarray(ref["edges"]))[0]
            value = psi(ref["proportions"], counts / max(1, counts.sum()))
            out.append({"feature": "risk score" if col == "_score" else col, "psi": round(value, 4),
                        "status": "significant" if value >= 0.25 else "moderate" if value >= 0.1 else "stable"})
        out.sort(key=lambda r: r["psi"], reverse=True)
        return {"rows": int(len(recent)), "features": out,
                "note": "PSI vs training month distribution: <0.1 stable, 0.1-0.25 moderate, >=0.25 significant"}
