"""Train, compare and register FraudSense models.

    python -m training.train            # generate data if needed, train, track in MLflow, write models/
    python -m training.train --no-mlflow

Split is by time (no shuffling): train Jan-Apr 2026, validate May, test June. Model selection
and risk thresholds use the validation month only; the test month is touched once, at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudsense import __version__
from fraudsense.config import DATA_END, DATASET_PATH, MODEL_DIR, MODEL_START, ROOT, SEED, TRAIN_END, VALID_END
from fraudsense.data_gen import load_or_generate
from fraudsense.features import FEATURES, build_features
from fraudsense.model import FraudModel
from training import evaluate as ev


def xgb_model(**params) -> xgb.XGBClassifier:
    base = dict(
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist", learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=2, random_state=SEED, n_jobs=4,
    )
    return xgb.XGBClassifier(**(base | params))


def candidates(pos_weight: float) -> dict:
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)  # noqa: E731
    return {
        "logistic_regression": (
            {"C": 0.5, "class_weight": "balanced"},
            lambda: make_pipeline(impute(), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)),
        ),
        "random_forest": (
            {"n_estimators": 300, "min_samples_leaf": 3, "class_weight": "balanced_subsample"},
            lambda: make_pipeline(impute(), RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        ),
        "xgboost_shallow": ({"max_depth": 3, "n_estimators": 300}, lambda: xgb_model(max_depth=3, n_estimators=300)),
        "xgboost_medium": ({"max_depth": 5, "n_estimators": 400}, lambda: xgb_model(max_depth=5, n_estimators=400)),
        "xgboost_deep": ({"max_depth": 7, "n_estimators": 600, "learning_rate": 0.03},
                         lambda: xgb_model(max_depth=7, n_estimators=600, learning_rate=0.03)),
        "xgboost_weighted": ({"max_depth": 5, "n_estimators": 400, "scale_pos_weight": round(pos_weight, 2)},
                             lambda: xgb_model(max_depth=5, n_estimators=400, scale_pos_weight=pos_weight)),
    }


def dataset_hash(raw: pd.DataFrame) -> str:
    return hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest()[:16]


def main(use_mlflow: bool = True) -> dict:
    raw = load_or_generate(DATASET_PATH)
    feats = build_features(raw)
    ts = feats["timestamp"]
    split = {
        "train": feats[(ts >= MODEL_START) & (ts < TRAIN_END)],
        "valid": feats[(ts >= TRAIN_END) & (ts < VALID_END)],
        "test": feats[(ts >= VALID_END) & (ts < DATA_END)],
    }
    X = {k: v[FEATURES] for k, v in split.items()}
    y = {k: v["is_fraud"].to_numpy() for k, v in split.items()}
    pos_weight = float(np.sqrt((y["train"] == 0).sum() / max(1, (y["train"] == 1).sum())))
    print({k: (len(v), int(y[k].sum())) for k, v in split.items()})

    mlflow = None
    if use_mlflow:
        import mlflow  # training-only dependency

        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("fraudsense-ai")

    results, fitted = {}, {}
    for name, (params, factory) in candidates(pos_weight).items():
        t0 = time.perf_counter()
        model = factory().fit(X["train"], y["train"])
        train_s = time.perf_counter() - t0
        p_val = model.predict_proba(X["valid"])[:, 1]
        val = ev.ranking_metrics(y["valid"], p_val)
        results[name] = {"params": params, "valid": val, "train_seconds": round(train_s, 2)}
        fitted[name] = model
        print(f"{name:22s} val PR-AUC {val['pr_auc']:.4f}  ROC-AUC {val['roc_auc']:.4f}  Brier {val['brier']:.5f}  ({train_s:.1f}s)")
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **params, "features": len(FEATURES), "split": "time"})
                mlflow.log_metrics({f"val_{k}": v for k, v in val.items()} | {"train_seconds": train_s})

    best = max(results, key=lambda n: results[n]["valid"]["pr_auc"])
    if not best.startswith("xgboost"):
        print(f"best by PR-AUC is {best}; serving model must be XGBoost, using best XGBoost instead")
        best = max((n for n in results if n.startswith("xgboost")), key=lambda n: results[n]["valid"]["pr_auc"])
    model = fitted[best]
    p_val = model.predict_proba(X["valid"])[:, 1]
    thresholds = ev.choose_thresholds(y["valid"], p_val)

    # Test month: evaluated once, for every candidate (comparison) and in depth for the selected model.
    for name, m in fitted.items():
        p = m.predict_proba(X["test"])[:, 1]
        results[name]["test"] = ev.ranking_metrics(y["test"], p)
    p_test = model.predict_proba(X["test"])[:, 1]
    test = split["test"].assign(score=p_test)
    medium, high = thresholds["medium"], thresholds["high"]
    by_scenario = (
        test[test["is_fraud"] == 1]
        .groupby("fraud_scenario")
        .apply(lambda g: pd.Series({"frauds": len(g), "caught_medium_or_high": int((g["score"] >= medium).sum()),
                                    "caught_high": int((g["score"] >= high).sum())}), include_groups=False)
        .reset_index()
    )
    by_scenario["recall_medium_or_high"] = (by_scenario["caught_medium_or_high"] / by_scenario["frauds"]).round(3)

    serving = FraudModel.from_booster(model.get_booster(), thresholds=thresholds, version="")
    contribs = serving.contributions(X["test"])
    importance = (
        pd.DataFrame({"feature": FEATURES, "mean_abs_contribution": np.abs(contribs).mean(axis=0)})
        .sort_values("mean_abs_contribution", ascending=False)
        .round(5)
    )

    data_hash = dataset_hash(raw)
    version = f"{__version__}+{best}.{data_hash[:8]}"
    metrics = {
        "selected_model": best,
        "selection_metric": "validation PR-AUC",
        "split": {k: {"rows": int(len(v)), "frauds": int(y[k].sum()),
                      "from": str(v["timestamp"].min()), "to": str(v["timestamp"].max())} for k, v in split.items()},
        "thresholds": thresholds,
        "threshold_policy": {
            "high": f"highest-recall threshold with validation precision >= {ev.HIGH_PRECISION_TARGET}",
            "medium": f"highest threshold with validation recall >= {ev.MEDIUM_RECALL_TARGET}",
        },
        "candidates": results,
        "test": {
            **ev.ranking_metrics(y["test"], p_test),
            "at_medium": ev.at_threshold(y["test"], p_test, medium),
            "at_high": ev.at_threshold(y["test"], p_test, high),
            "at_0.5": ev.at_threshold(y["test"], p_test, 0.5),
            "by_scenario": by_scenario.to_dict(orient="records"),
            "curves": ev.curves(y["test"], p_test),
            "threshold_sweep": ev.threshold_sweep(y["test"], p_test),
            "score_histogram": ev.score_histogram(y["test"], p_test),
        },
        "feature_importance": importance.to_dict(orient="records"),
    }
    meta = {
        "version": version,
        "model": best,
        "params": results[best]["params"],
        "features": FEATURES,
        "thresholds": thresholds,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_sha256_16": data_hash,
        "dataset_rows": int(len(raw)),
        "seed": SEED,
        "library_versions": {"xgboost": xgb.__version__, "scikit-learn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__, "python": platform.python_version()},
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    serving = FraudModel.from_booster(model.get_booster(), thresholds=thresholds, version=version)
    serving.save(MODEL_DIR)
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    reference = ev.reference_distribution(split["train"], FEATURES)
    train_scores = model.predict_proba(X["train"])[:, 1]
    reference["_score"] = ev.reference_distribution(pd.DataFrame({"_score": train_scores}), ["_score"])["_score"]
    (MODEL_DIR / "reference_stats.json").write_text(json.dumps(reference))

    if mlflow:
        with mlflow.start_run(run_name=f"selected:{best}"):
            mlflow.set_tags({"selected": "true", "model_version": version})
            mlflow.log_params({"model": best, **results[best]["params"], **{f"threshold_{k}": v for k, v in thresholds.items()}})
            mlflow.log_metrics({f"test_{k}": v for k, v in ev.ranking_metrics(y["test"], p_test).items()}
                               | {"test_recall_medium": metrics["test"]["at_medium"]["recall"],
                                  "test_precision_high": metrics["test"]["at_high"]["precision"]})
            for f in ("model.json", "model_meta.json", "metrics.json"):
                mlflow.log_artifact(str(MODEL_DIR / f))
        runs = mlflow.search_runs(experiment_names=["fraudsense-ai"], order_by=["attributes.start_time DESC"])
        keep = [c for c in runs.columns if c.startswith(("params.", "metrics.", "tags.mlflow.runName", "tags.selected"))]
        runs = runs[["run_id", "start_time", *keep]].copy()
        runs["start_time"] = runs["start_time"].astype(str)
        (MODEL_DIR / "experiments.json").write_text(runs.to_json(orient="records", indent=1))

    t = metrics["test"]
    print(f"\nselected {best}  version {version}\nthresholds {thresholds}")
    print(f"test PR-AUC {t['pr_auc']:.4f} ROC-AUC {t['roc_auc']:.4f}")
    for k in ("at_medium", "at_high"):
        m = t[k]
        print(f"{k}: precision {m['precision']:.3f} recall {m['recall']:.3f} alerts {m['alerts']} cm {m['confusion_matrix']}")
    print(by_scenario.to_string(index=False))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mlflow", action="store_true")
    main(use_mlflow=not parser.parse_args().no_mlflow)
