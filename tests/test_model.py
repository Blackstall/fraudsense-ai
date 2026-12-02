import json

import numpy as np

from fraudsense.config import MODEL_DIR
from fraudsense.features import FEATURES, build_features
from fraudsense.model import FraudModel


def test_model_scores_and_explanations(raw):
    model = FraudModel.load()
    feats = build_features(raw[raw["timestamp"] >= "2026-06-20"])
    p = model.predict_proba(feats)
    assert p.shape == (len(feats),) and (p >= 0).all() and (p <= 1).all()

    # TreeSHAP contributions plus the bias term reconstruct the model's log-odds output exactly.
    full = model.booster.predict(model._dmatrix(feats.head(50)), pred_contribs=True)
    logit = np.log(p[:50] / (1 - p[:50]))
    assert np.allclose(full.sum(axis=1), logit, atol=1e-3)

    scored = model.score_frame(feats.head(5))
    assert set(scored["risk_level"]) <= {"Low", "Medium", "High"}
    assert all(len(r) == 6 and {"factor", "detail", "contribution", "effect"} <= set(r[0]) for r in scored["reasons"])


def test_levels_follow_thresholds():
    model = FraudModel.load()
    t = model.thresholds
    assert 0 < t["medium"] < t["high"] < 1
    assert model.level(t["medium"] - 1e-6) == "Low"
    assert model.level(t["medium"]) == "Medium"
    assert model.level(t["high"]) == "High"


def test_committed_metrics_quality_gate():
    """Fails if a retrained model is committed with clearly worse held-out performance."""
    m = json.loads((MODEL_DIR / "metrics.json").read_text())
    meta = json.loads((MODEL_DIR / "model_meta.json").read_text())
    assert meta["features"] == FEATURES
    assert m["test"]["pr_auc"] >= 0.90
    assert m["test"]["at_high"]["precision"] >= 0.85
    assert m["test"]["at_medium"]["recall"] >= 0.90
    assert m["selection_metric"] == "validation PR-AUC"
