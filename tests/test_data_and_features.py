import numpy as np
import pandas as pd

from fraudsense.config import MODEL_START
from fraudsense.data_gen import COLUMNS, generate
from fraudsense.features import FEATURES, build_features, features_for


def test_generator_is_deterministic():
    a = generate(seed=7, n_customers=20)
    b = generate(seed=7, n_customers=20)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == COLUMNS


def test_dataset_shape_and_labels(raw):
    assert raw["transaction_id"].is_unique
    window = raw[raw["timestamp"] >= MODEL_START]
    assert 0.005 < window["is_fraud"].mean() < 0.03
    assert raw.loc[raw["timestamp"] < MODEL_START, "is_fraud"].sum() == 0, "fraud is only injected in the modelling period"
    assert set(raw.loc[raw["is_fraud"] == 1, "fraud_scenario"]) == {
        "payment_diversion", "account_takeover", "new_account_layering", "low_and_slow"}
    assert (raw["amount_myr"] > 0).all()
    assert (raw["beneficiary_account_age_days"] >= 0).all()


def _tx(i, ts, ben="BEN-1", amount=1000.0, customer="C1"):
    return {"transaction_id": f"T{i}", "timestamp": ts, "customer_id": customer, "amount_myr": amount,
            "channel": "online_banking", "beneficiary_id": ben, "customer_account_age_days": 900,
            "beneficiary_account_age_days": 900}


def test_features_are_point_in_time():
    rows = [_tx(i, f"2026-01-{i + 1:02d} 10:00:00") for i in range(10)]
    before = build_features(pd.DataFrame(rows)).set_index("transaction_id")
    future = rows + [_tx(99, "2026-02-01 10:00:00", ben="BEN-X", amount=1e6)]
    after = build_features(pd.DataFrame(future)).set_index("transaction_id")
    pd.testing.assert_frame_equal(before[FEATURES], after.loc[before.index, FEATURES])


def test_behavioural_features():
    rows = [_tx(i, f"2026-01-{i + 1:02d} 10:00:00", amount=1000.0) for i in range(8)]
    rows.append(_tx(8, "2026-01-09 10:30:00", ben="BEN-NEW", amount=6000.0))
    rows.append(_tx(9, "2026-01-09 10:40:00", ben="BEN-NEW2", amount=500.0))
    f = build_features(pd.DataFrame(rows)).set_index("transaction_id")
    assert f.loc["T0", "is_new_beneficiary"] == 1 and f.loc["T1", "is_new_beneficiary"] == 0
    assert np.isnan(f.loc["T2", "amount_vs_median_90d"]), "too little history -> missing, not a guess"
    assert f.loc["T8", "amount_vs_median_90d"] == 6.0
    assert f.loc["T9", "txn_count_1h"] == 1 and f.loc["T9", "new_beneficiaries_24h"] == 1
    assert f.loc["T9", "is_round_amount"] == 0 and f.loc["T8", "is_round_amount"] == 1


def test_serving_features_match_training_features(raw):
    """features_for (API path) must equal build_features (training path) for the same transaction."""
    full = build_features(raw).set_index("transaction_id")
    sample = raw[raw["timestamp"] >= "2026-06-01"].sample(25, random_state=1)
    served = features_for(sample, raw).set_index("transaction_id")
    pd.testing.assert_frame_equal(full.loc[served.index, FEATURES], served[FEATURES], check_exact=False, rtol=1e-9)
