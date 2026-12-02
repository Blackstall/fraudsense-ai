import io
import sqlite3

import pandas as pd
import pytest

NEW_PAYMENT = {
    "timestamp": "2026-07-01T02:15:00",
    "customer_id": "CUST-00042",
    "amount_myr": 185000,
    "channel": "mobile_app",
    "beneficiary_id": "BEN-NEW-TEST",
    "beneficiary_account_age_days": 9,
}


def test_health_and_model_card(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["history_rows"] > 50_000
    card = client.get("/api/model").json()
    assert card["thresholds"]["medium"] < card["thresholds"]["high"]
    r = client.get("/api/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "X-Request-ID" in r.headers


def test_score_single_payment(client):
    r = client.post("/api/score", json=NEW_PAYMENT)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_level"] == "High"
    assert body["reasons"][0]["effect"] == "raises risk"
    assert body["features"]["is_new_beneficiary"] == 1.0
    assert body["transaction_id"].startswith("TXN-API-")
    alerts = client.get("/api/reviews", params={"status": "all", "limit": 500}).json()
    assert any(a["transaction_id"] == body["transaction_id"] for a in alerts), "High score opens an alert"


@pytest.mark.parametrize("patch, fragment", [
    ({"customer_id": "CUST-99999", "beneficiary_id": "BEN-000001"}, "customer_account_age_days is required"),
    ({"beneficiary_account_age_days": None}, "beneficiary_account_age_days is required"),
    ({"channel": "carrier_pigeon"}, ""),
    ({"amount_myr": -5}, ""),
])
def test_score_rejects_bad_input(client, patch, fragment):
    r = client.post("/api/score", json=NEW_PAYMENT | patch)
    assert r.status_code == 422
    assert fragment in str(r.json()["detail"])


def test_batch_scoring_ignores_labels(client, raw):
    sample = raw[raw["timestamp"] >= "2026-06-01"].sample(40, random_state=3)
    with_labels = sample.to_csv(index=False).encode()
    without = sample.drop(columns=["is_fraud", "fraud_scenario"]).to_csv(index=False).encode()
    a = client.post("/api/score/batch", files={"file": ("a.csv", with_labels, "text/csv")}).json()
    b = client.post("/api/score/batch", files={"file": ("b.csv", without, "text/csv")}).json()
    assert a["summary"]["rows"] == 40
    sa = {r["transaction_id"]: r["risk_score"] for r in a["results"]}
    sb = {r["transaction_id"]: r["risk_score"] for r in b["results"]}
    assert sa == sb


def test_batch_validation(client):
    bad = client.post("/api/score/batch", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert bad.status_code == 422 and "missing columns" in bad.json()["detail"]
    df = pd.DataFrame([NEW_PAYMENT | {"transaction_id": "DUP"}, NEW_PAYMENT | {"transaction_id": "DUP"}])
    dup = client.post("/api/score/batch", files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert dup.status_code == 422 and "unique" in dup.json()["detail"]


def test_review_workflow_and_audit(client):
    alert = client.get("/api/reviews", params={"status": "open"}).json()[0]
    bad = client.post(f"/api/reviews/{alert['alert_id']}/decision", json={"decision": "approve", "reviewer": "x", "note": "n"})
    assert bad.status_code == 422
    r = client.post(f"/api/reviews/{alert['alert_id']}/decision",
                    json={"decision": "false_positive", "reviewer": "analyst.test", "note": "Known supplier, verified"})
    assert r.status_code == 200 and r.json()["status"] == "false_positive"
    audit = client.get("/api/audit").json()
    assert audit[0]["action"] == "review.false_positive" and audit[0]["actor"] == "analyst.test"
    mon = client.get("/api/monitoring").json()
    assert mon["reviewed"] >= 1 and mon["review_precision"] is not None
    assert client.post("/api/reviews/999999/decision",
                       json={"decision": "escalated", "reviewer": "ab", "note": "abc"}).status_code == 404


def test_audit_log_is_append_only(client):
    from api import main

    db = main.service.store.path
    con = sqlite3.connect(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("DELETE FROM audit_log")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("UPDATE audit_log SET actor='x'")
    con.close()


def test_drift_and_prometheus_metrics(client):
    drift = client.get("/api/monitoring").json()["drift"]
    assert drift["rows"] >= 30 and drift["features"]
    text = client.get("/metrics").text
    for name in ("fraudsense_requests_total", "fraudsense_scored_transactions_total", "fraudsense_open_alerts",
                 "fraudsense_model_info", "fraudsense_request_latency_seconds_bucket"):
        assert name in text


def test_transaction_lookup_and_samples(client):
    s = client.get("/api/transactions", params={"level": "High", "limit": 3}).json()
    assert len(s) == 3 and all(x["risk_level"] == "High" for x in s)
    t = client.get(f"/api/transactions/{s[0]['transaction_id']}").json()
    assert "synthetic_label" in t and t["reasons"]
    assert client.get("/api/transactions/NOPE").status_code == 404


def test_reset(client):
    r = client.post("/api/reset").json()
    assert r["status"] == "reset" and r["alerts_seeded"] > 0
    assert client.get("/api/audit").json()[-1]["action"] in ("queue.seeded", "demo.reset")


def test_csv_reader_rejects_garbage(client):
    r = client.post("/api/score/batch", files={"file": ("g.csv", io.BytesIO(b"\x00\x01\x02"), "text/csv")})
    assert r.status_code == 422


def test_lookup_does_not_create_alerts(client, raw):
    tx = raw[(raw["timestamp"] >= "2026-06-01") & (raw["is_fraud"] == 1)].iloc[-1]["transaction_id"]
    before = len(client.get("/api/reviews", params={"status": "all", "limit": 500}).json())
    client.get(f"/api/transactions/{tx}")
    after = len(client.get("/api/reviews", params={"status": "all", "limit": 500}).json())
    assert before == after
