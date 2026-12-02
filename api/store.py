"""SQLite persistence: scored transactions, the human review queue and an append-only audit log."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS scored_transactions (
    transaction_id TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL,
    timestamp      TEXT NOT NULL,
    amount_myr     REAL NOT NULL,
    channel        TEXT NOT NULL,
    beneficiary_id TEXT NOT NULL,
    risk_score     REAL NOT NULL,
    probability    REAL NOT NULL,
    risk_level     TEXT NOT NULL,
    reasons        TEXT NOT NULL,
    features       TEXT NOT NULL,
    source         TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    scored_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL UNIQUE REFERENCES scored_transactions(transaction_id),
    status         TEXT NOT NULL DEFAULT 'open'
                   CHECK (status IN ('open','escalated','confirmed_fraud','false_positive')),
    reviewer       TEXT,
    note           TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    at         TEXT NOT NULL,
    actor      TEXT NOT NULL,
    action     TEXT NOT NULL,
    subject    TEXT,
    detail     TEXT
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE INDEX IF NOT EXISTS idx_scored_at ON scored_transactions(scored_at);
CREATE INDEX IF NOT EXISTS idx_alert_status ON alerts(status);
"""

DECISIONS = ("escalated", "confirmed_fraud", "false_positive")


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    # -- writes -------------------------------------------------------------------------------
    def audit(self, actor: str, action: str, subject: str | None = None, detail: dict | None = None) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO audit_log(at, actor, action, subject, detail) VALUES (?,?,?,?,?)",
                (now(), actor, action, subject, json.dumps(detail or {}, default=str)),
            )

    def save_scores(self, rows: list[dict], source: str, model_version: str) -> int:
        """Upsert scored transactions; open an alert for every Medium/High one. Returns new alerts."""
        ts = now()
        new_alerts = 0
        with self._lock, self.conn:
            for r in rows:
                self.conn.execute(
                    """INSERT OR REPLACE INTO scored_transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (r["transaction_id"], r["customer_id"], str(r["timestamp"]), float(r["amount_myr"]), r["channel"],
                     r["beneficiary_id"], float(r["risk_score"]), float(r["probability"]), r["risk_level"],
                     json.dumps(r.get("reasons", [])), json.dumps(r.get("features", {})), source, model_version, ts),
                )
                if r["risk_level"] in ("Medium", "High"):
                    cur = self.conn.execute(
                        "INSERT OR IGNORE INTO alerts(transaction_id, created_at, updated_at) VALUES (?,?,?)",
                        (r["transaction_id"], ts, ts),
                    )
                    new_alerts += cur.rowcount
        return new_alerts

    def decide(self, alert_id: int, decision: str, reviewer: str, note: str) -> dict | None:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        with self._lock, self.conn:
            cur = self.conn.execute(
                "UPDATE alerts SET status=?, reviewer=?, note=?, updated_at=? WHERE alert_id=?",
                (decision, reviewer, note, now(), alert_id),
            )
            if cur.rowcount == 0:
                return None
        alert = self.alert(alert_id)
        self.audit(reviewer, f"review.{decision}", alert["transaction_id"], {"alert_id": alert_id, "note": note})
        return alert

    def reset(self) -> None:
        """Demo reset: drop and recreate everything, including the audit log (the triggers forbid
        row deletes, so a reset recreates the table instead)."""
        with self._lock, self.conn:
            self.conn.executescript(
                "DROP TABLE IF EXISTS alerts; DROP TABLE IF EXISTS scored_transactions; DROP TABLE IF EXISTS audit_log;"
            )
            self.conn.executescript(SCHEMA)

    # -- reads --------------------------------------------------------------------------------
    def _alert_rows(self, where: str = "", params: tuple = (), limit: int = 200) -> list[dict]:
        q = f"""SELECT a.*, s.customer_id, s.timestamp, s.amount_myr, s.channel, s.beneficiary_id,
                       s.risk_score, s.risk_level, s.reasons, s.source
                FROM alerts a JOIN scored_transactions s USING(transaction_id) {where}
                ORDER BY CASE a.status WHEN 'open' THEN 0 WHEN 'escalated' THEN 1 ELSE 2 END,
                         s.risk_score DESC LIMIT ?"""
        rows = self.conn.execute(q, (*params, limit)).fetchall()
        return [dict(r) | {"reasons": json.loads(r["reasons"])} for r in rows]

    def alerts(self, status: str | None = None, limit: int = 200) -> list[dict]:
        if status and status != "all":
            return self._alert_rows("WHERE a.status = ?", (status,), limit)
        return self._alert_rows(limit=limit)

    def alert(self, alert_id: int) -> dict | None:
        rows = self._alert_rows("WHERE a.alert_id = ?", (alert_id,), 1)
        return rows[0] if rows else None

    def scored(self, transaction_id: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM scored_transactions WHERE transaction_id=?", (transaction_id,)).fetchone()
        return None if r is None else dict(r) | {"reasons": json.loads(r["reasons"]), "features": json.loads(r["features"])}

    def recent_features(self, limit: int = 1000) -> list[dict]:
        rows = self.conn.execute(
            "SELECT features, probability FROM scored_transactions ORDER BY scored_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [json.loads(r["features"]) | {"_score": r["probability"]} for r in rows]

    def counts(self) -> dict:
        level = dict(self.conn.execute("SELECT risk_level, COUNT(*) FROM scored_transactions GROUP BY risk_level").fetchall())
        source = dict(self.conn.execute("SELECT source, COUNT(*) FROM scored_transactions GROUP BY source").fetchall())
        status = dict(self.conn.execute("SELECT status, COUNT(*) FROM alerts GROUP BY status").fetchall())
        return {"by_level": level, "by_source": source, "alerts_by_status": status}

    def audit_entries(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"] or "{}")} for r in rows]
