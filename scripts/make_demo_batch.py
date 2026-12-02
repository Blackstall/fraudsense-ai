"""Write the demo CSVs used by the Batch Analysis page (labels removed from both).

* demo_batch.csv          230 random legitimate + 20 fraudulent held-out (June 2026) transactions.
                          Fraud is enriched (8% vs ~1.6% in June) so a short demo shows alerts.
* demo_batch_shifted.csv  the same 250 rows with amounts x4 and times moved to 01:00-04:00,
                          to demonstrate drift monitoring (PSI) reacting to a distribution shift.
"""

import numpy as np
import pandas as pd

from fraudsense.config import SAMPLE_BATCH_PATH, VALID_END
from fraudsense.data_gen import load_or_generate

df = load_or_generate()
june = df[df["timestamp"] >= VALID_END]
legit = june[june["is_fraud"] == 0].sample(230, random_state=2026)
fraud = june[june["is_fraud"] == 1].sample(20, random_state=2026)
batch = pd.concat([legit, fraud]).sort_values("timestamp")
print(fraud["fraud_scenario"].value_counts().to_dict())
batch.drop(columns=["is_fraud", "fraud_scenario"]).to_csv(SAMPLE_BATCH_PATH, index=False)

rng = np.random.default_rng(4)
shifted = batch.drop(columns=["is_fraud", "fraud_scenario"]).copy()
shifted["transaction_id"] = shifted["transaction_id"].str.replace("TXN-", "TXN-S-")
shifted["amount_myr"] = (shifted["amount_myr"] * 4).round(2)
ts = pd.to_datetime(shifted["timestamp"]).dt.normalize() + pd.to_timedelta(rng.integers(3600, 4 * 3600, len(shifted)), unit="s")
shifted["timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
shifted.to_csv(SAMPLE_BATCH_PATH.with_name("demo_batch_shifted.csv"), index=False)
print(f"wrote {len(batch)} rows ({len(fraud)} synthetic frauds) and a shifted copy to {SAMPLE_BATCH_PATH.parent}")
