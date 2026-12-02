"""Compare a fresh training run against the committed model's metrics (CI reproducibility check).

    python -m scripts.compare_metrics <fresh_model_dir>
"""

import json
import sys
from pathlib import Path

committed = json.loads(Path("models/metrics.json").read_text())
fresh = json.loads((Path(sys.argv[1]) / "metrics.json").read_text())
meta_c = json.loads(Path("models/model_meta.json").read_text())
meta_f = json.loads((Path(sys.argv[1]) / "model_meta.json").read_text())

rows = [
    ("selected model", committed["selected_model"], fresh["selected_model"], None),
    ("test PR-AUC", committed["test"]["pr_auc"], fresh["test"]["pr_auc"], 0.02),
    ("test ROC-AUC", committed["test"]["roc_auc"], fresh["test"]["roc_auc"], 0.01),
    ("High precision", committed["test"]["at_high"]["precision"], fresh["test"]["at_high"]["precision"], 0.05),
    ("Medium+ recall", committed["test"]["at_medium"]["recall"], fresh["test"]["at_medium"]["recall"], 0.05),
]
failed = False
for name, a, b, tol in rows:
    ok = (a == b) if tol is None else abs(a - b) <= tol
    failed |= not ok
    print(f"{'OK ' if ok else 'BAD'} {name:16s} committed={a}  fresh={b}" + ("" if tol is None else f"  tol={tol}"))
same_data = meta_c["dataset_sha256_16"] == meta_f["dataset_sha256_16"]
print(f"dataset hash committed={meta_c['dataset_sha256_16']} fresh={meta_f['dataset_sha256_16']} identical={same_data}")
sys.exit(1 if failed else 0)
