# Architecture

## Components

| Component | Code | Responsibility |
|---|---|---|
| Data generator | `fraudsense/data_gen.py` | Deterministic synthetic customers, beneficiaries, payments and labelled fraud scenarios |
| Feature builder | `fraudsense/features.py` | 21 point-in-time features; one function for training and serving |
| Training pipeline | `training/train.py`, `training/evaluate.py` | Time split, 6 candidates, MLflow logging, thresholds, metrics, drift reference |
| Serving model | `fraudsense/model.py` | Probability, risk level, TreeSHAP explanations in plain language |
| Inference API | `api/main.py`, `api/service.py` | Validation, scoring, review workflow, metrics, structured logs |
| Persistence | `api/store.py` | SQLite (WAL): scored transactions, alerts, append-only audit log |
| Dashboard | `dashboard/` | Streamlit operations UI; talks to the API over HTTP only |
| Monitoring | `monitoring/` | Prometheus scrape config, Grafana datasource and dashboard provisioning |

## Training flow

```mermaid
flowchart TD
    A[generate or load<br/>data/transactions.csv.gz] --> B[build_features<br/>point-in-time]
    B --> C{time split}
    C -->|Jan-Apr| D[fit 6 candidates]
    C -->|May| E[validation PR-AUC<br/>select model]
    E --> F[thresholds on May:<br/>High precision >= 0.90<br/>Medium recall >= 0.95]
    C -->|June| G[test once:<br/>metrics, curves, per-scenario recall]
    D --> E
    F --> G
    G --> H[models/*.json]
    D -.-> M[(MLflow runs)]
    G -.-> M
```

## Scoring flow (one payment)

```mermaid
sequenceDiagram
    participant UI as Dashboard / client
    participant API as FastAPI
    participant S as FraudService
    participant DB as SQLite
    UI->>API: POST /api/score {payment}
    API->>API: Pydantic validation, rate limit
    API->>S: score(record)
    S->>S: fill account ages from history if omitted
    S->>S: features_for(payment, customer history)
    S->>S: XGBoost probability + TreeSHAP contributions
    S->>DB: save score; open alert if Medium/High; audit entry
    API-->>UI: score, level, reasons, features
    API->>API: Prometheus counters + JSON log line
```

## Design decisions

| Decision | Alternative | Reason |
|---|---|---|
| Time-based split | Random split | Fraud patterns and customer behaviour evolve; random splits leak the future and inflate metrics |
| PR-AUC for selection | Accuracy / ROC-AUC | 1% positive class: accuracy is ~99% for a model that flags nothing, and ROC-AUC saturates |
| Thresholds from a validation month | One threshold of 0.5 | Turns scores into an explicit workload/recall policy that is not tuned on test data |
| One feature function for training and serving | Re-implement features in the API | Removes training/serving skew; a test asserts identical output |
| `pred_contribs` TreeSHAP | `shap` package | Exact, fast, and no heavy dependency in the runtime image |
| Missing value when history < 5 payments | Fill with 1.0 / 0 | XGBoost handles missing natively; a guessed value would look like normal behaviour |
| SQLite with triggers for the audit log | Plain table | Append-only enforced by the database, not by convention |
| API and dashboard as separate processes | Model inside Streamlit | The API is the integration point; the UI is one client of it |

## Monitoring signals

| Signal | Where | Meaning |
|---|---|---|
| `fraudsense_requests_total{endpoint,method,status}` | Prometheus | Traffic and error rate |
| `fraudsense_request_latency_seconds` | Prometheus | Latency histogram (p95 in Grafana) |
| `fraudsense_scored_transactions_total{risk_level,source}` | Prometheus | Alert volume; a sudden High spike suggests an incident or drift |
| `fraudsense_risk_probability` | Prometheus | Score distribution over time |
| `fraudsense_open_alerts` | Prometheus | Review backlog |
| `fraudsense_review_decisions_total{decision}` | Prometheus | Human feedback volume |
| `fraudsense_feature_psi{feature}` | Prometheus, dashboard | Population stability vs the training month |
| Precision of reviewed alerts | Dashboard | Live precision estimate from human labels |
| JSON request logs with `request_id` | stdout | Tracing individual requests |
