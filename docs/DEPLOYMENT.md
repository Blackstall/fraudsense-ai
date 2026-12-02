# Deployment guide

## Option 1 — Render (free tier)

[`render.yaml`](../render.yaml) builds the Dockerfile as a free web service. The dashboard listens on
Render's `$PORT`; the API runs inside the same container on `127.0.0.1:8000`.

1. Sign in at https://render.com with GitHub and allow access to this repository.
2. **New → Blueprint**, select `fraudsense-ai`, **Apply**.
3. Wait for the build, then open `https://<service>.onrender.com`. The health check is
   `/_stcore/health`.

Free services have 512 MB RAM, sleep after about 15 minutes idle (the first request then takes about
a minute), and have an ephemeral disk. The review queue and audit log reset on every restart, which
is acceptable for a demo.

## Option 2 — Docker Compose with monitoring

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API + OpenAPI docs | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana (anonymous read-only; dashboard "FraudSense AI — service and model monitoring") | http://localhost:3000 |

Set `GRAFANA_ADMIN_PASSWORD` in `.env` before exposing Grafana anywhere.

## Option 3 — Local Python

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000
streamlit run dashboard/app.py
```

## Verification checklist

- [ ] `GET /api/health` returns `status: ok` and the model version
- [ ] Analyse transaction shows a High payment with reasons
- [ ] Batch analysis scores `demo_batch.csv` (250 rows)
- [ ] A review decision appears in the audit log
- [ ] `GET /metrics` contains `fraudsense_requests_total`
- [ ] Prometheus query `sum(fraudsense_scored_transactions_total)` returns a value (compose only)
