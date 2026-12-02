# FraudSense AI: API (internal, port 8000) + Streamlit dashboard (public, $PORT) in one image.
# docker-compose.yml runs the same image as separate api/dashboard services plus Prometheus and Grafana.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8501 \
    FRAUDSENSE_API_URL=http://127.0.0.1:8000 \
    FRAUDSENSE_STATE_DIR=/tmp/fraudsense-state

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fraudsense/ fraudsense/
# Generate the deterministic synthetic dataset at build time (the model is committed in models/).
RUN python -c "from fraudsense.data_gen import load_or_generate; print(len(load_or_generate()), 'transactions')"

COPY api/ api/
COPY dashboard/ dashboard/
COPY models/ models/
COPY data/samples/ data/samples/
COPY .streamlit/ .streamlit/
COPY start.sh .

RUN useradd -m -u 1000 appuser && mkdir -p /tmp/fraudsense-state && chown -R appuser /tmp/fraudsense-state && chmod +x start.sh
USER appuser

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health'); u.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

CMD ["./start.sh"]
