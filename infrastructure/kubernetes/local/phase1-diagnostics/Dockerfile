FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-phase1-production.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements-phase1-production.txt

COPY app/core/phase1_config.py app/core/phase1_config.py

COPY scripts/check_phase1_kubernetes.py scripts/check_phase1_kubernetes.py

USER 10001:10001

ENTRYPOINT ["python", "-m", "scripts.check_phase1_kubernetes"]
