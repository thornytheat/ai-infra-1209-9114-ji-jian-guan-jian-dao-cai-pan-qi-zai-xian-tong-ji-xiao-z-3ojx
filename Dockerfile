FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    SALLE_POLICY_PATH=/app/configs/salle_rerank_policy.json \
    SALLE_STRIPS_SEED_PATH=/app/configs/fencing_strips_seed.json \
    SALLE_DB_PATH=/app/data/salle_piste.sqlite

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data

RUN mkdir -p /app/data

COPY tests ./tests
EXPOSE 8000

CMD ["python3", "-m", "fencing_piste_rank.server", "--host", "0.0.0.0", "--port", "8000"]
