FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv==0.11.13

COPY pyproject.toml uv.lock ./
RUN uv sync --python 3.11 --locked --no-dev --group m2 --no-install-project

COPY . .

FROM python:3.11-slim AS runtime

WORKDIR /app
ENV PYTHONPATH=/app/src
EXPOSE 8000
COPY --from=builder /app /app
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "rerankguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
