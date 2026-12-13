FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY web ./web
COPY corpus ./corpus

RUN pip install --no-cache-dir .

ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/cache/fastembed

EXPOSE 8000

CMD ["uvicorn", "sourcebound.api:app", "--host", "0.0.0.0", "--port", "8000"]
