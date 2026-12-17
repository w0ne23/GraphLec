# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base-deps

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    gcc \
    python3-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 파이프라인 deps
COPY app/backend/pipeline/requirements.txt ./requirements_pipeline.txt
COPY app/backend/pipeline/requirements-gesture.txt ./requirements-gesture.txt
ARG TORCH_CPU_ONLY=0
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$TORCH_CPU_ONLY" = 1 ]; then \
        pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0; \
    fi
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements_pipeline.txt

# 백엔드 deps
COPY app/backend/requirements.txt ./requirements_backend.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements_backend.txt

FROM node:22-slim AS evaluation-web
WORKDIR /web
COPY app/frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build:evaluation

FROM base-deps AS evaluation
COPY query_service/requirements.txt ./requirements_query.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements_query.txt
COPY app/backend/pipeline/ ./app/backend/pipeline/
COPY app/backend/app/ ./app/backend/app/
COPY query_service/ ./query_service/
COPY --from=evaluation-web /web/dist-evaluation ./app/frontend/dist-evaluation/
ENV GRAPHLEC_EVALUATION_MODE=1 PYTHONPATH=/app:/app/app/backend
CMD ["uvicorn", "app.main:app", "--app-dir", "app/backend", "--host", "0.0.0.0", "--port", "8780"]

# 코드 레이어
FROM base-deps AS final

COPY app/backend/pipeline/ ./pipeline/
COPY app/backend/app/ ./app/
COPY app/backend/recommender/ ./recommender/

ENV PYTHONPATH=/app
ENV PIPELINE_ROOT=/app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
