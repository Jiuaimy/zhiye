FROM node:24-bookworm-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/vite.config.ts frontend/tsconfig.json ./
COPY frontend/src ./src
RUN npm run build

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app
COPY agent-service-toolkit/requirements.txt ./
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -r requirements.txt
COPY agent-service-toolkit/src/ ./src/
COPY --from=frontend /frontend/dist ./frontend/dist/
CMD ["python", "-m", "uvicorn", "support_api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8086"]
