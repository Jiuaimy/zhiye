FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app
COPY requirements.txt ./
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -r requirements.txt
COPY app.py knowledge.py milvus_store.py obs_qdrant.py rag.py retrieval.py support_workflow.py uploads.py vector_search.py ./
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8792"]
