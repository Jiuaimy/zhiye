# 阶段 1：构建 Vue 3 静态前端
FROM node:22-slim AS frontend-builder
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 阶段 2：Python 运行时（FastAPI 同源托管 Vue + Qdrant Local + ONNX + MCP）
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

COPY app.py build_chunks.py build_index.py evaluate_retrieval.py ./
COPY evaluation/ ./evaluation/
COPY backend/ ./backend/
COPY --from=frontend-builder /web/dist ./frontend/dist

EXPOSE 18087
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "18087"]
