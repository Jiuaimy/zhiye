# Windows 原生启动

## 快速验证

以下以 Windows PowerShell 和 Python 3.13 为例。先克隆本仓库并在仓库根目录执行。离线单测覆盖检索持久化、客服工作流、取消、重复提交、跨会话隔离和回执丢失，无需下载手册或模型。

```powershell
py -3.13 -m venv agent-service-toolkit/.venv
py -3.13 -m venv enterprise-knowledge-rag/.venv
$tk = '.\agent-service-toolkit\.venv\Scripts\python.exe'
& $tk -m pip install -r agent-service-toolkit/requirements.txt
& $tk -m unittest discover -s agent-service-toolkit/tests -p 'test_*.py'
Push-Location enterprise-knowledge-rag
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
Pop-Location
```

## 启动服务

### 1. 建知识库并启动检索服务

将 OBS PDF 放进 `enterprise-knowledge-rag/data/knowledge/obs/`。体验时可以只下载《常见问题》，复测时需要按评测说明准备同一批语料。 [华为云 OBS 官方下载中心](https://support.huaweicloud.com/download_obs/index.html)

| 模型文件 | 相对 `enterprise-knowledge-rag/` 的位置 |
| --- | --- |
| [BGE-small-zh ONNX](https://huggingface.co/Qdrant/bge-small-zh-v1.5/tree/46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59) 的 `model_optimized.onnx` 和 `tokenizer.json` | 自选目录，用 `OBS_QDRANT_SMALL_MODEL` 指定 |
| [BGE Reranker v2 M3 INT8](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b) 的 `onnx/model_int8.onnx` 和 `tokenizer.json` | `data/embeddings/reranker-v2-m3-int8/`，将 ONNX 文件命名为 `model.onnx` |

```powershell
cd enterprise-knowledge-rag
$env:OBS_QDRANT_ENCODER = 'bge-small-zh-v1.5'
$env:OBS_QDRANT_SMALL_MODEL = 'C:\path\to\bge-small-zh'
$env:OBS_VECTOR_BACKEND = 'qdrant'
.\.venv\Scripts\python.exe knowledge.py
.\.venv\Scripts\python.exe obs_qdrant.py build
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8792
```

单个 Qdrant Local 索引同一时间由一个进程打开。更换 PDF 或编码模型时，设置新的 `OBS_QDRANT_PATH` 建库，启动时使用同一组配置。首次构建与语料规模和 CPU 有关。

### 2. 启动本地模型

准备 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 的 `llama-server` 与 [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)。下面的两个路径按下载位置替换。

```powershell
& 'C:\path\to\llama-server.exe' -m 'C:\path\to\qwen2.5-1.5b-instruct-q4_k_m.gguf' --alias obs-qwen --host 127.0.0.1 --port 8785 --jinja
```

### 3. 启动客服网关和界面

从仓库根目录打开两个终端，分别运行网关和界面。

```powershell
$env:KNOWLEDGE_URL = 'http://127.0.0.1:8792'
$env:LLM_BASE_URL = 'http://127.0.0.1:8785/v1'
$env:LLM_MODEL = 'obs-qwen'
$env:LLM_RESPONSE_FORMAT = 'json_schema'
$env:LLM_API_KEY = ''
.\agent-service-toolkit\.venv\Scripts\python.exe -m uvicorn support_api:app --app-dir agent-service-toolkit/src --host 127.0.0.1 --port 8086
```

```powershell
.\agent-service-toolkit\.venv\Scripts\python.exe -m streamlit run agent-service-toolkit/src/support_ui.py --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false
```

[打开客服页](http://127.0.0.1:8503) · [客服 API](http://127.0.0.1:8086/docs) · [知识库 API](http://127.0.0.1:8792/docs)

