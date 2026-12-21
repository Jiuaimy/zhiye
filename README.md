# 知页 · OBS 技术支持 Agent

> 输入一个 OBS 使用问题，拿到可以回到 PDF 原页的排查依据。需要进一步支持时，补齐故障信息并确认生成本地工单，之后可用工单号回查。

知页以华为云 OBS 公开手册为语料，演示从技术文档自助排查到工单交接的完整流程。适合用来复现片段级混合检索、带依据的客服回复，以及需要用户确认的工具写入。

**Python 3.13 · FastAPI · Streamlit · LangGraph · Qdrant · ONNX Runtime · MCP · SQLite**

## 试一遍

| 步骤 | 输入或动作 | 系统行为 |
| --- | --- | --- |
| 1 | OBS 分享链接打不开 | 检索 OBS 手册，展示相关原文、手册名和物理页码 |
| 2 | 补充错误码 403 | 将错误码与上一轮问题结合，重新检索并摘录相关排查依据 |
| 3 | 帮我创建工单 | 进入工单流程，缺少信息时追问，齐备后展示草稿 |
| 4 | 点击确认 | LangGraph 恢复工作流，经 MCP 创建工单并读取回执。重复提交复用原工单 |
| 5 | 查询刚才返回的工单号 | 读取当前会话下的工单记录，返回状态 |

工单仅写入本机 SQLite，用于演示交接与状态查询。界面的「待处理」是本地状态，完整演示截至工单回查。

## 系统架构

```mermaid
flowchart LR
    UI["Streamlit 客服页"] --> API["FastAPI 会话网关"]
    API --> G["LangGraph 状态图"]
    G --- STATE[("SQLite 会话检查点")]
    G -->|"查手册"| KB["FastAPI 知识库"]
    G -->|"拟工单，等待用户确认"| G
    G -->|"确认建单 / 查询工单"| MCP["MCP 工单服务"]
    MCP --> TICKETS[("SQLite 工单库")]
    PDF["OBS PDF"] --> INGEST["pypdf 逐页提取与分块"]
    INGEST --> Q[("Qdrant Local 片段索引")]
    KB --> Q
    Q -->|"稠密 + BM25，各取 24"| RRF["RRF 合并，最多 16 个"]
    RRF --> R["BGE 重排，返回 Top 5"]
    R -->|"候选、原文与页码"| G
```

- **客服工作流** · 使用 JSON Schema 约束意图分流，LangGraph 管理多轮状态、证据不足时的有限补检与工单确认。检索返回 Top 5，客服从靠前的两个来源选取连续原文并附页码。
- **检索与溯源** · PDF 按物理页提取，并在页内分块。片段正文、页码、文档路径与稠密、稀疏向量一起入库。语义召回覆盖改写，BM25 保留错误码、工具名等精确线索，通过 RRF 融合后再用 BGE Reranker 排序。
- **工单写入** · 会话令牌保护网关访问。用户确认后才调用 MCP 写入，SQLite 唯一约束处理重复提交，随后读取回执，工单查询按会话范围执行。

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

## 跑完整流程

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

## 独立百题评测

两种配置在同一套冻结的 100 道问答题上各发起 100 次本地 HTTP 请求。表中均为已完成的单机实测。

| 指标 | 旧版文档级混合检索 | Qdrant 片段级混合检索 |
| --- | ---: | ---: |
| 纯检索 Recall@5 | 84% | **90%** |
| 客服首检 Recall@5 | 80% | **85%** |
| 客服首检 MRR@5 | 0.7165 | **0.7523** |
| 有据回答率 | 72% | **74%** |
| 摘录与 PDF 页码校验 | 188/188 | 188/188 |
| 客服端到端延迟 P50 / P95 | 10.04 / 16.08 秒 | **5.58 / 6.21 秒** |

有据回答率由单人按可见证据逐条复核。端到端从发出聊天请求到读完响应，排除创建会话。旧版复跑时同机有文档解析与建库任务，旧版此前低负载的 P50 / P95 为 7.116 / 9.688 秒。两组的检索粒度与嵌入模型也不同，表格反映整套配置的差异。 [评测口径、解析器对照和失败样例](docs/evaluation.md)

## 代码入口与来源

| 内容 | 入口 |
| --- | --- |
| 客服会话、分流及 LangGraph 编排 | [support_api.py](agent-service-toolkit/src/support_api.py) · [support_router.py](agent-service-toolkit/src/support_router.py) · [support_agent.py](agent-service-toolkit/src/agents/support_agent.py) |
| MCP 工单与幂等写入 | [ticket_server.py](agent-service-toolkit/src/ticket_server.py) |
| 文档导入、片段检索及重排 | [知识库 API](enterprise-knowledge-rag/app.py) · [Qdrant 片段索引](enterprise-knowledge-rag/obs_qdrant.py) |
| 冻结题集与复跑 | [题集](enterprise-knowledge-rag/holdout/questions.txt) · [跑测脚本](enterprise-knowledge-rag/holdout/qdrant100.py) |

项目从 Agent Service Toolkit 的 FastAPI、Streamlit 和 LangGraph 服务结构起步，新增面向 OBS 的客服工作流、MCP 工单、本地幂等写入，以及独立的手册检索与评测服务。上游的 MIT 许可声明保留在子目录。 [上游基线 44b86c6](https://github.com/JoshuaC215/agent-service-toolkit/tree/44b86c6) · [上游许可](agent-service-toolkit/LICENSE)
