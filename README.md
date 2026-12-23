# 知页 · OBS 技术支持 Agent

> 输入一个 OBS 使用问题，拿到可以回到 PDF 原页的排查依据。需要进一步支持时，补齐故障信息并确认生成本地工单，之后可用工单号回查。

知页以华为云 OBS 公开手册为语料，演示从技术文档自助排查到工单交接的完整流程。适合用来复现片段级混合检索、带依据的客服回复，以及需要用户确认的工具写入。

**Python 3.13 · FastAPI · Vue 3 · TypeScript · Vite · LangGraph · Qdrant · ONNX Runtime · MCP · SQLite**

## 试一遍

| 步骤 | 输入或动作 | 系统行为 |
| --- | --- | --- |
| 1 | OBS 分享链接打不开 | 检索 OBS 手册，展示相关原文、手册名和物理页码 |
| 2 | 补充错误码 403 | 将错误码与上一轮问题结合，重新检索并摘录相关排查依据 |
| 3 | 帮我创建工单 | 进入工单流程，缺少信息时追问，齐备后展示草稿 |
| 4 | 点击确认 | LangGraph 恢复工作流，经 MCP 创建工单并读取回执。重复提交复用原工单 |
| 5 | 查询工单 | 读取当前会话的工单，返回工单号和状态 |

工单仅写入本机 SQLite，用于演示交接与状态查询。界面的「待处理」是本地状态，完整演示截至工单回查。

## 系统架构

```mermaid
flowchart LR
    UI["Vue 3 客服页"] --> API["FastAPI 会话网关"]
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

## Docker Compose 快速开始

需要已运行的 Docker Engine 和 Docker Compose。Docker Compose 启动知识库、客服网关和 llama.cpp。构建时用 Node.js 和 Vite 打包 Vue 前端，运行时由 FastAPI 同源提供页面和会话 API。宿主机只需准备 Docker、公开手册和模型文件。第一次体验可只准备一份 OBS《常见问题》。

### 准备输入文件

克隆仓库后，在仓库根目录下按下表放置文件。目录不存在时先创建。

| 输入 | 文件位置 |
| --- | --- |
| [华为云 OBS 手册](https://support.huaweicloud.com/download_obs/index.html) | `docker-data/obs/*.pdf` |
| [BGE-small-zh ONNX](https://huggingface.co/Qdrant/bge-small-zh-v1.5/tree/46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59) | `docker-data/models/embedding/model_optimized.onnx` 和同目录的 `tokenizer.json` |
| [BGE Reranker v2 M3 INT8](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b) | 将 `onnx/model_int8.onnx` 放到 `docker-data/models/reranker/model.onnx`，同目录放置 `tokenizer.json` |
| [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | `docker-data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf` |

### 建索引并启动

```sh
docker compose run --rm --build knowledge python obs_qdrant.py build
docker compose up --build --wait
docker compose ps
```

打开 [客服页](http://127.0.0.1:18503) 体验。也可访问 [客服 API](http://127.0.0.1:18086/docs) 和 [知识库 API](http://127.0.0.1:18792/docs)。客户端点击引用时会打开宿主机可访问的 PDF 原页。默认端口仅绑定 `127.0.0.1`。可通过环境变量 `ZHIYE_UI_PORT`、`ZHIYE_GATEWAY_PORT` 和 `ZHIYE_KNOWLEDGE_PORT` 调整端口。

输入文件以只读方式挂载。Qdrant 片段索引、SQLite 会话和工单存放在 Docker 命名卷中。运行 `docker compose down` 停止服务并保留数据。原索引只允许一个进程打开，重复构建前先停止知识库。如果更换输入文件，可用另一个 Compose 项目名（例如 `docker compose -p zhiye-next …`）在独立卷中建库。

构建时若 PyPI 下载较慢，可通过 `ZHIYE_PIP_INDEX_URL` 指定可访问的镜像源。

### 前端本地开发

使用 Node.js 24，在仓库根目录执行：

~~~sh
cd frontend
npm ci
npm run dev
~~~

打开 [Vite 开发页面](http://127.0.0.1:5173)。Vite 默认将会话请求代理到 Windows 原生网关 `http://127.0.0.1:8086`。如果网关已由 Docker Compose 启动，在同一终端先将环境变量 `SUPPORT_API_URL` 设为 `http://127.0.0.1:18086`，再运行 `npm run dev`。完整原生启动及离线单测见 [Windows 原生启动](docs/native.md)。

Docker 烟测使用《常见问题》的 241 个片段，已验证混合检索、PDF 原页下载、确认建单、回查及服务重启后持久化。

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
| Vue 3 客服界面 | [App.vue](frontend/src/App.vue) · [会话 API 客户端](frontend/src/api.ts) |
| 客服会话、分流及 LangGraph 编排 | [support_api.py](agent-service-toolkit/src/support_api.py) · [support_router.py](agent-service-toolkit/src/support_router.py) · [support_agent.py](agent-service-toolkit/src/agents/support_agent.py) |
| MCP 工单与幂等写入 | [ticket_server.py](agent-service-toolkit/src/ticket_server.py) |
| 文档导入、片段检索及重排 | [知识库 API](enterprise-knowledge-rag/app.py) · [Qdrant 片段索引](enterprise-knowledge-rag/obs_qdrant.py) |
| 冻结题集与复跑 | [题集](enterprise-knowledge-rag/holdout/questions.txt) · [跑测脚本](enterprise-knowledge-rag/holdout/qdrant100.py) |

项目从 Agent Service Toolkit 的 FastAPI 和 LangGraph 服务骨架起步，新增面向 OBS 的客服工作流、MCP 工单、本地幂等写入，以及独立的手册检索与评测服务。上游的 MIT 许可声明保留在子目录。 [上游基线 44b86c6](https://github.com/JoshuaC215/agent-service-toolkit/tree/44b86c6) · [上游许可](agent-service-toolkit/LICENSE)
