# 知页（Zhiye）· OBS Agentic RAG 技术客服与工单系统

面向华为云 OBS（对象存储服务）用户的 **Agentic RAG 技术客服与工单闭环系统**，覆盖分层文档解析建库、混合检索与消融评测、三级降级意图路由、Grounded SSE 流式生成、LangGraph 多轮状态机与人工确认护栏、MCP 幂等工单闭环、Bearer Token 鉴权及 Docker Compose 一键部署。

```mermaid
flowchart TD
    UI["Vue 3 流式对话界面<br/>(Markdown + 可点击 PDF 页码)"] -->|"Bearer Token + SSE"| API["FastAPI 会话网关<br/>(sha256 哈希鉴权 + 同源托管)"]
    API --> Router["LangChain 三级降级路由<br/>云端 27B → 本地 1.5B + 规则 → 默认查手册"]
    Router --> Graph["LangGraph 状态机<br/>(分层记忆 + 最多 1 次自动补检 + Interrupt)"]
    Graph --> Qdrant["Qdrant Local 双向量检索<br/>BGE-M3 1024维 + BM25 稀疏 + RRF + Rerank"]
    Qdrant --> LLM["Grounded SSE 流式生成<br/>(带页码引用，异常降级原文摘录)"]
    Graph -->|"draft_ticket 挂起确认 (409 版本校验)"| Confirm["人工确认提交 / 取消"]
    Confirm -->|"确认提交"| MCP["MCP stdio 工单服务 (FastMCP / MCPServer)"]
    MCP --> SQLite["SQLite 工单库<br/>(request_id UNIQUE 幂等 + thread 隔离 + 写后回查)"]
```

## 开发范围

个人独立开发的模块包括 OBS 手册解析适配、检索评测、路由降级、会话鉴权、MCP 工单确认与回查，以及 Vue 流式对话界面。文档切分与分词沿用 `enterprise-knowledge-rag` 的实现，客服流程参考 [Agent Service Toolkit](https://github.com/JoshuaC215/agent-service-toolkit)。本仓库可单独部署。

## 核心设计亮点

1. **分层文档解析与 320 词法单元切分**
   - 高频且表格密集的《OBS 常见问题》（120 页）采用 **MinerU 2.7.6** 解析并人工核对 8 组跨页表格（231 片段）；其余 26 份 OBS 手册及 4 份 SDK Markdown 复用逐页缓存与大纲，共切分出 **21,708 片段**（`build_full_corpus.py`）。
   - 按自然段合并，超长段按词法单元（单汉字或连续英数字串）以 `max_words=320` 切分，避免截断英文错误码与 API 名称；头部统一拼接 `title + topic/section` 保持上下文。
2. **双路混合检索与 Qdrant 库内 RRF**
   - 稠密路：`BGE-M3` INT8 ONNX（1024 维 L2 归一化，`Distance.DOT`）；
   - 稀疏路：独立实现 BM25（中文 2-gram + 英文/数字/错误码正则，$k_1=1.5, b=0.75$，72,713 词项），文档侧存 TF/长度归一化权重、查询侧存 IDF 权重；
   - 支持断点续建（每 96 条落盘 `offset.json` 与语料/模型哈希指纹校验）与 Cross-Encoder（`reranker-v2-m3-int8`）精排。
3. **LangChain 三级降级路由 + Grounded SSE 流式回答**
   - 路由层剥夺写库权限（仅开放 `search_manual` / `read_ticket` / `draft_ticket`），基于 `ChatOpenAI` 构建「云端 API（`max_retries=0` 防雪崩）→ 本地 `llama.cpp` + 正则纠偏 → 默认查手册」三级降级链。
   - 前端通过 `fetch` + `ReadableStream` 消费 SSE 阶段进度（`stage`）与逐 Token 回答（`delta`），支持 `[第X页 ↗]` 直接打开内联 PDF 并定位原页；云端生成异常自动降级回原文摘录。
4. **LangGraph 状态机 + MCP 幂等工单闭环**
   - 状态分层存储环境偏好（`environment`）、近期追问（`recent`）和已解决问题摘要（`resolved`）；缺关键依据时最多自动补检 1 次，缺错误码时主动追问。
   - 建单前通过 `interrupt()` 挂起草稿并校验 409 版本号；确认后由 MCP `stdio` 子进程写入 SQLite（`request_id UNIQUE` + `ON CONFLICT DO NOTHING` 保证幂等），按 `thread_id` 隔离跨会话查询，并在写后强制 `read_ticket` 回查核验。
5. **会话鉴权与多阶段 Docker 部署**
   - `POST /sessions` 签发随机 Token，SQLite 仅存 `sha256` 摘要与 24h 有效期，未带/错误 Token 返回 `401/403`。
   - `Dockerfile` 采用 `node:22-slim` + `python:3.11-slim` 多阶段构建，FastAPI 同源托管 Vue 3 产物，单端口 `18087` 运行。

## 检索消融评测（实测）

在 `obs-retrieval.tsv`（24 题，全量 21,708 片段 24/24 覆盖）上运行 `evaluate_retrieval.py` 的四路消融结果：

| 检索方案 | Recall@5 | MRR@5 | P50 延迟 | 漏召回 |
| --- | --- | --- | --- | --- |
| `dense_only`（纯 BGE-M3） | 15/24 (62.5%) | 0.4076 | 31.5 ms | 9 题 |
| `bm25_only`（纯 BM25） | 22/24 (91.7%) | 0.6646 | 719.0 ms | OBS03, OBS08 |
| `hybrid_rrf`（BGE-M3 + BM25 + RRF） | **23/24 (95.8%)** | 0.6549 | **734.5 ms** | OBS08 |
| `hybrid_rerank`（+ Cross-Encoder 重排） | 22/24 (91.7%) | 0.6333 | 6672.0 ms | OBS08, OBS16 |

上述 95.8% 对应关闭重排的实验组。服务默认开启重排，该组命中 22/24，且延迟更高。题集用于定位检索问题，不能代表线上用户分布。

## 路由与工单验证

使用本机 HTTP 503 端点触发云端故障，每组 4 次转本地模型、2 次继续触发规则兜底。计时从进入路由到开始构造本地客户端，完整响应耗时另列在 JSON 中。

| 批次 | 默认重试 2 次 | 关闭重试 | 降级成功 | 工单边界 |
| --- | ---: | ---: | --- | --- |
| [首次测量](evaluation/agent_summary_initial.json) | 1366.38 ms | 236.41 ms | 两组各 6/6 | 6/6 |
| [发布版复测](evaluation/agent_summary.json) | 1339.69 ms | 207.55 ms | 两组各 6/6 | 6/6 |

运行 `python evaluate_agent.py` 需可用索引和本地模型服务。脚本复制索引，使用临时 SQLite 和真实 MCP 子进程，验证挂起、重复确认、版本冲突、跨会话访问、取消与写后回查。HTTP 409 适用于非流式 `/chat`。详细结果保存在本机 `eval_agent_report.json`。

## 目录结构

```text
.
├── app.py                      # uvicorn 启动入口
├── build_chunks.py             # 单本 MinerU 切分与跨页回填
├── build_full_corpus.py        # 全量 27 PDF + 4 MD 分层语料构建
├── build_index.py              # BGE-M3 + BM25 Qdrant 持久化建库（断点续建）
├── evaluate_agent.py           # 云端故障注入与工单边界测试
├── evaluation/                 # 检索题集、表格审核记录与评测摘要
├── evaluate_retrieval.py       # 四路消融评测脚本（Recall@5 / MRR@5 / P50）
├── backend/
│   ├── app.py                  # FastAPI 网关（鉴权、SSE 流式、PDF 内联、静态托管）
│   ├── config.py               # 路径与环境变量配置
│   ├── knowledge/              # 切分、分词、BGE-M3 ONNX、BM25、Qdrant 建库与检索
│   └── agent/                  # 三级降级路由、LangGraph 状态机、MCP 工单服务与客户端
├── frontend/                   # Vue 3 + Vite 流式对话界面
├── tools/knowledge/            # PDF 检查工具
├── Dockerfile                  # Node + Python 多阶段构建
├── docker-compose.yml          # 单容器同源编排（知识目录挂载、索引持久化）
├── .env.example                # 环境变量模板
└── requirements.txt            # Python 运行依赖
```

## 快速启动

### 1. 准备环境变量与模型/语料

本仓库不含原始 PDF 手册、ONNX 模型权重、本地数据库与 API Key。运行前请准备：
- 复制 `.env.example` 为 `.env` 并填入云端 OpenAI 兼容 API（或仅启动本地 `llama-server` 走第 2 级降级）；
- 准备 `bge-m3-int8` 与 `reranker-v2-m3-int8` ONNX 模型（放入 `knowledge/models/` 或通过 `ZHIYE_EMBEDDINGS_DIR` 指定）；
- 先执行 `python -m pip install -r requirements.txt`。将 OBS 手册置于 `knowledge/raw/`，FAQ 的 MinerU 输出置于 `knowledge/parsed/<标题>/auto/<标题>_content_list.json`。内置的 [表格审核记录](evaluation/table_reviews.json) 只适用于对应版本。解析块变化后需重新核对并提供 `knowledge/table_reviews.json`。
- 单本 FAQ 依次运行 `python build_chunks.py`、`python build_index.py`。全量模式还需在其他 PDF 旁提供同名 `.pages.json`（`{"pages":[["标题","正文"]]}`），可选 `.outline.json`（`{"entries":[[1,"标题",1]]}`）及 SDK Markdown。语料与权重需自行准备。

```bash
python build_full_corpus.py
python build_index.py --chunks knowledge/chunks_full.json --index-dir knowledge/indexes/bge-m3-full
python evaluate_retrieval.py --chunks knowledge/chunks_full.json --index-dir knowledge/indexes/bge-m3-full
```

全量服务在 `.env` 中设置 `ZHIYE_INDEX_DIR=knowledge/indexes/bge-m3-full`。Docker 使用 `ZHIYE_INDEX_NAME=bge-m3-full`，模型放在 `knowledge/models/`。

### 2. 本地开发启动

```powershell
# 后端 (18087)
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 18087

# 前端 (5173，已配置 /sessions 与 /manual 反向代理)
cd frontend
npm ci
npm run dev
```

### 3. Docker Compose 一键部署

```powershell
docker compose up --build -d
# 启动后访问 http://127.0.0.1:18087
```
