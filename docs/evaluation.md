# 知页 OBS 检索评测

## 配置和计分

旧版使用 BGE-M3 文档级召回，对候选片段在线编码。新版用 BGE-small-zh 512 维稠密向量和 BM25 稀疏向量为 21,748 个片段建库，以 Qdrant RRF 融合后复用 BGE Reranker。两组沿用 pypdf 语料、客服分流、补检和摘录逻辑。

- **纯检索 Recall@5** · Top 5 中至少一个片段包含该题的全部固定证据锚点。遇到客服误分流时，绕开网关补查以测量检索服务。
- **客服首检 Recall@5 与 MRR@5** · 使用实际发生的首次检索。误分流计为未命中，MRR 对每题首个命中的排名取倒数后求平均。
- **有据回答率** · 单人逐题检查用户可见的原文是否足以回答主问题，未做独立盲审。固定锚点覆盖率另计，为 62% → 66%。
- **溯源校验** · 逐条对照可见摘录、PDF 物理页和下载路径。两组各有 188 条摘录通过。
- **端到端延迟** · 从发送聊天请求到读完响应，排除创建会话。该评测未进行等负载隔离或并发压测。

## MinerU 对照

在本机 CPU 上，以三份 OBS 手册的相同九个物理页对照 MinerU 2.7.6 与 pypdf。MinerU 输出了 7 个结构化表格和 4 个图像块，权限指南第 38 页和 Python SDK 第 26 页的表格保留了行列关系。普通文本页的输出较接近。pypdf 的约 0.343 秒只计文本提取，MinerU 首轮约 388 秒包含权重下载、初始化和写文件。百题实测的两组都使用 pypdf 全量语料。

## 失败样例

- **H024** 两条可见摘录都集中在自定义域名，缺少问题所需的标准对象访问路径。
- **H091** 可见原文落到源码安装或依赖安装，缺少题目所需的 pip 包名。
- **H043** 首检有相关片段，补检后展示了通用分享限制。候选召回与最终展示质量需要分别测量。

## 复跑

使用原评测批次的《常见问题》、obsutil、Python SDK 等 PDF，文件名沿用题集中标注的手册名称，PDF 页序须与标签一致。官方手册更新后文档与标签可能需要重新匹配，发布仓库不附带手册快照或模型权重。仅用于体验的一份手册跑法会得到不同结果。

启动旧版 8782 和新版 8792 两个知识库实例，并启动 8785 的本地 Qwen。旧版使用本地 BGE-M3 与同一重排器。将 [BGE-M3 INT8](https://huggingface.co/gpahal/bge-m3-onnx-int8/tree/2b34e84df040034d4b9eabb62383a87c18955822) 的 `model_quantized.onnx` 与 `tokenizer.json` 放在 `enterprise-knowledge-rag/data/embeddings/bge-m3-int8/`，ONNX 文件命名为 `model.onnx`。旧版进程设置 `OBS_VECTOR_BACKEND=memory`，再从知识库目录执行 `python vector_search.py` 并启动 FastAPI。两个知识库实例使用同一批语料。

从仓库根目录运行。脚本会启动临时网关、校验冻结题集哈希，并写入本地 `验收结果/obs-qdrant/`。程序化得分与人工有据复核分别记录。人工复核按题序将 S（有据）、N（证据不足）或 U（无依据）逐行保存至 `before-semantic.txt` 和 `after-semantic.txt`，再使用 `qdrant_review.py before after` 汇总。

```powershell
$tk = '.\agent-service-toolkit\.venv\Scripts\python.exe'
& $tk enterprise-knowledge-rag/holdout/qdrant100.py before --url http://127.0.0.1:8782
& $tk enterprise-knowledge-rag/holdout/qdrant100.py after --url http://127.0.0.1:8792
& $tk enterprise-knowledge-rag/holdout/qdrant100.py score
```

[语料文件名和摘要](corpus-manifest.json) · [汇总指标](benchmark-summary.json) · [基线运行清单](before-manifest.json) · [Qdrant 运行清单](after-manifest.json)
