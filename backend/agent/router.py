"""基于 LangChain ChatOpenAI 的三级降级路由：云端 API → 本地 Qwen → 默认查手册。"""

import os
import re
import time
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from backend.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

ToolName = Literal["search_manual", "read_ticket", "draft_ticket"]

SYSTEM_PROMPT = """你是 OBS 客服分流员，只选择一个工具。
- search_manual：排查故障、查文档、咨询、补充错误码、先排查再考虑建单。默认选这个。
- read_ticket：查询已有工单的状态或进度。
- draft_ticket：明确要求现在新建工单、转人工。
例：链接打不开 → search_manual；帮我查一下工单进展 → read_ticket；麻烦帮我提个工单 → draft_ticket。
请只输出符合 JSON 格式的 {"tool": "..."}。"""


class RouteDecision(BaseModel):
    tool: ToolName


def apply_rules(text: str, predicted: ToolName) -> ToolName:
    """对两类高频误判执行确定性规则纠偏。"""
    tool = predicted
    ticket = re.search(r"工单|服务单|报修|报障|申请|受理|张单|单子|旧单|支持请求", text)
    if ticket and re.search(r"流程|如何|怎么申请|不要提|先别|说明", text):
        tool = "search_manual"
    elif ticket and re.search(r"编号|工单号|跟进|归谁|是否受理|哪一步|状态|进展|进度|结案", text):
        tool = "read_ticket"
    return tool


def _build_llm(base_url: str, model: str, api_key: str, timeout: float, extra_body: dict | None = None) -> ChatOpenAI:
    kwargs = {
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": api_key,
        "temperature": 0,
        "max_tokens": 60,
        "timeout": timeout,
        "max_retries": 0,  # 路由层不重试，失败立刻走降级链，避免拖慢用户响应
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    return ChatOpenAI(**kwargs)


async def _invoke_structured(llm: ChatOpenAI, text: str, method: str) -> ToolName:
    structured = llm.with_structured_output(RouteDecision, method=method)
    result = await structured.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=text),
    ])
    return result.tool


async def route_intent(text: str) -> dict:
    """三级降级路由：云端 API → 本地 llama.cpp → 规则兜底 search_manual。"""
    errors: dict[str, str] = {}

    # 1. 主路：云端 API（如魔搭）
    cloud_url = os.getenv("CLOUD_LLM_BASE_URL", "").strip()
    cloud_model = os.getenv("CLOUD_LLM_MODEL", "").strip()
    cloud_key = os.getenv("CLOUD_LLM_API_KEY", "").strip()
    if cloud_url and cloud_model and cloud_key:
        start = time.monotonic()
        try:
            llm = _build_llm(
                base_url=cloud_url,
                model=cloud_model,
                api_key=cloud_key,
                timeout=float(os.getenv("CLOUD_LLM_TIMEOUT_SEC", "8")),
                extra_body={"enable_thinking": False},
            )
            predicted = await _invoke_structured(llm, text, method="json_mode")
            return {
                "source": "cloud",
                "model": cloud_model,
                "predicted": predicted,
                "tool": apply_rules(text, predicted),
                "ms": round(1000 * (time.monotonic() - start)),
            }
        except Exception as exc:
            errors["cloud"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    # 2. 降级：本地 Qwen (llama.cpp)
    local_url = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8785/v1").strip()
    local_model = os.getenv("LOCAL_LLM_MODEL", "obs-qwen").strip()
    if local_url:
        start = time.monotonic()
        try:
            llm = _build_llm(
                base_url=local_url,
                model=local_model,
                api_key="local-no-key",
                timeout=float(os.getenv("LOCAL_LLM_TIMEOUT_SEC", "12")),
            )
            predicted = await _invoke_structured(llm, text, method="json_schema")
            return {
                "source": "local",
                "model": local_model,
                "predicted": predicted,
                "tool": apply_rules(text, predicted),
                "ms": round(1000 * (time.monotonic() - start)),
                "fallback_from": errors,
            }
        except Exception as exc:
            errors["local"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    # 3. 最终兜底：默认查手册
    return {
        "source": "fallback",
        "model": None,
        "predicted": None,
        "tool": "search_manual",
        "ms": 0,
        "fallback_from": errors,
    }

RAG_PROMPT = """你是华为云 OBS 技术支持工程师。请严格依据下方【手册片段】回答用户问题：
1. 只使用与用户问题直接相关的片段，主动忽略明显无关的片段（例如问分享链接却召回了图片处理）。
2. 用简洁、分点的中文给出排查步骤，并在每条结论后用 [来源N] 标注对应片段编号，例如引用片段2时写 [来源2]。
3. 手册片段里没有提到的原因或操作不要编造；如果信息不足，明确指出需要用户补充什么。"""


async def stream_rag_answer(question: str, sources: list[dict], environment: str = ""):
    """基于 Top-K 手册片段调用云端大模型做 Token 级流式回答。"""
    cloud_url = os.getenv("CLOUD_LLM_BASE_URL", "").strip()
    cloud_model = os.getenv("CLOUD_LLM_MODEL", "").strip()
    cloud_key = os.getenv("CLOUD_LLM_API_KEY", "").strip()
    if not (cloud_url and cloud_model and cloud_key):
        raise RuntimeError("未配置云端 API")

    context = "\n\n".join(
        f"【片段{i + 1} | {s['title']} · {s['section']}】\n{s['text']}"
        for i, s in enumerate(sources[:3])
    )
    user_content = f"用户环境：{environment or '未指定'}\n用户问题：{question}\n\n【手册片段】\n{context}"

    llm = ChatOpenAI(
        base_url=cloud_url.rstrip("/"),
        model=cloud_model,
        api_key=cloud_key,
        temperature=0.2,
        max_tokens=600,
        timeout=20,
        max_retries=0,
        extra_body={"enable_thinking": False},
    )
    async for chunk in llm.astream([
        SystemMessage(content=RAG_PROMPT),
        HumanMessage(content=user_content),
    ]):
        if chunk.content:
            yield chunk.content