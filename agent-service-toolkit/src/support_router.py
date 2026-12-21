"""Constrained routing inference (local llama.cpp or OpenAI-compatible cloud API). No write tool."""
import json
import os
import re
import time
from urllib.parse import urlparse

import httpx

TOOLS = ("search_manual", "read_ticket", "draft_ticket")
PROMPT = """你是 OBS 客服分流员，只选择一个工具。
search_manual：排查故障、查文档、咨询、补充错误码、先排查再考虑建单。默认选这个。
read_ticket：查询已有工单的状态或进度。
draft_ticket：明确要求现在新建工单、转人工。
例：链接打不开 → search_manual；帮我查一下工单进展 → read_ticket；麻烦帮我提个工单 → draft_ticket。"""
SCHEMA = {"type": "object", "properties": {"tool": {"type": "string", "enum": list(TOOLS)}},
          "required": ["tool"], "additionalProperties": False}


def llm_config():
    """Resolve OpenAI-compatible endpoint; defaults to local obs-qwen."""
    base_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8785/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "obs-qwen")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    fmt = os.getenv("LLM_RESPONSE_FORMAT", "json_schema").strip().lower()
    timeout = float(os.getenv("LLM_TIMEOUT_SEC", "12"))
    host = (urlparse(base_url).hostname or "").lower()
    is_local = host in ("127.0.0.1", "localhost", "::1")
    return dict(url=f"{base_url}/chat/completions", model=model, api_key=api_key,
                response_format=fmt, timeout=timeout, trust_env=not is_local)


def _response_format(fmt):
    if fmt == "json_object":
        return {"type": "json_object"}
    return {"type": "json_schema", "json_schema": {
        "name": "route", "strict": True, "schema": SCHEMA}}


async def choose(text):
    start = time.monotonic()
    cfg = llm_config()
    headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg["api_key"] else {}
    system_prompt = PROMPT
    if cfg["response_format"] == "json_object":
        system_prompt += '\n只输出 JSON，格式为 {"tool": "search_manual|read_ticket|draft_ticket"}。'
    async with httpx.AsyncClient(trust_env=cfg["trust_env"], timeout=cfg["timeout"]) as client:
        response = await client.post(cfg["url"], headers=headers, json={
            "model": cfg["model"], "temperature": 0, "max_tokens": 40,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}],
            "response_format": _response_format(cfg["response_format"]),
        })
        response.raise_for_status()
        data = response.json()
    tool = json.loads(data["choices"][0]["message"]["content"])["tool"]
    if tool not in TOOLS:
        raise ValueError("Unknown tool")
    predicted = tool
    ticket = re.search(r"工单|服务单|报修|报障|申请|受理|张单|单子|旧单|支持请求", text)
    if ticket and re.search(r"流程|如何|怎么申请|不要提|先别|说明", text):
        tool = "search_manual"
    elif ticket and re.search(r"编号|工单号|跟进|归谁|是否受理|哪一步|状态|进展|进度|结案", text):
        tool = "read_ticket"
    tokens = (data.get("usage") or {}).get("total_tokens", 0)
    return dict(source=cfg["model"], tool=tool, predicted=predicted, tokens=tokens,
                ms=round(1000 * (time.monotonic() - start)))
