import logging
import re
from collections.abc import Callable
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAIError

from rag import Match


logger = logging.getLogger(__name__)
INSUFFICIENT = "INSUFFICIENT"
NO_ANSWER = "当前检索范围内的资料不足以回答这个问题。"
CITATION = re.compile(r"\[([0-9]{1,5})\]")


class SupportState(TypedDict):
    question: str
    query: str
    top_k: int
    scope: str
    retrieval: str
    generate: bool
    rewritten: bool
    matches: NotRequired[list[Match]]
    fallback_matches: NotRequired[list[Match]]
    answer: NotRequired[str]
    result: NotRequired[dict]


def build_support_workflow(
    search: Callable[[str, str, str, int], list[Match]],
    answer_question: Callable[[str, list[Match]], str],
    rewrite_question: Callable[[str], str],
):
    def retrieve_sources(state: SupportState) -> dict:
        matches = search(state["query"], state["scope"], state["retrieval"], state["top_k"])
        return {"matches": matches}

    def after_retrieval(state: SupportState) -> Literal["generate_answer", "rewrite_query", "finalize"]:
        if not state["generate"]:
            return "finalize"
        if state["matches"]:
            return "generate_answer"
        return "finalize" if state["rewritten"] else "rewrite_query"

    def generate_answer(state: SupportState) -> dict:
        try:
            answer = answer_question(state["question"], state["matches"])
        except OpenAIError as error:
            logger.warning("Model request failed (%s)", type(error).__name__)
            answer = ""
        return {"answer": answer}

    def after_generation(state: SupportState) -> Literal["rewrite_query", "finalize"]:
        if state["answer"] == INSUFFICIENT and not state["rewritten"]:
            return "rewrite_query"
        return "finalize"

    def rewrite_query(state: SupportState) -> dict:
        try:
            query = rewrite_question(state["question"]).strip()
        except OpenAIError as error:
            logger.warning("Query rewrite failed (%s)", type(error).__name__)
            return {}
        if not query or len(query) > 500 or "\n" in query or query.casefold() == state["question"].casefold():
            return {}
        return {"query": query, "rewritten": True, "fallback_matches": state["matches"]}

    def after_rewrite(state: SupportState) -> Literal["retrieve", "finalize"]:
        return "retrieve" if state["rewritten"] else "finalize"

    def finalize(state: SupportState) -> dict:
        matches = state["matches"] or state.get("fallback_matches", [])
        sources = [
            {
                "id": index, "title": match.chunk.title, "section": match.chunk.section,
                "url": match.chunk.url, "text": match.chunk.text, "score": match.score,
                "terms": match.terms, "kind": match.chunk.kind, "download_url": match.chunk.download_url,
                "retrieval": state["retrieval"],
            }
            for index, match in enumerate(matches, start=1)
        ]
        answer = state.get("answer", "")
        if not sources or answer == INSUFFICIENT:
            mode, answer = "insufficient", NO_ANSWER
        elif not state["generate"]:
            mode, answer = "evidence", sources[0]["text"]
        else:
            ids = {int(index) for index in CITATION.findall(answer)}
            if not ids or not ids.issubset(range(1, len(sources) + 1)):
                mode, answer = "fallback", sources[0]["text"]
            else:
                mode = "rag"
        return {"result": {"mode": mode, "answer": answer, "sources": sources}}

    graph = StateGraph(SupportState)
    graph.add_node("retrieve", retrieve_sources)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieval)
    graph.add_conditional_edges("generate_answer", after_generation)
    graph.add_conditional_edges("rewrite_query", after_rewrite)
    graph.add_edge("finalize", END)
    return graph.compile()
