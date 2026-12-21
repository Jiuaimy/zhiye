import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    title: str
    paragraph: int
    text: str

    @property
    def reference(self) -> str:
        return f"《{self.title}》第 {self.paragraph} 段"


PASSAGES = (
    Passage("出差报销制度", 2, "出差期间乘坐网约车，报销时需提交电子发票和行程单。"),
    Passage("加班交通补贴", 1, "晚上 10 点后下班可报销打车费，需提交电子发票。"),
    Passage("差旅预订指引", 3, "出差住宿由员工自行预订，报销时需提交住宿发票。"),
)

TERM_WEIGHTS = {"出差": 3, "加班": 3, "打车": 2, "住宿": 2}
TERM_ALIASES = {"打车": ("网约车",)}


def find_terms(text: str) -> set[str]:
    return {
        term
        for term in TERM_WEIGHTS
        if any(word in text for word in (term, *TERM_ALIASES.get(term, ())))
    }


@dataclass(frozen=True)
class SearchResult:
    passage: Passage
    score: int
    matched_terms: tuple[str, ...]


def retrieve(query: str, equal_weights: bool = False) -> list[SearchResult]:
    query_terms = find_terms(query)
    results = []
    for passage in PASSAGES:
        passage_terms = find_terms(f"{passage.title}\n{passage.text}")
        matched_terms = tuple(sorted(query_terms & passage_terms))
        score = sum(1 if equal_weights else TERM_WEIGHTS[term] for term in matched_terms)
        results.append(SearchResult(passage, score, matched_terms))

    return sorted(results, key=lambda result: result.score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="用关键词检索制度原文")
    parser.add_argument("query", metavar="问题")
    parser.add_argument("--equal-weights", action="store_true", help="每个命中词记 1 分")
    args = parser.parse_args()

    results = retrieve(args.query, equal_weights=args.equal_weights)
    best = results[0]
    if best.score > 0:
        print(f"首位结果：{best.passage.reference}")
        print(best.passage.text)
    else:
        print("没有候选段落命中查询中的关键词。")

    print("\n候选排序（同分按输入顺序）：")
    for rank, result in enumerate(results, start=1):
        terms = "、".join(result.matched_terms) or "无"
        print(f"{rank}. {result.passage.reference} | {result.score} 分 | 命中：{terms}")


if __name__ == "__main__":
    main()
