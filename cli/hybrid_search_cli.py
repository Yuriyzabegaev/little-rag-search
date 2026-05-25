import argparse
from time import sleep
from typing import Literal, Optional


from cli.lib.hybrid_search import HybridSearch, normalize_scores
from cli.lib.types import Document
from cli.lib.utils import load_movies
from cli.llm import (
    enhance_extend_prompt,
    enhance_rewrite_prompt,
    enhance_spell_prompt,
    do_prompt,
    rerank_individual_prompt,
)


def normalize_command(values: list[float]) -> list[float]:
    normalized_scores = normalize_scores(values)
    for score in normalized_scores:
        print(f"* {score:.3f}")


def weighted_search_command(query: str, alpha: float, limit: int):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)
    results = hybrid_search.weighted_search(query=query, alpha=alpha, limit=limit)
    for i, result in enumerate(results.values()):
        title = result["document"]["title"]
        description = result["document"]["description"]
        print(f"{i + 1}. {title}")
        print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
        print(
            f"  BM25: {result['keyword_score']:.3f}, Semantic: {result['semantic_score']:.3f}"
        )
        print(f"  {description[:100]}")


def enhance_query(query: str, method: Literal["spell", "rewrite", "expand"]):
    if method == "spell":
        prompt = enhance_spell_prompt(query=query)

    elif method == "rewrite":
        prompt = enhance_rewrite_prompt(query=query)

    elif method == "expand":
        prompt = enhance_extend_prompt(query=query)
    else:
        raise NotImplementedError(method)

    resp = do_prompt(prompt=prompt)
    print(f"Enhanced query ({method}): '{query}' -> '{resp}'\n")

    return resp


def rerank_individual(query: str, doc: Document) -> float:
    prompt = rerank_individual_prompt(query=query, doc=doc)

    resp = do_prompt(prompt=prompt)
    try:
        new_score = float(resp)
        assert 0 <= new_score <= 10.0
    except Exception as e:
        raise RuntimeError("Could not rerank") from e
    print(f"Reranked individually {doc['title']}: {new_score}")
    return new_score


def rrf_search_command(
    query: str,
    k: float,
    limit: int,
    enhance: Optional[Literal["spell", "rewrite", "expand"]],
    rerank: Optional[Literal["individual"]],
):
    if enhance is not None:
        query = enhance_query(query=query, method=enhance)
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    original_limit = limit
    if rerank == "individual":
        limit *= 5

    results = hybrid_search.rrf_search(query=query, k=k, limit=limit)

    if rerank == "individual":
        for i, result in enumerate(results.values()):
            if i > 0:
                sleep(10)
            reranked_score = rerank_individual(query=query, doc=result["document"])
            result["reranked_score"] = reranked_score
        results = dict(
            sorted(results.items(), reverse=True, key=lambda x: x[1]["reranked_score"])
        )

    for i, result in enumerate(list(results.values())[:original_limit]):
        title = result["document"]["title"]
        description = result["document"]["description"]
        print(f"{i + 1}. {title}")
        if rerank is not None:
            print(f"  Re-rank Score: {result['reranked_score']:.3f}/10")
        print(f"  RRF Score: {result['rrf_score']:.3f}")
        print(
            f"  BM25 Rank: {result['keyword_rank']}, Semantic Rank: {result['semantic_rank']}"
        )
        print(f"  {description[:100]}")


def initialzie_parser():
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize scores")
    normalize_parser.add_argument("values", type=float, nargs="*")

    weighted_search_parser = subparsers.add_parser(
        "weighted-search", help="Weighted search"
    )
    weighted_search_parser.add_argument("query", type=str)
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5)
    weighted_search_parser.add_argument("--limit", type=int, default=5)

    rrf_search_parser = subparsers.add_parser("rrf-search", help="RRF search")
    rrf_search_parser.add_argument("query", type=str)
    rrf_search_parser.add_argument("--k", type=int, default=60)
    rrf_search_parser.add_argument("--limit", type=int, default=5)
    rrf_search_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    rrf_search_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual"],
        help="Query reranking method",
    )

    return parser


def main() -> None:
    parser = initialzie_parser()
    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalize_command(values=args.values)
        case "weighted-search":
            weighted_search_command(
                query=args.query, alpha=args.alpha, limit=args.limit
            )
        case "rrf-search":
            rrf_search_command(
                query=args.query,
                k=args.k,
                limit=args.limit,
                enhance=args.enhance,
                rerank=args.rerank_method,
            )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
