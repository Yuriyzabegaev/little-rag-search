import argparse

from cli.lib.hybrid_search import normalize_scores, HybridSearch
from cli.lib.utils import load_movies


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


def rrf_search_command(query: str, k: float, limit: int):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)
    results = hybrid_search.rrf_search(query=query, k=k, limit=limit)
    for i, result in enumerate(results.values()):
        title = result["document"]["title"]
        description = result["document"]["description"]
        print(f"{i + 1}. {title}")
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
            rrf_search_command(query=args.query, k=args.k, limit=args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
