import argparse

from cli.lib.hybrid_search import HybridSearch
from cli.lib.utils import load_movies
from cli.llm import (
    citations_prompt,
    do_prompt,
    question_prompt,
    rag_prompt,
    summarize_prompt,
)


def rag_command(query: str):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    results = hybrid_search.rrf_search(query=query, k=60, limit=5)
    docs = [r["document"] for r in results.values()]

    print("Search Results:")
    for doc in docs:
        print(f"- {doc['title']}")

    prompt = rag_prompt(query=query, docs=docs)

    rag_response = do_prompt(prompt=prompt)
    print("RAG Response:")
    print(rag_response)


def summarize_command(query: str):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    results = hybrid_search.rrf_search(query=query, k=60, limit=5)
    docs = [r["document"] for r in results.values()]

    print("Search Results:")
    for doc in docs:
        print(f"- {doc['title']}")

    prompt = summarize_prompt(query=query, docs=docs)

    summary = do_prompt(prompt=prompt)
    print("LLM Summary:")
    print(summary)


def citations_command(query: str):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    results = hybrid_search.rrf_search(query=query, k=60, limit=5)
    docs = [r["document"] for r in results.values()]

    print("Search Results:")
    for doc in docs:
        print(f"- {doc['title']}")

    prompt = citations_prompt(query=query, docs=docs)

    summary = do_prompt(prompt=prompt)
    print("LLM Answer:")
    print(summary)


def question_command(query: str):
    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    results = hybrid_search.rrf_search(query=query, k=60, limit=5)
    docs = [r["document"] for r in results.values()]

    print("Search Results:")
    for doc in docs:
        print(f"- {doc['title']}")

    prompt = question_prompt(query=query, docs=docs)

    summary = do_prompt(prompt=prompt)
    print("Answer:")
    print(summary)


def initialize_parser():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Perform search and summarize results with LLM"
    )
    summarize_parser.add_argument("query", type=str, help="Search query for RAG")

    citation_parser = subparsers.add_parser(
        "citations",
        help="Perform RAG search and cite found documents in the LLM answer",
    )
    citation_parser.add_argument("query", type=str, help="Search query for RAG")
    citation_parser.add_argument("--limit", type=int, default=5)

    question_parser = subparsers.add_parser(
        "question",
        help="Perform search and answer the user question",
    )
    question_parser.add_argument("query", type=str, help="Search query for RAG")
    question_parser.add_argument("--limit", type=int, default=5)

    return parser


def main() -> None:
    parser = initialize_parser()

    args = parser.parse_args()

    match args.command:
        case "rag":
            rag_command(query=args.query)
        case "summarize":
            summarize_command(query=args.query)
        case "citations":
            citations_command(query=args.query)
        case "question":
            question_command(query=args.query)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
