import argparse

from cli.lib.hybrid_search import HybridSearch
from cli.lib.utils import load_movies
from cli.llm import do_prompt, rag_prompt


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            rag_command(query=args.query)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
