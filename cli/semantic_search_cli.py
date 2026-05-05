#!/usr/bin/env python3

import argparse

from utils import load_movies
from lib.semantic_search import (
    SemanticSearch,
    verify_model,
    verify_embeddings,
    embed_query_text,
)


def embed_text(text: str):
    search = SemanticSearch()
    embedding = search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def search(query: str, limit: int):
    search = SemanticSearch()
    movies = load_movies()
    search.load_or_create_embeddings(documents=movies)
    search_results = search.search(query=query, limit=limit)
    for i, result in enumerate(search_results):
        print(f"{i + 1}. {result['title']} (score: {result['score']:.4f})")
        print(f"  {result['description']}")


def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the embeddings model")
    subparsers.add_parser("verify_embeddings", help="Verify embeddings")

    embed_text_parser = subparsers.add_parser("embed_text", help="Embed text")
    embed_text_parser.add_argument("text", type=str)

    embed_query_parser = subparsers.add_parser("embed_query", help="Embed query")
    embed_query_parser.add_argument("query", type=str)

    search_parser = subparsers.add_parser("search", help="Do search")
    search_parser.add_argument("query", type=str)
    search_parser.add_argument(
        "--limit", type=int, help="Search limit", nargs="?", default=5
    )

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "verify_embeddings":
            verify_embeddings()
        case "embed_text":
            embed_text(args.text)
        case "embed_query":
            embed_query_text(args.query)
        case "search":
            search(args.query, limit=args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
