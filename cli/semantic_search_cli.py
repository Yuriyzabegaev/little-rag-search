#!/usr/bin/env python3

import argparse

from cli.lib.semantic_search import (
    ChunkedSemanticSearch,
    SemanticSearch,
    chunk_fixed_size,
    semantic_chunk,
)
from cli.lib.utils import load_movies


def verify_model():
    search = SemanticSearch()
    print(f"Model loaded: {search.model}")
    print(f"Max sequence length: {search.model.max_seq_length}")


def verify_embeddings():
    movies = load_movies()
    search = SemanticSearch()
    embeddings = search.load_or_create_embeddings(documents=movies)
    print(f"Number of docs:   {len(movies)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def embed_query_text_command(query: str):
    search = SemanticSearch()
    embedding = search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def chunk_fixed_size_command(query: str, chunk_size: int, overlap: int):
    chunks = chunk_fixed_size(query=query, chunk_size=chunk_size, overlap=overlap)
    print(f"Chunking {len(query)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")


def semantic_chunk_command(query: str, max_chunk_size: int, overlap: int):
    chunks = semantic_chunk(query=query, max_chunk_size=max_chunk_size, overlap=overlap)
    print(f"Semantically chunking {len(query)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")


def search_command(query: str, limit: int):
    search = SemanticSearch()
    movies = load_movies()
    search.load_or_create_embeddings(documents=movies)
    search_results = search.search(query=query, limit=limit)
    for i, result in enumerate(search_results):
        print(f"{i + 1}. {result['title']} (score: {result['score']:.4f})")
        print(f"  {result['description']}")


def embed_chunks_command():
    movies = load_movies()
    semantic_search = ChunkedSemanticSearch()
    semantic_search.load_or_create_chunk_embeddings(documents=movies)
    print(f"Generated {len(semantic_search.chunk_embeddings)} chunked embeddings")


def search_chunked_command(query: str, limit: int):
    movies = load_movies()
    semantic_search = ChunkedSemanticSearch()
    semantic_search.load_or_create_chunk_embeddings(documents=movies)
    results = semantic_search.search_chunks(query=query, limit=limit)
    for i, result in enumerate(results):
        print(f"\n{i + 1}. {result['title']} (score: {result['score']:.4f})")
        print(f"   {result['document']}...")


def initialize_parser():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the embeddings model")
    subparsers.add_parser("verify_embeddings", help="Verify embeddings")

    embed_query_parser = subparsers.add_parser("embed_query", help="Embed query")
    embed_query_parser.add_argument("query", type=str)

    search_parser = subparsers.add_parser("search", help="Do search")
    search_parser.add_argument("query", type=str)
    search_parser.add_argument(
        "--limit", type=int, help="Search limit", nargs="?", default=5
    )

    chunk_parser = subparsers.add_parser("chunk", help="Do chunks")
    chunk_parser.add_argument("query", type=str)
    chunk_parser.add_argument(
        "--chunk-size", type=int, help="Chunk size", nargs="?", default=200
    )
    chunk_parser.add_argument(
        "--overlap", type=int, help="Adds overlap", nargs="?", default=0
    )

    semantic_chunk_parser = subparsers.add_parser(
        "semantic_chunk", help="Do semantic chunks"
    )
    semantic_chunk_parser.add_argument("query", type=str)
    semantic_chunk_parser.add_argument(
        "--max-chunk-size", type=int, help="Chunk size", nargs="?", default=4
    )
    semantic_chunk_parser.add_argument(
        "--overlap", type=int, help="Adds overlap", nargs="?", default=0
    )

    subparsers.add_parser("embed_chunks", help="Embed chunks")

    search_chunked_parser = subparsers.add_parser(
        "search_chunked", help="Do chunked search"
    )
    search_chunked_parser.add_argument("query", type=str)
    search_chunked_parser.add_argument(
        "--limit", type=int, help="Search limit", nargs="?", default=5
    )

    return parser


def main():
    parser = initialize_parser()

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "verify_embeddings":
            verify_embeddings()
        case "embed_query":
            embed_query_text_command(args.query)
        case "search":
            search_command(args.query, limit=args.limit)
        case "chunk":
            chunk_fixed_size_command(
                args.query, chunk_size=args.chunk_size, overlap=args.overlap
            )
        case "semantic_chunk":
            semantic_chunk_command(
                args.query, max_chunk_size=args.max_chunk_size, overlap=args.overlap
            )
        case "embed_chunks":
            embed_chunks_command()
        case "search_chunked":
            search_chunked_command(args.query, limit=args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
