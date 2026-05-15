#!/usr/bin/env python3

import argparse
import re

from cli.lib.semantic_search import (
    SemanticSearch,
    embed_query_text,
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


def chunk_fixed_size(query: str, chunk_size: int, overlap: int):
    words = query.split()
    chunks = []
    num_chunks = (len(words) // chunk_size) + int((len(words) % chunk_size) != 0)
    for i in range(num_chunks):
        ch_start = max(0, i * chunk_size - overlap)
        ch_end = (i + 1) * chunk_size
        chunks.append(" ".join(words[ch_start:ch_end]))

    print(f"Chunking {len(query)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")


def semantic_chunk(query: str, max_chunk_size: int, overlap: int):
    sentencies = re.split(r"(?<=[.!?])\s+", query)
    chunks = []
    num_chunks = (len(sentencies) // max_chunk_size) + int(
        (len(sentencies) % max_chunk_size) != 0
    )
    for i in range(num_chunks):
        ch_start = max(0, i * max_chunk_size - overlap)
        ch_end = (i + 1) * max_chunk_size
        chunks.append(" ".join(sentencies[ch_start:ch_end]))

    print(f"Semantically chunking {len(query)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")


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


def initialize_parser():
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
    return parser


def main():
    parser = initialize_parser()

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
        case "chunk":
            chunk_fixed_size(
                args.query, chunk_size=args.chunk_size, overlap=args.overlap
            )
        case "semantic_chunk":
            semantic_chunk(
                args.query, max_chunk_size=args.max_chunk_size, overlap=args.overlap
            )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
