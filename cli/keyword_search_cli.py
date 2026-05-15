#!/usr/bin/env python3
import argparse

from cli.lib.inverted_index import search
from cli.lib.utils import load_movies
from cli.lib.inverted_index import InvertedIndex, load_index, BM25_K1, BM25_B


def search_command(query: str):
    print("Searching for:", query)
    movies = load_movies()
    index = load_index()
    matches = search(movies=movies, index=index, query=query)
    for id, name in matches:
        print(id, name)


def build_command():
    print("Building index...")
    movies = load_movies()
    index = InvertedIndex()
    index.build(movies)
    index.save()


def tf_command(doc_id: int, term: str):
    index = load_index()
    result = index.get_tf(doc_id=doc_id, term=term)
    print(result)


def idf_command(term: str):
    index = load_index()
    idf = index.get_idf(term=term)
    print(f"Inverse document frequency of '{term}': {idf:.2f}")


def tfidf_command(doc_id: int, term: str):
    index = load_index()
    tf_idf = index.get_tfidf(doc_id=doc_id, term=term)
    print(f"TF-IDF score of '{term}' in document '{doc_id}': {tf_idf:.2f}")


def bm25_idf_command(term: str) -> None:
    index = load_index()
    bm25idf = index.get_bm25_idf(term=term)
    print(f"BM25 IDF score of '{term}': {bm25idf:.2f}")


def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> None:
    index = load_index()
    bm25tf = index.get_bm25_tf(doc_id=doc_id, term=term, k1=k1, b=b)
    print(f"BM25 TF score of '{term}' in document '{doc_id}': {bm25tf:.2f}")


def bm25_search_command(query: str, limit: int) -> None:
    movies = load_movies()
    index = load_index()
    bm25_scores = index.bm25_search(query=query, limit=limit)
    for i, (doc_id, score) in enumerate(bm25_scores.items()):
        print(f"{i + 1}. ({doc_id}) {movies[doc_id - 1]['title']} - Score: {score:.2f}")


def initialize_parser():
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build inverted index")

    tf_parser = subparsers.add_parser("tf", help="Computes tf")
    tf_parser.add_argument("doc_id", type=int, help="Document id")
    tf_parser.add_argument("term", type=str, help="Term to compute tf for")

    idf_parser = subparsers.add_parser(
        "idf", help="Computes the inverted document frequency score"
    )
    idf_parser.add_argument("term", type=str, help="Term to compute idf for")

    tfidf_parser = subparsers.add_parser("tfidf", help="Computes tf-idf")
    tfidf_parser.add_argument("doc_id", type=int, help="Document id")
    tfidf_parser.add_argument("term", type=str, help="Term to compute tf-idf for")

    bm25idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )

    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "limit", type=int, help="Search limit", nargs="?", default=5
    )
    return parser


def main() -> None:
    parser = initialize_parser()
    args = parser.parse_args()

    match args.command:
        case "search":
            search_command(query=args.query)
        case "build":
            build_command()
        case "tf":
            tf_command(doc_id=args.doc_id, term=args.term)
        case "idf":
            idf_command(term=args.term)
        case "tfidf":
            tfidf_command(doc_id=args.doc_id, term=args.term)
        case "bm25idf":
            bm25_idf_command(args.term)
        case "bm25tf":
            bm25_tf_command(doc_id=args.doc_id, term=args.term, k1=args.k1, b=args.b)
        case "bm25search":
            bm25_search_command(query=args.query, limit=args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
