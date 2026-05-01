import argparse
import json

from inverted_index import InvertedIndex, load_index
from tokenizer import tokenize


def search(
    movies: list, index: InvertedIndex, query: str, limit: int = 5
) -> list[tuple[int, str]]:
    query_tokens = tokenize(query)

    matches = []
    for token in query_tokens:
        doc_ids = index.get_documents(token)
        for doc_id in doc_ids:
            movie_title: str = movies[doc_id - 1]["title"]
            matches.append((doc_id, movie_title))
            if len(matches) >= limit:
                return matches
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequencies")
    tf_parser.add_argument("doc_id", type=int, help="Document id")
    tf_parser.add_argument("term", type=str, help="Term to count")

    idf_parser = subparsers.add_parser(
        "idf", help="Computes the inverted document frequency score"
    )
    idf_parser.add_argument("term", type=str, help="Term to compute idf for")

    args = parser.parse_args()

    with open("data/movies.json", "r") as f:
        movies = json.load(f)["movies"]

    match args.command:
        case "search":
            print("Searching for:", args.query)
            index = load_index()
            matches = search(movies=movies, index=index, query=args.query)
            for id, name in matches:
                print(id, name)
        case "build":
            print("Building index...")
            index = InvertedIndex()
            index.build(movies)
            index.save()
        case "tf":
            index = load_index()
            result = index.get_tf(doc_id=args.doc_id, term=args.term)
            print(result)
        case "idf":
            index = load_index()
            idf = index.get_idf(term=args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
