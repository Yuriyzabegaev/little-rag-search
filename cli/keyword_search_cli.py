import argparse
import json
import string

from nltk.stem import PorterStemmer


with open("data/stopwords.json", "r") as f:
    STOPWORDS = set(f.read().split("\n"))

stemmer = PorterStemmer()


def remove_punctuation(orig: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return orig.translate(table)


def tokenize(orig: str) -> list[str]:
    tokens = remove_punctuation(orig).split(" ")
    return [
        stemmer.stem(t, to_lowercase=True)
        for t in tokens
        if len(t) and t not in STOPWORDS
    ]


def check_partial_match(query: set[str], movie_title: list[str]) -> bool:
    for q_token in query:
        for m_token in movie_title:
            if q_token in m_token:
                return True
    return False


def search_exact_match_title(query: str, limit: int = 5) -> list[str]:
    with open("data/movies.json", "r") as f:
        movies = json.load(f)["movies"]

    original_query = query
    query_tokens = set(tokenize(query))

    matches = []
    for movie in movies:
        movie_title: str = movie["title"]
        movie_title_tokens = tokenize(movie_title)
        if check_partial_match(query_tokens, movie_title_tokens) > 0:
            matches.append(movie_title)
            if len(matches) >= limit:
                break
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            print("Searching for:", args.query)
            matches = search_exact_match_title(args.query)
            for i, match in enumerate(matches):
                print(i + 1, match)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
