import argparse

from cli.lib.multimodal_search import MultimodalSearch, verify_image_embedding
from cli.lib.utils import load_movies


def image_search_command(image_path: str):
    movies = load_movies()
    search = MultimodalSearch(documents=movies)
    results = search.search_with_image(image_path=image_path)
    for i, result in enumerate(results):
        doc = result["doc"]
        print(f"{i + 1}. {doc['title']} (similarity: {result['score']:.3f})")
        print(f"    {doc['description'][:100]}")


def initialize_parser():
    parser = argparse.ArgumentParser(description="Multimodal search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_image_embedding_parser = subparsers.add_parser("verify_image_embedding")
    verify_image_embedding_parser.add_argument(
        "image_path", type=str, help="Image path"
    )

    image_search_parser = subparsers.add_parser("image_search")
    image_search_parser.add_argument("image_path", type=str, help="Image path")

    return parser


def main() -> None:
    parser = initialize_parser()

    args = parser.parse_args()

    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(image_path=args.image_path)
        case "image_search":
            image_search_command(image_path=args.image_path)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
