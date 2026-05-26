import argparse
import mimetypes
import os

from google import genai
from google.genai import types

from cli.lib.hybrid_search import HybridSearch
from cli.lib.utils import load_movies
from cli.llm import do_prompt


def describe_image(query: str, image_path: str):
    api_key = os.environ["GEMINI_API_KEY"]

    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"

    with open(image_path, "rb") as f:
        image = f.read()

    client = genai.Client(api_key=api_key)

    system_prompt = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""

    parts = [
        system_prompt,
        types.Part.from_bytes(data=image, mime_type=mime),
        query.strip(),
    ]

    resp = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=parts,
    )
    print(f"Rewritten query: {resp.text.strip()}")
    if resp.usage_metadata is not None:
        print(f"Total tokens:    {resp.usage_metadata.total_token_count}")


def initialize_parser():
    parser = argparse.ArgumentParser(description="Describe image and do the search")
    parser.add_argument("--image", type=str, help="The path to an image file")
    parser.add_argument("--query", type=str, help="Query to do the search based on")
    return parser


def main() -> None:
    parser = initialize_parser()

    args = parser.parse_args()

    describe_image(query=args.query, image_path=args.image)


if __name__ == "__main__":
    main()
