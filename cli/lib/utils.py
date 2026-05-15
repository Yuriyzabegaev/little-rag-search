import json

from cli.lib.types import Document


def load_movies() -> list[Document]:
    with open("data/movies.json", "r") as f:
        return json.load(f)["movies"]
