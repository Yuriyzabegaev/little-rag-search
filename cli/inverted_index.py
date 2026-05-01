from collections import Counter, defaultdict
import math
import pickle
from pathlib import Path
from tokenizer import tokenize


def load_index() -> "InvertedIndex":
    index = InvertedIndex()
    try:
        index.load()
    except FileNotFoundError as e:
        print("Index files not found.")
        raise e
    return index


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = defaultdict(set)
        """A dictionary mapping tokens (strings) to sets of document IDs (integers)."""
        self.docmap: dict[int, list[str]] = dict()
        """A dictionary mapping document IDs to their full document objects."""
        self.term_frequencies: dict[int, Counter] = defaultdict(Counter)
        """A dictionary of document IDs to Counters."""

    def get_tf(self, doc_id: int, term: str) -> int:
        tokens = tokenize(term)
        if len(tokens) != 1:
            raise ValueError(f"Expected exactly one token, given: {term}")
        token = tokens[0]
        counter = self.term_frequencies[doc_id]
        return counter[token]

    def get_idf(self, term: str) -> float:
        tokens = tokenize(term)
        if len(tokens) != 1:
            raise ValueError(f"Expected exactly one token, given: {term}")
        token = tokens[0]

        term_match_doc_count = len(self.index[token])
        total_doc_count = len(self.docmap)
        idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
        return idf

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize(text)
        self.docmap[doc_id] = tokens
        counter = self.term_frequencies[doc_id]
        for token in tokens:
            self.index[token].add(doc_id)
            counter[token] += 1

    def get_documents(self, term: str) -> list[int]:
        document_ids = self.index[term.lower()]
        return sorted(list(document_ids))

    def build(self, movies: list[dict]) -> None:
        for movie in movies:
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']}")

    def save(self) -> None:
        path = Path("./cache")
        path.mkdir(exist_ok=True)
        with open(path / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open(path / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open(path / "term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

    def load(self) -> None:
        path = Path("./cache")
        try:
            with open(path / "index.pkl", "rb") as f:
                self.index = pickle.load(f)
            with open(path / "docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
            with open(path / "term_frequencies.pkl", "rb") as f:
                self.term_frequencies = pickle.load(f)
        except FileNotFoundError as e:
            raise e
