import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

from cli.lib.tokenizer import tokenize
from cli.lib.types import Document

BM25_K1 = 1.5
BM25_B = 0.75


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = defaultdict(set)
        """A dictionary mapping tokens (strings) to sets of document IDs (integers)."""
        self.docmap: dict[int, list[str]] = dict()
        """A dictionary mapping document IDs to their full document objects."""
        self.term_frequencies: dict[int, Counter] = defaultdict(Counter)
        """A dictionary of document IDs to Counters."""
        self.doc_lengths: dict[int, int] = dict()

        self.cache_dir = Path("./cache")
        self.path_index = self.cache_dir / "index.pkl"
        self.path_docindex = self.cache_dir / "docmap.pkl"
        self.path_term_frequencies = self.cache_dir / "term_frequencies.pkl"
        self.path_doc_lengths = self.cache_dir / "doc_lengths.pkl"

    def get_tf(self, doc_id: int, term: str) -> int:
        token = get_single_token(term)
        counter = self.term_frequencies[doc_id]
        return counter[token]

    def get_bm25_tf(
        self,
        doc_id: int,
        term: str,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> float:
        # Length normalization factor
        doc_length = self.doc_lengths.get(doc_id, 0)
        avg_doc_length = self.__get_avg_doc_length()
        length_norm = 1 - b + b * (doc_length / avg_doc_length)

        # Apply to term frequency
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id=doc_id, term=term)
        bm25_idf = self.get_bm25_idf(term=term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int) -> dict[int, float]:
        query_tokens = tokenize(query)
        scores: dict[int, float] = dict()
        for doc_id in self.docmap:
            doc_score = 0.0
            for query_token in query_tokens:
                doc_score += self.bm25(
                    doc_id=doc_id,
                    term=query_token,
                )
            scores[doc_id] = doc_score
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        return dict(sorted_scores)

    def get_idf(self, term: str) -> float:
        token = get_single_token(term)
        term_match_doc_count = len(self.index.get(token, set()))
        total_doc_count = len(self.docmap)
        idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
        return idf

    def get_bm25_idf(self, term: str) -> float:
        token = get_single_token(term)
        df = len(self.index.get(token, set()))
        N = len(self.docmap)
        return math.log((N - df + 0.5) / (df + 0.5) + 1)

    def get_tfidf(self, doc_id: int, term: str) -> float:
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize(text)
        self.doc_lengths[doc_id] = len(tokens)
        self.docmap[doc_id] = tokens
        counter = self.term_frequencies[doc_id]
        for token in tokens:
            self.index[token].add(doc_id)
            counter[token] += 1

    def __get_avg_doc_length(self) -> float:
        num_docs = len(self.doc_lengths)
        if num_docs == 0:
            return 0.0
        count = sum(self.doc_lengths.values())
        return count / num_docs

    def get_documents(self, term: str) -> list[int]:
        document_ids = self.index[term.lower()]
        return sorted(list(document_ids))

    def build(self, movies: list[Document]) -> None:
        for movie in movies:
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']}")

    def save(self) -> None:
        self.cache_dir.mkdir(exist_ok=True)
        with open(self.path_index, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.path_docindex, "wb") as f:
            pickle.dump(self.docmap, f)
        with open(self.path_term_frequencies, "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.path_doc_lengths, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self) -> None:
        try:
            with open(self.path_index, "rb") as f:
                self.index = pickle.load(f)
            with open(self.path_docindex, "rb") as f:
                self.docmap = pickle.load(f)
            with open(self.path_term_frequencies, "rb") as f:
                self.term_frequencies = pickle.load(f)
            with open(self.path_doc_lengths, "rb") as f:
                self.doc_lengths = pickle.load(f)
        except FileNotFoundError as e:
            raise e


def load_index() -> "InvertedIndex":
    index = InvertedIndex()
    try:
        index.load()
    except FileNotFoundError as e:
        print("Index files not found.")
        raise e
    return index


def get_single_token(term: str) -> str:
    tokens = tokenize(term)
    if len(tokens) != 1:
        raise ValueError(f"Expected exactly one token, given: {term}")
    return tokens[0]


def search(
    movies: list[Document], index: InvertedIndex, query: str, limit: int = 5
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
