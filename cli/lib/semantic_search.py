import heapq
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, TypedDict

import numpy as np
from sentence_transformers import SentenceTransformer
from torch import Tensor

from cli.lib.types import Document

SCORE_RECISION = 4


class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: Optional[Tensor] = None
        self.documents: Optional[list[Document]] = None
        self.document_map = dict()

        self.cache_dir = Path("./cache")
        self.path_movie_embeddings = self.cache_dir / "movie_embeddings.npy"

    def search(self, query: str, limit: int):
        if self.embeddings is None or self.documents is None:
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )
        query_embedding = self.generate_embedding(query)

        heap_of_distances: list[tuple[float, int]] = []
        heapq.heapify(heap_of_distances)
        for i, doc_embedding in enumerate(self.embeddings):
            distance = cosine_similarity(query_embedding, doc_embedding)
            heapq.heappush(heap_of_distances, (-distance, i + 1))

        result: list = []
        for i in range(limit):
            neg_dist, doc_id = heapq.heappop(heap_of_distances)
            document = self.document_map[doc_id]
            result.append(
                {
                    "score": -neg_dist,
                    "title": document["title"],
                    "description": document["description"],
                }
            )
        return result

    def load_or_create_embeddings(self, documents: list[Document]):
        self.documents = documents
        for document in documents:
            doc_id = document["id"]
            self.document_map[doc_id] = document

        if self.path_movie_embeddings.exists():
            embeddings = np.load(self.path_movie_embeddings)
            if len(embeddings) == len(documents):
                self.embeddings = embeddings
                return embeddings
            else:
                print("bad embeddings length, need to rebuild")
        return self.build_embeddings(documents)

    def generate_embedding(self, text: str):
        if len(text) == 0 or text == " ":
            raise ValueError

        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[Document]):
        self.documents = documents

        names_and_descriptions = []
        for document in documents:
            doc_id = document["id"]
            self.document_map[doc_id] = document
            names_and_descriptions.append(
                f"{document['title']}: {document['description']}"
            )

        self.embeddings = self.model.encode(
            names_and_descriptions, show_progress_bar=True
        )
        np.save(self.path_movie_embeddings, self.embeddings)
        return self.embeddings


class ChunkMetadata(TypedDict):
    movie_idx: int
    """The index of the document in self.documents"""
    chunk_idx: int
    """The index of the chunk within the document"""
    total_chunks: int
    """The total number of chunks in the document"""


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: Optional[Tensor] = None
        self.chunk_metadata: Optional[list[ChunkMetadata]] = None
        self.path_chunked_embeddings = self.cache_dir / "chunk_embeddings.npy"
        self.path_chunk_metadata = self.cache_dir / "chunk_metadata.json"

    def build_chunk_embeddings(self, documents: list[Document]) -> Tensor:
        print("Building chunk embeddings...")
        self.documents = documents
        all_chunks: list[str] = []
        chunk_metadata: list[ChunkMetadata] = []
        for i, document in enumerate(documents):
            doc_id = document["id"]
            self.document_map[doc_id] = document

            if len(document["description"]) == 0:
                continue

            chunks = semantic_chunk(
                query=document["description"], max_chunk_size=4, overlap=1
            )
            all_chunks.extend(chunks)
            for j in range(len(chunks)):
                chunk_metadata.append(
                    {
                        "movie_idx": i,
                        "chunk_idx": j,
                        "total_chunks": len(chunks),
                    }
                )
        print(f"Embedding {len(all_chunks)} chunks...")
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata
        np.save(self.path_chunked_embeddings, self.chunk_embeddings)
        with open(self.path_chunk_metadata, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2
            )
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        for document in documents:
            doc_id = document["id"]
            self.document_map[doc_id] = document
        if self.path_chunked_embeddings.exists() and self.path_chunk_metadata.exists():
            embeddings = np.load(self.path_chunked_embeddings)

            with open(self.path_chunk_metadata, "r") as f:
                metadata_json = json.load(f)
            chunk_metadata = metadata_json["chunks"]
            total_chunks = metadata_json["total_chunks"]

            if len(embeddings) == len(chunk_metadata) == total_chunks:
                self.chunk_embeddings = embeddings
                self.chunk_metadata = chunk_metadata
                return embeddings
            else:
                print("bad embeddings length, need to rebuild")
        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10):
        assert self.chunk_embeddings is not None
        assert self.chunk_metadata is not None
        assert self.documents is not None

        embedded_query = self.generate_embedding(query)
        movie_scores: dict[int, float] = defaultdict(lambda: -2.0)

        for chunk, chunk_metadata in zip(self.chunk_embeddings, self.chunk_metadata):
            movie_idx = chunk_metadata["movie_idx"]
            current_score = movie_scores[movie_idx]
            new_score = cosine_similarity(embedded_query, chunk)
            if new_score > current_score:
                movie_scores[movie_idx] = new_score

        sorted_scores = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
        sorted_scores = sorted_scores[:limit]
        return [
            {
                "id": movie_idx + 1,
                "title": self.documents[movie_idx]["title"],
                "document": self.documents[movie_idx]["description"][:100],
                "score": round(score, SCORE_RECISION),
            }
            for movie_idx, score in sorted_scores
        ]


def cosine_similarity(vec1, vec2) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def chunk_fixed_size(query: str, chunk_size: int, overlap: int):
    words = query.split()
    chunks = []
    i = 0
    num_words = len(words)
    while i < num_words:
        new_words = words[i : i + chunk_size]
        if chunks and len(new_words) <= overlap:
            break
        chunks.append(" ".join(new_words))
        i += chunk_size - overlap
    return chunks


def semantic_chunk(
    query: str,
    max_chunk_size: int,
    overlap: int,
) -> list[str]:
    query = query.strip()
    if len(query) == 0:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", query)

    if len(sentences) == 1 and not sentences[0].endswith((".", "!", "?")):
        return [query]

    chunks = []
    i = 0
    n_sentences = len(sentences)
    while i < n_sentences:
        chunk_sentences = []
        for sentence in sentences[i : i + max_chunk_size]:
            sentence = sentence.strip()
            if len(sentence) == 0:
                continue
            chunk_sentences.append(sentence)

        if chunks and len(chunk_sentences) <= overlap:
            break
        chunks.append(" ".join(chunk_sentences))
        i += max_chunk_size - overlap

    return chunks
