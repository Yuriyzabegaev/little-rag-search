import heapq
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from torch import Tensor

from cli.lib.types import Document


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


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: Optional[Tensor] = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents: list[Document]) -> None:
        self.build_embeddings(documents=documents)
        chunk_embeddings: list[str] = []
        chunk_metadata: list[dict] = []
        for document in documents:
            pass
        # self.documents = documents
        # self.document_map = None


def embed_query_text(query: str):
    search = SemanticSearch()
    embedding = search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)
