from collections import defaultdict
import os

import numpy as np

from cli.lib.keyword_search import InvertedIndex
from cli.lib.semantic_search import ChunkedSemanticSearch


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.path_index):
            self.idx.build()
            self.idx.save()
        self.idx.load()

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self.idx.bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(
            query=query, limit=limit * 500
        )

        bm25_doc_ids = bm25_results.keys()
        bm25_scores = normalize_scores(list(bm25_results.values()))

        semantic_doc_ids = [x["id"] for x in semantic_results]
        semantic_scores = normalize_scores([x["score"] for x in semantic_results])

        all_scores = defaultdict(lambda: {"keyword_score": 0, "semantic_score": 0})
        for doc_id, score in zip(bm25_doc_ids, bm25_scores):
            all_scores[doc_id]["keyword_score"] = score

        for doc_id, score in zip(semantic_doc_ids, semantic_scores):
            all_scores[doc_id]["semantic_score"] = score

        for doc_id, score_dict in all_scores.items():
            score_dict["hybrid_score"] = hybrid_score(
                bm25_score=score_dict["keyword_score"],
                semantic_score=score_dict["semantic_score"],
                alpha=alpha,
            )
            score_dict["document"] = self.semantic_search.document_map[doc_id]

        sorted_score = sorted(
            all_scores.items(), reverse=True, key=lambda elem: elem[1]["hybrid_score"]
        )
        return dict(sorted_score[:limit])

    def rrf_search(self, query: str, k: int, limit: int = 10):
        bm25_results = self.idx.bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(
            query=query, limit=limit * 500
        )
        all_ranks = defaultdict(lambda: {})
        for i, doc_id in enumerate(bm25_results.keys()):
            all_ranks[doc_id]["keyword_rank"] = i

        for i, semantic_result in enumerate(semantic_results):
            all_ranks[semantic_result["id"]]["semantic_rank"] = i

        for doc_id, rank_dict in all_ranks.items():
            rrf_score_ = 0
            if "keyword_rank" in rank_dict:
                rrf_score_ += rrf_score(rank=rank_dict["keyword_rank"], k=k)
            if "semantic_rank" in rank_dict:
                rrf_score_ += rrf_score(rank=rank_dict["semantic_rank"], k=k)
            rank_dict["rrf_score"] = rrf_score_
            rank_dict["document"] = self.semantic_search.document_map[doc_id]

        all_ranks = sorted(
            all_ranks.items(), reverse=True, key=lambda elem: elem[1]["rrf_score"]
        )
        return dict(all_ranks[:limit])


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60):
    return 1 / (k + rank)


def normalize_scores(values: list[float]) -> list[float]:
    if len(values) == 0:
        return []
    values = np.array(values)
    min_val = min(values)
    max_val = max(values)
    if abs(min_val - max_val) < 1e-10:
        values[:] = 1
        return values.tolist()
    return ((values - min_val) / (max_val - min_val)).tolist()
