import json
from time import sleep

from sentence_transformers import CrossEncoder

from cli.llm import do_prompt, rerank_batch_prompt, rerank_individual_prompt


def rerank_individual(query: str, results: dict) -> dict:
    for i, result in enumerate(results.values()):
        if i > 0:
            sleep(10)
        doc = result["document"]
        prompt = rerank_individual_prompt(query=query, doc=doc)

        resp = do_prompt(prompt=prompt)
        try:
            new_score = float(resp)
            assert 0 <= new_score <= 10.0
        except Exception as e:
            raise RuntimeError("Could not parse llm output") from e
        print(f"Reranked individually {doc['title']}: {new_score}")
        result["reranked_score"] = new_score
    return dict(
        sorted(results.items(), reverse=True, key=lambda x: x[1]["reranked_score"])
    )


def rerank_batch(query: str, results: dict) -> dict:
    prompt = rerank_batch_prompt(
        query=query, docs=[r["document"] for r in results.values()]
    )
    resp = do_prompt(prompt=prompt)
    try:
        ids = json.loads(resp)
    except Exception as e:
        raise RuntimeError("Could not parse LLM output") from e
    for rank, id_ in enumerate(ids):
        if id_ not in results:
            raise RuntimeError(f"LLM hallucinated nonexising doc id: {id_}.")
        results[id_]["reranked_rank"] = rank
    return dict(
        sorted(results.items(), key=lambda x: x[1].get("reranked_rank", len(ids)))
    )


def rerank_cross_encoder(query: str, results: dict) -> dict:
    pairs: list[str] = list()
    for result in results.values():
        doc = result["document"]
        pairs.append([query, f"{doc['title']} - {doc['description']}"])

    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")

    scores = cross_encoder.predict(pairs)
    for result, score in zip(results.values(), scores):
        result["cross_encoder_score"] = score

    return dict(
        sorted(results.items(), reverse=True, key=lambda x: x[1]["cross_encoder_score"])
    )
