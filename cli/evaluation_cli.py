import argparse
import json

from cli.lib.hybrid_search import HybridSearch
from cli.lib.utils import load_movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit
    print(f"k={limit}")

    with open("data/golden_dataset.json", "r") as f:
        golden_dataset = json.load(f)

    movies = load_movies()
    hybrid_search = HybridSearch(documents=movies)

    for case in golden_dataset["test_cases"]:
        query = case["query"]
        relevant_titles = case["relevant_docs"]

        results = hybrid_search.rrf_search(query=query, k=60, limit=limit)
        found_titles = [r["document"]["title"] for r in results.values()]

        num_found_relevant = 0
        for title in relevant_titles:
            if title in found_titles:
                num_found_relevant += 1

        precision = num_found_relevant / len(found_titles)
        recall = num_found_relevant / len(relevant_titles)
        f1_score = 2 * precision * recall / (precision + recall)

        print(f"\n- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1_score:.4f}")
        print(f"  - Retrieved: {found_titles}")
        print(f"  - Relevant: {relevant_titles}")


if __name__ == "__main__":
    main()
