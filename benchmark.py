import csv
import json
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from gptcache.embedding import Onnx
from cache import SemanticCache


THRESHOLDS = (0.80, 0.85, 0.90)
RESULTS = Path("results")


def latency_stats(values):
    if not values:
        return None

    return {
        "mean": round(mean(values), 3),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3)
    }


def summarize(rows, threshold):
    total = len(rows)
    hits = [row for row in rows if row["hit"]]
    misses = [row for row in rows if not row["hit"]]

    correct_hits = sum(row["correct_hit"] for row in rows)
    incorrect_hits = len(hits) - correct_hits

    categories = {}

    for category in sorted({row["category"] for row in rows}):
        subset = [
            row for row in rows
            if row["category"] == category
        ]

        categories[category] = {
            "requests": len(subset),
            "hits": sum(row["hit"] for row in subset),
            "correct_hits": sum(
                row["correct_hit"] for row in subset
            ),
            "incorrect_hits": sum(
                row["hit"] and not row["correct_hit"]
                for row in subset
            )
        }

    return {
        "cosine_similarity": threshold,
        "gptcache_threshold": (1 + threshold) / 2,
        "requests": total,
        "hits": len(hits),
        "misses": len(misses),
        "correct_hits": correct_hits,
        "incorrect_hits": incorrect_hits,
        "hit_rate_pct": round(len(hits) / total * 100, 2),
        "correct_hit_rate_pct": round(
            correct_hits / total * 100, 2
        ),
        "hit_precision_pct": round(
            correct_hits / len(hits) * 100, 2
        ) if hits else None,
        "lookup_latency_ms": latency_stats(
            [row["lookup_ms"] for row in rows]
        ),
        "hit_latency_ms": latency_stats(
            [row["lookup_ms"] for row in hits]
        ),
        "miss_latency_ms": latency_stats(
            [row["lookup_ms"] for row in misses]
        ),
        "insertion_latency_ms": latency_stats(
            [row["insert_ms"] for row in misses]
        ),
        "cache_processing_latency_ms": latency_stats(
            [row["total_ms"] for row in rows]
        ),
        "categories": categories
    }


def run_benchmark(workload, encoder, threshold):
    rows = []

    with SemanticCache(
        similarity=threshold,
        ttl=3600,
        encoder=encoder
    ) as cache:

        assert cache.count() == 0

        encoder.to_embeddings("Benchmark warm-up")

        for item in workload:
            start = perf_counter()

            response = cache.get(item["prompt"])

            lookup_ms = (perf_counter() - start) * 1000

            hit = response is not None
            correct_hit = hit and response == item["response"]

            insert_ms = 0.0

            if not hit:
                start = perf_counter()

                cache.put(
                    item["prompt"],
                    item["response"]
                )

                insert_ms = (perf_counter() - start) * 1000

            rows.append({
                "threshold": threshold,
                "id": item["id"],
                "category": item["category"],
                "intent": item["intent"],
                "prompt": item["prompt"],
                "expected_response": item["response"],
                "cached_response": response,
                "hit": hit,
                "correct_hit": correct_hit,
                "lookup_ms": round(lookup_ms, 3),
                "insert_ms": round(insert_ms, 3),
                "total_ms": round(lookup_ms + insert_ms, 3)
            })

            if len(rows) % 10 == 0:
                print(
                    f"Threshold {threshold:.2f}: "
                    f"{len(rows)}/{len(workload)} requests",
                    flush=True
                )

    return rows


def main():
    RESULTS.mkdir(exist_ok=True)

    workload = json.loads(
        Path("data/workload.json").read_text()
    )

    assert len(workload) == 50

    encoder = Onnx()

    all_rows = []
    summaries = []

    for threshold in THRESHOLDS:
        print(f"\nSimilarity threshold: {threshold:.2f}")

        rows = run_benchmark(
            workload, encoder, threshold
        )

        summary = summarize(rows, threshold)

        all_rows.extend(rows)
        summaries.append(summary)

        print(json.dumps(summary, indent=2))

    assert len(all_rows) == 150

    output = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "embedding_model": encoder.model,
            "embedding_dimension": encoder.dimension,
            "redis_version": "8.2.11"
        },
        "methodology": {
            "requests_per_threshold": len(workload),
            "response_source": "Predefined labelled responses",
            "live_llm_inference": False,
            "ttl_seconds": 3600
        },
        "summaries": summaries
    }

    (RESULTS / "benchmark.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )

    with (RESULTS / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(all_rows[0])
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nBenchmark completed.")
    print("Measured requests:", len(all_rows))
    print("Results: results/benchmark.json")
    print("Raw measurements: results/benchmark.csv")


if __name__ == "__main__":
    main()
