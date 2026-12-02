# LLM Semantic Caching

An implementation and evaluation of semantic caching using GPTCache and Redis Vector Search, covering embedding-based retrieval, similarity thresholds, cache staleness, measured hit rates and latency, and modeled cost trade-offs.

## Technology Stack

Python 3.10.12 · GPTCache 0.1.44 · Redis 8.2.11 · ONNX Runtime 1.23.2 · SQLite · Docker Compose

## Implementation and Validation

- Integrated GPTCache with Redis Vector Search using a FLAT index and cosine distance.
- Generated 768-dimensional embeddings locally using ONNX Runtime.
- Implemented configurable similarity thresholds, isolated cache namespaces, TTL expiration and explicit invalidation.
- Validated exact matches, semantic matches and negative-match rejection.
- Executed 150 benchmark requests across three thresholds using 50 labelled IT support requests.
- Verified benchmark measurements and response correctness against workload labels.

## Benchmark Results

| Similarity | Hits | Incorrect hits | Hit rate | Precision | Mean lookup | P95 lookup |
|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 15 | 3 | 30% | 80% | 541.51 ms | 573.94 ms |
| 0.85 | 11 | 0 | 22% | 100% | 554.42 ms | 629.73 ms |
| 0.90 | 11 | 0 | 22% | 100% | 598.72 ms | 808.50 ms |

Threshold 0.90 is retained as the conservative default. Both 0.85 and 0.90 produced no incorrect matches on the evaluated workload.

## Latency and Cost Trade-offs

Cost estimates assume 10,000 monthly requests, $0.005 per inference request, $0.0001 variable cache cost per request and $10 monthly cache infrastructure cost. The uncached baseline is $50 per month.

| Similarity | Correct hit rate | Break-even latency | Estimated cost | Estimated savings |
|---:|---:|---:|---:|---:|
| 0.80 | 24% | 3.89 s | $49 | $1 |
| 0.85 | 22% | 4.53 s | $50 | $0 |
| 0.90 | 22% | 4.87 s | $50 | $0 |

At the default threshold, downstream inference must exceed approximately 4.87 seconds to provide a modeled latency benefit. Neither stricter threshold produced projected net cost savings.

The estimates assume incorrect hits can be detected and replaced with fresh inference, excluding detection and correction overhead.

## When Semantic Caching Helps vs Hurts

| Helps | Hurts |
|---|---|
| Repeated requests with stable responses | Similar wording with different intentions |
| Slow or expensive inference | Fast or inexpensive inference |
| FAQs and technical documentation | Frequently changing information |
| Reusable knowledge-based responses | Personalized or transactional requests |
| High correct hit rates | Low response reusability |

At thresholds 0.85 and 0.90, semantic retrieval provided only one additional correct hit beyond the ten theoretical exact-match hits, indicating limited semantic reuse on the evaluated workload.

## Execution Evidence

### Actual Integration Measurements

![Integration measurements](evidence/01-integration-measurements.png)

Successful GPTCache initialization, Redis vector storage, semantic retrieval, negative-match rejection and SQLite response retrieval.

### TTL and Invalidation Validation

![TTL and invalidation validation](evidence/02-ttl-invalidation-validation.png)

Successful cache retrieval, TTL assignment, expiration and explicit invalidation.

### Actual Benchmark Results

![Benchmark results](evidence/03-benchmark-results.png)

Recorded benchmark execution across three similarity thresholds.

## Setup and Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
docker compose up -d --wait
```

Validate the implementation:

```bash
python -m pip check
python tests/validate_stack.py
PYTHONPATH=. python tests/validate_cache.py
```

Run the benchmark:

```bash
python benchmark.py
```

The embedding model is downloaded during initial execution.

Cleanup:

```bash
docker compose down
```

## Limitations

- Evaluation used a small, manually labelled workload with one sequential run per threshold and local CPU-based embeddings on WSL2.
- Cache operations were measured using predefined responses; live inference performance and actual billing were not evaluated. Cost and inference break-even estimates are modeled.
- GPTCache and Redis were evaluated as an integrated stack. The exact-match baseline was theoretical.
- Cache persistence across application restarts was not implemented. Concurrent workloads and production-scale performance were not evaluated.
- Expired and invalidated SQLite records remain until cleanup. Runtime correctness detection and context-aware retrieval filtering were not implemented.

## Documentation and Evidence

- [Research report](REPORT.md)
- [Benchmark summary](results/benchmark.json)
- [Raw benchmark measurements](results/benchmark.csv)
- [Benchmark consistency validation](results/benchmark-validation.txt)
- [Integration validation](results/stack-validation.txt)
- [Cache validation](results/cache-validation.txt)