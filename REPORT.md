# Semantic Caching for LLM Applications

## 1. Overview

This project evaluates semantic caching using GPTCache and Redis Vector Search, focusing on embedding-based retrieval, similarity thresholds, staleness, latency and cost trade-offs.

A minimal cache was implemented and tested on 50 labelled IT support requests across three similarity thresholds.

## 2. Embedding-Based Cache Keys

Traditional caching requires identical request keys. Semantic caching represents requests as numerical vectors and retrieves responses associated with similar requests.

The implementation uses:

- GPTCache for cache management and similarity evaluation.
- Redis Vector Search with a FLAT index and cosine distance.
- GPTCache/paraphrase-albert-onnx for local 768-dimensional embeddings.
- ONNX Runtime for CPU-based embedding generation.
- SQLite for cached responses and metadata.

GPTCache provides cache orchestration, while Redis provides vector storage, similarity search and native key expiration. Their performance was not compared independently.

Applications should also consider user context, model versions and knowledge-base versions when retrieving cached responses.

## 3. Similarity Thresholds

Redis calculates cosine distance as:

    cosine_distance = 1 - cosine_similarity

With the selected GPTCache distance evaluator:

    GPTCache threshold = (1 + target_cosine_similarity) / 2

| Cosine similarity | GPTCache threshold |
|---:|---:|
| 0.80 | 0.900 |
| 0.85 | 0.925 |
| 0.90 | 0.950 |

Preliminary embedding measurements relative to the Docker restart request:

| Request comparison | Cosine similarity |
|---|---:|
| Exact repetition | 1.000000 |
| Restart paraphrase | 0.966524 |
| Container deletion | 0.818706 |
| Email password reset | 0.131641 |

Relaxed thresholds increase matching tolerance but may return responses for different intentions. Stricter thresholds reduce this risk but may reject valid paraphrases.

## 4. Staleness and Invalidation

The implementation uses Redis TTL and explicit invalidation to limit the reuse of outdated responses.

Functional testing confirmed:

- Successful retrieval before expiration.
- Cache miss after a five-second TTL.
- Successful explicit invalidation.

Cache lookups do not refresh the TTL by design.

Expired Redis vectors are no longer searchable, but their SQLite records remain until cache cleanup.

TTL limits the reuse period but does not guarantee freshness. Longer-lived applications require coordinated cleanup and invalidation when source information changes.

## 5. Benchmark Methodology and Results

The workload contains 50 manually labelled IT support requests:

- 10 initial requests.
- 10 exact repetitions.
- 20 semantic paraphrases.
- 5 hard negatives.
- 5 unrelated requests.

Each threshold was evaluated once using the same request order and a fresh cache, producing 150 measured requests.

Predefined responses were stored on misses. Python's `perf_counter()` measured lookup and insertion latency, excluding model initialization.

| Similarity | Hits | Misses | Correct hits | Incorrect hits | Hit rate | Precision |
|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 15 | 35 | 12 | 3 | 30% | 80% |
| 0.85 | 11 | 39 | 11 | 0 | 22% | 100% |
| 0.90 | 11 | 39 | 11 | 0 | 22% | 100% |

Hit rate represents the proportion of requests served from the cache. Precision represents the proportion of cache hits returning the expected response.

### Latency Measurements

All values are measured in milliseconds.

| Similarity | Mean lookup | P50 lookup | P95 lookup | Mean insertion | Mean processing |
|---:|---:|---:|---:|---:|---:|
| 0.80 | 541.511 | 532.939 | 573.939 | 561.408 | 934.497 |
| 0.85 | 554.415 | 546.453 | 629.730 | 566.964 | 996.647 |
| 0.90 | 598.720 | 573.930 | 808.504 | 607.073 | 1072.236 |

Processing latency includes lookup and insertion on cache misses.

### Incorrect Cache Matches

Three incorrect responses occurred at threshold 0.80.

| Request | Expected command | Retrieved command |
|---|---|---|
| Linux memory usage | `free -h` | `df -h` |
| Repeated memory usage request | `free -h` | `df -h` |
| Docker container deletion | `docker rm` | `docker restart` |

The initial incorrect memory usage match prevented the correct response from being stored, resulting in another incorrect hit when the request was repeated.

Increasing the threshold to 0.85 and 0.90 eliminated the observed incorrect matches, while the hit rate decreased from 30% to 22%.

The recorded measurements and workload labels passed independent consistency checks.

## 6. Latency and Cost Trade-offs

Semantic caching reduces average latency when the inference work avoided exceeds cache processing overhead.

The simplified break-even model is:

    break_even_latency = mean_cache_processing / correct_hit_rate

The cost model uses the following assumptions:

- Monthly requests: 10,000.
- LLM cost per request: $0.005.
- Variable cache cost per request: $0.0001.
- Monthly cache infrastructure cost: $10.
- Baseline monthly inference cost: $50.

Only correct cache hits are counted as valid avoided inference requests.

| Similarity | Correct hit rate | Break-even latency | Estimated monthly cost | Estimated savings |
|---:|---:|---:|---:|---:|
| 0.80 | 24% | 3.894 s | $49.00 | $1.00 |
| 0.85 | 22% | 4.530 s | $50.00 | $0.00 |
| 0.90 | 22% | 4.874 s | $50.00 | $0.00 |

At the default threshold, downstream inference would need to exceed approximately 4.87 seconds for caching to reduce average latency under this model.

Neither stricter threshold produced projected net savings under the selected assumptions.

These projections assume incorrect hits can be detected and replaced with fresh inference, excluding detection and correction overhead. No live LLM inference or actual billing was measured.

## 7. When Semantic Caching Helps vs Hurts

| Helps | Hurts |
|---|---|
| Repeated requests with stable responses | Similar requests with different intentions |
| Slow or expensive LLM inference | Fast or inexpensive inference |
| Technical documentation and FAQs | Frequently changing information |
| Reusable knowledge-based responses | Personalized or transactional requests |
| High correct hit rates | Workloads with few reusable requests |

At thresholds 0.85 and 0.90, ten exact repetitions and one paraphrase returned the expected response.

An exact-match cache would theoretically achieve ten hits on this workload. Semantic caching provided only one additional correct hit at either stricter threshold.

The exact-match baseline was derived from the workload and was not independently benchmarked.

These results suggest that semantic caching should be adopted when reusable responses justify the additional processing overhead and operational cost.

## 8. Recommendation and Limitations

A similarity threshold of 0.90 is retained as the conservative default. Threshold 0.85 produced the same observed precision and hit count, making it a reasonable alternative.

The implementation was validated on WSL2 Ubuntu 22.04.5 using Python 3.10.12, GPTCache 0.1.44, Redis 8.2.11 and ONNX Runtime 1.23.2.

Redis client 5.2.1 and Redis OM 0.3.5 were pinned to resolve dependency compatibility issues.

Limitations:

- Small, manually labelled workload.
- One sequential benchmark run per threshold.
- Predefined responses rather than live LLM inference.
- No production-scale or concurrent testing.
- Expired SQLite records retained until cleanup.
- No independent runtime correctness detector.
- Cost and latency savings are conditional estimates.

Exact-match lookup before embedding generation and context filtering are potential improvements but were not implemented.

### References

- [GPTCache Documentation](https://gptcache.readthedocs.io/en/latest/)
- [GPTCache Source](https://github.com/zilliztech/GPTCache)
- [Redis Semantic Caching](https://redis.io/docs/latest/develop/use-cases/semantic-cache/)
- [Redis Expiration](https://redis.io/docs/latest/commands/expire/)
- [ONNX Embedding Model](https://huggingface.co/GPTCache/paraphrase-albert-onnx)

### Supporting Evidence

- [Benchmark Summary](results/benchmark.json)
- [Raw Measurements](results/benchmark.csv)
- [Benchmark Validation](results/benchmark-validation.txt)
- [Stack Validation](results/stack-validation.txt)
- [Cache Validation](results/cache-validation.txt)