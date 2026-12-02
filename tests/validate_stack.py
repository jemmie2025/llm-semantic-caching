from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import redis

from gptcache import Cache, Config
from gptcache.adapter.api import get, put
from gptcache.embedding import Onnx
from gptcache.manager import manager_factory
from gptcache.processor.pre import get_prompt
from gptcache.similarity_evaluation import SearchDistanceEvaluation


def main():
    client = redis.Redis(
        host="127.0.0.1",
        port=6380,
        socket_timeout=5
    )

    assert client.ping()
    print("Redis connectivity: PASS")

    namespace = f"validation:{uuid4().hex}:"
    index_name = namespace + "index"

    encoder = Onnx()
    encoder.to_embeddings("Warm-up request")

    with TemporaryDirectory() as directory:
        try:
            manager = manager_factory(
                "sqlite,redis",
                data_dir=directory,
                vector_params={
                    "host": "127.0.0.1",
                    "port": "6380",
                    "dimension": encoder.dimension,
                    "collection_name": index_name,
                    "namespace": namespace,
                    "top_k": 1
                }
            )

            cache = Cache()

            cache.init(
                pre_embedding_func=get_prompt,
                embedding_func=encoder.to_embeddings,
                data_manager=manager,
                similarity_evaluation=SearchDistanceEvaluation(
                    max_distance=2.0,
                    positive=False
                ),
                config=Config(similarity_threshold=0.95)
            )

            print("GPTCache initialization: PASS")

            original = "How do I restart a Docker container?"
            response = "Use docker restart followed by the container name."

            assert get(original, cache_obj=cache) is None
            print("Empty cache miss: PASS")

            put(original, response, cache_obj=cache)

            keys = list(client.scan_iter(namespace + "doc:*"))

            assert len(keys) == 1
            assert len(client.hget(keys[0], "vector")) == encoder.dimension * 4

            print("Redis vector storage: PASS")

            cases = [
                ("exact", original, response),
                (
                    "paraphrase",
                    "How can I restart my Docker container?",
                    response
                ),
                (
                    "hard_negative",
                    "How do I delete a Docker container?",
                    None
                ),
                (
                    "unrelated",
                    "How do I reset my email password?",
                    None
                )
            ]

            for label, prompt, expected in cases:
                start = perf_counter()
                result = get(prompt, cache_obj=cache)
                latency = (perf_counter() - start) * 1000

                print(
                    f"{label}: "
                    f"hit={result is not None}, "
                    f"latency={latency:.3f} ms, "
                    f"correct={result == expected}"
                )

                assert result == expected, f"{label} failed"

            print("SQLite response retrieval: PASS")
            print("Integrated semantic cache: PASS")

        finally:
            if index_name.encode() in client.execute_command("FT._LIST"):
                client.ft(index_name).dropindex(
                    delete_documents=True
                )

            client.close()
            print("Validation resources cleaned up.")


if __name__ == "__main__":
    main()
