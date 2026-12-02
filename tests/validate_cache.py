from time import sleep

from gptcache.embedding import Onnx
from cache import SemanticCache


def main():
    encoder = Onnx()
    prompt = "How do I restart a Docker container?"
    response = "Use docker restart followed by the container name."

    with SemanticCache(ttl=60, encoder=encoder) as cache:
        assert cache.get(prompt) is None
        cache.put(prompt, response)

        assert cache.count() == 1
        assert cache.get(prompt) == response
        assert cache.get(
            "How can I restart my Docker container?"
        ) == response

        assert cache.get(
            "How do I delete a Docker container?"
        ) is None

        keys = list(cache.client.scan_iter(cache.prefix + "*"))
        assert 0 < cache.client.ttl(keys[0]) <= 60

        print("Cache retrieval and TTL assignment: PASS")

        assert cache.invalidate() == 1
        assert cache.count() == 0
        assert cache.get(prompt) is None

        print("Explicit invalidation: PASS")

    with SemanticCache(ttl=5, encoder=encoder) as cache:
        cache.put(prompt, response)
        assert cache.get(prompt) == response

        sleep(6)

        assert cache.count() == 0
        assert cache.get(prompt) is None

        print("TTL expiration: PASS")

    print("Cache validation: PASS")


if __name__ == "__main__":
    main()
