from tempfile import TemporaryDirectory
from uuid import uuid4

import redis

from gptcache import Cache, Config
from gptcache.adapter.api import get, put
from gptcache.embedding import Onnx
from gptcache.manager import manager_factory
from gptcache.processor.pre import get_prompt
from gptcache.similarity_evaluation import SearchDistanceEvaluation


class SemanticCache:
    """Local semantic cache using GPTCache and Redis Vector."""

    def __init__(
        self,
        similarity=0.90,
        ttl=3600,
        encoder=None
    ):
        if not 0 <= similarity <= 1:
            raise ValueError("Similarity must be between 0 and 1.")

        if not isinstance(ttl, int) or ttl <= 0:
            raise ValueError("TTL must be a positive integer.")

        self.ttl = ttl
        self.similarity = similarity

        self.client = redis.Redis(
            host="127.0.0.1",
            port=6380,
            socket_timeout=5
        )

        self.client.ping()

        self.namespace = f"semantic:{uuid4().hex}:"
        self.index_name = self.namespace + "index"
        self.prefix = self.namespace + "doc:"

        self.directory = TemporaryDirectory()
        self.encoder = encoder if encoder is not None else Onnx()

        self.manager = manager_factory(
            "sqlite,redis",
            data_dir=self.directory.name,
            vector_params={
                "host": "127.0.0.1",
                "port": "6380",
                "dimension": self.encoder.dimension,
                "collection_name": self.index_name,
                "namespace": self.namespace,
                "top_k": 1
            }
        )

        self.cache = Cache()

        self.cache.init(
            pre_embedding_func=get_prompt,
            embedding_func=self.encoder.to_embeddings,
            data_manager=self.manager,
            similarity_evaluation=SearchDistanceEvaluation(
                max_distance=2.0,
                positive=False
            ),
            config=Config(
                similarity_threshold=(1 + similarity) / 2
            )
        )

    def get(self, prompt):
        """Return a cached response or None."""
        return get(prompt, cache_obj=self.cache)

    def put(self, prompt, response):
        """Store a response and assign expiration."""
        put(prompt, response, cache_obj=self.cache)

        for key in self.client.scan_iter(self.prefix + "*"):
            self.client.expire(key, self.ttl, nx=True)

    def count(self):
        """Count active Redis vector entries."""
        return sum(
            1 for _ in self.client.scan_iter(self.prefix + "*")
        )

    def invalidate(self):
        """Remove searchable vectors in this cache."""
        keys = list(self.client.scan_iter(self.prefix + "*"))

        if keys:
            return self.client.delete(*keys)

        return 0

    def close(self):
        """Remove resources belonging to this cache instance."""
        try:
            self.client.ft(self.index_name).dropindex(
                delete_documents=True
            )
        finally:
            self.client.close()
            self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
