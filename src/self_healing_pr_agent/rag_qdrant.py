"""Optional Qdrant dense-vector backend; `qdrant_client` (and its grpc DLL) loads lazily."""

import warnings
from collections.abc import Sequence
from typing import Any


class QdrantDense:
    """Dense vector store for one repo namespace, keyed by SQLite chunk ids."""

    def __init__(self, collection: str, dim: int, url: str) -> None:
        from qdrant_client import QdrantClient, models

        self.models: Any = models
        self.client = QdrantClient(url=url)
        self.collection = collection
        if not self.client.collection_exists(collection):
            params = models.VectorParams(size=dim, distance=models.Distance.COSINE)
            self.client.create_collection(collection, vectors_config=params)

    def upsert(self, ids: Sequence[int], vectors: Sequence[list[float]]) -> None:
        points = [self.models.PointStruct(id=i, vector=v) for i, v in zip(ids, vectors, strict=True)]
        if points:
            self.client.upsert(self.collection, points=points)

    def delete(self, ids: Sequence[int]) -> None:
        if ids:
            selector = self.models.PointIdsList(points=list(ids))
            self.client.delete(self.collection, points_selector=selector)

    def search(self, vector: list[float], limit: int) -> list[int]:
        result = self.client.query_points(self.collection, query=vector, limit=limit)
        return [int(point.id) for point in result.points]


def open_qdrant(collection: str, dim: int, url: str) -> QdrantDense | None:
    """Return a Qdrant backend, or None (with one warning) if grpc/package/server is unavailable."""
    try:
        return QdrantDense(collection, dim, url)
    except Exception as exc:  # e.g. ImportError from an Application-Control-blocked grpc DLL
        warnings.warn(f"Qdrant unavailable ({type(exc).__name__}); using SQLite vectors", RuntimeWarning)
        return None
