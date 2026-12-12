"""Everything Lumi does with Qdrant, in one class.

Lumi reads and writes through an alias (COLLECTION_ALIAS, `lumi_chunks`) that points at a versioned collection
(`lumi_chunks_v1`, `lumi_chunks_v2`, ...). `python -m lumi.migrate` builds the next version and moves the alias.
"""

from __future__ import annotations

import re

from qdrant_client import QdrantClient, models

from lumi.config import Settings


class DimensionMismatch(RuntimeError):
    pass


def _match(key: str, values: list[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchAny(any=values))])


class Store:
    def __init__(self, qdrant: QdrantClient, alias: str) -> None:
        self.qdrant = qdrant
        self.alias = alias

    @classmethod
    def from_settings(cls, settings: Settings) -> Store:
        return cls(QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=2),
                   settings.collection_alias)

    def live(self) -> str | None:
        """The collection the alias points at, or None."""
        return next((a.collection_name for a in self.qdrant.get_aliases().aliases if a.alias_name == self.alias), None)

    def ensure(self, dim: int) -> str:
        """The collection the alias points at, checked against the model's vector size. On an empty Qdrant,
        creates `<alias>_v1` and the alias."""
        live = self.live()
        if live is None:
            live = self.next_version()
            self.create(live, dim)
            self.point_alias(live)
            return live
        size = self.vector_size(live)
        if size != dim:
            raise DimensionMismatch(
                f"{self.alias} -> {live} holds {size}-d vectors but EMBEDDING_MODEL gives {dim}-d vectors. Do not "
                f"drop {live}: run `python -m lumi.migrate` to build a {dim}-d collection and move the alias (SRE "
                f"wiki: 'Re-embedding / changing the embedding model').")
        return live

    def vector_size(self, name: str) -> int:
        return self.qdrant.get_collection(name).config.params.vectors.size

    def next_version(self) -> str:
        pattern = re.compile(rf"{re.escape(self.alias)}_v(\d+)")
        versions = [int(m.group(1)) for c in self.qdrant.get_collections().collections if (m := pattern.fullmatch(c.name))]
        return f"{self.alias}_v{max(versions, default=0) + 1}"

    def create(self, name: str, dim: int) -> None:
        self.qdrant.create_collection(name, vectors_config=models.VectorParams(size=dim,
                                                                               distance=models.Distance.COSINE))
        for field in ("source", "doc_id"):
            self.qdrant.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)

    def point_alias(self, name: str) -> None:
        """Point the alias at `name` in one atomic step. The collection it pointed at before is left as it is."""
        ops: list = [models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=name,
                                                                                alias_name=self.alias))]
        if self.live():
            ops.insert(0, models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias)))
        self.qdrant.update_collection_aliases(change_aliases_operations=ops)

    def count(self, collection: str | None = None) -> int:
        return self.qdrant.count(collection or self.alias, exact=True).count

    def hashes(self, source: str, collection: str | None = None) -> dict[str, str]:
        """doc_id -> content hash of every document of `source`."""
        out: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.qdrant.scroll(collection or self.alias, scroll_filter=_match("source", [source]),
                                                limit=1000, offset=offset, with_payload=["doc_id", "hash"],
                                                with_vectors=False)
            out.update((p.payload["doc_id"], p.payload.get("hash", "")) for p in points)
            if offset is None:
                return out

    def delete_docs(self, doc_ids: list[str], collection: str | None = None) -> None:
        if doc_ids:
            self.qdrant.delete(collection or self.alias,
                               points_selector=models.FilterSelector(filter=_match("doc_id", doc_ids)), wait=True)

    def upsert(self, points: list[models.PointStruct], batch_size: int, collection: str | None = None) -> None:
        for i in range(0, len(points), batch_size):
            self.qdrant.upsert(collection or self.alias, points=points[i : i + batch_size], wait=True)

    def search(self, vector: list[float], top_k: int, min_score: float) -> list[models.ScoredPoint]:
        return self.qdrant.query_points(self.alias, query=vector, limit=top_k, score_threshold=min_score,
                                        with_payload=True).points
