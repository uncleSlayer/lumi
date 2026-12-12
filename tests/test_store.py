import pytest

from conftest import FakeEmbedder
from lumi.ingest import ingest_source
from lumi.migrate import migrate
from lumi.search import search
from lumi.store import DimensionMismatch


def test_fresh_qdrant_gets_v1_behind_the_alias(store):
    assert store.live() == "lumi_chunks_v1"
    assert store.ensure(768) == "lumi_chunks_v1"
    assert store.vector_size("lumi_chunks_v1") == 768


def test_a_model_with_another_size_is_refused(store):
    with pytest.raises(DimensionMismatch, match="lumi.migrate"):
        store.ensure(1024)


def test_migrate_builds_v2_and_keeps_v1(settings, store, embedder):
    ingest_source("handbook", settings, store, embedder)
    bigger = FakeEmbedder(dim=1024)
    assert migrate(settings, store, bigger) == "lumi_chunks_v2"
    assert store.live() == "lumi_chunks_v2"
    assert store.vector_size("lumi_chunks_v2") == 1024
    assert store.count("lumi_chunks_v1") == 3  # kept for rollback
    assert search("parental leave", settings, store, bigger)[0]["title"] == "Parental leave"
