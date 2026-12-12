"""Move Lumi to another embedding model without downtime (SRE-961).

    EMBEDDING_MODEL=<new model> python -m lumi.migrate

Builds the next collection (`lumi_chunks_v2` after `lumi_chunks_v1`), re-embeds every source into it and checks
the point count, then points the alias at it in one atomic step. Lumi keeps answering from the old collection until
the swap. The old collection stays for rollback (point the alias back); delete it by hand after 7 days. Deploy the
API with the new EMBEDDING_MODEL right after the swap: until then its questions are embedded with the old model.
"""

from __future__ import annotations

import logging

from lumi.config import SOURCES, Settings
from lumi.embeddings import Embedder, get_embedder
from lumi.ingest import ingest_source
from lumi.store import Store

log = logging.getLogger("lumi.migrate")


def migrate(settings: Settings, store: Store, embedder: Embedder) -> str:
    old, new = store.live(), store.next_version()
    store.create(new, embedder.dimension)
    log.info("%s: building %s (%s, %d-d); the alias stays on %s until it is complete",
             store.alias, new, embedder.model, embedder.dimension, old)
    total = sum(ingest_source(s, settings, store, embedder, full=True, collection=new) for s in SOURCES)
    count = store.count(new)
    if count != total:
        raise SystemExit(f"{new} has {count} points, expected {total}: the alias is still on {old}")
    store.point_alias(new)
    log.info("%s: %s -> %s (%d points). Keep %s for 7 days for rollback.", store.alias, old, new, count, old)
    return new


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    migrate(settings, Store.from_settings(settings), get_embedder(settings))


if __name__ == "__main__":
    main()
