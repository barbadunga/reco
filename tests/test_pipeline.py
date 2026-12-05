from pathlib import Path

import torch

from src.catalog.importers import FileCatalogAdapter
from src.catalog.pipeline import index_products
from src.models.semantic_ids import SemanticID
from src.storage.database import Store


def test_index_reuses_cached_representations_and_preserves_collisions(tmp_path, monkeypatch):
    # Fake expensive model boundaries; real SQLite, hashing and representation pipeline.
    calls = []

    class Embedder:
        def __init__(self, *args):
            calls.append("load_embedding")

        def encode(self, texts, batch_size):
            calls.append(("embed", len(texts)))
            return torch.nn.functional.normalize(torch.ones(len(texts), 4096), dim=1)

        def __del__(self):
            calls.append("release_embedding")

    class Codebook:
        @classmethod
        def load(cls, path):
            calls.append("load_codebook")
            return cls()

        def encode(self, vectors):
            return [SemanticID((1, 2, 3))] * len(vectors)

    monkeypatch.setattr("src.catalog.pipeline.QwenEmbedder", Embedder)
    monkeypatch.setattr("src.catalog.pipeline.ReleasedCodebook", Codebook)
    monkeypatch.setattr("src.catalog.pipeline.require_model", lambda *args: tmp_path)
    products = FileCatalogAdapter().load(Path("fixtures/hhv-small.json"))
    store = Store(tmp_path / "test.sqlite")
    config = {
        "variant": "text",
        "device": "cpu",
        "embedding_gpu_gib": 10,
        "embedding_cpu_gib": 20,
        "max_input_tokens": 2048,
        "embedding_batch_size": 2,
    }
    try:
        store.import_products("test", products)
        sids, report = index_products(store, products, tmp_path, config)
        assert len(sids) == 3
        assert report["collisions"]["items_in_collisions"] == 3
        assert calls.index("release_embedding") < calls.index("load_codebook")
        calls.clear()
        repeated, report = index_products(store, products, tmp_path, config)
        assert repeated == sids
        assert report["timings"]["embedding"]["cache_misses"] == 0
        assert calls == []
        changed = products[0].model_copy(update={"color": "blue"})
        store.import_products("test", [changed])
        index_products(store, [changed, *products[1:]], tmp_path, config)
        assert ("embed", 1) in calls
        assert ("embed", 2) not in calls
    finally:
        store.close()
