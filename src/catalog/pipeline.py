from pathlib import Path

import torch

from src.models.config import manifest, require_model
from src.models.embeddings import QwenEmbedder
from src.models.runtime import measurement, release_memory
from src.models.semantic_ids import ReleasedCodebook, collision_report


def index_products(store, products, data_dir: Path, config: dict):
    specs = manifest()
    variant = config["variant"]
    keys = [
        p.representation_key(variant, specs["embedding"], config["max_input_tokens"])
        for p in products
    ]
    missing = list(dict.fromkeys(k for k in keys if store.embedding(k) is None))
    product_by_key = dict(zip(keys, products, strict=True))
    timings = {"embedding": {"cache_misses": len(missing)}, "tokenization": {}}
    if missing:
        embedder = None
        try:
            with measurement(timings["embedding"], config["device"]):
                embedder = QwenEmbedder(
                    data_dir,
                    config["device"],
                    config["embedding_gpu_gib"],
                    config["embedding_cpu_gib"],
                    config["max_input_tokens"],
                )
                # Persist each small batch for resumability without holding the entire catalog in RAM.
                size = config["embedding_batch_size"]
                for start in range(0, len(missing), size):
                    batch = missing[start : start + size]
                    vectors = embedder.encode(
                        [product_by_key[k].representation(variant) for k in batch], size
                    )
                    for key, vector in zip(batch, vectors, strict=True):
                        store.save_embedding(key, vector.numpy())
        finally:
            del embedder
            release_memory()
    # Embedding weights are released BEFORE codebook loading.
    revision = specs["item_tokenizer"]["revision"]
    sids = {}
    codebook = None
    try:
        with measurement(timings["tokenization"], "cpu"):
            for key, product in zip(keys, products, strict=True):
                sid = store.sid(key, revision)
                if sid is None:
                    if codebook is None:
                        codebook = ReleasedCodebook.load(
                            require_model("item_tokenizer", data_dir) / "model.pt"
                        )
                    sid = codebook.encode(torch.from_numpy(store.embedding(key))[None, :])[0]
                store.save_sid(key, revision, sid, product.key, variant)
                sids[product.key] = sid
    finally:
        del codebook
        release_memory()
    return sids, {
        "timings": timings,
        "collisions": collision_report(sids),
        "representation_keys": dict(zip((p.key for p in products), keys, strict=True)),
    }
