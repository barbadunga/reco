"""Released residual codebook inference and vocabulary contract. No codebook training."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True, order=True)
class SemanticID:
    codes: tuple[int, int, int]

    def __post_init__(self):
        if len(self.codes) != 3 or any(type(c) is not int or not 0 <= c < 8192 for c in self.codes):
            raise ValueError("SID requires three integer codes in [0, 8192)")

    @property
    def tokens(self):
        return (
            ["<|sid_begin|>"]
            + [f"<s_{layer}_{code}>" for layer, code in zip("abc", self.codes, strict=True)]
            + ["<|sid_end|>"]
        )

    @property
    def text(self):
        return "".join(self.tokens)

    def token_ids(self, tokenizer):
        ids = []
        for token in self.tokens:
            encoded = tokenizer.encode(token, add_special_tokens=False)
            if len(encoded) != 1 or tokenizer.convert_ids_to_tokens(encoded[0]) != token:
                raise ValueError(f"Not an atomic pretrained SID token: {token}")
            ids.append(encoded[0])
        if tokenizer.encode(self.text, add_special_tokens=False) != ids:
            raise ValueError("SID serialization changed token boundaries")
        return ids


def verify_vocabulary(tokenizer):
    """Check every released code, not just a single lucky SID."""
    tokens = [f"<s_{layer}_{i}>" for layer in "abc" for i in range(8192)]
    tokens += ["<|sid_begin|>", "<|sid_end|>"]
    ids = []
    for token in tokens:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1 or tokenizer.convert_ids_to_tokens(encoded[0]) != token:
            raise ValueError(f"Invalid pretrained token: {token}")
        ids.append(encoded[0])
    if len(set(ids)) != len(tokens):
        raise ValueError("SID token aliases detected")
    return {"atomic_sid_tokens": len(ids), "min_id": min(ids), "max_id": max(ids)}


class ReleasedCodebook:
    def __init__(self, centroids: list[torch.Tensor]):
        if len(centroids) != 3 or any(c.shape != (8192, 4096) for c in centroids):
            raise ValueError("Expected released 3 x 8192 x 4096 centroid geometry")
        self.centroids = [c.detach().float().cpu().contiguous() for c in centroids]
        if any(not torch.isfinite(c).all() for c in self.centroids):
            raise ValueError("Non-finite codebook")

    @classmethod
    def load(cls, path: Path):
        # Never opt into arbitrary pickle execution to accommodate a checkpoint.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Only tensor state_dict codebooks are accepted")
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        keys = {f"centroids.{i}" for i in range(3)}
        if set(state) != keys:
            raise ValueError(f"Unexpected codebook state keys: {set(state)}")
        return cls([state[f"centroids.{i}"] for i in range(3)])

    @torch.inference_mode()
    def encode(self, embeddings: torch.Tensor):
        if embeddings.ndim != 2 or embeddings.shape[1] != 4096:
            raise ValueError("Use full 4096-dimensional Qwen3-Embedding-8B embeddings")
        if not torch.isfinite(embeddings).all():
            raise ValueError("Non-finite embedding")
        residual = embeddings.detach().float().cpu().clone()
        codes = []
        for centroids in self.centroids:
            # Squared Euclidean residual quantization, matching released inference.
            distances = torch.addmm(
                residual.square().sum(1, keepdim=True) + centroids.square().sum(1)[None, :],
                residual,
                centroids.T,
                alpha=-2.0,
            )
            selected = distances.argmin(1)
            residual -= centroids[selected]
            codes.append(selected)
        return [SemanticID(tuple(row)) for row in torch.stack(codes, dim=1).tolist()]


def collision_report(product_sids: dict[str, SemanticID]):
    mapping = defaultdict(list)
    for pid, sid in product_sids.items():
        mapping[sid.text].append(pid)
    counts = [Counter(sid.codes[i] for sid in product_sids.values()) for i in range(3)]
    n = len(product_sids)
    return {
        "items": n,
        "unique_sids": len(mapping),
        "excess_collision_rate": (n - len(mapping)) / n if n else 0.0,
        "items_in_collisions": sum(len(v) for v in mapping.values() if len(v) > 1),
        "utilization_per_layer": [len(c) / 8192 for c in counts],
        "token_counts_per_layer": [dict(sorted(c.items())) for c in counts],
        "sid_to_products": dict(mapping),
    }
