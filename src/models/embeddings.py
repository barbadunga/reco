from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.models.config import require_model


def last_token_pool(hidden, attention_mask):
    # Works for either padding side; all-pad rows are an error.
    if not attention_mask.any(dim=1).all():
        raise ValueError("Empty embedding sequence")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    last = (positions[None, :] * attention_mask).max(dim=1).values
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


class QwenEmbedder:
    def __init__(self, data_dir: Path, device="cuda", gpu_gib=10, cpu_gib=20, max_tokens=2048):
        path = require_model("embedding", data_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        self.max_tokens = max_tokens
        # Full precision CPU path requires ~32 GB weights alone; use bf16 CPU for
        # explicit CPU experiments, still unquantized. CUDA offload avoids fitting
        # the entire ~16 GB bf16 embedding model on a 16 GB GPU.
        options = dict(
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
        )
        if device == "cuda":
            options.update(
                device_map="auto", max_memory={0: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}
            )
        else:
            options.update(device_map="cpu")
        self.model = AutoModel.from_pretrained(path, **options).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size=1):
        if batch_size < 1 or not texts or any(not t.strip() for t in texts):
            raise ValueError("Nonempty texts and positive batch size required")
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            if batch.input_ids.shape[1] > self.max_tokens:
                raise ValueError("Metadata exceeds max_input_tokens; no silent truncation")
            batch = batch.to(self.model.get_input_embeddings().weight.device)
            hidden = self.model(**batch).last_hidden_state
            pooled = last_token_pool(hidden, batch.attention_mask)
            vectors.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
        result = torch.cat(vectors)
        if result.shape[1] != 4096 or not torch.isfinite(result).all():
            raise ValueError("Invalid Qwen3-Embedding-8B representation")
        return result
