from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.config import require_model
from src.models.likelihood import batched_scores, reference_scores

OFFICIAL_PROMPT = "这是一个视频：<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>，帮我总结一下这个视频讲述了什么内容"
ENGLISH_EXAMPLE_PROMPT = (
    "Here is a video: <|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>. "
    "Summarize what this video is about. Use English for your reasoning and answer."
)


def example_prompt(language="en"):
    if language == "en":
        return ENGLISH_EXAMPLE_PROMPT
    if language == "zh":
        return OFFICIAL_PROMPT
    raise ValueError("example_language must be 'en' or 'zh'")


def load_tokenizer(data_dir: Path):
    return AutoTokenizer.from_pretrained(
        require_model("onerec", data_dir),
        local_files_only=True,
        trust_remote_code=False,
    )


class OneRec:
    def __init__(self, data_dir: Path, device="cuda"):
        self.tokenizer = load_tokenizer(data_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            require_model("onerec", data_dir),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map=device,
            attn_implementation="sdpa",
        ).eval()

    def prompt_ids(self, prompt, thinking=False):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )

    @torch.inference_mode()
    def describe(self, prompt, *, thinking=False, max_new_tokens=256, sample=False):
        ids = self.prompt_ids(prompt, thinking=thinking)
        inputs = torch.tensor([ids], device=self.model.device)
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=sample,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        if sample:
            kwargs.update(temperature=0.75, top_p=0.95, top_k=20)
        output = self.model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), **kwargs
        )
        generated = output[0, len(ids) :].tolist()
        return {
            "prompt": prompt,
            "text": self.tokenizer.decode(generated, skip_special_tokens=False),
            "generated_token_ids": generated,
            "prompt_token_ids": ids,
            "hit_token_limit": len(generated) == max_new_tokens,
        }

    def score(self, prompt, sids, batch_size=4, include_boundaries=True, verify=False):
        prefix = self.prompt_ids(prompt, thinking=False)
        candidates = [sid.token_ids(self.tokenizer) for sid in sids]
        # Even with boundaries excluded from the sum, begin still conditions code a.
        values = batched_scores(
            self.model,
            prefix,
            candidates,
            batch_size,
            self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        max_error = None
        if verify:
            ref = reference_scores(self.model, prefix, candidates)
            max_error = max(
                (
                    abs(a - b)
                    for r, s in zip(ref, values, strict=True)
                    for a, b in zip(r, s, strict=True)
                ),
                default=0.0,
            )
            # bf16 CUDA attention kernels may differ by batch geometry.
            tolerance = 0.05 if self.model.dtype == torch.bfloat16 else 1e-4
            if max_error > tolerance:
                raise RuntimeError(f"Scoring mismatch {max_error} > {tolerance}")
        return {
            "scores": [sum(v if include_boundaries else v[1:-1]) for v in values],
            "token_logprobs": values,
            "boundary_tokens_scored": include_boundaries,
            "reference_max_abs_error": max_error,
            "prompt_token_ids": prefix,
        }
