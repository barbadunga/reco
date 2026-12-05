"""Exact teacher-forced scoring with unmodified full-vocabulary normalization."""

import torch


def _validate(prompt, candidates, batch_size):
    if not prompt or batch_size < 1:
        raise ValueError("Nonempty prompt and positive batch size required")
    if any(not row for row in candidates):
        raise ValueError("Empty candidate")


@torch.inference_mode()
def reference_scores(model, prompt: list[int], candidates: list[list[int]]):
    """Independent token-by-token forwards; deliberately slow correctness oracle."""
    _validate(prompt, candidates, 1)
    model.eval()
    device = model.get_input_embeddings().weight.device
    result = []
    for candidate in candidates:
        prefix = list(prompt)
        token_scores = []
        for token in candidate:
            x = torch.tensor([prefix], device=device)
            logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
            token_scores.append(logits[0, -1].float().log_softmax(-1)[token].item())
            prefix.append(token)
        result.append(token_scores)
    return result


@torch.inference_mode()
def batched_scores(model, prompt: list[int], candidates: list[list[int]], batch_size=4, pad_id=0):
    """One forward per batch, right padded. Deduplicate identical sequences.

    Return per-token log probabilities in original input order. Prompt and padding
    never contribute. No shortlist softmax, masking, EOS or length normalization.
    Shared KV prefix caching is deferred until validated against this path.
    """
    _validate(prompt, candidates, batch_size)
    model.eval()
    device = model.get_input_embeddings().weight.device
    unique = list(dict.fromkeys(tuple(x) for x in candidates))
    scores = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start : start + batch_size]
        length = len(prompt) + max(map(len, batch))
        ids = torch.full((len(batch), length), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, candidate in enumerate(batch):
            row = prompt + list(candidate)
            ids[i, : len(row)] = torch.tensor(row, device=device)
            mask[i, : len(row)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        # Select only continuation positions BEFORE fp32 log_softmax: don't allocate
        # an additional full prompt x 176k vocabulary tensor in fp32.
        for i, candidate in enumerate(batch):
            selected = logits[i, len(prompt) - 1 : len(prompt) + len(candidate) - 1].float()
            targets = torch.tensor(candidate, device=device)
            logp = selected.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
            scores[candidate] = logp.cpu().tolist()
        del logits
    return [scores[tuple(candidate)] for candidate in candidates]
