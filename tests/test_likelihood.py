import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.models.likelihood import batched_scores, reference_scores


@pytest.fixture
def tiny_qwen():
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=43,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=0,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_real_transformer_batched_matches_tokenwise_oracle(tiny_qwen, batch_size):
    prompt = [4, 8, 11, 12]
    candidates = [[20, 21, 22, 23, 24], [20, 30, 31], [20, 21, 22, 23, 24], [33]]
    expected = reference_scores(tiny_qwen, prompt, candidates)
    got = batched_scores(tiny_qwen, prompt, candidates, batch_size, pad_id=0)
    for a, b in zip(expected, got, strict=True):
        assert b == pytest.approx(a, abs=1e-6)
    assert got[0] == got[2]


def test_full_vocabulary_normalization_not_shortlist(tiny_qwen):
    with torch.no_grad():
        for parameter in tiny_qwen.parameters():
            parameter.zero_()
    got = batched_scores(tiny_qwen, [4, 5], [[6, 7], [8, 9]])
    expected = -torch.log(torch.tensor(43.0)).item()
    assert got[0] == pytest.approx([expected, expected])
    assert sum(got[0]) != pytest.approx(-torch.log(torch.tensor(2.0)).item())


def test_candidates_are_deduplicated(tiny_qwen):
    forwards = []
    handle = tiny_qwen.register_forward_pre_hook(
        lambda module, args, kwargs: forwards.append(kwargs["input_ids"].shape[0]), with_kwargs=True
    )
    try:
        batched_scores(tiny_qwen, [4, 5], [[6, 7], [6, 7], [8]], batch_size=8)
    finally:
        handle.remove()
    assert forwards == [2]


def test_candidate_order_and_padding_do_not_change_scores(tiny_qwen):
    a, b = [20], [21, 22, 23, 24]
    one = batched_scores(tiny_qwen, [4, 5], [a, b], 2, 0)
    two = batched_scores(tiny_qwen, [4, 5], [b, a], 2, 42)
    assert one[0] == pytest.approx(two[1], abs=1e-6)
    assert one[1] == pytest.approx(two[0], abs=1e-6)


@pytest.mark.parametrize(
    "prompt,candidates,size", [([], [[3]], 1), ([2], [[]], 1), ([2], [[3]], 0)]
)
def test_invalid_scoring_inputs(tiny_qwen, prompt, candidates, size):
    with pytest.raises(ValueError):
        batched_scores(tiny_qwen, prompt, candidates, size)
