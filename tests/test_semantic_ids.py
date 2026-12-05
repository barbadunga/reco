from pathlib import Path

import pytest
import torch

from src.models.config import model_path
from src.models.embeddings import last_token_pool
from src.models.onerec import load_tokenizer
from src.models.semantic_ids import (
    ReleasedCodebook,
    SemanticID,
    collision_report,
    verify_vocabulary,
)


@pytest.mark.parametrize("codes", [(1, 2), (-1, 0, 0), (0, 8192, 0), (True, 1, 2), (1.0, 2, 3)])
def test_invalid_sid(codes):
    with pytest.raises(ValueError):
        SemanticID(codes)


def test_collision_report_keeps_every_product():
    report = collision_report(
        {"a": SemanticID((1, 2, 3)), "b": SemanticID((1, 2, 3)), "c": SemanticID((1, 2, 4))}
    )
    assert report["unique_sids"] == 2
    assert report["excess_collision_rate"] == pytest.approx(1 / 3)
    assert report["items_in_collisions"] == 2
    assert report["sid_to_products"][SemanticID((1, 2, 3)).text] == ["a", "b"]
    assert report["utilization_per_layer"] == [1 / 8192, 1 / 8192, 2 / 8192]


def test_pooling_both_padding_sides():
    hidden = torch.arange(24).reshape(2, 4, 3)
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    torch.testing.assert_close(
        last_token_pool(hidden, mask), torch.stack([hidden[0, 3], hidden[1, 1]])
    )
    with pytest.raises(ValueError):
        last_token_pool(hidden, torch.zeros_like(mask))


@pytest.mark.assets
def test_official_vocabulary_and_template():
    if not (model_path("onerec", Path("data")) / "tokenizer.json").exists():
        pytest.skip("Run scripts.download --component assets")
    tokenizer = load_tokenizer(Path("data"))
    assert verify_vocabulary(tokenizer)["atomic_sid_tokens"] == 24578
    assert SemanticID((0, 0, 0)).token_ids(tokenizer) == [176245, 151669, 159861, 168053, 176246]
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "test"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.assets
def test_released_codebook_against_brute_force_distance():
    path = model_path("item_tokenizer", Path("data")) / "model.pt"
    if not path.exists():
        pytest.skip("Run scripts.download --component assets")
    model = ReleasedCodebook.load(path)
    torch.manual_seed(101)
    x = torch.nn.functional.normalize(torch.randn(1, 4096), dim=1)
    actual = model.encode(x)[0]
    # Independent subtract-square-reduce oracle, not the optimized addmm identity.
    residual = x[0].clone()
    expected = []
    for centroids in model.centroids:
        distances = torch.cat(
            [(block - residual).square().sum(1) for block in centroids.split(256)]
        )
        code = distances.argmin().item()
        expected.append(code)
        residual -= centroids[code]
    assert actual.codes == tuple(expected)
    assert model.encode(x)[0] == actual
