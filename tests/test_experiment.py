import json
from pathlib import Path

import pytest

from src.evaluation.m0 import make_review_files, run_experiment, shuffled_controls
from src.models.runtime import model_lease
from src.models.semantic_ids import SemanticID


def test_shuffled_controls_have_no_fixed_items():
    sids = [SemanticID((i, i, i)) for i in range(10)]
    shuffled = shuffled_controls(sids, 42)
    assert sorted(shuffled) == sorted(sids)
    assert all(a != b for a, b in zip(sids, shuffled, strict=True))
    assert shuffled == shuffled_controls(sids, 42)


def test_all_collisions_cannot_claim_distinct_controls():
    sid = SemanticID((1, 2, 3))
    assert shuffled_controls([sid, sid], 42) == [sid, sid]


def test_gpu_lease_rejects_concurrent_model_load(tmp_path):
    with model_lease(tmp_path):
        with pytest.raises(RuntimeError, match="active"):
            with model_lease(tmp_path):
                pass
    with model_lease(tmp_path):
        pass


def test_failed_hardware_gate_writes_honest_report(tmp_path, monkeypatch):
    def fail(_):
        raise RuntimeError("no test CUDA")

    monkeypatch.setattr("src.evaluation.m0.require_device", fail)
    config = json.loads(Path("configs/experiment.json").read_text())
    config["data_dir"] = str(tmp_path / "data")
    with pytest.raises(RuntimeError, match="no test CUDA"):
        run_experiment(config, Path("fixtures/hhv-small.json"), tmp_path / "run", "test")
    result = json.loads((tmp_path / "run/report.json").read_text())
    assert result["status"] == "blocked_or_failed"
    assert result["m0_complete"] is False
    assert "product_sids" not in result


def test_blinded_description_review_separates_answer_key(tmp_path):
    report = {
        "item_understanding": [
            {
                "product": {"title": "test"},
                "control_distinct": True,
                "correct": {"text": "x"},
                "shuffled": {"text": "y"},
            }
        ]
    }
    make_review_files(report, tmp_path, 42)
    reviews = json.loads((tmp_path / "blinded-review.json").read_text())
    assert "correct" not in json.dumps(reviews)
    key = json.loads((tmp_path / "review-key.json").read_text())
    correct_letter = next(k for k, v in key["0"].items() if v == "correct")
    assert reviews[0][correct_letter]["description"] == "x"
