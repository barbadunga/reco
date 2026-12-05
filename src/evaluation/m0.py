import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch

from scripts.diagnose import diagnose
from src.catalog.importers import FileCatalogAdapter
from src.catalog.pipeline import index_products
from src.models.config import manifest, require_model
from src.models.onerec import OneRec, example_prompt, load_tokenizer
from src.models.runtime import (
    measurement,
    model_lease,
    release_memory,
    require_device,
    require_ollama_idle,
)
from src.models.semantic_ids import ReleasedCodebook, SemanticID, verify_vocabulary
from src.storage.database import Store


def recommendation_prompt(intent, variant, history):
    # These are explicitly experimental prompt hypotheses, not official examples.
    # History must consist only of positively rated/reference SIDs.
    sequence = "".join(sid.text for sid in history)
    if variant == "intent_en":
        return f"Recommend one item for this shopping request: {intent}\nPositive item history: {sequence}\nRespond with one semantic ID."
    if variant == "intent_zh":
        return f"请根据购物需求推荐一个商品：{intent}\n用户喜欢的商品：{sequence}\n只输出一个商品的语义ID。"
    if variant == "history_en":
        return f"User interaction history: {sequence}\nShopping intent: {intent}\nPredict the next item as a semantic ID."
    raise ValueError(f"Unknown prompt variant: {variant}")


def shuffled_controls(sids, seed):
    if len(sids) < 2:
        raise ValueError("Item understanding needs at least two products for shuffled controls")
    order = list(range(len(sids)))
    random.Random(seed).shuffle(order)
    # A cycle gives no fixed product assignments; collisions can still cause equal SIDs.
    result = [None] * len(sids)
    for pos, original in enumerate(order):
        result[original] = sids[order[(pos + 1) % len(order)]]
    return result


def asset_checks(data_dir):
    tokenizer = load_tokenizer(data_dir)
    vocabulary = verify_vocabulary(tokenizer)
    example = SemanticID((340, 6566, 5603))
    codebook = ReleasedCodebook.load(require_model("item_tokenizer", data_dir) / "model.pt")
    # Synthetic vectors ONLY validate the numerical/vocabulary contract, not transfer.
    generator = torch.Generator().manual_seed(42)
    probes = torch.nn.functional.normalize(torch.randn(4, 4096, generator=generator), dim=1)
    sids = codebook.encode(probes)
    result = {
        "vocabulary": vocabulary,
        "official_example_sid_token_ids": example.token_ids(tokenizer),
        "codebook_shape": [3, 8192, 4096],
        "synthetic_probe_sids": [s.text for s in sids],
        "synthetic_probe_token_ids": [s.token_ids(tokenizer) for s in sids],
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "new_clothing_transfer_validated": False,
    }
    del codebook, tokenizer
    release_memory()
    return result


def run_official_example(config, output):
    """Phase A in isolation, without needing embedding-model weights or a catalog."""
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "models": manifest(),
        "environment": diagnose(),
        "config": config,
        "m0_complete": False,
        "measurement": {},
    }
    prompt = example_prompt(config.get("example_language", "en"))
    report["prompt_language"] = config.get("example_language", "en")
    report["prompt_variant"] = (
        "english_adaptation" if report["prompt_language"] == "en" else "upstream_original"
    )
    try:
        require_device(config["device"])
        require_ollama_idle()
        with model_lease(Path(config["data_dir"])):
            torch.manual_seed(config["seed"])
            model = None
            try:
                with measurement(report["measurement"], config["device"]):
                    model = OneRec(Path(config["data_dir"]), config["device"])
                    report["prompt"] = prompt
                    report["generation"] = model.describe(
                        prompt,
                        thinking=True,
                        sample=True,
                        max_new_tokens=config["max_new_tokens"],
                    )
                report["status"] = "execution_passed_output_review_pending"
            finally:
                del model
                release_memory()
    except Exception as exc:
        report.update(
            status="blocked_or_failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
        raise
    finally:
        (output / "official-example.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )
    return report


def run_experiment(config, catalog_path: Path, output: Path, intent: str, limit=1000):
    output.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config["data_dir"])
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "config": config,
        "models": manifest(),
        "environment": diagnose(),
        "m0_complete": False,
        "semantic_transfer_verdict": "not evaluated",
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
    }
    report_path = output / "report.json"

    def save():
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(report_path)

    save()
    try:
        require_device(config["device"])
        require_ollama_idle()
        with model_lease(data_dir):
            torch.manual_seed(config["seed"])
            report["asset_checks"] = asset_checks(data_dir)
            save()
            # Phase A precedes new-product processing. Release OneRec before
            # loading the 8B embedder, then reload it for phases B/C.
            model = None
            report["official_example_measurement"] = {}
            try:
                with measurement(report["official_example_measurement"], config["device"]):
                    model = OneRec(data_dir, config["device"])
                    language = config.get("example_language", "en")
                    prompt = example_prompt(language)
                    report["official_example"] = {
                        "prompt": prompt,
                        "prompt_language": language,
                        "prompt_variant": "english_adaptation"
                        if language == "en"
                        else "upstream_original",
                        "enable_thinking": True,
                        "generation": model.describe(
                            prompt,
                            thinking=True,
                            max_new_tokens=config["max_new_tokens"],
                            sample=True,
                        ),
                        "note": "Official example SID and chat template; prompt language/variant recorded above. Bounded output and recommended 1.7B sampling. No golden output supplied upstream.",
                    }
            finally:
                del model
                release_memory()
            save()
            products = FileCatalogAdapter().load(catalog_path, limit)
            if len(products) < 2:
                raise ValueError("At least two products required for shuffled controls")
            store = Store(data_dir / "reco.sqlite")
            try:
                store.import_products("m0", products)
                sids, report["indexing"] = index_products(store, products, data_dir, config)
            finally:
                store.close()
            report["product_sids"] = {key: sid.text for key, sid in sids.items()}
            save()
            # No embeddings or codebook remain resident when OneRec is loaded.
            timing = report["onerec_measurement"] = {}
            model = None
            try:
                with measurement(timing, config["device"]):
                    model = OneRec(data_dir, config["device"])
                    ordered = [sids[p.key] for p in products]
                    shuffled = shuffled_controls(ordered, config["seed"])
                    descriptions = []
                    for product, sid, control in zip(products, ordered, shuffled, strict=True):
                        row = {
                            "product": product.model_dump(mode="json"),
                            "sid": sid.text,
                            "shuffled_sid": control.text,
                            "control_distinct": sid != control,
                        }
                        for label, item_sid in [("correct", sid), ("shuffled", control)]:
                            row[label] = model.describe(
                                f"Here is an item: {item_sid.text}. Describe this item. Respond only in English.",
                                max_new_tokens=config["max_new_tokens"],
                            )
                        descriptions.append(row)
                        report["item_understanding"] = descriptions
                        save()
                    report["likelihood_experiments"] = {}
                    for variant in config["prompt_variants"]:
                        prompt = recommendation_prompt(intent, variant, history=[])
                        result = model.score(
                            prompt,
                            ordered,
                            config["scoring_batch_size"],
                            config["score_sid_boundaries"],
                            verify=True,
                        )
                        result.update(prompt=prompt, product_order=[p.key for p in products])
                        report["likelihood_experiments"][variant] = result
                        save()
            finally:
                del model
                release_memory()
            # Human semantic judgment is deliberately separate from successful execution.
            report.update(
                status="execution_passed_semantic_review_pending",
                semantic_transfer_verdict="pending blinded human review",
            )
            make_review_files(report, output, config["seed"])
    except Exception as exc:
        report.update(
            status="blocked_or_failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
        raise
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
    return report


def make_review_files(report, output, seed):
    rng = random.Random(seed)
    reviews, key = [], {}
    for i, row in enumerate(report["item_understanding"]):
        labels = ["correct", "shuffled"]
        rng.shuffle(labels)
        item = {
            "review_id": i,
            "product": row["product"],
            "control_distinct": row["control_distinct"],
        }
        for letter, label in zip("AB", labels, strict=True):
            item[letter] = {
                "description": row[label]["text"],
                "semantic_match_0_to_2": None,
                "unsupported_claims": None,
                "notes": "",
            }
        reviews.append(item)
        key[str(i)] = dict(zip("AB", labels, strict=True))
    (output / "blinded-review.json").write_text(json.dumps(reviews, indent=2, ensure_ascii=False))
    (output / "review-key.json").write_text(json.dumps(key, indent=2))
