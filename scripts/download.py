"""Explicit public checkpoint downloads; inference itself is offline."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from src.models.config import manifest, model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--component",
        choices=["assets", "onerec", "embedding", "item_tokenizer", "all"],
        default="assets",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    components = {
        "assets": ["onerec", "item_tokenizer"],
        "all": ["onerec", "item_tokenizer", "embedding"],
    }.get(args.component, [args.component])
    for name in components:
        spec = manifest()[name]
        patterns = ["*.json", "*.txt", "*.md", "LICENSE*", "*.safetensors"]
        if name == "item_tokenizer":
            patterns = ["model.pt", "README.md", "LICENSE*"]
        elif args.component == "assets":
            patterns = ["*.json", "*.txt", "README.md", "LICENSE*"]
        target = model_path(name, args.data_dir)
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            local_dir=target,
            allow_patterns=patterns,
            max_workers=2,
        )
        files = {}
        for path in sorted(target.iterdir()):
            if path.is_file() and path.name != "download-manifest.json":
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                files[path.name] = {"sha256": digest, "bytes": path.stat().st_size}
        (target / "download-manifest.json").write_text(
            json.dumps({**spec, "files": files}, indent=2)
        )
        print(f"Downloaded {name}@{spec['revision']} to {target}")


if __name__ == "__main__":
    main()
