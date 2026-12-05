import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import psutil
import torch

from src.models.config import manifest
from src.models.runtime import require_device


def diagnose():
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_available_bytes": psutil.virtual_memory().available,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_build": torch.version.cuda,
        "torch_arch_list": torch.cuda.get_arch_list(),
        "models": manifest(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["torch", "transformers", "accelerate", "huggingface-hub", "numpy"]
        },
        "ollama_installed": bool(shutil.which("ollama")),
        "weight_estimates_gib_not_measurements": {"onerec_bf16": 3.17, "embedding_bf16": 14.90},
        "hermes_minimum_context_tokens": 64000,
        "target_hardware_validated": False,
    }
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        result["nvidia_smi"] = proc.stdout.strip() or proc.stderr.strip()
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        result["gpu"] = {
            "name": prop.name,
            "vram_bytes": prop.total_memory,
            "capability": list(torch.cuda.get_device_capability()),
        }
        try:
            require_device("cuda")
            result["cuda_kernel_smoke"] = "passed"
        except Exception as exc:
            result["cuda_kernel_smoke"] = f"failed: {exc}"
    else:
        result["cuda_kernel_smoke"] = "not run: no CUDA device"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(diagnose(), indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
