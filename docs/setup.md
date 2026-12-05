# Reproducible setup and execution

## Preparation host and compatibility scope

The recorded host is macOS 26.6.2 arm64, Python 3.12.9, 24 GiB physical RAM. It has no CUDA
device and no Ollama binary. `docs/results/environment-macos.json` records actual observations.
Only approximately 6.5 GiB RAM was available at measurement time; a full 8B CPU run was not
attempted. The model weights were not replaced by a smaller embedder.

`pyproject.toml` pins Torch 2.7.1, Transformers 4.51.3, Accelerate 1.7.0 and NumPy 2.2.6.
The official OneRec quickstart requires Transformers >=4.51.0. The installed version loads
the actual tokenizer and runs the Qwen3 architecture in CPU scoring tests. Full released
checkpoint runtime compatibility remains a target-host verification step.

`uv.lock` includes all resolved packages and hashes. The explicit `pytorch-cu128` source applies
to Linux only; macOS gets the normal PyPI Torch wheel. This is a conservative CUDA 12.8 build,
not a claim that Torch 2.7.1 is the newest version. PyTorch introduced Blackwell support in
2.7 with CUDA 12.8 ([release notes](https://pytorch.org/blog/pytorch-2-7/)). Do not replace it
with a CUDA 12.6 build on an RTX 5070 Ti.

## Ubuntu 24.04

1. Install a supported NVIDIA driver for the RTX 5070 Ti and CUDA 12.8 runtime. Verify
   `nvidia-smi` first. The pip wheel contains CUDA libraries; a system compiler toolkit is
   unnecessary for this eager/SDPA implementation. No FlashAttention compilation is required.
2. Install `uv` using its official installation instructions. Copy this repository, excluding
   `.venv` and platform-specific `.cache/uv`; optionally copy `data/models` to avoid downloads.
3. Run `UV_CACHE_DIR=.cache/uv uv sync --locked`. `uv` selects Python 3.12.
4. Run `uv run --locked python -m scripts.diagnose --output data/runs/ubuntu-environment.json`.
   Confirm CUDA build, GPU identity, VRAM and `cuda_kernel_smoke: passed`. The smoke test
   executes a bf16 matrix multiplication and synchronizes; merely detecting a GPU is insufficient.
5. Run the tests and download commands from the README.

No script changes system drivers, starts Ollama, edits existing Hermes settings, or deploys
anything. Do not copy the preparation host's `.venv` onto Linux.

## Models and offline operation

The exact model repositories and immutable revisions are in `configs/models.lock.json`.
Only `scripts.download` accesses Hugging Face. It records SHA-256 and file sizes in each
model directory's `download-manifest.json`. Public model downloads require network access;
inference uses `local_files_only=True`. For a fully disconnected experiment, download first,
then set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1`.

Download selections:

```bash
uv run --locked python -m scripts.download --component assets          # vocab + codebook
uv run --locked python -m scripts.download --component onerec         # full OneRec weights
uv run --locked python -m scripts.download --component embedding       # original 8B embedder
uv run --locked python -m scripts.download --component all
```

Phase A is also independently runnable with only OneRec weights (no embedder required):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python -m scripts.m0 official \
  --output data/runs/official-001
```

Weights and caches are not committed. The tokenizer checkpoint has no declared license at
the pinned revision; consult the upstream owner before redistributing it. The download tool
obtains it directly for local experimentation without vendoring checkpoint contents.

## Memory policy

The M0 run is sequential:

1. Load and validate the item codebook, then release it.
2. Load OneRec, run the official example, then release it.
3. Load Qwen3-Embedding-8B with a 10 GiB GPU weight budget and 20 GiB CPU budget.
4. Release the embedding model; encode cached vectors using the CPU codebook.
5. Release the codebook; load OneRec for descriptions and scoring.

The embedding weights alone are approximately 15 GiB at bf16, so putting the entire model
on a 16 GiB GPU is not the default. `max_memory` guides weight placement, not total process
memory: activations, logits, allocator overhead and OS memory require additional headroom.
Batch size defaults to one for embedding. Change budgets in `configs/experiment.json` based
on diagnostics. No 4-bit/8-bit embedding quantization is enabled.

`data/model.lock` prevents overlapping Reco processes. A resident Ollama model causes M0 to
fail with an instruction to stop it, rather than allocating beside it. This lock cannot
control unrelated applications. Simultaneous Hermes/Ollama/OneRec residency is **not tested**.

Per-stage measurements record synchronized elapsed time, PyTorch peak allocated bytes and
peak reserved bytes. These exclude allocations outside PyTorch and are not an NVML total-
process measurement. Also record `nvidia-smi` externally during target validation. CPU results
use null for CUDA memory, never zero as if GPU use had been measured.

`--device cpu` is an explicit debugging override, not an automatic fallback. OneRec uses fp32
on CPU (roughly 7 GiB weights); the original embedding model uses unquantized bf16 (roughly
15 GiB weights). Full CPU inference has not been validated on this preparation host.

## Experiment controls

```bash
uv run --locked python -m scripts.m0 run \
  --catalog /absolute/path/products.json \
  --limit 20 --intent 'Dark clothing for everyday city life' \
  --output data/runs/clothing-002
```

The default intent is a test scenario, not an inferred user preference. The M0 runner does
not create a preference profile. Use a new output directory per experiment; `report.json`
is atomically updated after stages. All failures remain visible and re-raise with a nonzero
exit code. Partial embedding batches are cached for the next run.

New runs use an English adaptation of the official example prompt and explicitly request
English reasoning and answers. Clothing descriptions also explicitly request English, and
the default scoring variants are `intent_en` and `history_en`. Each generated result records
its actual prompt. Existing reports retain their original raw outputs; rerun into a new output
directory to obtain English-prompt results. The model's language compliance still needs review.

For exact upstream-prompt reproduction only, set `example_language` to `zh` in the experiment
config. This selects the released Chinese prompt; the report records `upstream_original`
versus `english_adaptation`. Both modes use the released chat template with thinking enabled,
recommended small-model sampling, and a 256-token safety cap. The upstream example allows
32,768 generated tokens. `hit_token_limit` makes this difference visible; increase
`max_new_tokens` for a faithful longer reproduction and inspect reasoning/final text. There
is no published golden text to assert byte-for-byte equality.

For Variant B, a product may include `visual_description` and `visual_provenance` containing
model revision/digest, image hash and caption prompt version. Setting `variant` to `visual`
requires both. Automated local image captioning is still pending; the runner never invents
captions or silently treats text-only input as the visual variant.
