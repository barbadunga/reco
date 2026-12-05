# Local-first personal recommendation research

**M0 implementation and local asset validation are ready. M0 feasibility is not yet established.**
This repository starts with the research gate requested in the specification: can the released
OpenOneRec vocabulary represent previously unseen clothing products without fine-tuning?
It does not yet provide the M1–M5 recommender, Hermes MCP server, or gallery.

The preparation host is macOS/Apple Silicon with 24 GiB RAM, no NVIDIA GPU and no Ollama.
The user confirmed that the Ubuntu/RTX 5070 Ti host is unavailable. Actual CUDA inference,
new-clothing embeddings, semantic understanding and target peak memory remain pending.

Implemented and tested:

- Official OneRec tokenizer vocabulary validation and released codebook inference.
- Original Qwen3-Embedding-8B adapter, full 4096-dimensional normalized text representations,
  unquantized bf16 inference, and configurable CUDA/CPU weight offloading.
- Offline JSON/CSV product import, revision-aware embedding/SID caches, SQLite persistence.
- Independently callable exact candidate likelihood scorer and slow tokenwise oracle.
- Official-example runner (English adaptation by default), correct/shuffled SID description controls, two default English
  recommendation prompts, raw token scores, collision maps and blinded review files.
- Reproducible dependency lock, model commit pins, download hashes, diagnostics and failure reports.

## Local checks

Run from the repository root. Python 3.12 and `uv` are required.

```bash
UV_CACHE_DIR=.cache/uv uv sync --locked
uv run --locked python -m scripts.diagnose --output data/runs/environment.json
uv run --locked pytest -q
```

Tests do not download models. Two real-asset tests skip if assets are missing.
To run those tests and the independent asset validation (about 420 MB of public downloads):

```bash
HF_HOME=.cache/huggingface uv run --locked python -m scripts.download --component assets
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python -m scripts.m0 assets
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q
```

These commands have run on the preparation host. Results are in `docs/results/`.
Synthetic-vector checks validate codebook mechanics; they do **not** validate clothing transfer.

## Target Ubuntu experiment

See [setup](docs/setup.md) for NVIDIA compatibility, memory limits and model downloads.
On the Ubuntu 24.04 / RTX 5070 Ti host:

```bash
UV_CACHE_DIR=.cache/uv uv sync --locked
uv run --locked python -m scripts.diagnose --output data/runs/ubuntu-environment.json
HF_HOME=.cache/huggingface uv run --locked python -m scripts.download --component all
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked python -m scripts.m0 run \
  --catalog fixtures/hhv-small.json --output data/runs/clothing-001
```

`all` downloads approximately 20 GB; allow additional space for the environment and cache.
The run performs Phase A first, unloads OneRec, embeds and tokenizes the products, then reloads
OneRec for item understanding and scoring. It never substitutes another recommendation model.
Every inference model loads only local files with `trust_remote_code=False`.

Inspect `report.json`, then independently rate `blinded-review.json` before opening
`review-key.json`. A run finishing successfully leaves the semantic verdict pending.
For a production-sized catalog, first establish this small M0 experiment; the slow reference
scorer deliberately makes M0 unsuitable for a 1,000-item interactive session.

## Reading the results

- [Research findings and outstanding gates](docs/research-report.md)
- [Scoring definition and prompt experiments](docs/scoring.md)
- [Architecture and milestone boundaries](docs/architecture.md)
- [Pinned upstream evidence and licenses](docs/sources.md)
- [Hermes integration findings](docs/hermes.md)
- [Sample catalog provenance](fixtures/README.md)

The current fixture contains three real HHV products with paraphrased metadata. Prices are
historical snapshots, size availability is unknown, and image references have not been
acquired. It is an M0 input, not a live shopping catalog or a preference benchmark.

All private state and downloaded model files live under gitignored `data/`. No external
inference API, vector database, fine-tuning or retailer credentials are used.
