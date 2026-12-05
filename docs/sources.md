# Upstream verification and provenance

Inspected on 2026-12-05. Mutable web pages are cited for context; implementation pins use
immutable commits. Full downloaded research material is under gitignored `data/upstream/`
on the preparation host and is not redistributed with source code.

| Source | Verified use |
|---|---|
| [OpenOneRec repository](https://github.com/Kuaishou-OneRec/OpenOneRec/tree/a969edcadd579a06c1966ae1db5984e02f48beff) | Transformers quickstart, official SID-description prompt |
| [Residual codebook inference](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/a969edcadd579a06c1966ae1db5984e02f48beff/tokenizer/infer_res_kmeans.py) | checkpoint state dict and centroid geometry |
| [Codebook algorithm](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/a969edcadd579a06c1966ae1db5984e02f48beff/tokenizer/res_kmeans.py) | residual squared-Euclidean nearest-centroid inference |
| [Adaptation discussion #2](https://github.com/Kuaishou-OneRec/OpenOneRec/issues/2) | original Qwen3-Embedding-8B requirement; text-based codebook; alignment caveat |
| [Technical report](https://arxiv.org/abs/2512.24762) | research framing and benchmark scope |
| [OneRec checkpoint](https://huggingface.co/OpenOneRec/OneRec-1.7B-pro/tree/5dc1b097ab8194f48f14730e5400a276a22f4ca1) | Qwen3 architecture, vocab, template, Apache-2.0 license |
| [Item tokenizer weights](https://huggingface.co/OpenOneRec/OneRec-tokenizer/tree/4d4af6dc84df3442ee659825eeebf71c10e997e9) | released `model.pt`; no license file/metadata in snapshot |
| [Qwen embedding model](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af) | 4096 dimensions, last-token pooling, L2 normalization, Apache-2.0 |
| [Hermes provider docs](https://github.com/NousResearch/hermes-agent/blob/57c0bb88aaa5ab828ec8cf037de440110faa801a/website/docs/integrations/providers.md) | local OpenAI-compatible Ollama endpoint, 64K context requirement |
| [Hermes MCP configuration](https://github.com/NousResearch/hermes-agent/blob/57c0bb88aaa5ab828ec8cf037de440110faa801a/website/docs/reference/mcp-config-reference.md) | `mcp_servers`, stdio `command`/`args`/`env` schema |
| [PyTorch 2.7 release](https://pytorch.org/blog/pytorch-2-7/) | Blackwell/CUDA 12.8 wheel support |
| [Ollama Qwen3.5 4B](https://ollama.com/library/qwen3.5:4b) | published model tag; local digest/runtime not yet validated |

The local SID implementation is inference-only and independently checked against brute-force
distances. It does not import unpinned remote Python code or train a replacement codebook.

The Python package pins were resolved to a real `uv.lock`, installed and tested on macOS.
That verifies the preparation environment; it does not certify target CUDA execution.
