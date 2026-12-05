# M0 research report — 2026-12-05

## Finding

The released SID tokenizer can be loaded safely and its output vocabulary matches the
released OneRec language tokenizer. This establishes a necessary compatibility condition.
It does **not** establish semantic transfer to unseen clothing or recommendation quality.

The target Ubuntu machine was unavailable, as confirmed by the user. Work was prepared and
tested on the available Mac. No full Qwen3-Embedding-8B or OneRec weight inference was attempted;
there are no generated clothing SIDs, model descriptions or user preference results to report.

## Measured locally

| Check | Observation |
|---|---|
| Preparation host | macOS 26.6.2 arm64, 24 GiB RAM |
| CUDA / Ollama | absent |
| Python / Torch / Transformers | 3.12.9 / 2.7.1 / 4.51.3 |
| Released codebook loading | succeeded with `torch.load(weights_only=True)` |
| Codebook shape | 3 layers, 8,192 centroids per layer, 4,096 dimensions |
| Atomic distinct SID tokens | 24,578, IDs 151669 through 176246 |
| Official example SID token IDs | 176245, 152009, 166427, 173656, 176246 |
| Synthetic vector -> SID -> vocabulary | succeeded; not a clothing experiment |
| Exact scoring mechanics | batched vs independent tokenwise Qwen3 CPU tests passed |
| Persistence/cache/collision tests | passed |
| Target run | failed explicitly at CUDA guard; failure report persisted |
| Target GPU peak memory | unmeasured |
| New-catalog semantic transfer | unmeasured |

Machine-readable evidence:

- `results/environment-macos.json`
- `results/asset-checks.json`
- `results/tests.xml`
- `results/target-gate/report.json`

The downloaded `model.pt` is 402,655,183 bytes; SHA-256:
`f5a019612c8c85e27351eb3e19d9663c387faa8f6b7d5cea22c6e76f9a6e134e`.
The language tokenizer JSON SHA-256 is
`0ccf4231869d9f8755b55133c211b48521a298a86cddf8b59ba9fe0481ecd9ba`.
Model and source commit pins are recorded in `configs/models.lock.json`.

## Research limitations

The upstream catalog-adaptation discussion supports applying the released codebook to the
original Qwen3 text embeddings. It also suggests alignment work for domain adaptation; it
does not prove that no-fine-tuning fashion personalization will work. The trained domain is
not this clothing fixture. The repository must preserve a negative or inconclusive result.

The embedding adapter uses last-token pooling and L2 normalization from the Qwen model card.
The adaptation discussion does not specify the exact metadata serialization, instruction
prefix or normalization used to train the released codebook. Our structured metadata format
is therefore an explicit experimental choice; test serialization/pooling sensitivity before
attributing failure solely to the recommender. There is no substituted embedding model or
newly trained codebook.

The three HHV items are a small plumbing fixture, not a representative fashion sample. Their
metadata was manually transcribed/paraphrased from publicly readable product pages; image
acquisition and live availability verification are pending. A useful semantic experiment
needs diverse categories, colors and retailers, plus blinded judgments against real images.

The tokenizer-weight repository has no declared license at the pinned revision. OneRec and
the embedding model declare Apache-2.0. Do not infer the tokenizer's license from its neighbors.

Current Hermes documentation requires at least 64K context. A 4B quantized conversational
model's weight size alone is insufficient to establish coexistence with OneRec on 16 GB.
Ollama digest, configured context, actual memory and tool-use reliability must be measured
on the target before claiming an interactive fit.

## Next experiments, in order

1. On the target, run diagnostics and the official OneRec example. Inspect actual generated
   text, thinking mode, termination and peak memory. A 256-token cap may truncate the example;
   this is recorded explicitly and can be raised.
2. Encode unseen clothing using the original 8B embedder and released codebook. Inspect code
   usage, collision counts and the complete product mapping.
3. Generate descriptions from correct and shuffled SIDs, with the original metadata withheld
   from the model. Review the randomized A/B descriptions before opening the answer key.
4. Verify batched likelihoods against tokenwise inference on the released checkpoint. Compare
   the three documented prompt hypotheses; keep every raw score and boundary-token setting.
5. Record a positive, negative or inconclusive semantic result. Only then proceed to M1's
   baselines, full-catalog scoring and explicitly attributed collision resolution.

The hypothesis remains open. No quality, speed or GPU feasibility claim is inferred from
unit tests or valid SID syntax.
