# Architecture and milestone boundaries

## Implemented M0 path

```mermaid
flowchart LR
  F[Local JSON or CSV] --> C[Product validation]
  C --> DB[(SQLite)]
  C --> E[Original Qwen3 embedding model]
  E --> V[4096-d vectors]
  V --> K[Released residual codebook]
  K --> S[SID to all product IDs]
  S --> O[OneRec Transformers adapter]
  O --> L[Raw likelihoods and descriptions]
  L --> R[JSON reports and blinded review]
  V --> DB
  S --> DB
```

`src/catalog/` defines the validated schema, file adapter and sequential indexing pipeline.
`src/models/` independently exposes the embedder, codebook, vocabulary checks and exact scorer.
`src/storage/` stores snapshots and representations in SQLite. `src/evaluation/` orchestrates
the feasibility experiment. `scripts/` provides explicit download, diagnose and experiment
entry points. No import starts a service or downloads a model.

Product identity is the JSON encoding of `[source, product_id]`, preventing accidental cross-
retailer collisions. Incremental imports use a transaction and reject older snapshots. Embedding
cache keys include normalized text, variant, model revision, precision, pooling, token limit
and representation format version. SID cache keys additionally include the codebook revision.
Changes invalidate product links while leaving old cached values reusable. Every colliding
product remains in the product-to-representation relation and generated SID mapping.

External product descriptions remain data. The importer accepts only declared schema fields,
rejects non-HTTP product/image URLs and escapes model control delimiters before embedding.
Descriptions are never evaluated or promoted to system instructions. This is not a general
prompt-injection detector; the future Hermes harness must also treat tool results as untrusted.

## Intended four services after M0

| Component | Responsibility | Current status |
|---|---|---|
| Catalog | import, normalization, captioning, embeddings, SIDs | file import/index core implemented; URL adapters and captions pending |
| Recommendation | filtering, scoring, collision resolution, rankings, preferences | independent model scorer implemented; service and baselines pending |
| Hermes integration | conversational context and MCP tool use | upstream configuration researched; MCP tools pending |
| Local Gradio gallery | real images, feedback, method comparison | deferred until feasibility gate |

The requested `src/recommendation`, `src/personalization`, `src/integrations` and `src/demo`
directories are reserved in this workspace; no fake implementations are supplied.

## Gate status

| Milestone | Evidence needed | Status |
|---|---|---|
| M0 | official inference, real clothing SIDs, controlled understanding and target memory | assets/mechanics passed; hardware and semantic experiments pending |
| M1 | 300–1,000 real products, exhaustive ranking, two embedding baselines and hybrid | not started |
| M2 | onboarding, durable positive/negative history, separate held-out labels | not started |
| M3 | all requested FastMCP tools, Hermes conversation/session distinction | not started |
| M4 | localhost gallery, images, feedback, blinded slate comparison | not started |
| M5 | second retailer and transfer without profile mutation | not started |

The original request requires completing each milestone before proceeding. The preparation
host cannot complete the target-hardware gate, so later milestones are explicitly deferred.
This repository is a tested feasibility implementation, not a completed interactive prototype.

If the semantic control experiment fails, record that failure. Subsequent M1 work can still
compare raw SID likelihoods against explicit embedding and hybrid alternatives, but it must
not rename those alternatives as successful OpenOneRec transfer.

## Evaluation still required

The M0 fixture is neither a taste profile nor a held-out preference set. M1/M2 must implement
separate onboarding/evaluation stores; NDCG@5/10, precision@10, recall@20 and pairwise accuracy
on labeled candidates; coverage and hard-constraint satisfaction; conversational consistency;
time/inspections until first liked product; two-retailer transfer; and randomized blinded slates.
Unrated items must remain unknown. No user preference metrics are reported by the M0 code.
