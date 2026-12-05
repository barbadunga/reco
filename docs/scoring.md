# Exact likelihood scoring

Given chat-template prompt tokens P and candidate tokens C, the primary score is:

```text
score(C | P) = sum_t log softmax(logits(P + C[:t]))[C[t]]
C = [sid_begin, a_code, b_code, c_code, sid_end]
```

All five SID tokens contribute by default. Prompt tokens, padding, EOS, chat-end tokens and
generated reasoning do not. The full pretrained vocabulary is the denominator at every
position; there is no softmax restricted to catalog items or permitted SID tokens. No length
penalty or per-item normalization is applied. These scores are conditional sequence log
likelihoods, not calibrated probabilities that a person will like an item.

If `score_sid_boundaries` is false, only the three code token log probabilities are summed.
The begin boundary still conditions code A; the full five-token sequence is passed to the
scorer and the raw per-token vector is retained. The end boundary then does not contribute.
The start-boundary term is common across candidates but the end-boundary term is not.

The actual tokenizer must encode each SID token atomically, distinguish all 24,578 vocabulary
entries and encode their concatenation identically. No offset is guessed in the production
adapter. Regression tests additionally assert the observed zero-code IDs.

`batched_scores` deduplicates identical token sequences before forwarding the model. It
right-pads variable-length candidates with an attention mask, selects logits beginning at
`len(prompt)-1`, and takes log-softmax in fp32. Each input receives its own score entry even
when multiple products share a SID. Empty candidates/prompts and invalid batch sizes fail.

`reference_scores` independently predicts one candidate token per forward with the growing
prefix. CPU tests compare both implementations using an actual randomly initialized Qwen3
transformer, including variable lengths, reordered candidates and duplicate SIDs. A uniform-
logit test checks the full-vocabulary denominator. Random weights test mechanics only.

The M0 runner also compares both paths on the **released checkpoint** when it is available.
Per-token maximum absolute error is reported. The acceptance tolerance is 1e-4 for fp32 and
0.05 for bf16 because different batch geometries can change low-precision attention results.
This is floating-point tolerance, not a claim of bitwise identity. Investigate larger errors;
the run raises and does not replace the results with baseline rankings. Near-tied item orders
can differ even within tolerance and must be inspected in later ranking experiments.

Shared-prefix KV caching is deliberately deferred. This implementation saves duplicate
candidate computation but recomputes the prompt for each unique candidate. The explicit
reference verification makes the current runner appropriate for a small M0 catalog.

## Prompt hypotheses

The official prompt describes a video from a SID; it is **not** a validated fashion-
recommendation prompt. New runs default to an English adaptation of that prompt, explicitly
labeled in the report. Set `example_language: "zh"` to reproduce the original Chinese prompt.
The experiment retains the actual prompt and template parameters for each run.
For candidate scoring, thinking is disabled through the official template so scores condition
on the assistant's answer prefix. Two English hypotheses are evaluated by default; the
Chinese comparison remains opt-in:

| Variant | Meaning |
|---|---|
| `intent_en` | English shopping intent plus explicitly positive SID history |
| `intent_zh` | Optional Chinese comparison; excluded from the default configuration |
| `history_en` | Next-item prediction framing with intent |

M0 uses empty history and a stated test intent. The helper accepts positive SID history for
future experiments; it does not claim reliable negative-feedback interpretation. Negative
feedback, persistent profiles and session refinements are M2/M3 work.

## Item-understanding controls

Items are described using only their SID, with an explicit instruction to respond in English.
Metadata is retained for comparison, never placed
in the description prompt. A seeded permutation cycle assigns another product's entire SID
as a shuffled control. Every product assignment changes, but collisions can make its SID
unchanged; `control_distinct` marks that limitation. Such pairs cannot establish transfer.

The blinded file hides correct/shuffled labels behind A/B. Human reviewers should rate
category, silhouette, colors and supported details against metadata/images, and count
unsupported claims. The current fixture has no acquired images, so visual comparison remains
pending. Do not infer success from fluent descriptions or mechanically valid tokens.

Collision metrics report both `(items - unique SIDs) / items` and the number of items involved
in collisions. Every SID maps to a list of all corresponding product keys. There is no
product-level tie breaking, embedding reranking or hybrid score yet; later improvements must
be reported separately from these raw OpenOneRec values.
