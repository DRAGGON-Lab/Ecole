# E000 · Architectural fidelity to Titans MAC

**Verdict — describe the existing models as a small, gated Titans-MAC variant.**
They implement adaptive neural memory, persistent tokens and causal attention.
The published recipe differs in memory width, positions, update timing and context geometry.
The strongest evidence for the variant comes from the saved model configurations and
executable state transitions. The preset name alone is insufficient.

This review covers the six E000.10 epoch-16 CPU models used for the later synthetic
retrieval and generation studies. E000.11 also evaluates earlier milestones.
The scope is MAC and the corresponding Transformer control. MAG, MAL and standalone
memory are separate architectures. No weights were trained or converted for this audit.

## Evidence and reproducibility

The reference is Behrouz et al., [Titans, NeurIPS 2025][paper], 38-page proceedings PDF,
SHA-256 `9b0f0c4a0163abab6bc2f8acb105ae3c95f3fff25573aa71a252b0b9c040bf78`.
Page numbers below refer to that PDF. The evidence includes the figures and Appendix E.1.

- Ecole's [constructor](bench.py#L39), [widths](tasks.py), [tokenizer](transfer.py),
  [archive checks](exposure_report.py#L22) and [checkpoint loader](long_context.py#L20).
  The inspected Ecole checkout was `a9e025091a5638beb704ee4d9183ecdd77842fb3`.
- ATCG-FM `dba48467f2840e3e862c94262aee0f282093eb7e`, PyTorch 2.13.0.
  The [tiny preset][preset] sets expansion to 2 even though the [generic spec][config]
  defaults to 4. The [adapter][adapter] selects GatedMACBlock and replaces the outer
  feed-forward dimensions. The standard [Transformer mixer][attention] uses rotary attention.
- synbio-torch `890ec32c236a5c5473e4b59a87543aa5ea479e57`.
  Installed [MAC][mac], [memory][memory] and [state][state] files matched the Git objects
  byte for byte. The probe pins their SHA-256 hashes. This review applies to those sources,
  without assuming that a sibling working tree or a future release behaves identically.

## Architecture by component

“Match” refers to the stated mechanism. “Choice” flags details the paper leaves open
or describes inconsistently. “Difference” indicates a concrete departure from the recipe.

| Component | Finding in the executed path | Assessment |
|---|---|---|
| [§2.1, Eqs. 1–3][update] | Learned initial fast weights, zero initial surprise. Each valid token writes a key/value association using gradients of the memory MLP. The outer optimizer learns projections and initialization. | Match |
| Inner loss | Half the sum of squared residuals. Eq. 2 prints the full squared norm. Appendix F uses the half factor for linear memory. | Convention differs from Eq. 2. At fixed write rate the gradient is halved. |
| Surprise and forgetting | For gradient g, S' = ηS − θg and W' = (1 − α)W + S'. Inner forgetting is independent of outer AdamW decay. | Match to Eq. 3 |
| Gates, [pp. 29–30][mask] | Two learned sigmoid heads emit α, η, θ per output channel. Matrix rows share gates with biases. The second head also covers LayerNorm. Initial values 0.001, 0.9, 0.001 with zero head weights. | Input-dependent, layer-specific mechanism matches. Sharing and initialization are choices. |
| [§3.3][arch] memory network | Two biased linear maps, GELU between them, LayerNorm after the second, input residual around that path. Both biases and normalization scale/shift adapt. | Structure matches. **64 → 128 → 64** differs from published **64 → 256 → 64** at this width. Bias and normalization adaptation are choices. |
| [§2.2][chunk] and [E.1][setup] | Every token differentiates at the immediately preceding weights, equivalent to chunk size 1. The paper evaluates gradients at the previous chunk boundary with chunk size 16. | Difference in the update trajectory as well as parallelism. A 32-token attention segment does not set chunk size. |
| [§2.3][chunk] persistent memory | Four learned input-independent vectors per block, shared across examples, frozen during evaluation. | Mechanism matches. Published count 128. |
| [§3.1, Fig. 2][flow] retrieval | All queries for a segment read its incoming memory before writes. The memory branch projects normalized, position-enriched inputs. Each query returns one vector. | Core routing matches. 32 retrievals for 32 inputs vs 256 for 512 in E.1. The paper gives no unique compression rule. |
| Eq. 7 and [Fig. 4a][mask] | Layout is persistent, retrieval, current. Eq. 7 places current before retrieval. Fig. 4a's caption puts retrieval second. | Follows the caption. The paper is internally inconsistent. |
| Eq. 8 attention | Four heads of width 16, biased QKV and output projections, scaled softmax. Only current rows reach the output. Row i sees all persistent tokens and both streams through i. Invalid keys are blocked. | Causal choice. A plain triangle over the concatenation could expose future input through future query-derived retrievals. |
| Eq. 9 write | The input residual plus attention output passes through RMSNorm before the memory update. A separate causal query history supports a read immediately after each token's write. | Matches attention-conditioned writing. The paper's segment notation leaves within-segment read timing open. |
| Eq. 10 fusion and §3.3 | With residual stream y and post-write read r, E000 computes y + sigmoid(W[y,r] + b) ⊙ r. Attention's output projection precedes fusion. There is no separate normalized, gated final mixer projection after fusion. | Partial. The gate is explicit in code. Eq. 10 leaves the operator open. The detailed discussion following Eq. 13 concerns MAG. Exact MAC fusion equivalence is unverified. |
| §3.3 Q/K/V | Memory uses bias-free projections, SiLU, causal depthwise width-4 convolutions initialized to identity, then unit-length Q and K. V stays unnormalized. Three histories carry the last three inputs for pre-read, write and post-read. | Match on memory paths. Local attention has neither these convolutions nor Q/K normalization. Scope, activation order and grouping are underspecified. |
| §3.3 positions | MAC adds a learned 32 × 64 table after input RMSNorm in each block and restarts positions each segment. No rotary transform in MAC attention. The control rotates Q and K within its 64-token window. | **Difference** from RoPE. The comparison also varies position encoding. |
| §3.3 outer network | Pre-normalization, residual paths, SwiGLU, final RMSNorm, tied input/output embeddings, dropout zero. MAC outer hidden width 160, control 568. | RMSNorm and SwiGLU match. Tying and precise widths are local choices. The packed 320-channel MAC projection splits into two 160-channel halves. |
| Training graph | The [adapter][adapter] enables differentiable inner gradients during training. The [ordered trainer][trainer] carries state over two 32-token segments before backpropagation. Each example ends its stream. | Supports meta-gradients across the boundary. The paper does not establish an identical truncation policy. |
| Test time | Registered parameters stay fixed. Adaptive mode keeps writing fast weights with detached updates. Long-context probes carry detached state between complete segments. The reset control discards weights, surprise **and convolution histories**. | Adaptive behavior matches. Reset measures the whole carried state. It cannot isolate learned fast weights alone. |

Source anchors in synbio-torch are [memory lines 17–88][memory] for the MLP and gates,
[94–214][projection] for projections and loss, [216–344][write] for gradients and scan,
[MAC lines 16–35][mac] for visibility, [92–128][attend] for attention and
[168–219][gated] for the executed block. Masking skips invalid writes, while convolution
histories advance over the supplied tensor. The audit uses complete segments and makes
no claim about resuming a partially padded segment.

## Experimental comparability

[§4.1][arch] and [Appendix E.1][setup] describe language models at 170M parameters
and above, a 32K Llama 2 vocabulary, 4K training length, 512-token MAC segments and
a 2,048-token sliding window where applicable. Their prose gives AdamW, cosine
annealing, 4e-4, about 0.5M tokens per batch and 0.1 weight decay. Table 5 gives
different, scale-specific peak rates. No entry specifies a 250K-parameter recipe.

E000.10 uses the same two blocks, width 64, four heads and 11 vocabulary entries
in both models. Each symbol in `0123QKR` has one ID in order, followed by PAD 7,
BOS 8, EOS 9 and UNK 10. Training includes BOS and omits EOS. Each of 1,280
records contributes 64 targets per epoch. The final answer carries 32× loss weight
with normalization by summed weights. This gives 1,310,720 actual targets over
16 epochs, 512 per step, 2,560 updates. FP32 AdamW uses constant 3e-4, decay
0.1, clip norm 1, eight examples per update, microbatches of two for MAC and
eight for the control.

The 64-token control sees the entire training record. At long delays the rolling
control loses direct access to earlier writes by design. Report the visible-cue
and hidden-cue regimes separately. A win over the cropped window cannot establish
superiority over full-context attention. The digit tasks measure synthetic recall
and conditional generation. They do not reproduce the paper's language benchmarks.

## Measured parameter and state accounting

All counts below come from instantiated models. State is scalar elements per stream
across both blocks. It excludes gradients, activations and optimizer buffers.

| Model | Outer hidden | Trainable | Recurrent | Status |
|---|---:|---:|---:|---|
| Transformer | 568 | 251,904 | 0 | Archived |
| MAC 2× | 160 | 251,392 | 67,968 | Archived |
| MAC 4× | 160 | 334,336 | 134,016 | Constructed only |
| Transformer | 784 | 334,848 | 0 | Constructed only |

Per 2× block the memory contains 16,576 linear parameters plus 128 LayerNorm
parameters, giving **16,704**. Each stream carries this many fast values and
as many surprise values plus 3 × 3 × 64 history scalars. Across two blocks
that is 265.5 KiB in FP32. At 4× it becomes 523.5 KiB. Widening adds 16,512
memory parameters and 24,960 gate parameters per block. The dynamic copies are
excluded from trainable totals. A wider gate accounts for more of the increase
than the memory MLP itself.

## CPU evidence

All six epoch-16 archives passed manifest, milestone hash (epochs 4, 8, 16),
step history, runtime, configuration and parameter checks. This verifies local
consistency against the manifests. It does not re-run training or authenticate the
original data source. Checkpoint SHA-256 prefixes are included for comparison.

| Seed | Transformer | MAC | Max fast-weight change | Carry gradient norm | Surprise gradient norm |
|---|---|---|---:|---:|---:|
| 17 | 4453a3743bde | fc655ab09800 | 0.062287 | 0.126116 | 0.00018361 |
| 42 | 73aad1790bf1 | 556d4072f670 | 0.113194 | 2.147381 | 0.00014290 |
| 73 | 9de04f21c03b | 3712ce8c05df | 0.036817 | 2.792912 | 0.00011891 |

For every MAC seed, changing the last 16 of 32 symbols gave **zero maximum
absolute logit difference** on the first 16. A separate two-write calculation
using the implementation's projections and gates reproduced all fast and surprise
tensors in both blocks with **zero maximum absolute error** (tolerance 1e-6).
Registered parameters were unchanged in evaluation. The first block's input
matrix changed in fast state. The last logit for symbol 0 in segment two had a
nonzero derivative with respect to that carried matrix. Squared surprise norm
had a nonzero derivative with respect to its initialization. These probes show
graph connectivity on a fixed input. They do not measure useful recall, prove
causality on all inputs or identify the authors' exact implementation.

## Reproduce and extend

Use the pinned worktree from [E000 section 8](README.md#8--e0009-final-answer-supervision).
Run from Ecole with the ATCG-FM environment. The first two commands after setup
require no archives. The last one reads trusted local E000.10 files.

```bash
PY=../ATCG-FM/.venv/bin/python
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src:$P/atcg-sequence/src"
"$PY" experiments/E000/fidelity.py
"$PY" -m pytest -q experiments/E000/test_fidelity.py
"$PY" experiments/E000/fidelity.py --root runs/E00010
```

Exercise — predict the increase from widening just the two linear memory layers.
Compare it with the change in the JSON `counts` and `expansion4` pairs
(trainable, recurrent). Account for the remainder using the two gate heads.

## Recommendation for E000.15

1. Preserve the archives. Test width first with the 4× MAC and width-784 control
   above (512 parameters apart, about 0.15%). Retain both historical arms.
   This tests expansion with added capacity. A fixed-budget MAC sensitivity
   comparison would also need to redistribute capacity elsewhere.
2. In separate versioned variants introduce rotary positions, then chunk-16
   gradient evaluation. Specify positions for persistent and retrieval tokens,
   retain causal visibility tests and count parameters again after each change.
   Keep the tokenwise implementation as a reference for chunk size 1.
3. Separate carried history from adaptive storage by independently resetting
   convolution histories and fast-weight/surprise pairs. Include a control with
   direct cue access at longer lengths. Keep seeds, targets and decoding fixed.
4. Before claiming recipe fidelity, specify a 256-from-512 retrieval mapping,
   output normalization and projection order, and the treatment of Q/K/V in each
   branch. Record these as assumptions until independently verified. The
   [published ablations][ablation] do not establish that 4× is necessary or
   optimal for this task.

[paper]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=1
[update]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=4
[chunk]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=5
[flow]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=6
[arch]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=7
[ablation]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=10
[mask]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=30
[setup]: https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf#page=32
[preset]: https://github.com/DRAGGON-Lab/ATCG-FM/blob/dba48467f2840e3e862c94262aee0f282093eb7e/packages/atcg-models/src/atcg/models/presets.py#L88
[config]: https://github.com/DRAGGON-Lab/ATCG-FM/blob/dba48467f2840e3e862c94262aee0f282093eb7e/packages/atcg-models/src/atcg/models/config.py#L114
[adapter]: https://github.com/DRAGGON-Lab/ATCG-FM/blob/dba48467f2840e3e862c94262aee0f282093eb7e/packages/atcg-models/src/atcg/models/titans/mac.py#L18
[attention]: https://github.com/DRAGGON-Lab/ATCG-FM/blob/dba48467f2840e3e862c94262aee0f282093eb7e/packages/atcg-models/src/atcg/models/mixers/attention.py#L21
[trainer]: https://github.com/DRAGGON-Lab/ATCG-FM/blob/dba48467f2840e3e862c94262aee0f282093eb7e/packages/atcg-runtime/src/atcg/runtime/ordered_comparison.py#L283
[mac]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/mac.py#L16
[attend]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/mac.py#L92
[gated]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/mac.py#L168
[memory]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/memory.py#L17
[projection]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/memory.py#L94
[write]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/memory.py#L216
[state]: https://github.com/DRAGGON-Lab/synbio-torch/blob/890ec32c236a5c5473e4b59a87543aa5ea479e57/src/synbiotorch/models/titans/state.py
