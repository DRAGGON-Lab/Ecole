# E000 delayed recall · development pilot

On seed 17 the model with carried MAC state recovered all 256 validation answers at
epochs three and four. Resetting that same model at the segment boundary reduced
accuracy to exactly 25%. Full-context attention solved the task earlier and faster.

| Condition | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Active training seconds |
|---|---:|---:|---:|---:|---:|
| Short attention | 25% | 25% | 25% | 25% | 2.47 |
| Full attention | 28.13% | 100% | 100% | 100% | 2.28 |
| MAC | 25% | 34.38% | 100% | 100% | 283.24 |
| MAC reset during evaluation | 25% | 25% | 25% | 25% | Same checkpoint |

The pilot used the micro preset, horizon two, 64 symbols per example, 1,024 training
examples and four passes. The 256 validation answers share 64 independent distractor
sequences. A perfect score on this sample gives no guarantee about other seeds,
longer delays or harder tasks. The cue is repeated and also supplied as the first
query's correct answer. This measures retention of a redundant cue.

Short attention scored 95.31% on the local-copy control and 23.05% at the final random
position with 2.006 bits per symbol overall. All three models ran on all three tasks at
smoke scale. No held-out pilot or study tests were evaluated.

## Hardware and reproducibility

The tested driver and task files are preserved in Ecole commit d71d81b. Initial runs
preceded that commit and record the previous Git HEAD plus matching file hashes.
ATCG-FM 1b7bac8, PyTorch 2.13.0, FP32, one CPU thread. Training seconds exclude
validation and checkpoint time. The short probe below timed three steps after warm-up.
These rates are diagnostic. Some checks ran concurrently on the same machine.

| Model | Trainable parameters | State elements per stream | CPU symbols/s | MPS symbols/s |
|---|---:|---:|---:|---:|
| Short | 251,776 | 0 | 97,240 | 27,530 |
| Full | 251,776 | 0 | 107,058 | 42,759 |
| MAC | 251,264 | 67,968 | 924 | 194 |

The two-step MPS restart test measured a maximum absolute weight difference of
4.66 × 10⁻¹⁰. CPU interruption and recovery tests matched exactly, including after
damage to the latest checkpoint.

See the [walkthrough](README.md) for the generator, controls and separate study grid.
