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

## Lesson · Which part of memory carries the answer?

Run this from Ecole after completing the CPU recall pilot with seed 17.

```bash
../ATCG-FM/.venv/bin/python experiments/E000/memory_probe.py
```

The probe verifies the checkpoint and validation hashes, then writes memory_probe.json
beside the checkpoint. It preserves the trained parameters and changes only the
runtime state entering the second segment. No optimizer updates or test examples
are used. Results below are exploratory, from epoch 4 (step 512).

Take four examples with cues 0, 1, 2 and 3. Their second-segment inputs are identical.
Rotate the states by one row so that the donor cues become 1, 2, 3 and 0.
For each intervention, predict whether the answer follows the original cue or the donor.

| State entering segment two | First quartet predictions | Original accuracy | Donor agreement | Original target loss (bits) |
|---|---|---:|---:|---:|
| Unchanged | 0 1 2 3 | 100% | 0% | 0.2575 |
| Reset | 0 0 0 0 | 25% | 25% | 3.0890 |
| Entire donor state | 1 2 3 0 | 0% | 100% | 4.5529 |
| Donor fast weights | 1 2 3 0 | 0% | 100% | 4.5152 |
| Donor momentum | 0 1 2 3 | 100% | 0% | 0.2576 |
| Donor projection histories | 0 1 2 3 | 100% | 0% | 0.2575 |
| Donor fast weights and momentum | 1 2 3 0 | 0% | 100% | 4.5528 |

Accuracy and loss summarize 64 quartets (256 examples). Digit accuracy is four-way.
Loss is the mean of −log₂ p(original answer) over the full vocabulary. A reset
model must get one answer right per quartet, even if it confidently favors one
digit. That explains why 25% accuracy can coincide with more than two bits of loss.

Swapping the entire state checks that permutation behaves as expected. The selective
swap is more informative. Changing only the fast weights in both blocks redirected
all predictions. Momentum slightly altered loss without flipping the winning digit.
This probes information crossing one boundary. Momentum or histories could still
matter when forming or reading those weights. The task repeats the cue and the
experiment uses one rotation and one checkpoint. It does not identify a unique
storage location within a block or establish general long-term recall.

## E000.3 · What happens one segment beyond training?

The frozen seed-17 epoch-four model picked digit 0 on **every** extended example,
including the exploratory 96-symbol follow-up. The four answers occur equally often.
A constant prediction is therefore correct 64 times out of 256 at each length.

| Symbols | Segments | Inserted digits | Correct | Mean answer loss (bits) |
|---:|---:|---:|---:|---:|
| 64 | 2 | 0 | 256 | 0.2575 |
| 96 (follow-up) | 3 | 32 | 64 | 7.7127 |
| 128 | 4 | 64 | 64 | 6.0910 |
| 256 | 8 | 192 | 64 | 4.7280 |
| 512 | 16 | 448 | 64 | 4.6061 |
| 1,024 | 32 | 960 | 64 | 4.5469 |

The experiment holds learned parameters fixed. MAC still updates its per-example
memory. After the first 32 inputs, each quartet receives a common prefix of a
deterministic random digit stream. The original final 32 inputs, including Q, are
unchanged. Each query runs on a separate branch. No query updates reach the next
length. Reset needs only one evaluation per quartet because the final segment is
identical across lengths. The 64-symbol and reset predictions reproduced the prior
probe exactly. The same 64 validation quartets appear throughout, so lengths are
paired. Test data remains reserved.

**Lesson.** Chance accuracy can hide systematic mistakes. A uniform four-digit
predictor would cost two bits per answer. The much larger 96-symbol loss indicates
low probabilities for correct answers on some examples. Loss uses all nine logits,
while accuracy ranks only the digits. The model may still encode the cue even if
the winning digit is constant. This experiment cannot distinguish overwritten
memory from failure to read it, or locate a precise forgetting threshold.
The next diagnostic is to compare the final answer after allowing or withholding
memory writes during just the inserted segment.

Reproduce from the Ecole root with the saved pilot. Four workers are optional.
The main chart excludes the post-hoc midpoint.

```bash
E=experiments/E000
D=runs/E000/pilot-micro-recall-mac-L64-H2-17-cpu
../ATCG-FM/.venv/bin/python "$E/retention.py" --workers 4
../ATCG-FM/.venv/bin/python "$E/retention.py" --workers 4 --midpoint
.venv/bin/python "$E/retention_plot.py" "$D/retention.json"
```

Inspect retention.json and midpoint.json in the run directory. For each quartet
compare the four predictions at length 64 with the 96-symbol predictions. The
extra_sha256 field identifies the complete distractor stream before truncation.

## E000.4 · Does the failure follow the fast weights?

We replayed the same 64 validation quartets from the 96-symbol follow-up.
The seed-17 epoch-four checkpoint stayed fixed. Every final segment used adaptive
memory and identical query inputs within each quartet. Both the ordinary and reset
conditions reproduced the earlier predictions and answer losses.

| Memory entering the final segment | Correct out of 256 | Accuracy | Mean answer loss (bits) |
|---|---:|---:|---:|
| A · Ordinary updates during distraction | 64 | 25% | 7.7127 |
| B · Freeze writes only during distraction | 256 | 100% | 0.2575 |
| C · Restore only pre-distraction fast weights | 256 | 100% | 0.3204 |
| D · Reset all state before the query | 64 | 25% | 3.0890 |
| E · Keep post-distraction fast weights and restore everything else | 64 | 25% | 4.6030 |

**Exercise.** Compare A with C, then C with E. Which component tracks the switch
between predicting zero for every cue and answering correctly? Both blocks underwent
the same intervention. C retains momentum and projection histories produced during
ordinary distraction. E reverses the swap. B holds fast weights and momentum fixed
while projection histories can still advance. B and C gained 75 percentage points
over A in every quartet. The paired standard error is zero on this sample, which does
not measure variation across model seeds.

The choice of fast weights controlled recall in these interventions. The extra segment
alone did not prevent the final query from working. This does not show whether updates
erased the cue, suppressed it, or changed how the final segment reads it. The mixed
states are experimental interventions. Freezing writes here relies on knowing where
the distractors occur. It does not establish a general memory policy.

From the Ecole root, first run the midpoint command above if needed, then run

```bash
../ATCG-FM/.venv/bin/python experiments/E000/forgetting.py
```

The driver checks the checkpoint, validation and distractor hashes, then writes
forgetting.json beside midpoint.json. It never trains or opens the held-out test.

## E000.5 · When does recall fail, and which layer can rescue it?

The first error appeared at write 7. By write 19, the model predicted digit zero
on all 256 validation examples. This is a curve of fast-weight interventions, not
a sequence-length threshold. We replayed the same final query with both blocks'
fast weights saved after each distractor write, holding momentum and projection
histories at their pre-distraction values. The query itself used adaptive writes.
The zero-write point replicated the original 64-symbol result. The final point
replicated E000.4 condition E, which differs from ordinary evaluation.

| Distractor writes | Correct | Accuracy | SE across 64 quartets (pp) | Answer loss (bits) |
|---:|---:|---:|---:|---:|
| 0 | 256 | 100% | 0 | 0.2575 |
| 6 | 256 | 100% | 0 | 0.2924 |
| 7 | 255 | 99.61% | 0.39 | 0.3191 |
| 10 | 235 | 91.80% | 1.68 | 0.5807 |
| 12 | 172 | 67.19% | 3.19 | 1.0549 |
| 14 | 113 | 44.14% | 2.54 | 1.6740 |
| 16 | 76 | 29.69% | 1.23 | 2.2404 |
| 19 | 64 | 25% | 0 | 2.8963 |
| 32 | 64 | 25% | 0 | 4.6030 |

A separate intervention used the ordinary state after 32 writes and replaced only
the named layer's fast weights with their pre-distraction values.

| Restored weights | Correct | Answer loss (bits) |
|---|---:|---:|
| Neither | 64 | 7.7127 |
| Layer 1 only | 256 | 1.0273 |
| Layer 2 only | 64 | 7.4665 |
| Both (E000.4 C) | 256 | 0.3204 |

Layer 1 restoration was sufficient to recover all winning digits on this checkpoint.
Restoring layer 2 as well improved probability assignments. Neither observation
establishes a unique location for the cue or proves erasure.

| Measurement | Layer 1 | Layer 2 |
|---|---:|---:|
| Weight norm, write 1 → 32 | 9.931 → 9.551 | 9.335 → 9.061 |
| Cosine to initial weights at write 32 | 0.98291 | 0.99691 |
| Mean weight change norm | 0.06006 | 0.02645 |
| Mean momentum norm | 0.05852 | 0.02398 |
| Mean decay gate α | 0.001069 | 0.001220 |
| Mean momentum gate η | 0.894134 | 0.888986 |
| Mean learning-rate gate θ | 0.001196 | 0.001140 |

Norms are Euclidean over flattened fast parameters or momentum. Each projection
channel contributes once to each gate mean. Averages can hide channel-specific
changes. These observations do not identify which gate causes the error.

**Exercise.** Move the chart slider to write 14. Layer 1 cosine is still 0.99617
while recall is 44.14%. Global similarity measures the direction of the whole
weight vector. Some changes can alter the winning digit while barely changing
that direction. Compare writes 19 and 32 to see confidence change at fixed accuracy.

Run from the Ecole root after E000.4. The temporary write observer depends on the
pinned synbio-torch implementation. The script checks exact equality of observed
and unobserved final-position logits and all recurrent tensors for the middle segment.
It checks the ordinary and post-fast-only results against E000.4 for every quartet.

```bash
D=runs/E000/pilot-micro-recall-mac-L64-H2-17-cpu
../ATCG-FM/.venv/bin/python experiments/E000/dynamics.py --workers 4
.venv/bin/python experiments/E000/dynamics_plot.py "$D/dynamics.json"
```

Open dynamics.html in the run directory. The JSON contains per-quartet results
and all 33 snapshots. Only seed 17 validation was used. The test remains reserved.

## E000.6 · Which updates interfere with delayed recall?

Three independently initialized MAC pilots trained for four epochs on the same
ordered synthetic examples. All scored 256/256 at length 64 and 64/256 with state
reset. We then inserted the same 32 distractors as E000.4. Gate changes applied in
both layers during distraction only. The final query always used adaptive memory.
See the [equations, exercise and commands](README.md#5--e0006-gate-interventions).

| Condition | Seed 17 | Seed 42 | Seed 73 | Mean accuracy | Seed SD (pp) | Gain (pp) | Mean bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64-symbol control | 256 | 256 | 256 | 100% | 0 | — | 0.2272 |
| Ordinary 96-symbol | 64 | 227 | 148 | 57.16% | 31.84 | 0 | 4.8555 |
| No decay | 64 | 236 | 152 | 58.85% | 33.60 | 1.69 | 4.8241 |
| No momentum carry | 256 | 255 | 256 | 99.87% | 0.23 | 42.71 | 0.2769 |
| No new gradient contribution | 256 | 247 | 256 | 98.83% | 2.03 | 41.67 | 0.3707 |
| Freeze writes | 256 | 256 | 256 | 100% | 0 | 42.84 | 0.2272 |
| Restore layer 1 fast weights | 256 | 256 | 256 | 100% | 0 | 42.84 | 1.3597 |
| Restore layer 2 fast weights | 64 | 245 | 162 | 61.33% | 35.39 | 4.17 | 3.8065 |

Seed columns count correct answers out of 256. Gain is relative to ordinary updates
on the same examples. SD is across training seeds. Loss uses the probability of the
correct answer over the entire vocabulary. The same 64 independent distractor
quartets were reused for each seed. These are exploratory validation measurements.
The seed-17 observations informed this experiment. Seeds 42 and 73 are new replications.

**Interpretation.** Complete collapse did not replicate across seeds. Restoring
layer 1 recovered all winning digits in every run, though the loss remained higher
than with frozen writes. Both suppressing momentum carry and suppressing new gradient
contributions helped all seeds. Removing explicit decay alone helped little.
Disabling either term also changes the magnitude and trajectory of the writes.
This design cannot isolate an interaction or identify momentum as the sole cause.
The experiment supplies the distraction boundaries. It does not show that the model
can learn when to protect memory.

**Exercise.** Inspect seed 42. Removing decay recovers nine answers while increasing
loss from 1.6800 to 1.7182 bits. A correct top-ranked digit and high probability on
the correct answer measure different things. For a follow-up, compare a matched
write-size control before attributing the improvement to the direction of momentum.

## E000.7 · How much does update magnitude explain?

We evaluated the same three frozen MAC checkpoints on 64 validation quartets
per seed. There was no new training. The 100%, 90%, 50% and 0% conditions multiply
the learned momentum gate during distraction. The final two rows match the norm of
each weight change to a reference run. All ordinary and zero-carry predictions on
noise reproduced E000.6. The maximum relative error across matched steps was
0.00076%. See the [equations and reproduction commands](README.md#6--e0007-momentum-and-matched-step-lengths).

| Momentum during noise | Step sizes | Seed 17 | Seed 42 | Seed 73 | Mean | Mean answer bits |
|---|---|---:|---:|---:|---:|---:|
| 100% | Own | 25.00% | 88.67% | 57.81% | 57.16% | 4.8555 |
| 90% | Own | 37.11% | 100% | 96.48% | 77.86% | 2.1605 |
| 50% | Own | 100% | 100% | 100% | 100% | 0.3783 |
| 0% | Own | 100% | 99.61% | 100% | 99.87% | 0.2769 |
| 0% | Match 100% | 25.78% | 99.22% | 96.48% | 73.83% | 1.3463 |
| 100% | Match 0% | 75.78% | 100% | 100% | 91.93% | 2.6813 |

Changing the size of ordinary updates to the zero-carry reference recovered 34.77
percentage points on average. The first layer's mean step norm fell from 0.05980
to 0.01442 and the second layer's from 0.02505 to 0.01170. With ordinary sizes
fixed, removing carryover still gained 16.67 points on average. The gain ranged
from 0.78 points on seed 17 to 38.67 on seed 73. At zero-carry sizes, the mean
gain was 7.94 points. These contrasts depend on the reference path. They are
not additive shares of a single effect. Momentum also changes update direction
and the unscaled buffer carried into the query.

**Second cue.** With ordinary updates the winning digit matched the second cue in
138 of 768 paired presentations. Even before inserting that cue, 110 answers
already matched it. The net change was 3.65 percentage points. At half carryover
the model selected the original digit 767 times and the second digit once.
These are 256 examples reused across three training seeds. No rule specified which
cue should win. The task tests sensitivity to a competing cue, not whether the
model can learn an instruction to replace old information. A useful follow-up
would explicitly distinguish keep and replace trials and balance the two objectives.

**Exercise.** In runs/E000/momentum.html compare seed 17 with seed 73 at ordinary
step sizes. Then compare half and zero carry on noise. Half carry wins by a single
answer but has higher mean loss. This pilot provides no basis to select a universally
optimal gate value. The test partition remains reserved.

## E000.8 · Can the model follow a conditional write?

Nine CPU runs at revision a159110 used the same 327,680 targets each.
The Transformers had 251,904 trainable parameters and MAC had 251,392 plus
67,968 recurrent state elements per stream. All reached step 640. These are
epoch-four validation means over seeds 17, 42 and 73. Each seed saw the same
320 validation prompts. Pair counts give the number solved out of 144 per seed.

| Mode | Overall | K | R | KKK | RRR | Pairs by seed | Answer bits |
|---|---:|---:|---:|---:|---:|---|---:|
| Short Transformer | 52.08% | 25% | 95.83% | 25% | 91.67% | 8 / 0 / 0 | 1.4979 |
| Full Transformer | 43.85% | 48.96% | 60.42% | 45.83% | 58.33% | 0 / 0 / 0 | 1.8097 |
| MAC | 31.67% | 29.17% | 41.67% | 28.12% | 51.04% | 0 / 0 / 2 | 1.9365 |
| MAC reset | 29.58% | 25% | 29.17% | 25% | 25% | 0 / 0 / 0 | 6.6607 |

Every trained model solved the early local query perfectly. Copying the final
candidate mechanically gives 55% overall and zero pairs. The short model's
performance resembles this shortcut. It scored 95.83% on R but 0% on KRK,
where the middle candidate must win. The full Transformer recovered some
original cues yet solved no changed-answer pairs. None demonstrated reliable
conditional updating. Reset's high loss measures probability across the entire
vocabulary even when the top digit is correct.

**Exercise.** Open `runs/E0008/selective.html` and compare seed 73 with seed 17
at epoch four. Does clearing memory always move MAC accuracy in the same
direction? The same prompts are reused, so three runs do not triple the number
of independent examples. Test data remains reserved.

**Next controlled comparison.** Give the final answer more weight during
training while keeping examples, steps, model sizes and seeds fixed. Compare
against the current all-position loss using Both as the primary measure.
This would test whether sparse answer supervision limits learning. This pilot
alone cannot identify the mechanism of failure.

## E000.9 · Does stronger answer supervision change the result?

We repeated the nine E000.8 CPU pilots at each of three weights. Driver
07d02cb and ATCG-FM dba4846 used the E000.8 splits and order. Every run
completed 640 updates on 327,680 targets. All 644 metric records in each
1× run matched E000.8 exactly after excluding elapsed time.

Epoch-four validation means follow. Counts are out of 144 changed-answer
pairs per seed, in order 17, 42 and 73. Reset reuses MAC weights.

| Model | Weight | Overall | Both | Pairs by seed | Answer bits |
|---|---:|---:|---:|---|---:|
| Short Transformer | 1× | 52.08% | 1.85% | 8 / 0 / 0 | 1.498 |
| Short Transformer | 8× | 74.58% | 53.94% | 78 / 79 / 76 | 0.875 |
| Short Transformer | 32× | 85.00% | 76.62% | 110 / 110 / 111 | 0.515 |
| Full Transformer | 1× | 43.85% | 0.00% | 0 / 0 / 0 | 1.810 |
| Full Transformer | 8× | 81.25% | 65.28% | 71 / 67 / 144 | 0.667 |
| Full Transformer | 32× | 100.00% | 100.00% | 144 / 144 / 144 | 0.074 |
| MAC | 1× | 31.67% | 0.46% | 0 / 0 / 2 | 1.937 |
| MAC | 8× | 50.10% | 0.46% | 0 / 1 / 1 | 1.675 |
| MAC | 32× | 72.71% | 49.07% | 67 / 82 / 63 | 1.112 |
| MAC reset | 1× | 29.58% | 0.00% | 0 / 0 / 0 | 6.661 |
| MAC reset | 8× | 35.00% | 0.23% | 0 / 0 / 1 | 4.762 |
| MAC reset | 32× | 27.92% | 0.69% | 1 / 0 / 2 | 4.778 |

**Interpretation.** The 1× failure depended strongly on the training objective.
At 32× full attention solved every validation pair and short attention reached
the 85% overall ceiling. MAC benefited from 32× in every seed. Clearing its
state disrupted performance, but the model never trained with this reset.
The drop alone cannot distinguish stored cue information from a broader
distribution shift. These are 40 shared validation contexts. Generalization
to other programs, lengths and held-out examples remains unmeasured.

**Exercise.** Open `runs/E0009/supervision.html`. Compare 1× and 8× MAC
overall accuracy with Both. The model got more individual answers right
while solving the same total number of pairs. Then inspect the 8× full
Transformer one seed at a time before drawing conclusions from the mean.

## E000.10 · Does the gap persist with more training?

Six CPU continuations at Ecole revision 2c334f2 restored E000.9's 32×
epoch-four checkpoints with ATCG-FM dba4846. They kept the original optimizer,
seed, data order and validation protocol. Each added 1,920 optimizer steps
on the same training rows. The report verified all six parent histories,
2,560 steps per run and 18 milestone checkpoint digests. Test stayed reserved.

| Mode | Epoch | Pairs solved by seed 17 / 42 / 73 | Both | Overall | Answer bits |
|---|---:|---|---:|---:|---:|
| Full Transformer | 4 | 144 / 144 / 144 | 100% | 100% | 0.0744 |
| Full Transformer | 8 | 144 / 144 / 144 | 100% | 99.90% | 0.0159 |
| Full Transformer | 16 | 144 / 144 / 144 | 100% | 99.90% | 0.0092 |
| MAC | 4 | 67 / 82 / 63 | 49.07% | 72.71% | 1.1119 |
| MAC | 8 | 141 / 143 / 144 | 99.07% | 99.48% | 0.0502 |
| MAC | 16 | 142 / 139 / 144 | 98.38% | 98.96% | 0.0681 |
| MAC reset | 4 | 1 / 0 / 2 | 0.69% | 27.92% | 4.7781 |
| MAC reset | 8 | 0 / 4 / 9 | 3.01% | 30.83% | 6.7793 |
| MAC reset | 16 | 6 / 0 / 15 | 4.86% | 34.58% | 5.3682 |

**Finding.** MAC gained 50 percentage points between epochs four and eight.
Between eight and sixteen it solved one additional pair for seed 17, four
fewer for seed 42 and the same number for seed 73. The mean decline was
0.69 percentage points. These three training seeds share 144 validation
pairs, so the data do not establish a lasting plateau or overfitting.
MAC learned more slowly on this task and nearly closed the accuracy gap.
At epoch sixteen the full Transformer still assigned higher probability to
the correct answer on average. Clearing MAC state sharply reduced performance,
although the reset itself also changes the distribution of internal states.

**Exercise.** In `runs/E00010/exposure.html`, compare MAC seed 42 with seed 73
from epochs eight to sixteen. Inspect KKK and RKK separately. When a model
succeeds on these fixed instruction layouts, what evidence would you need to
conclude it can execute a longer, unfamiliar program?

## E000.11 · Does the rule transfer?

We evaluated all 18 frozen E000.10 checkpoints on 832 new synthetic digit
prompts each. The evaluator checked model tensors and checkpoint hashes for
changes. Epoch 16 is the primary comparison. The dashboard also shows epochs
four and eight. No optimizer ran in this evaluation. Test stayed reserved.

Each cell reports the mean percentage of changed-answer pairs solved across
seeds 17, 42 and 73. The denominator is per seed. Identical probes were reused
across training seeds. MAC reset uses the same trained weights.

| Probe | Pairs | Full Transformer | MAC | MAC reset |
|---|---:|---:|---:|---:|
| Familiar layout | 60 | 100.00% | 96.11% | 2.22% |
| Shifted positions | 60 | 67.78% | 48.33% | 2.22% |
| Longer delay | 60 | 37.22% | 37.22% | 5.56% |
| Repeated candidates | 60 | 100.00% | 80.00% | 2.78% |
| Two commands | 28 | 96.43% | 96.43% | 4.76% |
| Four commands | 124 | 70.70% | 50.81% | 0.27% |

**Reading the tie.** On the longer delay, full attention solved 25, 34 and
8 pairs. MAC solved 24, 21 and 22. The same mean hides different behavior.
For individual prompts ending in R, MAC was correct 97.92% of the time.
For prompts ending in K it was correct 42.19% of the time. The corresponding
full-attention scores were 67.19% and 55.73%.

| Final K on longer delay | Full Transformer | MAC |
|---|---:|---:|
| Keep original cue (KKK) | 47 / 48 | 46 / 48 |
| Retain earlier replacement (KRK, RKK, RRK) | 60 / 144 | 35 / 144 |

MAC retained earlier replacements on 143 of 144 familiar-layout presentations.
This comparison suggests a specific difficulty using writes at unfamiliar
positions. Earlier writes now occur in the first segment, the last command
moves to the start of segment two, and more distractors precede the query.
The probe cannot isolate those effects. Four commands also require closer
spacing. These small, correlated groups support exploratory conclusions only.

**Exercise.** In `runs/E00011/programs.csv`, filter for epoch 16, mode mac
and program RKK. Compare control against delay, then repeat for KKK.
These programs both end in two keep instructions. What changes is the source
of the digit that must survive.

## E000.12 · How far can a cue or replacement travel?

The epoch-16 checkpoints trained with 64 inputs. This CPU probe tests
inference at up to 64 times that length. Each cell counts correct answers
out of 96 presentations, comprising eight backgrounds × four targets × three
training seeds. A constant guess within every quartet scores 24.

| Inputs | Window cue | MAC cue | Window replacement | MAC replacement | Reset replacement |
|---:|---:|---:|---:|---:|---:|
| 64 | 94 | 90 | 96 | 93 | 27 |
| 96 | 24 | 53 | 31 | 85 | 24 |
| 128 | 24 | 36 | 24 | 78 | 24 |
| 256 | 24 | 25 | 24 | 69 | 24 |
| 512 | 24 | 23 | 24 | 53 | 24 |
| 1,024 | 24 | 22 | 24 | 51 | 24 |
| 2,048 | 24 | 24 | 24 | 42 | 24 |
| 4,096 | 24 | 27 | 24 | 16 | 24 |

Reset cue scores were 24 throughout. At 1,024 inputs, MAC retrieved the
replacement on 20, 8 and 23 of 32 trials for seeds 17, 42 and 73. At 2,048
the counts were 19, 9 and 14. The advantage varied by seed and disappeared
by 4,096. The original cue was already near chance at 256. At 1,024 the
replacement answer loss was 3.62 bits despite 53.13% digit accuracy. The
model can still assign very low probabilities to correct answers on misses.

These results show some long-range transfer for a replacement written at
a familiar position. The window sees no target information from 128 onward.
Native long attention and length-matched training remain untested. The
replacement is 30 tokens more recent than the initial cue, is explicitly
marked and appears in a different segment. E000.11 placed earlier writes
in unfamiliar positions. The two probes address different layouts.

## E000.13 · Can a checkpoint generate and execute a continuation?

Valid outputs across seeds 17, 42 and 73 follow. The same small prompt sets
were reused across checkpoints. The prompts contain only artificial symbols.
There are 336 continuations overall. The last answer in Finish and Program
is greedy even when the preceding continuation is sampled.

| Task | Transformer greedy | MAC greedy | Transformer sampled | MAC sampled |
|---|---:|---:|---:|---:|
| Cue | 12/12 | 12/12 | 12/12 | 12/12 |
| Finish | 48/48 | 44/48 | 47/48 | 44/48 |
| Program | 23/24 | 20/24 | 18/24 | 18/24 |

Both models produced 18 well-formed sampled programs and answered all
18 correctly. Of those, 17 Transformer and 15 MAC programs also had distinct
candidates. The greedy MAC program counts were 8, 4 and 8 of eight.
The small number of prompts and draws limits comparisons of decoder quality.

**Exercise.** Open `runs/E00013/comparison.html`. For seed 42 inspect how
a generated run of repeated digits can disrupt a command slot. Then select
all seeds and compare sampled programs. Grammar and register correctness
measure only two aspects of generative performance.

## E000.14 · Can a retrieved value guide a whole continuation?

Six frozen epoch-16 CPU models ran on the same eight E000.12 replacement
backgrounds at eight input lengths. The digit-only predictions reproduced
E000.12. Each cell counts successes among 96 presentations across the same
three training seeds. No further training or test evaluation took place.

| Context | MAC recall | Program 8 | Program 16 | Program 32 | Echo 8 | Echo 16 | Echo 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 93 | 28 | 0 | 0 | 14 | 5 | 2 |
| 96 | 85 | 12 | 0 | 0 | 15 | 15 | 15 |
| 128 | 78 | 8 | 0 | 0 | 16 | 13 | 12 |
| 256 | 69 | 11 | 0 | 0 | 15 | 10 | 9 |
| 512 | 53 | 13 | 0 | 0 | 7 | 3 | 3 |
| 1,024 | 51 | 16 | 0 | 0 | 6 | 1 | 0 |
| 2,048 | 42 | 19 | 1 | 0 | 0 | 0 | 0 |
| 4,096 | 16 | 9 | 0 | 0 | 0 | 0 | 0 |

The rolling Transformer achieved zero complete outputs in either task.
MAC reset produced zero complete programs, 16 complete echoes of length
eight, 16 of length sixteen and zero of length 32 across 768 presentations
per output size. It can get a single target right by repeating a constant.
The controls do not measure native long attention.

**A closer look at 1,024.** MAC generated the correct first echo symbol in
50 of 96 presentations when all seven task symbols competed. Six stayed
correct for eight symbols. In the program task, 45 final digits were correct,
30 outputs had valid structure and 16 met both criteria. Counts of complete
eight-symbol programs were 12, 3 and 1 across seeds 17, 42 and 73.

As a post hoc check, count matched quartets where two or more different
target values led to complete success. A constant guess cannot pass this
check. At 1,024, MAC passed 5 of 24 quartets for eight-symbol programs and
zero for eight-symbol echo. At 4,096, none of the nine successful programs
shared their quartet with a second success. The eight backgrounds recur
across seeds. The small sample limits claims about generalization.

**Cost and diversity.** Across contexts, MAC produced 3.09 distinct
eight-symbol program strings per quartet on average. The window produced
1.19 and reset produced 1.00. Different strings can reflect mistakes.
Median batch times after context processing were approximately 695 ms for
MAC, 7 ms for the window and 696 ms for reset on this CPU setup. These
reference timings include partial-segment replay and concurrent jobs.

**Interpretation.** Retrieval sometimes affected generation. Reliable control
of a whole continuation remains unproven. Training only supervised a single
final answer. Repetition was never requested in the training data, and the
additional program block shifts the learned layout. Longer program outputs
also receive less scaffolding. Even the shortest context is a difficult
generation task here, which limits conclusions about long-range memory.

**Exercise.** In `runs/E00014/conditional.html`, choose seed 17, context
1,024 and background 0. Compare the eight-symbol echo outputs for digits
2 and 3. Then inspect the corresponding program outputs. Which part of
each continuation depends on the distant digit?
