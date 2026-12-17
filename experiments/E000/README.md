# E000 · Can adaptive memory recover a cue after 32 symbols?

E000 is an artificial delayed-recall experiment. It accepts no external sequences.
Run commands below from Ecole's root on macOS or Linux with a sibling ATCG-FM checkout.
The tested ATCG-FM revision is 1b7bac8. Its lock pins synbio-torch at 890ec32.
The driver uses that environment directly. Ecole's install stays independent of PyTorch.

## 1 · Establish the controls

```bash
(cd ../ATCG-FM && uv sync --locked)
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
"$PY" "$E/bench.py" probe --device cpu
"$PY" "$E/bench.py" probe --device mps
"$PY" "$E/bench.py" start --stage smoke --model short --root runs/lesson
"$PY" "$E/report.py" --root runs/lesson
```

Each probe times three complete training steps after one warm-up. MPS timing synchronizes
the device. CPU uses one PyTorch thread. The projected seconds cover a single model
and task, excluding evaluation, warm-up, data construction and checkpoints.

Each example starts a new stream. The record has 64 targets, including two Q markers on
the structured tasks. The tokenizer adds a start input and no end target. For recall,
a uniform digit d appears four times, followed by Q, d, 56 independent uniform digits,
Q and d. For local copy, the final answer is the last distractor. For random, all
64 positions are independent uniform digits. Random has no Q positions.

**Exercise.** Inspect the last query through the model's eyes.

```bash
(cd experiments/E000 && python3 -c 'from tasks import examples
for row in examples("recall","validation",4):
    print(row[:6], row[31:-1], "answer", row[-1])')
```

The input shifts by one, so the second segment starts with the 32nd symbol. The four
suffixes are identical and the four answers differ. Each deterministic short-context
prediction therefore gets one of four correct. The driver checks this property on
validation and test for both short attention and segment-reset MAC. In the random task
25% is an expectation, not an exact constraint. Two bits per independent uniform digit
is the entropy floor. The classifier also assigns probability to non-digit tokens.

## 2 · Learn to interrupt a run

```bash
"$PY" "$E/bench.py" start --model mac --horizon 1 --pause-at 1 --root runs/lesson
"$PY" "$E/bench.py" resume --model mac --horizon 1 --root runs/lesson
"$PY" "$E/report.py" --root runs/lesson
```

After step one, eight half-finished streams have live memory. Horizon one detaches that
memory before the next step. Horizon two lets the final query's gradient reach the first
segment within one optimizer update. At length 64 and horizon two each global step
covers eight examples, or 512 targets. MAC uses microbatches of two, attention eight.
At horizon one, short attention and MAC see 256 targets per update, doubling optimizer
steps. Treat this as a sensitivity analysis with an update-frequency confound.

Press Ctrl+C once or send SIGTERM to request a pause at the next safe boundary. A second
interrupt aborts. During validation the current evaluation finishes before a graceful
exit. Use identical arguments with resume, omitting --pause-at, which is an absolute
completed step. Start refuses populated folders. Copy the entire folder when relocating.
Run only trusted local checkpoints. The driver binds the data, architecture, settings,
PyTorch version, driver source hashes and ATCG revision to the checkpoint identity.

Each runs/E000 subdirectory contains run.json, metrics.jsonl, a writer lock, two rolling
checkpoint files after the first update that triggers a save, and an atomic checkpoints.json
index. The initial state, epoch boundaries, explicit pauses and five-minute intervals
are committed. After a crash only committed work survives. Recovery checks file hashes,
falls back to the previous entry and discards any later uncommitted log tail.
The HTML report uses only committed rows. Preserve the index and log alongside weights.

## 3 · Run the pilot

```bash
"$PY" "$E/matrix.py" controls
"$PY" "$E/bench.py" start --stage pilot --model mac --task local
"$PY" "$E/report.py"
```

The matrix command prints commands for review. It does not launch training. Use a fresh
--root for independent reruns. The default device is CPU and the default task is recall.
The report path is runs/E000/report.html. The generator fixes the dataset across model
seeds. Each task, split and length has its own deterministic random stream. Dataset
sizes share examples, so results across scales are correlated.

| Stage | Train sequences | Validation | Test | Epochs | Training symbols per epoch at L64 |
|---|---:|---:|---:|---:|---:|
| smoke | 64 | 16 | 16 | 2 | 4,096 |
| pilot | 1,024 | 256 | 512 | 4 | 65,536 |
| study | 4,096 | 1,024 | 2,048 | 8 | 262,144 |
| large | 16,384 | 1,024 | 2,048 | 8 | 1,048,576 |
| extended | 65,536 | 1,024 | 2,048 | 16 | 4,194,304 |

Smoke uses width 32. Other stages use width 64. Use --scale nano, micro or small
to specify widths 32, 64 or 128. Models use two layers and four heads. Micro uses
feed-forward widths 568 and 160 for attention and MAC. This is a whole-block comparison.
The default schedule is constant AdamW at 0.0003, weight decay 0.1, gradient clipping
1 and FP32. The loss covers all symbols. Accuracy considers digits only. Log loss
includes all nine vocabulary entries. Per-example mean loss is target-weighted
because each example in a run has equal length.

**Exercise.** Compare accuracy at position 6 and the final position. The same cue is
easy to predict locally. A single missed final answer can barely move all-symbol loss.

## 4 · Freeze the research protocol

The primary outcome is final-epoch delayed digit accuracy. Compare adaptive MAC with
its segment-reset evaluation on identical held-out quartets. Report the absolute
difference and use full-context attention as the task-solvability check. Short attention
provides the visibility control. Reset removes all recurrent information, including
projection histories. This contrast cannot attribute an effect solely to fast weights.

Use the pilot for development. Freeze code and hypotheses before the confirmatory
study. Print the three-seed grid and optional later length sweep with the commands below.

```bash
"$PY" "$E/matrix.py" confirm
"$PY" "$E/matrix.py" length
```

After all study runs complete and decisions are frozen, evaluate each matching final
checkpoint once, replacing start with test in the corresponding command. For example,

```bash
"$PY" "$E/bench.py" test --stage study --model mac --seed 17
"$PY" "$E/report.py"
```

The test command writes test.json and refuses repeat evaluation. Report final scores
for seeds 17, 42 and 73 with mean and sample SD. The report's quartet standard error
describes sampling variability across independent distractors within a seed. Compare
paired group scores on the same examples. Three seeds provide limited evidence.
Longer lengths retrain on more targets at fixed sequence count and change the number of
updates for segmented models. These are exploratory comparisons, not an isolated
estimate of forgetting or zero-shot transfer. No biological conclusion follows.

## Checks

```bash
.venv/bin/python -m pytest
"$PY" -m pytest experiments/E000/test_runtime.py -q -s
```

CPU tests demand exact equality after interruption and recovery. The conditional MPS
test compares optimizer and weight tensors at absolute tolerance 1e-5 and relative
tolerance 1e-4, recording maximum weight error. These local checks do not establish
cross-device determinism.

## 5 · E000.6 gate interventions

Use the 64-symbol pilot checkpoints. Reuse any completed matching runs and use
resume for interrupted runs. For a clean repetition under a new root, run these
commands from Ecole. This trains three short synthetic pilots with fixed data.

```bash
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
ROOT=runs/gate-replication
for seed in 17 42 73; do
    "$PY" "$E/bench.py" start --stage pilot --task recall --model mac --seed "$seed" --root "$ROOT" || break
    "$PY" "$E/gates.py" --run "$ROOT/pilot-micro-recall-mac-L64-H2-$seed-cpu" --workers 4 || break
done
.venv/bin/python "$E/gate_report.py" --root "$ROOT"
```

For the existing runs, use ROOT=runs/E000 and skip the training command.
The report reads gates.json from each run and writes gates.html in the root.
It rejects repeated seeds or mismatches in the training recipe, split hashes
or distractor hashes. The training seed changes parameter initialization. It
leaves the artificial examples and their order fixed.

### Read the two equations before interpreting the table

For a weight W and its stored update S, at each write the model computes

```text
S[t] = η[t] S[t−1] − θ[t] gradient[t]
W[t] = (1 − α[t]) W[t−1] + S[t]
```

Each coefficient is a per-channel gate. Disable one at a time in both blocks
only during the 32 extra distractors. Each case starts from the same first
segment's state. Every final query runs the ordinary adaptive model.

- α = 0 removes explicit decay. S still changes W.
- η = 0 discards momentum carryover at every step. Each new gradient still acts.
- θ = 0 removes the new gradient's contribution. S can still move W.
- Freezing writes preserves W and S. Projection histories can still advance.

**Exercise.** Set θ to zero on paper for two steps. The old momentum acts twice,
first scaled by η₁, then by η₂η₁. Setting all gates to zero would instead clear
S. Neither intervention is equivalent to freezing writes. Inspect the bits column
even when accuracy is tied. The trained weights stay fixed in every evaluation.

The driver also repeats the per-layer restoration checks from E000.5. It verifies
the original 64-symbol recall against the final validation log and, when present,
checks E000.4 and E000.5 control predictions and losses for each quartet.
Seed-level paired gains compare the same 64 quartet scores with ordinary updates.
The reported standard error within one seed is across distractor quartets. Across
seeds the report uses sample SD, keeping initialization and example variability
separate. The protocol uses validation only. The 64-symbol control has no added
distractors and is excluded from causal comparisons between gates.

## 6 · E000.7 momentum and matched step lengths

Start with the three completed E000.6 CPU runs and their gates.json files. This
exercise only evaluates frozen checkpoints. Use the Ecole root as working directory.

```bash
E=experiments/E000
for seed in 17 42 73; do
    D=runs/E000/pilot-micro-recall-mac-L64-H2-${seed}-cpu
    for task in noise competing; do
        ../ATCG-FM/.venv/bin/python "$E/momentum.py" --run "$D" --task "$task" --workers 4
    done
done
.venv/bin/python "$E/momentum_report.py"
```

Open runs/E000/momentum.html. Each run contains momentum_noise.json and
momentum_competing.json with individual quartet scores and mean step lengths.

### What is a matched step?

For one write, let W denote the incoming fast weights and W' the proposed weights
after decay and the surprise update. Concatenate all fast tensors in that block.
The raw step is Δ = W' − W. In a matched condition the new weights are

```text
W + Δ × (reference step norm / current step norm)
```

The reference is the measured Euclidean step length for the same example, block
and position under the other momentum condition. Matching is applied to every one
of the 32 intervening writes. The surprise buffer keeps the value computed by the
original update. Its next step therefore starts with the modified weights and the
unscaled buffer. Matching does not align step directions, final displacement, or
the state used during the final query. Some individual reference steps can be
larger or smaller than the proposed step.

Use the unmodified and zero-carry conditions to establish two reference paths.
Then run zero carry with ordinary step lengths and ordinary carry with zero-carry
lengths. The 50% and 90% conditions multiply the learned η gate by 0.5 and 0.9.
All interventions end before the final query. The unmodified and zero-carry noise
runs must reproduce E000.6 digit predictions and loss. A zero-length step fails
the experiment because it has no direction.

### What does a competing cue measure?

Each validation quartet shares the original query inputs and the same 32 random
distractors from E000.3. In the competing task the first six distractors become
a second cue, e.g. 3333Q3. The remaining 26 are unchanged. Each quartet rotates
the replacement digit by one, two or three modulo four. Every new digit differs
from the first and all four are represented. No extra start token is inserted.
We did not train a rule to answer with the newest cue. A second-cue choice is
evidence of sensitivity to that cue, not a measure of general learning ability.

**Exercise.** Compare the original-vs-zero momentum difference first at ordinary
step sizes, then at zero-carry step sizes. Check individual seeds before reading
the mean. A changed gap indicates that the effect of carryover depends on the
size of the weight steps. A residual difference can also reflect changes in the
buffer, subsequent gates or retrieval.

## 7 · E000.8 selective memory

Can a model ignore one digit and accept the same digit when instructed to update?
The earlier competing cue experiment had no correct update rule. Here a register
starts at the first digit. K leaves it alone and R stores the following digit.
The answer to the final Q is the current register. For example, starting at 2,
the instructions R1 K3 K0 give 1. Changing just the last command to R0 gives 0.

### Inspect a pair

Run from Ecole's root. The first 31 symbols and a start token form segment one.
The first cue is repeated four times, queried once, then followed by 25 random
digits. The second segment contains three ten-symbol slots, one extra distractor
and Q. An active slot contains a command, four copies of its candidate and five
random digits. In single-command trials only the last slot is active. The final
answer is a target and is never visible to the prediction.

```bash
python3 - <<'PY'
from experiments.E000.selective import examples
rows = examples("validation", 320)
for row in rows[24:26]:
    print(row[:31], row[31:41], row[41:51], row[51:61], row[61:63], "=>", row[-1])
PY
```

**Exercise.** Find the last R before the query in each row. Which digit should
the model predict if there is no R? Why can't a model seeing only the second
segment solve KKK above 25%? Every suffix is shared across all four initial cues.

### Reproduce the pilot

Each split has its own fixed generator seed. One block has five instruction
prefixes (empty, KK, KR, RK and RR), four starting digits and both final commands.
Candidates within a triple are distinct. Slots cycle through all four digits
over four blocks. Training shuffles once and repeats that order each epoch.
Validation keeps pairs adjacent. The 1,280 training rows give 81,920 targets per
epoch, including markers. Four passes give 327,680 targets and 640 optimizer
steps. All positions contribute to the loss. Only one in 64 directly supervises
the final answer. Validation has 320 rows and the reserved test split has 640.
The 40-row smoke split is for software checks only.

```bash
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
"$PY" "$E/bench.py" start --task selective --model mac --root runs/E0008-smoke --pause-at 2
"$PY" "$E/bench.py" resume --task selective --model mac --root runs/E0008-smoke

for seed in 17 42 73; do
  for model in short full mac; do
    "$PY" "$E/bench.py" start --task selective --stage pilot --model "$model" --seed "$seed"
  done
done
python3 "$E/selective_report.py"
open runs/E0008/selective.html
```

Use Ctrl+C once to pause and repeat the same command with `resume` in place of
`start`. Already completed runs need only the report command. The smoke commands use a separate
directory so the report sees only pilot runs. The report requires matching settings and a complete
three-model set per seed. Each run's `run.json` stores the split hashes,
ordered source digests, parameter count and recurrent state elements. In
`metrics.jsonl`, validation modes contain `programs` for digit accuracy and
`pairs` for counts by prefix. The MAC reset condition uses the same weights
with state cleared before segment two.

### Read the result

Use epoch four as the pilot endpoint. Of 160 validation pairs, 16 leave the
answer unchanged and are excluded from **Both**. The 144 remaining pairs
include 24 single-command pairs, 24 after KK and 32 each after KR, RK and RR.
A predictor indifferent to the final instruction cannot get both members
right on those trials. A uniformly random independent guess
on each member would average 6.25% on Both. A high Both score could still come
from learning the last command alone. Inspect RKK, KRK and RRK for retention
of a previous write, and compare K and KKK with reset for cross-segment recall.
The 40 validation contexts share candidates and noise within groups of eight.
Treat seed variation as training variability on the same examples.

## 8 · E000.9 final-answer supervision

**Question.** Can the same models learn conditional writes when an error on
the final answer contributes more to training? This changes the relative
importance of one existing label. The number of labels stays fixed.

The primary outcome is epoch-four validation **Both** on the same 144
changed-answer pairs as E000.8. Compare within each training seed first.
The secondary outcomes are digit accuracy by program, overall digit accuracy
and final-answer bits. Test remains reserved. MAC reset is an evaluation
condition on each trained MAC checkpoint.

For an example with 64 target losses, weight the last loss by w and divide the
sum by 63 + w. ATCG-FM normalizes over the entire global batch, including all
microbatches. Only a true stream ending receives extra weight. The early query
and the end of the first segment retain unit weight. There is no EOS target.
Training loss now measures the weighted objective. Use unweighted validation
bits for comparisons between conditions.

| Weight | Final answer share | Other 63 targets combined |
|---|---:|---:|
| 1 | 1.56% | 98.44% |
| 8 | 11.27% | 88.73% |
| 32 | 33.68% | 66.32% |

### Reproduce or resume

Use the sibling ATCG-FM environment from section 1 at base revision 1b7bac8.
The [weighting branch](https://github.com/DRAGGON-Lab/ATCG-FM/pull/4) lives
in a separate worktree. The pilot used dba4846. The follow-up commit changes
tests only. Keep the worktree at the recorded revision for resume.

```bash
# From Ecole. Skip the fetch and add if the pinned worktree already exists.
git -C ../ATCG-FM fetch origin refs/pull/4/head
git -C ../ATCG-FM worktree add --detach "$PWD/runs/ATCG-FM-E0009" dba48467f2840e3e862c94262aee0f282093eb7e
```

Run the next commands in a fresh shell so earlier E000 studies continue to
use their own ATCG-FM checkout.

```bash
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src"
"$PY" "$E/bench.py" start --task selective --answer-weight 32 --model mac --pause-at 2 --root runs/lesson9
"$PY" "$E/bench.py" resume --task selective --answer-weight 32 --model mac --root runs/lesson9
```

For a new pilot use all 27 conditions below. A single Ctrl+C requests a
checkpoint at the end of the active optimizer step. For individual runs,
repeat that command with `resume` and the same weight, model and seed.
The loop is for a fresh run directory. Use the individual command for
interactive pauses.

```bash
for w in 1 8 32; do
  for seed in 17 42 73; do
    for model in short full mac; do
      "$PY" "$E/bench.py" start --stage pilot --task selective --answer-weight "$w" --seed "$seed" --model "$model"
    done
  done
done
```

The default directory is `runs/E0009/w{weight}/{run}`. Each manifest includes
`answer_weight`, the ATCG-FM revision and the SHA-256 of the loaded ordered
trainer source. E000.8 manifests are unchanged. The report checks the committed
checkpoint digest, run identity, exposure, settings and pairing denominators.

```bash
python3 experiments/E000/supervision.py --baseline runs/E0008
open runs/E0009/supervision.html
```

Omit `--baseline` on a machine without E000.8. When supplied, the report checks
every 1× validation epoch against its earlier counterpart. The CSV contains
one row per model or reset condition, weight, epoch and seed.

**Exercise.** Select the short Transformer at weight 32 by reading its row.
Four starting digits produce the same visible suffix on K and KKK. Even a
perfect predictor of the eight other programs gets at most
(8 + 0.25 + 0.25) / 10 = 85% overall. Now compare KKK with RKK. In which
case does the second segment contain all information needed to answer?

## 9 · E000.10 training exposure

**Question.** With the final answer still weighted 32×, how much does MAC
improve as it sees the same 1,280 training examples again? Compare it with
full attention at epochs 4, 8 and 16. Each architecture uses the same three
training seeds. The primary measure is validation Both. Overall accuracy,
answer bits and the MAC reset condition give additional context.

| Epoch | Total optimizer steps | Total targets | Additional targets since E000.9 |
|---|---:|---:|---:|
| 4 | 640 | 327,680 | 0 |
| 8 | 1,280 | 655,360 | 327,680 |
| 16 | 2,560 | 1,310,720 | 983,040 |

This is repeated exposure to a fixed training set. The same validation contexts
are reused at every milestone. Three seeds measure training variability on
those contexts. A perfect score leaves no room for further gains in accuracy.
Inspect final-answer bits for changes in confidence. A few flat epochs cannot
establish a permanent limit on learning.

### Continue an existing E000.9 pilot

Use the pinned worktree and environment in section 8. With a fresh checkout,
first run the six E000.9 pilots for weight 32, models full and mac and seeds
17, 42 and 73. No short or lower-weight runs are required. The parent source
must match the current driver or the reviewed E000.9 revision and all other
fingerprint fields. Use the same runtime revision that produced the parent.

```bash
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src"
"$PY" "$E/bench.py" start --exposure --model mac --seed 17
```

Press Ctrl+C once to pause after the current step. To resume that run use

```bash
"$PY" "$E/bench.py" resume --exposure --model mac --seed 17
```

For a completely new set of continuations, use this loop instead of starting
an individual run. The subshell stops the loop on a failed command or SIGINT.

```bash
(
  set -e
  trap 'exit 130' INT
  for model in full mac; do
    for seed in 17 42 73; do
      "$PY" "$E/bench.py" start --exposure --model "$model" --seed "$seed"
    done
  done
)
```

`--source` defaults to `runs/E0009` and `--root` defaults to `runs/E00010`.
Each contains a `w32` subdirectory. Only the new run is written. The driver
checks the epoch-four checkpoint digest, committed metrics, identity, empty
stream store, exposure and cursor. It restores optimizer and random state,
copies the committed metric prefix and saves a separate checkpoint with a new
identity. The first new update is step 641. The manifest records the parent
identity, checkpoint digest, prefix byte count and digest independently of
location. After initialization the child directory can be moved and resumed
without its parent. Keep its manifest, metrics, checkpoint index and all files
listed in that index together. The index retains the latest two checkpoints
and the three milestones. Evaluation runs after each epoch on validation only.

### Audit and explore

```bash
python3 experiments/E000/exposure_report.py --source runs/E0009
open runs/E00010/exposure.html
```

The audit requires all six completed runs, checks every step and milestone
digest, and writes a CSV and an interactive HTML report. Omit `--source`
to audit a standalone archive without checking against the original parents.

**Exercise.** Select each training seed and compare KKK and RKK. KKK needs
the initial digit from segment one. RKK needs the first write in segment two.
Compare the MAC trajectory with reset on each. Reset can change the distribution
of internal states, so a reset penalty alone does not reveal what the model stored.

## 10 · E000.11 frozen transfer

Can models apply the keep/replace rule when the sequence layout changes?
The primary comparison uses the final epoch-16 checkpoints. Epochs four and
eight show how transfer developed. No training or checkpoint selection occurs.
The reserved test set stays outside these exploratory probes.

### Read the design

All inputs have 64 tokens including BOS. Each command consists of K or R
followed by four copies of a digit. The numbers below are zero-based offsets
in the string before adding BOS. MAC's second segment starts at offset 31.
The answer follows Q and is excluded from the input.

| Probe | Command offsets | Prompts | Changed-answer pairs |
|---|---|---:|---:|
| Fresh control | 31, 41, 51 | 128 | 60 |
| Shifted positions | Add 1–5 independently to each control position | 128 | 60 |
| Longer delay | 11, 21, 31 | 128 | 60 |
| Repeated candidates | 31, 41, 51 with the first two candidates equal | 128 | 60 |
| Two commands | 41, 51 | 64 | 28 |
| Four commands | 31, 38, 45, 52 | 256 | 124 |

The three-command probes reuse starting cues, background noise and instruction
strings. Shift and delay also preserve all candidate digits. Delay increases
the gap between the last candidate and Q from six to 26 distractors. It also
moves the first two commands into segment one. The control matches the
three-command subset of training. It excludes single-command trials.

Training covered every one- and three-command string. Two commands introduce
all four unseen pairs of operations. Four commands introduce all 16 longer
programs, with tighter spacing to fit segment two. Each program uses four
digit rotations and all four initial cues. Four distinct candidates necessarily
cover every digit. Candidate order, spacing and length may all affect results.
The repeat condition keeps the last candidate distinct so a final write can
still change the answer.

The generator uses independent E000.11 seeds. Each evaluation checks prompt
uniqueness and excludes exact matches with training and validation. It uses
the same 832 prompts across models, seeds and epochs. The 16 contexts in each
three-command condition each generate eight related prompts. Avoid treating
these or repeated model evaluations as independent samples.

### Run and verify

Start from the completed E000.10 runs and the pinned ATCG-FM worktree in
section 8. The runtime uses CPU. No optimizer is constructed. MAC can update
its temporary state during each prompt. The reset condition clears that state
before segment two. Model tensors and checkpoint hashes are checked before
and after evaluation.

```bash
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src"
../ATCG-FM/.venv/bin/python experiments/E000/transfer.py
python3 experiments/E000/transfer_report.py
open runs/E00011/transfer.html
```

Use `--seed 17` for a single training seed. Rerunning skips completed
checkpoints with matching metadata. Each JSON under `runs/E00011` stores the
source run identity, checkpoint digest, evaluation and generator digests,
probe hashes, predictions and scores. The report checks all 18 files against
their sources and recomputes digit metrics from the predictions. It exports
`transfer.csv`, per-program counts in `programs.csv` and `transfer.html`. Both commands accept `--root` for the
E000.10 directory and `--out` for E000.11 results.

### Exercise

Print a matched pair with the correct answers separated from the inputs.

```bash
python3 - <<'PY'
from experiments.E000.transfer_tasks import examples
for case in ("control", "jitter", "delay", "repeat"):
    for row in examples(case)[16:18]:
        print(case, row[:31], "|", row[31:-1], "=>", row[-1])
PY
```

Read the commands left to right. Which digit should survive the last K?
In the dashboard, compare Switch with Both. Switch counts changed predictions
on pairs with different correct answers. Both requires the two predictions
to be correct. Their gap measures changes that fail to solve the pair.
Keep and Replace include all examples ending with each command. Bits uses
the entire vocabulary while digit accuracy ranks the four digits only.

## 11 · E000.12 long-context retrieval

How far can a model trained on 64 input tokens carry a digit at inference?
Use the six epoch-16 E000.10 CPU checkpoints with 32× answer supervision.
Each trial starts a fresh stream. Query at 64, 96, 128, 256, 512, 1,024,
2,048 and 4,096 inputs including BOS and the final Q. A query uses a branch
of the stream. The next probe receives ordinary distractors in place of
that Q, and no answer tokens. The early cue still has its familiar local
query and answer as in training.

* **Cue** varies the starting digit and holds all three K commands fixed.
* **Write** holds the starting digit fixed and varies the candidate of R
  at offset 31, followed by two Ks. The four candidates include a no-op
  replacement and can coincide with ignored candidates. This keeps the
  rest of the prompt identical within a quartet.

Both conditions share eight backgrounds. Each background has all four
correct answers. The final Q moves later as random digits accumulate after
the commands. The input count is distinct from the retention distance.
The last explicit cue copy is at input index 6 and the last copy of the
replacement is at 36, counting BOS at zero. At length L the respective
numbers of intervening tokens before Q are L − 8 and L − 38. The original
cue and replacement also appear in different positions and formats.
Avoid attributing their difference solely to memory decay.

| Mode | Input available to the final prediction |
|---|---|
| Window | The full Transformer checkpoint receives the last 64 tokens, with positions restarted. No new BOS is inserted. |
| MAC | Consecutive 32-token segments with detached adaptive state carried forward. |
| Reset | Same MAC weights with empty state at the final segment. |

At 96 inputs the Transformer window can still see the replacement, but
the original cue is already gone. At 128 and beyond it sees identical
inputs for the four answers in either condition. Reset loses both at 96.
Identical inputs force exactly one correct answer per quartet. The report
checks this symmetry. A 25% window score in that regime follows directly
from truncation. This design does not compare MAC with native long attention.

Answer accuracy ranks digits 0–3. Answer bits use the full vocabulary.
Distinct predictions counts how many guesses a model makes across each
quartet. A value of one means the winning prediction never changed, even
if probabilities did. Training seeds share all backgrounds and probes.
The eight backgrounds are an exploratory sample.

## 12 · E000.13 autoregressive generation

Can the same checkpoints produce valid multi-token continuations on their
own? All tasks use ATCG-FM reference generation with fresh state, adaptive
MAC memory and only the seven task symbols allowed. The decoder receives
its own output at every step. No command, answer or grammar is forced.
Generation length is fixed per task.

| Task | Prompt | Generated | Success criterion |
|---|---|---|---|
| Cue | One digit | 5 symbols | Three more copies, Q and the original digit |
| Finish | 53 symbols through the final K or R and first candidate digit | 11 symbols | Three copies of that digit, six arbitrary digits, Q and the correct register answer |
| Program | 31 symbols through the initial cue and noise | 33 symbols | A valid one- or three-command layout, Q and the answer implied by the generated commands |

For a program, each active slot has K or R and four identical digits.
Only the final slot may be active alone. Positions outside the commands
and Q must contain digits. Repeated candidates are legal in this grammar.
The separate distinct flag checks the stricter candidate pattern from
training. A legal continuation can still be repetitive and uninteresting.

Use greedy decoding or temperature 1 sampling. For the longer two tasks
ATCG-FM generates through the Q position. The evaluator calls its independent
sequence API on the resulting 64 inputs including BOS, then greedily chooses
the final symbol from the same seven-symbol alphabet. A missing Q remains
an error. Cue sampling includes all five generated symbols. Sampling draws
start at 13000 and are shared across models and matched K/R prompts. There
is one draw per prompt per sampled checkpoint. These small tests assess
structure and consistency in an artificial language.

### Run both experiments

Use the pinned worktree from section 8 and the completed E000.10 archives.
No additional training is needed. From the Ecole root run

```bash
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src"
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
"$PY" "$E/long_context.py"
"$PY" "$E/generate_digits.py"
python3 "$E/context_report.py"
open runs/E00013/comparison.html
```

Use `--seed 17` on either evaluator for a single seed. Both skip previously
committed groups with matching metadata. The report requires all three
seeds. Each result JSON links the checkpoint, run identity and code digests.
Retrieval also records the input hash, digit predictions and full-vocabulary
answer loss. Generation records the prompt, output, draw and grading fields.
The report checks all source archives, recomputes accuracy and validity, and
writes `runs/E00012/{quartets,retrieval}.csv` and `runs/E00013/samples.csv`.
The dashboard is self-contained. No test partition is used.

**Exercise.** Inspect the 96-token column for the window. Explain why a
replacement can still be visible after the initial cue disappears. Then set
the seed to 42 and choose greedy program generation. Read a failed example.
Does it violate the command layout, return the wrong digit, or both?

## 13 · E000.14 long-context conditional generation

Can a model produce a whole continuation that respects an earlier write?
Reuse the E000.12 write quartets and frozen epoch-16 CPU checkpoints.
A quartet shares all inputs except the four copies of the digit following
R at input index 32, with BOS at zero. Each of 8 backgrounds is evaluated
with 3 model seeds and all 4 target digits. The resulting 96 presentations
per cell reuse prompts across seeds. The earlier test partition stays reserved.

### Two different demands on the model

**Program preservation** asks for a legal three-K block ending in Q and
the original register digit. After an unqueried context of L inputs the
model receives the beginning of a 33-symbol block. Every active slot has
K, four copies of a candidate digit and five filler digits. After three
slots come one extra filler digit, Q and the answer. Filler can be any
digit. The model receives the first 33 − N symbols and generates N.

| N | Prompt length including BOS | What the model must supply |
|---:|---:|---|
| 8 | L + 25 | Six filler digits, Q, answer |
| 16 | L + 17 | Remaining filler, last command and candidate, filler, Q, answer |
| 32 | L + 1 | Everything after the first K |

Structure requires all three commands to be K. Even a legal R that happens
to write the correct digit fails preservation. This is an evaluation rule.
The model receives no extra instruction specifying future commands. The
extension places an extra block after a training-length or longer context.
Changing N changes how much structure is supplied. Differences between N
values therefore combine length and prompt difficulty.

**Echo** ends the E000.12 prompt with Q at input L and asks for N copies
of the correct register digit. Only the first answer was supervised in
training. This tests zero-shot repetition. Each prompt has one 32-symbol
greedy rollout, also scored at prefixes 8 and 16. An answer can influence
the rest of generation through ordinary feedback. Even perfect repetition
would not establish independent retrieval at every output position.

### Metrics and controls

* Complete is the primary measure. It requires the entire output to satisfy
  the task. Structure ignores the identity of the answer. For echo, any one
  digit repeated throughout has valid structure.
* Answer checks only the program's final symbol or the echo's first symbol.
  Recall replays the E000.12 digit-only ranking on the original Q branch.
  All generated tokens compete across the seven task symbols.
* Distinct is the mean number of different output strings in a quartet.
  It measures sensitivity to the write, including changes that are wrong.
* Batch ms is median CPU decode time for four prompts. It excludes shared
  context processing, file I/O and text conversion. Echo timing includes
  the query segment. Program timing includes the partial block. These are
  local reference implementation timings under concurrent seed workloads.

The Transformer slides a 64-input window per output. MAC carries state over
32-input segments. Reset drops state at each segment boundary, including
between the echo query and the feedback of its answer. The decoder commits
only complete context segments. For each partial output it replays the
growing prefix from the same segment-start state with padding masked. No
correct output symbols are provided during decoding. When the write is
invisible, each deterministic control must generate identical strings within
a quartet. This can yield up to 25% complete accuracy by constant guessing.
The full-length attention baseline remains untested.

### Reproduce the evaluation

Use the worktree in section 8, the E000.10 checkpoints and the E000.12
retrieval results. The report compares every digit-only query prediction
against those saved predictions and checks quartet symmetry, prefix
consistency, input hashes and source identities.

```bash
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src"
../ATCG-FM/.venv/bin/python experiments/E000/conditional.py
python3 experiments/E000/conditional_report.py
open runs/E00014/conditional.html
```

Pass `--seed 17` to evaluate one seed. Rerun to continue after a stop.
The evaluator saves each completed model, seed and background atomically.
It refuses to reuse a file with conflicting metadata. The report requires
all six checkpoints' results. It writes `summary.csv` and `continuations.csv`.
The latter repeats quartet latency and diversity for each member.

**Exercise.** Select Echo at 64 inputs. Find a correct first digit followed
by an error. Increase output length from eight to 32. Why can complete
accuracy only stay constant or decrease for these nested prefixes? Compare
the program task, where the model receives a different partial block at
each length.

The dashboard's **2+** column is an exploratory diagnostic. It counts the
fraction of matched quartets with at least two complete continuations for
different targets. No constant output can achieve this. Each CSV row in a
quartet repeats its shared 2+ indicator.

## Architectural fidelity

Read the [NeurIPS 2025 comparison and CPU exercise](FIDELITY.md) before
interpreting E000.10–14. The archived MAC uses 2× expansion and local learned
positions. The audit measures the size of a 4× variant without training it.

## 14 · E000.15 memory width

Does a wider neural memory improve selective recall more than spending the
same additional parameter budget on the Transformer? This first experiment
changes width only. Positions, tokenwise writes, the gate design and the
attention mask retain the [audited implementation](FIDELITY.md).

| Arm | Memory expansion | Outer SwiGLU hidden | Trainable | State scalars per stream |
|---|---:|---:|---:|---:|
| E000.10 full | — | 568 | 251,904 | 0 |
| E000.10 MAC | 2× | 160 | 251,392 | 67,968 |
| E000.15 full | — | 784 | 334,848 | 0 |
| E000.15 MAC | 4× | 160 | 334,336 | 134,016 |

Both arms add 82,944 trainable parameters. MAC expands 64 → 256 → 64,
including wider channel gates. The Transformer spends its increase on the
outer network. This controls parameter count within 0.16% at the new size.
Fast-state size, compute and parameter allocation still differ. A gain
cannot be attributed exclusively to MLP capacity.

### Fixed protocol

Use the [section 8 worktree](#8--e0009-final-answer-supervision) and trusted
local checkpoints. Run from Ecole. The two new arms start from scratch.
They share the historical 64-symbol synthetic selective task, training order,
seven-symbol alphabet plus four special IDs, 32× final-answer weight,
CPU FP32, AdamW at constant 3e-4, decay 0.1, clip 1 and eight examples per
step. MAC uses two 32-token segments with horizon two and microbatches of two.
The Transformer uses one 64-token window and microbatches of eight.
The pilot uses 1,280 train, 320 validation and 640 held-out examples.
After 16 epochs each model has 2,560 steps and 1,310,720 targets.
Validation runs every epoch. Keep the held-out set sealed during comparison.

### Exercise · interrupt a smoke run

The default smoke stage uses the actual model sizes with 40 examples per
partition and two epochs. Use a fresh root for a repeat. Each start refuses
an existing run. Ctrl+C once pauses at a completed step.

```bash
PY=../ATCG-FM/.venv/bin/python
E=experiments/E000
P="$PWD/runs/ATCG-FM-E0009/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src:$P/atcg-sequence/src"
for arm in full mac; do
  "$PY" "$E/bench.py" start --width --model "$arm" --root runs/width-lesson --pause-at 2
  "$PY" "$E/bench.py" resume --width --model "$arm" --root runs/width-lesson
done
"$PY" "$E/width.py" --root runs/width-lesson --probes
"$PY" -m pytest -q "$E/test_width.py"
```

Predict the target count at the pause and after resume. Eight records of
64 targets yield 512 per step, so the expected counts are 1,024 and 5,120.
The tests compare all non-timing training and validation metrics, optimizer,
weights, training state, PyTorch RNG and stream state against a continuous run.

### Smoke observations

Seed 17 reached 35% final-answer validation accuracy for full and 40% for MAC
(35% with reset). Each got 25% cue and write retrieval at both 64 and 128
inputs on one quartet, 25% exact echo and 0% exact program generation across
8, 16 and 32 generated symbols. These ten-step checks establish executability.
They are too small to judge the width hypothesis. The held-out set was unused.

| Smoke arm | Run identity (SHA-256) |
|---|---|
| full | `84c7456ecfe7d4c7865ad05678de1fb238548b3f7b326701387700732ebb2d93` |
| mac | `771448c58f5ed4698e2139d768e86ab9227706c9f918f3e009295398c47e9f3b` |

### Pilot · opt in one run at a time

Use the shell setup above. Repeat with each of `full` and `mac` and seeds
17, 42 and 73. Only use the resume command after a pause or interruption.

```bash
arm=mac
seed=17
"$PY" "$E/bench.py" start --width --stage pilot --model "$arm" --seed "$seed"
```

```bash
"$PY" "$E/bench.py" resume --width --stage pilot --model "$arm" --seed "$seed"
```

Each run occupies `runs/E00015/w32/{stage}-micro-selective-{arm}-L64-H2-{seed}-cpu/`.
Keep `run.json`, `metrics.jsonl`, `checkpoints.json` and all indexed weights
together. The manifest binds study, configuration, split hashes, environment,
driver and runtime. The checkpoint index retains the latest, previous and
completed epochs 4, 8 and 16. The reader verifies milestone hashes, committed
offsets and ordered target counts. Smoke and pilot folders are independent.

### Compare the frozen models

After the six new pilots, use the historical six E000.10 archives alongside
them. Omit `--probes` for validation only. Add `--seed 17` to inspect a single
completed quartet with `width.py`. The paired report requires all seeds.

```bash
"$PY" "$E/width.py" --pilot --probes > runs/E00015/results.json
"$PY" "$E/width_report.py" runs/E00015/results.json
```

Probes repeat E000.12 retrieval and E000.14 conditional decoding on eight
backgrounds through 4,096 inputs. Results include whole-state reset and
rolling-window controls. The program and echo accuracies use exact success
as defined in section 13. Groups are cached under `runs/E00015/probes/{stage}`
with checkpoint and code hashes. Rerun the command to continue at the first
missing group. Changed or damaged cache entries are rejected.

The primary outcome is epoch-16 validation final-answer accuracy. For each
seed calculate MAC minus full within each study, then subtract the historical
gap from the new gap. A change of 0.05 means the relative MAC advantage grew
by five percentage points. Inspect all three values alongside the mean.
Both-correct accuracy on command pairs with different answers, retrieval by
delay and exact generation are secondary. A hidden cue gives the 64-token
control no direct access to that information. Interpret these results
separately from cases where both models can see the cue.

### One-command launcher

Run from the Ecole root after the section 8 worktree setup. This checkout
uses the sibling ATCG-FM environment, a clean pinned ATCG-FM worktree and
the six E000.10 CPU archives. The script sets the import paths itself.
Keep the Mac plugged in with the lid open. On macOS the full launcher asks
`caffeinate` to prevent idle system sleep for its lifetime.

```bash
./experiments/E000/run_width.sh full
```

The full command verifies historical archives first, then trains full and
MAC at seeds 17, 42 and 73. It verifies each final model, evaluates retrieval
and conditional generation through 4,096 inputs and creates the paired
report. The held-out test partition remains sealed. No files are uploaded.

- Press Ctrl+C once while training. Allow the current step or validation to
  finish and the checkpoint to commit. Run `full` again to continue. After
  abrupt termination only committed work is recoverable.
- During frozen evaluation the unit of recovery is a completed background
  group. Rerunning `full` rechecks completed models and group caches.
  When E000.12 and E000.14 archives both exist their verified measurements
  supply the historical comparison. Missing archive directories trigger
  recomputation. Inconsistent archives stop the command.
- Run `./experiments/E000/run_width.sh status` in a second terminal to see
  committed steps and saved probe file counts. Counts can lag active work.
- Run `./experiments/E000/run_width.sh smoke` for a separate 10-step check
  per model under `runs/E00015-smoke/`. To practice stopping on a fresh smoke
  directory, add `--pause-at 2` once, then rerun without that option.
  A completed smoke directory is verified and reused.
- Run `./experiments/E000/run_width.sh benchmark` to refresh the optional
  local `runs/E00015-device.json` timing file. This creates temporary model
  instances and never updates an experiment checkpoint. It does not change
  the CPU protocol.

#### Device measurement

On this M5 Max with 40 GPU cores, Metal 4, arm64 PyTorch 2.13.0 and macOS
27.2.1 the restricted session reported MPS built but unavailable. The same
interpreter outside the sandbox allocated a native MPS tensor and passed
the MPS resume test. The benchmark disabled CPU fallback, synchronized MPS
at timing boundaries, and used identical seed-17 pilot batches, FP32 and
512 targets per optimizer step. Median timings exclude one warm-up step.

| Model | Measured steps per device | CPU ms/step | MPS ms/step | CPU targets/s | MPS targets/s |
|---|---:|---:|---:|---:|---:|
| Transformer | 20 | 5.20 | 5.46 | 98,492 | 93,737 |
| MAC 4× | 3 | 591.25 | 2,515.89 | 866 | 204 |

The CPU uses one PyTorch intra-op thread to match the historical runs.
The Transformer timings are close. MAC dominates the runtime and was 4.26×
faster on CPU here. This is specific to these small networks and sequential
updates. The six training runs project to 76 minutes on CPU or 323 minutes
on MPS for optimizer steps alone. A CPU check of 40 validation examples
took 5.66 seconds for MAC including reset and 0.010 seconds for full.
One complete probe group on the smoke models took 124.7 and 0.70 seconds,
respectively. Linear extrapolation adds about 36 minutes of validation and
50 minutes of probes with historical reuse. Allow roughly three hours.
These short samples cannot predict sustained thermals or competing workloads.

#### Analysis handoff

Keep the run directories locally for recovery. Share only
`runs/E00015/analysis.zip` for review. The launcher atomically replaces
the ZIP after verification. It includes the following files.

| File | Contents |
|---|---|
| `epochs.csv` | Per-epoch weighted training bits, validation and final-answer bits, accuracy, reset accuracy, cumulative targets, active seconds, cumulative throughput, model size and final checkpoint digest |
| `results.json` | Per-seed validation, paired answer accuracy, reset and probe scores for all four arms |
| `comparison.json` | Per-seed gaps and mean changes, or a smoke-only flag |
| `sessions.jsonl`, `environment.json` | UTC events, device, versions, revision, wall times and process high-water RSS at training returns. RSS covers the entire process and is cumulative across models. |
| `device_benchmark.json` | Optional most recent local device measurements including individual timings and MPS allocation samples |
| Study directories | Run manifests, checkpoint indexes and metrics including learning rate, gradient norm, step loss and validation breakdowns |
| `probes/` | Synthetic retrieval predictions, bits, generated strings, timings and provenance |

Weights and optimizer tensors stay outside the bundle. Epoch training bits
reflect 32× answer weighting. Validation bits use the ordinary target mean.
Session wall times include overhead, while active time covers optimizer steps.

## 15 · E000.16a–c · 4SAIL

The [4-letter Synthetic Artificial Intelligence Languages](sail4/README.md)
benchmark defines four symbolic processes, reproducible linear and circular
corpora, and an exercise comparing local and delayed predictability.
All four small and medium releases can be rebuilt from the v1 specification.

## 16 · E000.16d matched language models

Can MAC use the lag-128 rule of S03 after learning the local S02 rule in
a separate run? S01 provides a uniform baseline. Each language is trained
independently. Only the verified [4SAIL v1 small linear](sail4/README.md)
release is accepted. S04, circles and the test partition stay outside this
comparison. Verification checks all files, including the test file. Only
training and validation examples enter the runtime.

Each group requires a MAC and two parameter-matched causal Transformers.
The driver instantiates all three, rejects differences over 5% relative to
MAC, and checks the exact order of document IDs, offsets and target IDs
within optimizer batches. The two controls have identical initial weights
within a group and use different non-overlapping attention blocks.

| Memory expansion | MAC trainable | Each Transformer | Difference | MAC state per stream |
|---|---:|---:|---:|---:|
| 2× | 251,200 | 251,712 | 0.204% | 67,968 scalars |
| 4× | 334,144 | 334,656 | 0.153% | 134,016 scalars |

Compared with E000.15 the tied embedding now has three fewer rows. The
alphabet is ABCD plus the four reserved tokenizer IDs. BOS supplies the
first input. Each real symbol contributes one equally weighted target.
Padding and line breaks are excluded and there is no EOS. The output
distribution includes reserved IDs, so a poorly calibrated model can
score worse than the uniform four-letter baseline of 2 bits per symbol.

### Context and interpretation

| Model | Block size | Blocks per gradient horizon | Information carried between blocks |
|---|---:|---:|---|
| Transformer 64 | 64 | 4 | None |
| Transformer 256 | 256 | 1 | None |
| TITANS-MAC | 32 | 8 | Adaptive state until the document ends |

Each horizon spans up to 256 targets per active document. This lets some
S03 losses propagate through the relevant memory write. State is detached
at horizon boundaries and cleared at document boundaries. The 64-symbol
control cannot see the lag-128 source. The 256-symbol control can see it
for targets whose source is in the same block. For the first 128 symbols
of each document there is no delayed parent. Even later, the longer
Transformer loses access across its block boundaries. These are bounded
attention controls. The final reset ablation clears all MAC state every
32 symbols, including convolution histories.

Use the final mean validation negative log likelihood in bits per symbol
as the primary outcome, with lower scores preferred. Positive MAC gains
mean the control consumed more bits. Compare all three seeds separately
and inspect the full epoch trajectory. The oracle is the empirical
surprisal of the actual validation documents under the generating law.
The resulting excess score can fluctuate on finite samples. The final
report includes reset, token accuracy, perplexity and validation bins for
positions 1–128 and 129 onward. These are prediction measurements. They
do not establish free-running generation quality.

### Run from the Ecole root

Use the pinned sibling environment and worktree from section 8. If the
release is missing, run the [small linear build](sail4/README.md#releases-and-reproducibility).
The launcher checks the worktree and dependency hashes and replays the
release. On macOS it uses caffeinate during full runs. Keep the lid open.

```bash
./experiments/E000/run_sail.sh smoke
./experiments/E000/run_sail.sh status
```

Smoke uses seed 17, the first 391 and 417 symbols from two training
documents and 273 symbols from the first validation document. Each of 18
models receives two updates, with 512 and 296 targets. These short runs
check mechanics and metrics. Their scores cannot rank the architectures.

To start with just one matched group, use the following command.

```bash
./experiments/E000/run_sail.sh full --language S03 --width 4 --seed 17
```

To run the entire matrix, including any remaining work after a partial run,
use the unfiltered command. The same command resumes after interruption.

```bash
./experiments/E000/run_sail.sh full
```

The full matrix comprises three languages × two widths × three seeds
(17, 42, 73) × three models = 54 runs. Every run has five epochs of 64
documents, 262,144 targets per epoch and 1,310,720 total. Validation has
32,768 targets per epoch. The shared protocol uses CPU FP32, AdamW with
constant 3e-4 learning rate, decay 0.1, gradient clipping at 1, up to
eight active documents per step and microbatches of two for MAC and eight
for attention. Tail batches may have fewer streams or targets. The full
study is opt-in. Allow roughly nine hours on the measured M5 Max, based
on two training steps and one validation document per configuration on
S03. Timing can vary with sustained load and document lengths.

### Recovery and results

Press Ctrl+C once. The launcher finishes the current step or evaluation
and saves progress. Repeat the command to continue. An abrupt exit can lose
work since the last commit. The driver saves at initialization, about every
five minutes and after each epoch. It retains the previous checkpoint and
epoch boundaries. Restoration checks hashes and falls back to the most
recent intact entry. Each checkpoint includes the complete committed
metrics, ordered cursor, stream state, RNG and optimizer state. The
`metrics.json` view is rebuilt on resume. Only load trusted local files.

Under `runs/E00016d/{smoke,full}/`, a folder such as `S03-4x-17/` contains
`comparison.json` and three model folders. Each holds `run.json`,
`checkpoints.json`, indexed weights and `metrics.json`. Keep them together.
On unfiltered completion the launcher creates `results.json`, `paired.csv`
and `analysis.zip`. The ZIP contains comparison results, metrics, manifests
and checkpoint indexes. Model weights remain local. To regenerate the CSV
from the ZIP using only Python's standard library, run

```bash
.venv/bin/python experiments/E000/sail_report.py runs/E00016d/full/analysis.zip
```

**Exercise.** Compare the oracle to the 64-symbol control on S02 and S03.
Then compare MAC to both controls and its own reset result on S03.
If all models struggle on S02, treat that as a warning about training
before drawing conclusions about delayed recall.

## 17 · E000.16e extended S03 exposure

Can the same models improve on the 128-symbol delay with more training?
Every E000.16d Transformer-256 was close to two bits per symbol at epoch 3.
Five of six improved by epoch 5. This follow-up fixes epoch 16 as the primary
endpoint and tracks epochs 6, 8 and 12 along the way.

Use the same pinned CPU environment and small linear 4SAIL release as
[section 16](#16--e00016d-matched-language-models). Keep the original
`runs/E00016d/full/S03-*` groups, including their manifests, comparison files,
metrics, checkpoint indexes and final weights. The analysis ZIP lacks weights.
The smoke command uses the corresponding E000.16d smoke groups. If those
are missing, first run `./experiments/E000/run_sail.sh smoke`.

```bash
# Short check on two tiny S03 training documents, from epoch 1 to 3
./experiments/E000/run_sail.sh extend smoke

# Restore and verify all 18 epoch-5 starting states without training
./experiments/E000/run_sail.sh extend prepare

# Launch or resume the full S03 continuation
./experiments/E000/run_sail.sh extend full

# Inspect the most recent durable steps from a second terminal
./experiments/E000/run_sail.sh extend status
```

Press **Ctrl+C once** to pause. Wait for the pause message before closing
the terminal. A pause during validation can take until the epoch checkpoint.
Repeat the same full command to resume. The launcher locks the output tree,
checks experiment identities and saves every five minutes or at epoch end.
If a continuation checkpoint is damaged the runner searches its index for
the most recent intact one. The initial fork requires the exact final
parent checkpoint. Keep both trees when transferring a running experiment.

Each of seeds 17, 42 and 73 uses both 2× and 4× groups. Each group retains
its matched Transformer-64, Transformer-256 and MAC-32. We keep the same
documents, order, gradient horizon, constant learning rate, optimizer and
FP32 precision. The extended runs start at step 685 with 1,310,720 targets
and end at step 2,192 with 4,194,304 targets per model. Epoch 6 begins
with fresh document state. Resuming within an epoch restores active streams.
The 11 additional epochs increase exposure to the same 262,144 symbols.
They introduce no new training documents.

Outputs under `runs/E00016e/{smoke,full}/` follow section 16. Each
`run.json` records the parent identities and checkpoint hashes. The child
contains a separate starting checkpoint plus subsequent checkpoints.
The metrics and reported training seconds include inherited epochs. For
incremental training time, sum step seconds for epochs 6 through 16 only.
The CPU estimate of 5.6 additional hours scales measured S03 step times by
11/5 and excludes validation, checkpointing and pauses.

Validation covers every epoch. The final `paired.csv` retains the original
scores and MAC resets at both endpoints. The full `analysis.zip` can be
re-read with the standard library.

```bash
.venv/bin/python experiments/E000/sail_report.py runs/E00016e/full/analysis.zip
```

**Exercise.** Follow seed 73 in the smaller group. Compare its Transformer-256
at epochs 5, 6, 8, 12 and 16. Does it cross below the uniform baseline of
2 bits per symbol? Check the other seeds before interpreting the mean.
For MAC, compare the final score with Transformer-64 and with reset.
A reset effect alone can reflect convolution history or a change in the
frequency of restarts. This study measures validation predictions on S03.
The test split and free-running generation remain separate.

## 18 · E000.16f synthetic MAC speed smoke tests

How much time can we save by batching independent documents while preserving
the sequential memory update? This CPU-only diagnostic uses freshly generated
ABCD prefixes, two blocks, width 64, 4× memory, FP32, one CPU thread and seed
17. No external input files, saved weights, or running experiments are used.
The benchmark imports isolated operators from [ATCG-FM PR 5](https://github.com/DRAGGON-Lab/ATCG-FM/pull/5).
Keep the interpreter described in section 8. If the separate benchmark worktree
is absent, create it from the Ecole root.

```bash
git -C ../ATCG-FM fetch origin feat/4sail-memory-benchmark
git -C ../ATCG-FM worktree add --detach "$PWD/runs/ATCG-FM-E00016f" 05fb717ed0cfef50c8d66c6c89089d666b471be1
```

If you already have the clean revision elsewhere, set `SAIL_SPEED_ATCG` to
its absolute directory. Run the checks from Ecole.

```bash
./experiments/E000/run_sail_speed.sh test
./experiments/E000/run_sail_speed.sh --streams 2 --repeats 5 --updates
./experiments/E000/run_sail_speed.sh --streams 4 --repeats 5 --updates
```

The timer covers forward, loss and outer backward on 256 S03 targets per
document, starting with fresh state. Each repetition reuses the same initial
parameters. Each case has one untimed warmup and alternates its position in
forward and reverse order. Compare median total times within the same run.
Timing excludes optimizer work, input generation, validation and checkpoint I/O.
Transformer-64 and Transformer-256 each have 334,656 trainable parameters.
Each MAC has 334,144, plus 134,016 recurrent scalars per stream.

| Case | Comparison | Interpretation |
|---|---|---|
| mac | Reference | One document at a time, gradient at every position |
| direct | mac | Same MLP equations without module rebinding |
| batched | mac | Independent fast weights per row, batched projections, current attention outputs only |
| partial1 | mac | Inner derivative holds the key and value fixed, including the first write |
| chunk16 | partial1 | Compute 16 individual gradients at chunk entry, then accumulate writes and read causally |

The first two optimizations must pass numerical checks against MAC. Direct
requires exact equality. Batched uses absolute tolerance 3e-5 and relative
tolerance 3e-4 on logits, loss, parameter gradients and final recurrent state.
The reference first write can differentiate through its preceding memory
read. The last two variants deliberately change this derivative path and
are checked against independent scalar calculations. They are experimental
controls. No timing result establishes equivalent model quality.

With `--updates` the separate optimizer check trains disposable copies for
three AdamW steps on 768 symbols per document, then scores two 129-symbol
validation prefixes. Both Transformer controls, MAC, direct and batched use
the same global batch and microbatch size equal to the selected stream count.
This differs from the eight-document global training batch in E000.16e.
The command also saves unsigned maximum parameter differences from MAC.
The test suite separately checks interrupted optimizer runs with live memory,
padding, causal visibility, gradients through state, and stream independence.

Each command that measures speed prints a new JSON path in `runs/E00016f/`.
The file includes raw times, source hashes, platform, input digest and peak
process RSS across the timing cases. Peak RSS includes the runtime and all
models. It cannot be assigned to any one candidate. The optional optimizer
check is recorded separately under `optimizer_smoke`. No model is retained.

**Exercise.** Divide MAC total time by batched total time at each stream count.
Then compare chunk16 with partial1. Which gain comes from using more documents
at once? Which one requires changing the memory rule?
