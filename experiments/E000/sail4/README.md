# 4SAIL v1 · 4-letter Synthetic Artificial Intelligence Languages

E000.16a–c defines four artificial languages on the ordered alphabet
`ABCD`. Every symbol is observable. The generators take no external text.
The central comparison is between S02 and S03. The same rule gives the
same long-run predictive advantage at two different distances.

## First exercise

From Ecole's root using Python 3.12 or later, inspect a fresh training document.

```bash
.venv/bin/python - <<'PY'
from experiments.E000.sail4.languages import LANGUAGES, sample
for language in LANGUAGES:
    text = sample(language, "linear", "train", 0)
    print(language, text[:40])
    for lag in (1, 127, 128):
        pairs = list(zip(text, text[lag:]))
        print(lag, sum(a == b for a, b in pairs) / len(pairs))
PY
```

In S03 expect about half the pairs to match at distance 128 and a quarter
at 127. A local observer may see apparently random text despite a precise
long-range dependency. S02 should show the same half-match effect at lag 1.

## The four processes

Encode A, B, C, D as 0, 1, 2, 3. Addition wraps modulo four. For example,
adding 1 to D yields A. All draws are independent except for the dependencies
specified here. Length is sampled independently of content.

| ID | Linear document law | What the task measures |
|---|---|---|
| S01 · Independent | Each symbol is uniformly drawn from the four letters. | Calibration under irreducible uncertainty |
| S02 · Local | Start with one uniform symbol. Add an increment sampled uniformly by **slot** from [0, 0, 1, 2] to the previous symbol. | Local grammar |
| S03 · Delayed | Start with 128 independent uniform symbols. Apply the S02 increment rule to the symbol 128 positions earlier. | Distant prediction across 128 interleaved chains |
| S04 · Switching | Start with a uniform symbol and a fair hidden mode. In mode 0 use S02. In mode 1 use [0, 0, −1, −2]. After each transition flip mode with probability 1/64. | Hidden regime inference with a mean linear run of 64 transitions |

The [machine-readable specification](v1.json) lists the parameters. For
S02 and S03, given A the next dependent letter is A with probability 1/2,
B and C with probability 1/4 each, and never D. S04 can produce both
directions, with no visible mode markers. Its observable language is
probabilistic. A simple forbidden-pair count cannot distinguish its modes.

### Boundaries and circular documents

Each line is one independent document. In a linear document every dependency
chain begins with a fresh random state. In a circular one the last and first
positions are neighbours. The origin is arbitrary. For lag L and length n,
repeated addition of L modulo n partitions positions into gcd(n,L) cycles.
For **each** cycle draw a uniform initial state, simulate exactly n/gcd(n,L)
transitions and accept only if the final state equals the initial state.
On rejection redraw the entire cycle. S04 closes both the symbol and mode.
S01 remains independent. A ring is sampled once and stored at one origin.

Uniform initial states and conditioning on closure give a probability
proportional to the product of transition probabilities around each cycle.
That product is invariant to rotation. For S03, changing length can also
change the number of cycles. Record this when interpreting topology effects.
The two topologies use independent draws with matched document lengths.
Never count rotations as independent observations or expose the future
suffix to an autoregressive prediction at the beginning of a document.

### What the oracle measures

`oracle_bits` returns the negative base-two log probability of the entire
ordered document under the specified process. The manifest divides the
sum of these scores by the number of observed symbols. This empirical
score fluctuates between samples. It is distinct from a fitted model's loss.

- S01 has exactly 2 bits per symbol. A predictable step in S02 or S03 has
  entropy 1.5 bits. For a linear document of length n ≥ L the expected
  document score is 1.5n + 0.5L bits, including the L initial draws.
  At mean length 4,096 the expected S03 score is 1.515625 bits per symbol.
- S04 would have 1.5 bits per transition if the current mode were known.
  The observer sees only symbols. The forward calculation sums over hidden
  paths, yielding a higher score. S04 is a separate diagnostic.
- For a circular chain of m transitions with transition matrix P, divide
  its closed-path probability product by trace(P^m). In S04 the numerator
  sums over all closed mode paths and P is the joint eight-state matrix.
  The score is for a specified ordering. Rotation hashes are only for
  duplicate detection.
- Mutual information uses empirical pair counts pooled within a split at
  distances 1 and 128, with wrapping only on circles. It detects pairwise
  structure and may miss dependencies involving several symbols. Small
  positive estimates can arise from sampling.

## Releases and reproducibility

```bash
.venv/bin/python -m experiments.E000.sail4 build --scale small --topology linear
.venv/bin/python -m experiments.E000.sail4 verify runs/4SAIL/v1/small-linear
```

Use `verify` for existing releases. To independently regenerate one, add
`--root runs/4SAIL/replica` to the build command. The other topology is
`circular`. Each release holds all four languages in separate folders.
Each language has eight validation and sixteen test documents at every scale.

| Scale | Training documents per language | Training symbols per language |
|---|---:|---:|
| nano | 4 | 16,384 |
| micro | 16 | 65,536 |
| small | 64 | 262,144 |
| medium | 256 | 1,048,576 |
| large | 1,024 | 4,194,304 |

Lengths vary between 3,584 and 4,608 inclusive. Every block of four uses
two uniformly drawn positive offsets and their negatives around 4,096 in
shuffled order. Lengths within a block are therefore dependent. Content
draws use separate streams. The schedule is shared across languages and
topologies to control for lengths.

The SHAKE-256 input is the ASCII slash-joined list beginning with
`4SAIL/1/17`. All integer fields use decimal notation. Indices start at zero.

- Append `length/{split}/{block}`. Read two little-endian 16-bit integers,
  reduce each modulo 512 and add one, yielding a and b. Permute [a,−a,b,−b]
  by sorting the four slot indices on the first eight bytes from
  `order/{split}/{block}/{slot}` with the same common prefix.
- For content append `{topology}/{language}/{split}/{index}`. S01 takes
  the two low bits of each successive output byte as the symbol.
- For the other languages further append `/{start}/{attempt}` for each path
  or cycle. Start indices are consecutive from zero. An attempt begins at
  zero and increments on rejection. The first byte gives the initial symbol
  in its two low bits and S04 mode in bit 2. Each remaining byte selects the
  increment slot from its two low bits. S04 flips when the upper six bits
  are all zero.

Neither the scale nor the filesystem path enters a document stream.
Medium includes the entire small training prefix. Never pool these sets
as independent replicates. Keep validation and test fixed for comparisons.
Create a new version for grammar, RNG, length law or boundary changes.

### Files and integrity

`S01/train.txt` through `S04/test.txt` use ASCII with one LF after each
document. LF is a separator outside the alphabet. The release manifest
contains the specification, SHA-256 file hashes, ordered document IDs,
lengths, raw and minimum-rotation SHA-256 digests, symbol counts, oracle
scores and pairwise information. Its fingerprint hashes sorted, two-space
indented JSON with one trailing LF before adding the fingerprint field.
The build stages files in a sibling temporary directory and refuses reuse
of an existing destination. Verification replays all draws, compares file
bytes and recomputes the manifest. Duplicate or rotated documents within
a release are rejected, including across partitions. Evaluation files
remain reserved for later studies. No model is trained by these commands.

### Verified local v1 fingerprints

| Release | SHA-256 |
|---|---|
| small-linear | `a94d2ea08229804769ebbff979f1a06f27f3430ef933568bf814eba238e44cf9` |
| small-circular | `0a69b5e6daf1a0baa55fe791e6d6faa81b6d4297dd50b3045b1f74b3eb46d3cd` |
| medium-linear | `2306eb47ad0e8685788a9cf43b39b248df7fc6643517b61b917a73ce1923f126` |
| medium-circular | `a50414a85f4bf3de9a0fb3ce317372e12d85f9eb55082389523edf145631ae33` |

The two medium releases together contain 2,240 distinct documents and
9,175,040 symbols, counting training and both evaluation partitions once.
