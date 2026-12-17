# Architecture

## System boundary

`Ecole (producer) -> versioned dataset directory + manifest -> ATCG-FM (consumer)`

Ecole is a model-independent data compiler. It must not import `atcg`, PyTorch or any ATCG model runtime. ATCG-FM must not require Ecole at training time; it reads released bytes and their metadata.

## Components

1. `download.py`: explicitly downloads the pinned historical source files, checks source-shard SHA-256, and does not mutate model code.
2. `cli.py`: selects genome accessions, chooses source windows, prepares guarded coordinate splits, checks duplicate reverse complements, writes deterministic compressed FASTA, and produces/validates manifest schema 2.
3. `fasta.py`, `records.py`, `experiment.py`, `transforms.py`: extracted deterministic sequence primitives with original behavior, maintained independently.
4. `configs/`: immutable input recipes, versions, source identifiers and selection thresholds.
5. `tests/`: offline synthetic fixtures for split and artifact contracts.

## Scientific data model

- **Genome identity**: exact assembly accession including version.
- **ANI group**: metadata-provided `clade_group`; this is a grouping assertion, not an ANI calculation performed by Ecole.
- **Sequence**: source contig sequence, original header, local and global half-open coordinates.
- **Role**: train / within-genome held-out / clade-held-out.
- **Release**: named dataset, immutable content checksums, source manifest checksums, selection parameters, and per-split coordinates.

Within-genome test windows are unseen coordinates of a training accession; they do **not** imply source-genome independence. Clade test windows are from distinct metadata-provided ANI-99 groups. A repeat/homology leakage analysis across partitions remains necessary for rigorous benchmark claims.

## Compatibility contract

Output names remain exactly `train.fa.gz`, `validation_within.fa.gz`, `test_within.fa.gz`, `validation_clade.fa.gz`, and `test_clade.fa.gz`. `manifest.json` retains `schema_version=2`, `split_sha256`, `dataset_fingerprint`, `roles`, `coordinate_contract`, `base_counts`, and `stream_counts`. Additive `producer` metadata is allowed. Do not reinterpret `dataset_fingerprint`: it is the SHA-256 over each ordered split name and that split's compressed-file SHA-256 bytes.

ATCG-FM's baseline experiment uses the IUPAC fixed alphabet with BOS and no EOS, segment length 128, and ordered streams. Encoding and training policies belong to ATCG-FM rather than the producer.

## Operational policy

- Raw inputs stay in `data/raw/` (ignored by Git).
- Never overwrite a populated output directory; releases are immutable.
- Validate file hashes and sequence counts before consumption.
- Pin source and package versions; log manifest fingerprint for every training run.
- Prefer separate service accounts: Ecole publishing credentials can write; ATCG training credentials read only.
- The reference implementation is CPU-first and needs no network access during build or validation.
- Download is opt-in and uses external Google Drive access; no credentials live in the repository.
- A scheduler/container is optional; no persistent service, auth endpoint or frontend is required.

## Risks / follow-ups

- Source-shard selection stops scanning each shard after 24 distinct qualifying groups, matching the historical notebook's bounded scan heuristic; ensure this is scientifically appropriate when expanding the dataset.
- Input groups and FASTA headers must be reconciled to exact assemblies, versions, and taxonomy.
- Fixed ID download source may be unavailable; future releases should prefer accession-based NCBI/GTDB retrieval with versioned checksums.
- Legacy gzip compression was timestamp-dependent; the new producer uses zero-mtime gzip for repeatable *new* releases, so it does not promise historical byte-identical hashes.
- The script enforces exact canonical duplicate rejection, not an exhaustive approximate homology search.

See `ADR-001.md` for separation rationale.

## E000 experiment boundary

The standalone E000 scripts live outside the installed package. An artificial task
generator supplies balanced examples and split fingerprints. The ATCG-FM interpreter
runs the experiment via its model, trainer, tokenizer, state and checkpoint APIs.
The standard-library report reads committed metrics. E000 run manifests have a
separate identity and never enter the historical schema-2 dataset workflow.
See the [experiment contract](experiments/E000/README.md).

E000.8 adds a closed conditional-write generator in `experiments/E000/selective.py`.
Its seven symbols, paired diagnostics and budgets apply only to `--task selective`.
The driver includes the generator digest in these run identities. The standalone
report reads committed validation metrics under `runs/E0008`. The compatibility
check permits the specific previous driver digest for the three original tasks
only when all other identity fields match. No release manifest changes.

E000.9 uses the ATCG-FM ordered trainer's optional final target weight. The
driver fingerprints that weight and runtime source for selective runs with
explicit weights. Validation stays unweighted. The standard-library comparison
reads the committed runs for all three weights and can verify 1× control
scores against E000.8. No installed Ecole package dependencies change.

E000.10 forks verified 32× epoch-four runs into independent 16-epoch runs.
The child manifest fingerprints the parent checkpoint and committed metric
prefix. After initialization, restoration needs only the child archive and the
matching code environment. The experiment uses the existing ordered trainer
and checkpoint schema. The exposure report audits all six histories and
milestone digests before comparing validation results.

E000.11 reads the six E000.10 archives without modifying them. The closed
probe generator and report use the standard library. Only the standalone
evaluator imports the optional ATCG-FM runtime. It verifies checkpoint and
model integrity and writes per-checkpoint predictions to a separate directory.

E000.12 and E000.13 evaluate frozen E000.10 models through ATCG-FM's
segment and inference interfaces. Retrieval branches queries from a
distractor stream. Generation uses the reference decoder and grades
its outputs with a closed digit grammar. The standard-library report
checks source identities and predictions. Both studies keep their
results separate from training archives.

E000.14 branches generation from the E000.12 write streams. It uses the
existing ATCG-FM segment interface and the epoch-16 checkpoints without
training. A standalone report verifies the original digit predictions,
scores free-running continuations and checks hidden-instruction symmetry.

The [E000 fidelity audit](experiments/E000/FIDELITY.md) lives outside the
installed package. It checks archived models through the existing loader and
uses ATCG-FM constructors for parameter counts. The historical MAC preset
uses 2× neural memory expansion and learned segment positions. The audit
keeps the original experiment drivers and checkpoint identities unchanged.

E000.15 uses an explicit `bench.py --width` protocol. It starts fresh runs
in `runs/E00015` and shares the selective generator, ordered trainer and
milestone policy. The historical E000.10 fork still requires a verified
epoch-four parent. Compatibility checks recognize the preceding driver
hashes for historical studies only. The standalone `width.py` loads final
archives, rechecks the training protocol and runs optional frozen probes.
`width_report.py` computes paired contrasts using only the standard library.
These scripts leave the installed package and dataset release schema unchanged.

The E000.15 shell launcher pins the external environment. Its Python driver
locks the matrix, delegates each training run to the existing benchmark and
checks final checkpoints before evaluation. It reuses verified historical
E000.12 and E000.14 outputs when present. The analysis ZIP is an export of
measurements and provenance. Recovery uses the local indexed checkpoints.
All launcher artifacts stay under ignored `runs/`.

The standalone 4SAIL benchmark in `experiments/E000/sail4` uses Python's
standard library. Its v1 specification and language laws define closed
symbolic processes. A separate corpus module creates, fingerprints and
replays releases under `runs/4SAIL/v1`. Document identity is independent of
corpus scale. The installed Ecole CLI, historical datasets and release
contracts remain unchanged. See the [4SAIL manifest contract](experiments/E000/sail4/README.md#files-and-integrity).

### Parameter-matched controls

For future E000 architecture comparisons, every TITANS configuration must
include a causal Transformer control at a similar trainable parameter count.
Instantiate both models, report actual counts, exclude per-stream state and
keep exposure, objective, document order and evaluation splits matched.
E000.16d enforces a 5% maximum difference relative to MAC before training.
Its 64- and 256-symbol controls share their parameter budget. The driver
uses the pinned ATCG-FM ordered trainer, validation and checkpoint APIs.
No training dependencies enter the installed Ecole package.

### E000.16e continuation

The optional `sail_exposure.py` driver imports the frozen E000.16d runner.
It reconstructs the S03 protocol and matched model specifications, checks
parent identities, optimizer progress, histories and checkpoint hashes, then
restores each complete epoch boundary through ATCG-FM. A directory rename
publishes the initial checkpoint and manifest under `runs/E00016e`. The new
identity includes the continuation driver hash, parent references and final
epoch. It excludes local paths. E000.16d files remain read-only inputs.
The original training loop handles subsequent optimizer steps and recovery.
The standard-library reporter validates each study's distinct comparison
matrix. The dataset manifest, release fingerprint and installed CLI are unchanged.

### Synthetic operator timings

E000.16f is an optional, independent CPU smoke harness. Ecole supplies
deterministic S03 prefixes, matched constructors and reporting. The separate
ATCG-FM benchmark worktree owns experimental operators and timed math.
It shares no output directory with training. All changes to memory gradients
are labelled separately from reference-equivalent optimizations. Temporary
recovery checks fingerprint each variant. No preset, dataset or installed
package changes are involved.
