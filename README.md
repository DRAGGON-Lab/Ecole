# Ecole

**Ecole** is DRAGGON Lab's independently versioned, reproducible genome-dataset production repository. Its initial supported workflow is the **E. coli-related hybrid benchmark** formerly prepared inside [ATCG-FM](https://github.com/DRAGGON-Lab/ATCG-FM).

**Boundaries:** Ecole owns acquisition manifests, genome selection, ANI-aware split assignments, sequence extraction, QC and data-release manifests. ATCG-FM owns tokenization, model code, data loading, training, evaluation and checkpoints. Ecole has no PyTorch dependency.

## Quick start

Requires Python 3.12+; no Docker or GPU required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[download,dev]'
python -m ecole.download --config configs/ecoli_hybrid_v1.json --source data/raw/ecoli-hybrid-v1
ecole build --config configs/ecoli_hybrid_v1.json --source data/raw/ecoli-hybrid-v1 --output data/outputs/stage-small
ecole verify --dataset data/outputs/stage-small
pytest
```

The source download uses the **fixed historical Google Drive IDs**, and the builder verifies source-shard SHA-256 hashes against the upstream shard manifest. Download credentials, access quotas and permissions depend on the source. Data is not bundled with this repository.

### Outputs

```text
data/outputs/stage-small/
  train.fa.gz                 # 16M bases
  validation_within.fa.gz    # 2M bases
  test_within.fa.gz          # 2M bases
  validation_clade.fa.gz     # 2M bases
  test_clade.fa.gz           # 2M bases
  manifest.json              # schema_version 2; accession groups, coordinates, checksums
```

ATCG-FM can consume these files using its existing `parse_fasta`, `FixedAlphabetTokenizer` and `OrderedCausalStreamDataset` APIs. See [ARCHITECTURE.md](ARCHITECTURE.md) for the contract and [docs/ATCG-FM.md](docs/ATCG-FM.md) for the migration.

### Quality and scientific scope

The default benchmark uses a deterministic seed (17), 16 ANI-99-distinct source genomes per role, minimum estimated completeness 95%, maximum contamination 5%, and 128-base guards at within-genome split boundaries. Its fixed source lists and derived hashes are captured in `configs/ecoli_hybrid_v1.json` and each output manifest. The split groups are inherited from the source manifests: Ecole does **not** recompute ANI-99 from genomes.

This is an *E. coli-related* benchmark selected from the existing bacterial corpus, **not** a verified all-*E. coli* species-wide survey. Taxonomic coverage, cross-split sequence homology, and ANI-group quality beyond the supplied metadata need independent validation before stronger biological claims.

## Repository

- `configs/`: versioned dataset recipes and source file IDs
- `src/ecole/`: FASTA processing, deterministic split logic, builder, verifier, downloader
- `tests/`: synthetic, offline contract tests
- `docs/`: producer/consumer interface and provenance policy
- `ARCHITECTURE.md`, `PRODUCT.md`, `AGENT.md`, `ADR-001.md`: maintenance and engineering decisions

No large raw data, credentials, model checkpoints or experimental artifacts are committed.

## Maintainer workflow

ChatGPT coordinates architecture, decisions and scoped work. Codex implements small PRs against the contracts in `ARCHITECTURE.md` and `AGENT.md`. New benchmark versions must never silently modify an existing published dataset fingerprint.

## Storage

Keep dataset bytes in an object store (the current lab GCS location is `gs://draggon-lab-data`), with read-only training identities and checksum verification. Make publication a separate reviewed operation; do not run destructive storage synchronization from the builder.

## Container policy

The production tool is a Python CLI. Containers are optional for portability and not needed for local CPU development. Dataset ingestion and training operate independently.

Licensed under MIT. See [LICENSE](LICENSE).

## E000 synthetic memory experiment

[Run the E000 exercises](experiments/E000/README.md) to compare segmented attention,
full-context attention and TITANS-MAC on artificial symbols. The standalone driver uses
the sibling ATCG-FM environment. The Ecole package and historical dataset stay unchanged.

[E000.8](experiments/E000/README.md#7--e0008-selective-memory) tests whether a
model can keep or replace a digit when only the final instruction changes.

[E000.9](experiments/E000/README.md#8--e0009-final-answer-supervision)
compares 1×, 8× and 32× training weights on the same final-answer task.

[E000.10](experiments/E000/README.md#9--e00010-training-exposure) continues
the 32× synthetic pilots and compares memory at epochs 4, 8 and 16.

[E000.11](experiments/E000/README.md#10--e00011-frozen-transfer) evaluates
frozen checkpoints on fresh digit programs with altered layouts and delays.

[E000.12 and E000.13](experiments/E000/README.md#11--e00012-long-context-retrieval)
test retrieval through 4,096 inputs and generation of synthetic digit programs.

[E000.14](experiments/E000/README.md#13--e00014-long-context-conditional-generation)
tests whether a distant register write guides 8–32 generated symbols.

The [E000 architecture audit](experiments/E000/FIDELITY.md) compares the
saved gated MAC models with the NeurIPS 2025 paper and includes CPU probes.

[E000.15](experiments/E000/README.md#14--e00015-memory-width) compares a
4× memory MLP with a parameter-matched Transformer on synthetic digit programs.

Run the [E000.15 launcher](experiments/E000/README.md#one-command-launcher)
with `./experiments/E000/run_width.sh full` from this directory. It resumes
the CPU matrix and writes the measurement bundle to `runs/E00015/analysis.zip`.

[4SAIL v1](experiments/E000/sail4/README.md) defines four artificial
languages on ABCD for E000.16. It includes variable-length linear and
circular documents, replayable releases and probability-based checks.

[E000.16d](experiments/E000/README.md#16--e00016d-matched-language-models)
compares each TITANS memory width with parameter-matched Transformers at
two attention lengths. Run `./experiments/E000/run_sail.sh smoke` after
building the small linear 4SAIL release.

[E000.16e](experiments/E000/README.md#17--e00016e-extended-s03-exposure)
continues the 18 S03 models from epoch 5 through 16. Use
`./experiments/E000/run_sail.sh extend prepare` to verify and stage the
checkpoints and `./experiments/E000/run_sail.sh extend full` to train or resume.

[E000.16f](experiments/E000/README.md#18--e00016f-synthetic-mac-speed-smoke-tests)
measures synthetic CPU memory operators on two or four independent ABCD
streams. Run `./experiments/E000/run_sail_speed.sh test` with the isolated
ATCG-FM benchmark worktree. The existing training launcher stays unchanged.
