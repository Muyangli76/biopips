# BioPIPS RNA feature pipeline

This repository converts unit-specific CHO RNA differential-expression tables
from four biological BP2 runs into compact, auditable RNA features and an
aligned RNA/offline-process table for later machine-learning work.

The pipeline treats a biological run, reactor unit, and daily sample as distinct
levels. RNA values are log2 fold changes against each reactor unit's own D0;
they describe within-unit trajectories and are not absolute expression values.

## What is included

- An installable Python package and one `biopips-rna` command.
- A versioned BP2 configuration with the documented BP2RUN2 U02 Day 14 gap.
- The compact frozen BP2RUN1 C1-C6 membership with ERCC controls excluded.
- Inventory, build, validation, C1-C4 model-table, and QC commands.
- Synthetic tests that require no private data.

Private raw RNA files, cleaned process tables, and generated outputs are not
committed. See [the data contract](docs/data-contract.md) for required inputs.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

For exact comparison with the tested Windows environment, install versions from
`requirements-lock.txt`. The broader compatible ranges in `pyproject.toml` are
intended for normal internal use.

## Reproduce the BP2 outputs

```powershell
biopips-rna inventory --config configs/bp2.json --source-root "D:\path\to\ourdata"
biopips-rna build --config configs/bp2.json --source-root "D:\path\to\ourdata" --output-root outputs/bp2
biopips-rna validate --config configs/bp2.json --output-root outputs/bp2 --source-root "D:\path\to\ourdata"
biopips-rna model-table --config configs/bp2.json --output-root outputs/bp2
biopips-rna qc --config configs/bp2.json --output-root outputs/bp2 --export
```

The process input defaults to `<source-root>/Analysis/cleaned`. Override it with
`--process-cleaned-root` when needed. The source tree is always read-only.

Expected row counts and SHA-256 hashes for the validated BP2 build are recorded
in `reference/bp2_expected.json`.

For predictive evaluation, group splits by `run_id`. Fit scaling, feature
selection, PCA, or any learned representation inside each training fold only.
