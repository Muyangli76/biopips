# Data contract

## RNA inputs

Each run directory beneath `source-root` must contain unit-specific CSV files
whose names end in:

```text
<prefix>-U02_D0_vs_U02_D1-dge.csv
```

Required columns are `EnsemblID`, `gene_name`, `logFC`, `logCPM`, and
`gene_biotype`. `PValue` and `FDR` are optional because the BP2RUN4 vendor schema
does not contain them. `EnsemblID` is the primary gene key.

## Process inputs

The verified process root contains `<run_id>/offline.csv`. The pipeline selects
exactly one `Sample == "First daily"` row per run, unit, and nominal day. This
timestamp alignment remains provisional until a shared RNA/offline draw is
confirmed. Whole-day online summaries are not used.

## Canonical keys

- `run_id`: independent biological batch/run
- `unit_id`: reactor within a run
- `sample_id`: stable RNA comparison identifier
- `nominal_day`: protocol day label
- `sample_timestamp`: provisional first-daily offline timestamp
- `culture_day`: continuous process age from the cleaned offline table

## Outputs

The parent build contains C1-C6 medians, IQRs, threshold fractions, observed
gene counts, and coverage. The model-facing table contains only median, IQR, and
the fraction with absolute log2FC at least one for C1-C4. C5/C6 remain available
for audit but are not model inputs.
