# Reproducibility boundary

Exact BP2 reproduction requires authorized access to the four-run RNA DGE files
and the verified cleaned offline tables. Those private inputs are intentionally
not stored in Git.

The pipeline records input-relative paths, SHA-256 hashes, configuration hash,
feature-set version, row counts, schema type, known missing samples, cluster
coverage, and timestamp provenance. Validation can recheck all source hashes
when `--source-root` is supplied.

Expected BP2 results are:

- 168 expected run/unit/day comparisons
- 167 present comparisons
- one documented gap: BP2RUN2 U02 Day 14
- 7,649 non-ERCC frozen cluster members
- 167 parent feature rows and 167 aligned rows
- 12 model-facing RNA features from C1-C4

The supplied tests use synthetic data and verify behavior without exposing
private experimental measurements.
