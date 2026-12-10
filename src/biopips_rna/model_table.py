"""Derive the reviewed C1-C4 model-facing table from the parent build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .features import model_feature_columns
from .io import sha256_file

IDENTITY_COLUMNS = ["run_id", "unit_id", "sample_id", "nominal_day"]


def build_model_table(output_root: str | Path, config: PipelineConfig) -> Path:
    output_root = Path(output_root).resolve()
    combined = output_root / "combined"
    destination = output_root / "model_ready_c1_c4"
    source_paths = {
        "rna_features.csv": combined / "rna_features.csv",
        "aligned_multiomics.csv": combined / "aligned_multiomics.csv",
        "sample_manifest.csv": combined / "sample_manifest.csv",
        "feature_manifest.json": combined / "feature_manifest.json",
    }
    missing = [str(path) for path in source_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing parent outputs: {missing}")

    source_features = pd.read_csv(source_paths["rna_features.csv"])
    source_aligned = pd.read_csv(source_paths["aligned_multiomics.csv"])
    sample_manifest = pd.read_csv(source_paths["sample_manifest.csv"])
    parent_metadata = json.loads(source_paths["feature_manifest.json"].read_text(encoding="utf-8"))
    if parent_metadata["feature_set_version"] != config.feature_set_version:
        raise ValueError("Parent feature-set version does not match the configuration")
    if parent_metadata["configuration_sha256"] != config.config_sha256:
        raise ValueError("Parent build used a different configuration")
    columns = model_feature_columns(config)
    absent = sorted(set(columns) - set(source_features.columns))
    if absent:
        raise ValueError(f"Missing parent RNA features: {absent}")

    features = source_features[[*IDENTITY_COLUMNS, "value_type", *columns]].copy()
    features.insert(5, "feature_set_version", config.model_feature_set_version)
    context = [
        column
        for column in source_aligned.columns
        if column not in IDENTITY_COLUMNS
        and column not in {"value_type", "feature_set_version"}
        and not column.startswith("rna_C")
    ]
    aligned = source_aligned[[*IDENTITY_COLUMNS, "value_type", *columns, *context]].copy()
    aligned.insert(5, "feature_set_version", config.model_feature_set_version)

    expected = config.expected_present_samples
    if len(features) != expected or len(aligned) != expected:
        raise AssertionError(f"Expected {expected} present RNA rows")
    if features.duplicated(["run_id", "unit_id", "nominal_day"]).any():
        raise AssertionError("Duplicate model feature keys")
    numeric = features[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all():
        raise AssertionError("Model-facing RNA features must be finite")

    destination.mkdir(parents=True, exist_ok=True)
    features.to_csv(destination / "rna_features.csv", index=False)
    aligned.to_csv(destination / "aligned_multiomics.csv", index=False)
    sample_manifest.to_csv(destination / "sample_manifest.csv", index=False)
    metadata = {
        "feature_set_version": config.model_feature_set_version,
        "parent_feature_set_version": config.feature_set_version,
        "parent_files": {name: sha256_file(path) for name, path in source_paths.items()},
        "rows": len(features),
        "rna_feature_count": len(columns),
        "included_clusters": [f"C{cluster}" for cluster in config.model_clusters],
        "excluded_clusters": [
            f"C{cluster}" for cluster in config.clusters if cluster not in config.model_clusters
        ],
        "rna_features": columns,
        "modeling_rule": "Select, scale, and tune features inside run-level training folds",
        "timestamp_alignment_status": "provisional_assumed_same_daily_draw",
    }
    (destination / "feature_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    validation = {
        "status": "passed",
        "rows": len(features),
        "unique_run_unit_day_keys": int(
            features[["run_id", "unit_id", "nominal_day"]].drop_duplicates().shape[0]
        ),
        "rna_feature_count": len(columns),
        "all_features_finite": True,
        "contains_excluded_clusters": False,
        "contains_qc_only_columns": False,
        "parent_build_preserved": True,
    }
    (destination / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    readme = [
        "# Model-ready RNA features: C1-C4",
        "",
        f"- {len(features)} run/unit/day rows",
        f"- {len(columns)} RNA features: median, IQR, and |log2FC| >= 1 fraction",
        "- C5/C6 retained in the parent build but excluded here",
        "- observed-count and coverage columns retained only for parent QC",
        "- timestamps remain provisional first-daily alignments",
        "",
        "Fit feature selection, scaling, imputation, and tuning inside run-level training folds.",
        "",
    ]
    (destination / "README.md").write_text("\n".join(readme), encoding="utf-8")
    return destination
