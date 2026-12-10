"""Deterministic validation of a generated RNA feature build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .io import sha256_file
from .schema import SAMPLE_KEYS


def _check(condition: bool, message: str, checks: list[dict]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def validate_build(
    output_root: str | Path,
    config: PipelineConfig,
    *,
    source_root: str | Path | None = None,
) -> dict:
    """Validate tables, feature contract, provenance, and optional input hashes."""
    output_root = Path(output_root).resolve()
    combined = output_root / "combined"
    required = {
        "manifest": combined / "sample_manifest.csv",
        "features": combined / "rna_features.csv",
        "aligned": combined / "aligned_multiomics.csv",
        "membership": combined / "cluster_membership_frozen.csv",
        "metadata": combined / "feature_manifest.json",
    }
    missing_files = [str(path) for path in required.values() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Missing generated files: {missing_files}")

    manifest = pd.read_csv(required["manifest"])
    features = pd.read_csv(required["features"])
    aligned = pd.read_csv(required["aligned"])
    membership = pd.read_csv(required["membership"])
    metadata = json.loads(required["metadata"].read_text(encoding="utf-8"))
    checks: list[dict] = []

    _check(len(manifest) == config.expected_samples, "expected sample count", checks)
    _check(
        int(manifest["present"].sum()) == config.expected_present_samples,
        "present sample count",
        checks,
    )
    expected_missing = config.expected_samples - config.expected_present_samples
    _check(int(manifest["known_missing"].sum()) == expected_missing, "known missing count", checks)
    _check(not manifest.duplicated(list(SAMPLE_KEYS)).any(), "manifest keys are unique", checks)
    _check(
        manifest.loc[manifest["present"], "source_sha256"].notna().all(),
        "source hashes are recorded",
        checks,
    )
    for run_id, spec in config.runs.items():
        schemas = set(
            manifest.loc[manifest["run_id"].eq(run_id) & manifest["present"], "source_schema"]
        )
        _check(schemas == {spec.expected_schema}, f"{run_id} source schema", checks)

    _check(len(features) == config.expected_present_samples, "RNA feature row count", checks)
    _check(len(aligned) == config.expected_present_samples, "aligned row count", checks)
    _check(not features.duplicated(list(SAMPLE_KEYS)).any(), "RNA feature keys are unique", checks)
    _check(not aligned.duplicated(list(SAMPLE_KEYS)).any(), "aligned keys are unique", checks)
    present_keys = set(map(tuple, manifest.loc[manifest["present"], list(SAMPLE_KEYS)].to_numpy()))
    _check(
        set(map(tuple, features[list(SAMPLE_KEYS)].to_numpy())) == present_keys,
        "feature keys match manifest",
        checks,
    )
    _check(
        set(map(tuple, aligned[list(SAMPLE_KEYS)].to_numpy())) == present_keys,
        "aligned keys match manifest",
        checks,
    )

    _check(
        not membership["gene_id"].astype(str).str.upper().str.startswith("ERCC-").any(),
        "ERCC excluded",
        checks,
    )
    counts = membership.groupby("cluster_label").size().to_dict()
    _check(counts == dict(config.expected_membership_counts), "frozen membership counts", checks)
    _check(not membership["gene_id"].duplicated().any(), "membership gene IDs are unique", checks)
    _check(
        set(features["feature_set_version"]) == {config.feature_set_version},
        "feature-set version",
        checks,
    )

    feature_columns = [column for column in features if column.startswith("rna_C")]
    _check(len(feature_columns) == len(config.clusters) * 5, "all cluster feature columns", checks)
    numeric = features[feature_columns].apply(pd.to_numeric, errors="coerce")
    _check(np.isfinite(numeric.to_numpy()).all(), "all cluster features are finite", checks)
    for cluster, expected in config.expected_membership_counts.items():
        _check(
            (numeric[f"rna_{cluster}_n_observed"] == expected).all(),
            f"{cluster} observed count",
            checks,
        )
        _check(
            (numeric[f"rna_{cluster}_coverage_fraction"] == 1.0).all(),
            f"{cluster} coverage",
            checks,
        )

    _check(
        pd.to_datetime(aligned["sample_timestamp"], errors="coerce").notna().all(),
        "sample timestamps",
        checks,
    )
    _check(
        set(aligned["timestamp_source"]) == {"cleaned_offline_first_daily"},
        "timestamp source",
        checks,
    )
    _check(
        set(aligned["timestamp_alignment_status"]) == {"provisional_assumed_same_daily_draw"},
        "timestamp assumption is explicit",
        checks,
    )
    _check(
        not any(column.startswith("online") for column in aligned),
        "no full-day online variables",
        checks,
    )
    _check(metadata["configuration_sha256"] == config.config_sha256, "configuration hash", checks)
    _check(metadata["daily_online_used"] is False, "online exclusion metadata", checks)

    hashes_checked = 0
    if source_root is not None:
        source_root = Path(source_root).resolve()
        for row in manifest.loc[manifest["present"]].itertuples(index=False):
            if sha256_file(source_root / row.source_relative_path) != row.source_sha256:
                raise AssertionError(f"RNA source hash changed: {row.source_relative_path}")
            hashes_checked += 1
        _check(hashes_checked == config.expected_present_samples, "all source hashes match", checks)

    return {
        "status": "passed",
        "checks_passed": len(checks),
        "checks": checks,
        "source_hashes_verified": hashes_checked,
        "rows": {"manifest": len(manifest), "features": len(features), "aligned": len(aligned)},
        "cluster_counts": counts,
        "feature_set_version": config.feature_set_version,
    }


def write_validation(result: dict, output_root: str | Path) -> Path:
    destination = Path(output_root).resolve() / "combined" / "postbuild_validation.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return destination
