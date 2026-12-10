"""Read-only RNA discovery, process alignment, and output writing."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .features import compute_cluster_features
from .io import read_dge, schema_name, sha256_file
from .schema import OFFLINE_COLUMNS, RNA_FILE_RE, SAMPLE_KEYS


def discover_sample_manifest(
    source_root: str | Path,
    config: PipelineConfig,
    *,
    include_hashes: bool = False,
) -> pd.DataFrame:
    """Discover expected unit/day comparisons and retain documented gaps."""
    source_root = Path(source_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")

    rows: list[dict] = []
    for run_id, spec in config.runs.items():
        run_root = source_root / run_id
        if not run_root.is_dir():
            raise FileNotFoundError(f"Missing run directory: {run_root}")
        found: dict[tuple[str, int], Path] = {}
        for path in run_root.rglob("*-dge.csv"):
            match = RNA_FILE_RE.fullmatch(path.name)
            if match is None:
                continue
            key = (match.group("unit").upper(), int(match.group("day")))
            if key in found:
                raise ValueError(f"Duplicate RNA comparison for {run_id} {key}")
            found[key] = path.resolve()

        expected = {(unit, day) for unit in spec.units for day in spec.days}
        unexpected = sorted(set(found) - expected)
        if unexpected:
            raise ValueError(f"Unexpected RNA comparisons for {run_id}: {unexpected}")

        for unit in spec.units:
            for day in spec.days:
                key = (unit, day)
                path = found.get(key)
                missing_reason = spec.known_missing.get(key, "")
                record = {
                    "run_id": run_id,
                    "unit_id": unit,
                    "sample_id": f"{run_id}_{unit}_D{day}",
                    "nominal_day": day,
                    "comparison": f"{unit}_D0_vs_{unit}_D{day}",
                    "value_type": config.value_type,
                    "present": path is not None,
                    "known_missing": path is None and bool(missing_reason),
                    "missing_reason": missing_reason if path is None else "",
                    "source_relative_path": (
                        path.relative_to(source_root).as_posix() if path is not None else ""
                    ),
                    "source_sha256": (
                        sha256_file(path) if path is not None and include_hashes else ""
                    ),
                    "source_schema": "",
                    "source_column_count": np.nan,
                }
                if path is not None:
                    columns = pd.read_csv(path, nrows=0).columns.tolist()
                    record["source_schema"] = schema_name(columns)
                    record["source_column_count"] = len(columns)
                rows.append(record)

    manifest = (
        pd.DataFrame(rows).sort_values(list(SAMPLE_KEYS), kind="stable").reset_index(drop=True)
    )
    validate_sample_manifest(manifest)
    return manifest


def validate_sample_manifest(manifest: pd.DataFrame) -> None:
    if manifest.duplicated(list(SAMPLE_KEYS)).any():
        raise ValueError("Duplicate run/unit/day keys in sample manifest")
    unexplained = manifest.loc[~manifest["present"] & ~manifest["known_missing"]]
    if not unexplained.empty:
        raise ValueError("Sample manifest contains unexplained missing comparisons")
    unsupported = manifest.loc[manifest["present"] & manifest["source_schema"].eq("unsupported")]
    if not unsupported.empty:
        raise ValueError("Sample manifest contains unsupported DGE schemas")


def build_rna_features(
    manifest: pd.DataFrame,
    source_root: str | Path,
    membership: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one frozen-cluster feature row per present RNA comparison."""
    source_root = Path(source_root).resolve()
    feature_rows: list[dict] = []
    qc_parts: list[pd.DataFrame] = []
    for sample in manifest.loc[manifest["present"]].itertuples(index=False):
        dge = read_dge(source_root / sample.source_relative_path)
        features, qc = compute_cluster_features(dge, membership, config)
        identity = {
            "run_id": sample.run_id,
            "unit_id": sample.unit_id,
            "sample_id": sample.sample_id,
            "nominal_day": int(sample.nominal_day),
            "value_type": sample.value_type,
        }
        feature_rows.append({**identity, **features})
        for key, value in identity.items():
            qc[key] = value
        qc_parts.append(qc)
    features = pd.DataFrame(feature_rows).sort_values(list(SAMPLE_KEYS), kind="stable")
    features = features.reset_index(drop=True)
    qc = pd.concat(qc_parts, ignore_index=True) if qc_parts else pd.DataFrame()
    return features, qc


def load_offline_context(
    process_cleaned_root: str | Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Load the first daily offline sample used as the provisional RNA timestamp."""
    process_cleaned_root = Path(process_cleaned_root).resolve()
    parts: list[pd.DataFrame] = []
    for run_id in config.runs:
        path = process_cleaned_root / run_id / "offline.csv"
        frame = pd.read_csv(path)
        required = {"Run", "Unit", "Day", "Sample", *OFFLINE_COLUMNS}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path}: missing offline columns {missing}")
        first = frame.loc[frame["Sample"].eq("First daily")].copy()
        if first.duplicated(["Run", "Unit", "Day"]).any():
            raise ValueError(f"{path}: duplicate First daily rows")
        keep = first[["Run", "Unit", "Day", *OFFLINE_COLUMNS]].rename(
            columns={"Run": "run_id", "Unit": "unit_id", "Day": "nominal_day", **OFFLINE_COLUMNS}
        )
        keep["sample_timestamp"] = pd.to_datetime(keep["sample_timestamp"], errors="raise")
        keep["timestamp_source"] = "cleaned_offline_first_daily"
        keep["timestamp_alignment_status"] = "provisional_assumed_same_daily_draw"
        parts.append(keep)
    result = pd.concat(parts, ignore_index=True)
    result["nominal_day"] = pd.to_numeric(result["nominal_day"], errors="raise").astype(int)
    return result


def align_offline_context(
    rna_features: pd.DataFrame, offline_context: pd.DataFrame
) -> pd.DataFrame:
    """Attach same-day offline measurements without using future process values."""
    keys = list(SAMPLE_KEYS)
    aligned = rna_features.merge(
        offline_context,
        on=keys,
        how="left",
        validate="1:1",
        indicator=True,
    )
    missing = aligned.loc[aligned["_merge"].ne("both"), keys]
    if not missing.empty:
        raise ValueError("RNA rows without offline alignment:\n" + missing.to_string(index=False))
    return aligned.drop(columns="_merge")


def iter_rna_long(manifest: pd.DataFrame, source_root: str | Path) -> Iterable[pd.DataFrame]:
    source_root = Path(source_root).resolve()
    for sample in manifest.loc[manifest["present"]].itertuples(index=False):
        chunk = read_dge(source_root / sample.source_relative_path)
        chunk.insert(0, "nominal_day", int(sample.nominal_day))
        chunk.insert(0, "sample_id", sample.sample_id)
        chunk.insert(0, "unit_id", sample.unit_id)
        chunk.insert(0, "run_id", sample.run_id)
        chunk["value_type"] = sample.value_type
        yield chunk


def write_cleaned_outputs(
    output_root: str | Path,
    manifest: pd.DataFrame,
    features: pd.DataFrame,
    qc: pd.DataFrame,
    membership: pd.DataFrame,
    aligned: pd.DataFrame,
    config: PipelineConfig,
    *,
    source_root: str | Path,
    membership_path: str | Path,
    process_cleaned_root: str | Path,
    write_rna_long: bool = False,
) -> None:
    """Write versioned artifacts outside the read-only source tree."""
    output_root = Path(output_root).resolve()
    source_root = Path(source_root).resolve()
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("Output root must not be inside the read-only source tree")
    output_root.mkdir(parents=True, exist_ok=True)
    combined = output_root / "combined"
    combined.mkdir(exist_ok=True)

    for run_id in config.runs:
        run_out = output_root / run_id
        run_out.mkdir(exist_ok=True)
        manifest.loc[manifest["run_id"].eq(run_id)].to_csv(
            run_out / "sample_manifest.csv", index=False
        )
        features.loc[features["run_id"].eq(run_id)].to_csv(
            run_out / "cluster_features.csv", index=False
        )
        qc.loc[qc["run_id"].eq(run_id)].to_csv(run_out / "rna_qc.csv", index=False)

    manifest.to_csv(combined / "sample_manifest.csv", index=False)
    features.to_csv(combined / "rna_features.csv", index=False)
    aligned.to_csv(combined / "aligned_multiomics.csv", index=False)
    membership.to_csv(combined / "cluster_membership_frozen.csv", index=False)

    if write_rna_long:
        long_path = combined / "rna_long.csv.gz"
        first = True
        for chunk in iter_rna_long(manifest, source_root):
            chunk.to_csv(
                long_path,
                index=False,
                mode="wt" if first else "at",
                header=first,
                compression="gzip",
            )
            first = False

    metadata = {
        "dataset_id": config.dataset_id,
        "feature_set_version": config.feature_set_version,
        "configuration_sha256": config.config_sha256,
        "source_root": str(source_root),
        "source_root_policy": "read_only",
        "process_cleaned_root": str(Path(process_cleaned_root).resolve()),
        "membership_filename": Path(membership_path).name,
        "membership_sha256": sha256_file(membership_path),
        "ercc_excluded": True,
        "rna_samples_expected": len(manifest),
        "rna_samples_present": int(manifest["present"].sum()),
        "rna_samples_known_missing": int(manifest["known_missing"].sum()),
        "cluster_feature_rows": len(features),
        "effect_threshold_abs_log2fc": config.effect_threshold_abs_log2fc,
        "timestamp_alignment_status": "provisional_assumed_same_daily_draw",
        "daily_online_used": False,
    }
    (combined / "feature_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
