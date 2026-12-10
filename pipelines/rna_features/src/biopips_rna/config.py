"""Validated JSON configuration for a reproducible RNA feature build."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class RunSpec:
    """Expected reactor units, sampling days, and documented gaps for one run."""

    run_id: str
    expected_schema: str
    units: tuple[str, ...]
    days: tuple[int, ...]
    known_missing: Mapping[tuple[str, int], str]

    @property
    def expected_samples(self) -> int:
        return len(self.units) * len(self.days)


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable settings that define a feature set and its expected dataset."""

    dataset_id: str
    feature_set_version: str
    model_feature_set_version: str
    value_type: str
    clusters: tuple[int, ...]
    model_clusters: tuple[int, ...]
    effect_threshold_abs_log2fc: float
    expected_membership_counts: Mapping[str, int]
    runs: Mapping[str, RunSpec]
    config_path: Path
    config_sha256: str

    @property
    def expected_samples(self) -> int:
        return sum(spec.expected_samples for spec in self.runs.values())

    @property
    def expected_present_samples(self) -> int:
        missing = sum(len(spec.known_missing) for spec in self.runs.values())
        return self.expected_samples - missing


def _sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def load_config(path: str | Path) -> PipelineConfig:
    """Read and validate a pipeline JSON configuration."""
    config_path = Path(path).resolve()
    payload = config_path.read_bytes()
    raw = json.loads(payload)

    clusters = tuple(int(value) for value in raw["clusters"])
    model_clusters = tuple(int(value) for value in raw["model_clusters"])
    if not clusters or len(set(clusters)) != len(clusters):
        raise ValueError("clusters must be a non-empty unique list")
    if not set(model_clusters).issubset(clusters):
        raise ValueError("model_clusters must be a subset of clusters")
    threshold = float(raw["effect_threshold_abs_log2fc"])
    if threshold != 1.0:
        raise ValueError("This feature contract requires effect_threshold_abs_log2fc == 1.0")

    runs: dict[str, RunSpec] = {}
    for item in raw["runs"]:
        run_id = str(item["run_id"])
        if run_id in runs:
            raise ValueError(f"Duplicate run_id in configuration: {run_id}")
        units = tuple(str(unit).upper() for unit in item["units"])
        days = tuple(int(day) for day in item["days"])
        if not units or not days or len(set(units)) != len(units) or len(set(days)) != len(days):
            raise ValueError(f"Run {run_id} must have unique, non-empty units and days")
        known_missing: dict[tuple[str, int], str] = {}
        for missing in item.get("known_missing", []):
            key = (str(missing["unit_id"]).upper(), int(missing["nominal_day"]))
            if key not in {(unit, day) for unit in units for day in days}:
                raise ValueError(f"Known missing sample is outside run grid: {run_id} {key}")
            if key in known_missing:
                raise ValueError(f"Duplicate known missing sample: {run_id} {key}")
            known_missing[key] = str(missing["reason"])
        expected_schema = str(item["expected_schema"])
        if expected_schema not in {"dge_with_statistics", "dge_core_only"}:
            raise ValueError(f"Unsupported expected_schema for {run_id}: {expected_schema}")
        runs[run_id] = RunSpec(run_id, expected_schema, units, days, known_missing)

    counts = {str(key): int(value) for key, value in raw["expected_membership_counts"].items()}
    expected_labels = {f"C{cluster}" for cluster in clusters}
    if set(counts) != expected_labels or any(value <= 0 for value in counts.values()):
        raise ValueError("expected_membership_counts must define every configured cluster")

    return PipelineConfig(
        dataset_id=str(raw["dataset_id"]),
        feature_set_version=str(raw["feature_set_version"]),
        model_feature_set_version=str(raw["model_feature_set_version"]),
        value_type=str(raw["value_type"]),
        clusters=clusters,
        model_clusters=model_clusters,
        effect_threshold_abs_log2fc=threshold,
        expected_membership_counts=counts,
        runs=runs,
        config_path=config_path,
        config_sha256=_sha256_bytes(payload),
    )
