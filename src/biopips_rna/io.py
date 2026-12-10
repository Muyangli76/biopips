"""Input parsing and file hashing."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .schema import OPTIONAL_DGE_COLUMNS, REQUIRED_DGE_COLUMNS


def sha256_file(path: str | Path, block_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def schema_name(columns: list[str]) -> str:
    column_set = set(columns)
    if not set(REQUIRED_DGE_COLUMNS).issubset(column_set):
        return "unsupported"
    if set(OPTIONAL_DGE_COLUMNS).issubset(column_set):
        return "dge_with_statistics"
    return "dge_core_only"


def read_dge(path: str | Path) -> pd.DataFrame:
    """Read either supported vendor layout into one canonical gene table."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_DGE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    if frame["EnsemblID"].isna().any() or frame["EnsemblID"].duplicated().any():
        raise ValueError(f"{path}: EnsemblID must be present and unique")

    result = pd.DataFrame(
        {
            "gene_id": frame["EnsemblID"].astype(str),
            "gene_name": frame["gene_name"],
            "gene_biotype": frame["gene_biotype"],
            "log2fc_vs_unit_d0": pd.to_numeric(frame["logFC"], errors="coerce"),
            "logcpm": pd.to_numeric(frame["logCPM"], errors="coerce"),
        }
    )
    for source, target in (("PValue", "p_value"), ("FDR", "fdr")):
        result[target] = (
            pd.to_numeric(frame[source], errors="coerce") if source in frame else np.nan
        )
    result["is_ercc"] = result["gene_id"].str.upper().str.startswith("ERCC-")
    return result


def load_cluster_membership(path: str | Path, config: PipelineConfig) -> pd.DataFrame:
    """Load the frozen membership and exclude ERCC controls."""
    path = Path(path)
    frame = pd.read_csv(path)
    required = {"EnsemblID", "gene_name", "cluster"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing membership columns {missing}")
    if frame["EnsemblID"].isna().any() or frame["EnsemblID"].duplicated().any():
        raise ValueError(f"{path}: EnsemblID must be present and unique")

    result = pd.DataFrame(
        {
            "gene_id": frame["EnsemblID"].astype(str),
            "gene_name": frame["gene_name"],
            "cluster": pd.to_numeric(frame["cluster"], errors="raise").astype(int),
        }
    )
    result["is_ercc"] = result["gene_id"].str.upper().str.startswith("ERCC-")
    result = result.loc[~result["is_ercc"]].copy()
    if set(result["cluster"].unique()) != set(config.clusters):
        raise ValueError("Frozen membership clusters do not match the configuration")
    result["cluster_label"] = "C" + result["cluster"].astype(str)
    counts = result.groupby("cluster_label").size().to_dict()
    if counts != dict(config.expected_membership_counts):
        raise ValueError("Frozen membership counts do not match the configuration")
    result["feature_set_version"] = config.feature_set_version
    return result.reset_index(drop=True)
