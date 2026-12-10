"""Frozen-cluster feature calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PipelineConfig


def compute_cluster_features(
    dge: pd.DataFrame,
    membership: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    """Summarize one unit/day DGE table using the configured frozen clusters."""
    joined = membership[["gene_id", "cluster"]].merge(
        dge[["gene_id", "log2fc_vs_unit_d0"]],
        on="gene_id",
        how="left",
        validate="1:1",
    )
    features: dict[str, float | int | str] = {"feature_set_version": config.feature_set_version}
    qc_rows: list[dict[str, float | int | str]] = []
    for cluster in config.clusters:
        values = joined.loc[joined["cluster"].eq(cluster), "log2fc_vs_unit_d0"]
        observed = values.dropna()
        total = len(values)
        prefix = f"rna_C{cluster}"
        q25 = observed.quantile(0.25) if len(observed) else np.nan
        q75 = observed.quantile(0.75) if len(observed) else np.nan
        features[f"{prefix}_median_log2fc"] = observed.median() if len(observed) else np.nan
        features[f"{prefix}_iqr_log2fc"] = q75 - q25 if len(observed) else np.nan
        features[f"{prefix}_fraction_abs_ge_1"] = (
            float(observed.abs().ge(config.effect_threshold_abs_log2fc).mean())
            if len(observed)
            else np.nan
        )
        features[f"{prefix}_n_observed"] = len(observed)
        features[f"{prefix}_coverage_fraction"] = len(observed) / total if total else np.nan
        qc_rows.append(
            {
                "cluster": f"C{cluster}",
                "membership_genes": total,
                "observed_log2fc": len(observed),
                "coverage_fraction": len(observed) / total if total else np.nan,
            }
        )
    return features, pd.DataFrame(qc_rows)


def model_feature_columns(config: PipelineConfig) -> list[str]:
    return [
        f"rna_C{cluster}_{metric}"
        for cluster in config.model_clusters
        for metric in ("median_log2fc", "iqr_log2fc", "fraction_abs_ge_1")
    ]
