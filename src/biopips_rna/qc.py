"""Descriptive cross-run QC tables and figures."""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PipelineConfig

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
LINESTYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D", "v", "P")


def build_qc_tables(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    median_columns = [
        column for column in features if re.fullmatch(r"rna_C\d+_median_log2fc", column)
    ]
    median_long = features.melt(
        id_vars=["run_id", "unit_id", "sample_id", "nominal_day"],
        value_vars=median_columns,
        var_name="feature",
        value_name="median_log2fc",
    )
    median_long["cluster"] = median_long["feature"].str.extract(r"rna_(C\d+)_")[0]
    median_long["cluster_number"] = median_long["cluster"].str[1:].astype(int)
    trajectory = (
        median_long.groupby(["run_id", "nominal_day", "cluster", "cluster_number"], as_index=False)
        .agg(
            run_median_log2fc=("median_log2fc", "median"),
            unit_min_log2fc=("median_log2fc", "min"),
            unit_max_log2fc=("median_log2fc", "max"),
            units_observed=("unit_id", "nunique"),
        )
        .sort_values(["cluster_number", "run_id", "nominal_day"])
    )
    trajectory["unit_range_log2fc"] = trajectory["unit_max_log2fc"] - trajectory["unit_min_log2fc"]

    iqr_columns = [column for column in features if re.fullmatch(r"rna_C\d+_iqr_log2fc", column)]
    iqr_long = features.melt(
        id_vars=["run_id", "unit_id", "sample_id", "nominal_day"],
        value_vars=iqr_columns,
        var_name="feature",
        value_name="iqr_log2fc",
    )
    iqr_long["cluster"] = iqr_long["feature"].str.extract(r"rna_(C\d+)_")[0]
    iqr_long["cluster_number"] = iqr_long["cluster"].str[1:].astype(int)
    iqr_trajectory = (
        iqr_long.groupby(["run_id", "nominal_day", "cluster", "cluster_number"], as_index=False)
        .agg(
            run_median_iqr_log2fc=("iqr_log2fc", "median"),
            unit_min_iqr_log2fc=("iqr_log2fc", "min"),
            unit_max_iqr_log2fc=("iqr_log2fc", "max"),
            units_observed=("unit_id", "nunique"),
        )
        .sort_values(["cluster_number", "run_id", "nominal_day"])
    )
    replicate_spread = (
        trajectory.groupby(["run_id", "cluster", "cluster_number"], as_index=False)
        .agg(
            median_unit_range_log2fc=("unit_range_log2fc", "median"),
            max_unit_range_log2fc=("unit_range_log2fc", "max"),
            days=("nominal_day", "nunique"),
            min_units_observed=("units_observed", "min"),
        )
        .sort_values(["cluster_number", "run_id"])
    )
    run_range = (
        trajectory.groupby(["nominal_day", "cluster", "cluster_number"], as_index=False)
        .agg(
            across_run_min_log2fc=("run_median_log2fc", "min"),
            across_run_max_log2fc=("run_median_log2fc", "max"),
            runs_observed=("run_id", "nunique"),
        )
        .sort_values(["cluster_number", "nominal_day"])
    )
    run_range["across_run_range_log2fc"] = (
        run_range["across_run_max_log2fc"] - run_range["across_run_min_log2fc"]
    )
    feature_columns = [column for column in features if column.startswith("rna_C")]
    variability = pd.DataFrame(
        [
            {
                "feature": column,
                "unique_values": int(features[column].nunique(dropna=True)),
                "standard_deviation": float(features[column].std()),
                "zero_fraction": float(features[column].eq(0).mean()),
                "minimum": float(features[column].min()),
                "maximum": float(features[column].max()),
                "role": (
                    "qc"
                    if column.endswith(("_n_observed", "_coverage_fraction"))
                    else "candidate_model_feature"
                ),
            }
            for column in feature_columns
        ]
    )
    return {
        "trajectory": trajectory,
        "iqr_trajectory": iqr_trajectory,
        "replicate_spread": replicate_spread,
        "run_range": run_range,
        "feature_variability": variability,
    }


def _series_style(run_id: str, run_ids: list[str]) -> dict:
    index = run_ids.index(run_id)
    return {
        "color": COLORS[index % len(COLORS)],
        "linestyle": LINESTYLES[index % len(LINESTYLES)],
        "marker": MARKERS[index % len(MARKERS)],
    }


def _panel_figure(
    table: pd.DataFrame,
    clusters: list[str],
    run_ids: list[str],
    value_column: str,
    ylabel: str,
) -> plt.Figure:
    rows = int(np.ceil(len(clusters) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 5.2 * rows), sharex=True, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for cluster, ax in zip(clusters, axes):
        subset = table.loc[table["cluster"].eq(cluster)]
        for run_id in run_ids:
            run = subset.loc[subset["run_id"].eq(run_id)]
            ax.plot(
                run["nominal_day"],
                run[value_column],
                label=run_id,
                **_series_style(run_id, run_ids),
            )
        if value_column == "run_median_log2fc":
            ax.axhline(0, color="black", linewidth=1.0)
        else:
            ax.set_ylim(bottom=0)
        ax.text(0.03, 0.91, cluster, transform=ax.transAxes, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, 15))
    for ax in axes[-2:]:
        ax.set_xlabel("Nominal culture day")
    for ax in axes[len(clusters) :]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(4, len(run_ids)))
    return fig


def _save_and_close(fig: plt.Figure, output: Path, stem: str, formats: tuple[str, ...]) -> None:
    for extension in formats:
        kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(output / f"{stem}.{extension}", bbox_inches="tight", **kwargs)
    fig.clear()
    plt.close(fig)
    gc.collect()


def _replicate_figure(
    spread: pd.DataFrame,
    clusters: list[str],
    run_ids: list[str],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    spread = spread.loc[spread["cluster"].isin(clusters)]
    for run_id in run_ids:
        run = spread.loc[spread["run_id"].eq(run_id)].sort_values("cluster_number")
        ax.plot(
            run["cluster"],
            run["median_unit_range_log2fc"],
            label=run_id,
            **_series_style(run_id, run_ids),
        )
    ax.set_xlabel("Frozen RNA cluster")
    ax.set_ylabel("Median daily range across reactor units (log2FC)")
    ax.legend(ncol=2)
    return fig


def write_qc(
    output_root: str | Path,
    config: PipelineConfig,
    *,
    export: bool = False,
    formats: tuple[str, ...] = ("png", "eps"),
    style_path: str | Path | None = None,
) -> Path:
    output_root = Path(output_root).resolve()
    features = pd.read_csv(output_root / "combined" / "rna_features.csv")
    destination = output_root / "qc"
    destination.mkdir(parents=True, exist_ok=True)
    tables = build_qc_tables(features)
    filenames = {
        "trajectory": "cluster_trajectory_summary.csv",
        "iqr_trajectory": "cluster_iqr_trajectory_summary.csv",
        "replicate_spread": "cluster_replicate_spread.csv",
        "run_range": "cluster_across_run_range.csv",
        "feature_variability": "feature_variability.csv",
    }
    for name, filename in filenames.items():
        tables[name].to_csv(destination / filename, index=False)

    variability = tables["feature_variability"]
    roles = {
        "candidate_model_features": variability.loc[
            variability["role"].eq("candidate_model_feature"), "feature"
        ].tolist(),
        "qc_only_columns": variability.loc[variability["role"].eq("qc"), "feature"].tolist(),
        "note": "The reviewed model table selects C1-C4; candidacy here describes parent-table structure.",
    }
    (destination / "recommended_feature_roles.json").write_text(
        json.dumps(roles, indent=2), encoding="utf-8"
    )

    clusters = [f"C{cluster}" for cluster in config.model_clusters]
    run_ids = list(config.runs)
    if style_path is not None:
        plt.style.use(Path(style_path))
    if export:
        median_fig = _panel_figure(
            tables["trajectory"], clusters, run_ids, "run_median_log2fc", "Median cluster log2FC"
        )
        _save_and_close(median_fig, destination, "cluster_trajectories_across_runs", formats)
        iqr_fig = _panel_figure(
            tables["iqr_trajectory"],
            clusters,
            run_ids,
            "run_median_iqr_log2fc",
            "Within-cluster gene IQR (log2FC)",
        )
        _save_and_close(iqr_fig, destination, "cluster_gene_iqr_across_runs", formats)
        spread_fig = _replicate_figure(tables["replicate_spread"], clusters, run_ids)
        _save_and_close(spread_fig, destination, "within_run_reactor_spread", formats)

    summary = {
        "status": "completed",
        "feature_rows": len(features),
        "runs": run_ids,
        "clusters": clusters,
        "figures_exported": export,
        "formats": list(formats) if export else [],
        "interpretation": "Descriptive frozen-cluster QC; not pathway activity or model validation",
    }
    (destination / "qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = [
        "# Four-run RNA cluster QC",
        "",
        "This directory contains descriptive QC for the frozen parent clusters.",
        "The figures show only the reviewed model-facing clusters C1-C4.",
        "",
        "- RNA values are log2 fold changes versus each reactor unit's own D0.",
        "- Trajectories aggregate reactor units within each biological run.",
        "- Gene IQR and reactor-to-reactor spread are distinct quantities.",
        "- These diagnostics do not establish pathway activity or causality.",
        "",
    ]
    (destination / "README.md").write_text("\n".join(report), encoding="utf-8")
    return destination
