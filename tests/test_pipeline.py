from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from biopips_rna.config import load_config
from biopips_rna.io import load_cluster_membership, read_dge
from biopips_rna.model_table import build_model_table
from biopips_rna.pipeline import (
    align_offline_context,
    build_rna_features,
    discover_sample_manifest,
    load_offline_context,
    write_cleaned_outputs,
)
from biopips_rna.schema import OFFLINE_COLUMNS
from biopips_rna.validation import validate_build


class PipelineTests(unittest.TestCase):
    def _fixture(self, root: Path) -> dict[str, Path]:
        source = root / "source"
        run_dir = source / "TEST_RUN" / "rna" / "U02"
        run_dir.mkdir(parents=True)
        genes = [f"g{cluster}" for cluster in range(1, 7)]
        pd.DataFrame(
            {
                "EnsemblID": genes,
                "gene_name": [gene.upper() for gene in genes],
                "logFC": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
                "logCPM": [4.0] * 6,
                "gene_biotype": ["protein_coding"] * 6,
            }
        ).to_csv(run_dir / "fixture-U02_D0_vs_U02_D1-dge.csv", index=False)

        membership_path = root / "membership.csv"
        pd.DataFrame(
            {
                "EnsemblID": genes + ["ERCC-00001"],
                "gene_name": [gene.upper() for gene in genes] + ["ERCC-00001"],
                "cluster": [1, 2, 3, 4, 5, 6, 1],
            }
        ).to_csv(membership_path, index=False)

        process = root / "process" / "TEST_RUN"
        process.mkdir(parents=True)
        offline_row = {"Run": "TEST_RUN", "Unit": "U02", "Day": 1, "Sample": "First daily"}
        for source_column in OFFLINE_COLUMNS:
            offline_row[source_column] = (
                "2026-01-02 08:00:00" if source_column == "Timestamp" else 1.0
            )
        pd.DataFrame([offline_row]).to_csv(process / "offline.csv", index=False)

        config_path = root / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "dataset_id": "fixture",
                    "feature_set_version": "fixture_parent_v1",
                    "model_feature_set_version": "fixture_model_v1",
                    "value_type": "log2_fold_change_vs_unit_D0",
                    "clusters": [1, 2, 3, 4, 5, 6],
                    "model_clusters": [1, 2, 3, 4],
                    "effect_threshold_abs_log2fc": 1.0,
                    "expected_membership_counts": {f"C{cluster}": 1 for cluster in range(1, 7)},
                    "runs": [
                        {
                            "run_id": "TEST_RUN",
                            "expected_schema": "dge_core_only",
                            "units": ["U02"],
                            "days": [1],
                            "known_missing": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return {
            "source": source,
            "process": root / "process",
            "membership": membership_path,
            "config": config_path,
            "output": root / "output",
        }

    def test_reduced_schema_preserves_missing_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._fixture(Path(tmp))
            dge_path = next(paths["source"].rglob("*-dge.csv"))
            frame = read_dge(dge_path)
            self.assertTrue(frame["p_value"].isna().all())
            self.assertTrue(frame["fdr"].isna().all())

    def test_end_to_end_build_validate_and_model_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._fixture(Path(tmp))
            config = load_config(paths["config"])
            manifest = discover_sample_manifest(paths["source"], config, include_hashes=True)
            membership = load_cluster_membership(paths["membership"], config)
            features, qc = build_rna_features(manifest, paths["source"], membership, config)
            offline = load_offline_context(paths["process"], config)
            aligned = align_offline_context(features, offline)
            write_cleaned_outputs(
                paths["output"],
                manifest,
                features,
                qc,
                membership,
                aligned,
                config,
                source_root=paths["source"],
                membership_path=paths["membership"],
                process_cleaned_root=paths["process"],
            )
            result = validate_build(paths["output"], config, source_root=paths["source"])
            self.assertEqual(result["status"], "passed")
            destination = build_model_table(paths["output"], config)
            model = pd.read_csv(destination / "rna_features.csv")
            self.assertEqual(len(model), 1)
            self.assertEqual(len([column for column in model if column.startswith("rna_C")]), 12)
            self.assertFalse(any(column.startswith(("rna_C5", "rna_C6")) for column in model))

    def test_cluster_summary_excludes_ercc(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._fixture(Path(tmp))
            config = load_config(paths["config"])
            membership = load_cluster_membership(paths["membership"], config)
            self.assertEqual(len(membership), 6)
            self.assertFalse(membership["gene_id"].str.startswith("ERCC-").any())
            manifest = discover_sample_manifest(paths["source"], config)
            features, _ = build_rna_features(manifest, paths["source"], membership, config)
            self.assertTrue(np.isfinite(features.filter(like="rna_C").to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
