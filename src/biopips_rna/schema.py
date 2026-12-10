"""Canonical input and output schema constants."""

from __future__ import annotations

import re

RNA_FILE_RE = re.compile(
    r".+-(?P<unit>U\d+)_D0_vs_(?P=unit)_D(?P<day>\d+)-dge\.csv$",
    flags=re.IGNORECASE,
)
REQUIRED_DGE_COLUMNS = ("EnsemblID", "gene_name", "logFC", "logCPM", "gene_biotype")
OPTIONAL_DGE_COLUMNS = ("PValue", "FDR")
SAMPLE_KEYS = ("run_id", "unit_id", "nominal_day")

OFFLINE_COLUMNS = {
    "Timestamp": "sample_timestamp",
    "Age": "culture_day",
    "Glutamine": "offline__glutamine_mmol_l",
    "Glutamate": "offline__glutamate_mmol_l",
    "Glucose": "offline__glucose_g_l",
    "Lactate": "offline__lactate_g_l",
    "Ammonium": "offline__ammonium_mmol_l",
    "Sodium": "offline__sodium_mmol_l",
    "Potassium": "offline__potassium_mmol_l",
    "Calcium": "offline__calcium_mmol_l",
    "Offline pH": "offline__ph",
    "Offline PO2": "offline__po2_mmhg",
    "PCO2": "offline__pco2_mmhg",
    "Osmolality": "offline__osmolality_mosm_kg",
    "VCD FLEX2": "offline__vcd_flex2_1e6_cells_ml",
    "Viability FLEX2": "offline__viability_flex2_pct",
    "Diameter FLEX2": "offline__diameter_flex2_um",
    "Titer": "offline__titer_mg_l",
}
