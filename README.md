# BioPIPS

BioPIPS is an internal monorepo for reproducible bioprocess data pipelines and
modeling code. Each pipeline is self-contained under `pipelines/`, with its own
dependencies, configuration, tests, documentation, and reproducibility record.

## Pipelines

| Pipeline | Purpose | Status |
|---|---|---|
| [`rna_features`](pipelines/rna_features/) | Convert four-run CHO RNA DGE data into validated cluster features and aligned multi-omic tables | Validated |

## Repository layout

```text
biopips/
├── pipelines/
│   └── rna_features/
│       ├── configs/
│       ├── docs/
│       ├── reference/
│       ├── src/
│       └── tests/
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

New project code should be added as another self-contained folder under
`pipelines/`. Shared code should only be introduced after two or more pipelines
need the same stable interface.

## RNA pipeline quick start

```powershell
cd pipelines/rna_features
python -m pip install -e .
biopips-rna --help
```

Raw experimental data, private cleaned inputs, generated outputs, build
artifacts, and local environments are excluded from Git.
