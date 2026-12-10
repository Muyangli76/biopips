"""Command-line interface for the BioPIPS RNA feature pipeline."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from importlib.resources import as_file, files
from pathlib import Path

from .config import load_config
from .io import load_cluster_membership
from .model_table import build_model_table
from .pipeline import (
    align_offline_context,
    build_rna_features,
    discover_sample_manifest,
    load_offline_context,
    write_cleaned_outputs,
)
from .qc import write_qc
from .validation import validate_build, write_validation


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="Versioned pipeline JSON config")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="biopips-rna", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inventory = commands.add_parser(
        "inventory", help="Check expected RNA files without writing outputs"
    )
    _add_config(inventory)
    inventory.add_argument("--source-root", type=Path, required=True)

    build = commands.add_parser("build", help="Build parent C1-C6 RNA and aligned tables")
    _add_config(build)
    build.add_argument("--source-root", type=Path, required=True)
    build.add_argument("--process-cleaned-root", type=Path)
    build.add_argument("--membership", type=Path)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--write-rna-long", action="store_true")

    validate = commands.add_parser("validate", help="Validate a completed parent build")
    _add_config(validate)
    validate.add_argument("--output-root", type=Path, required=True)
    validate.add_argument("--source-root", type=Path, help="Also verify every source hash")

    model = commands.add_parser("model-table", help="Create the reviewed C1-C4 model table")
    _add_config(model)
    model.add_argument("--output-root", type=Path, required=True)

    qc = commands.add_parser("qc", help="Create descriptive cross-run QC")
    _add_config(qc)
    qc.add_argument("--output-root", type=Path, required=True)
    qc.add_argument("--export", action="store_true")
    qc.add_argument("--formats", nargs="+", choices=("png", "eps"), default=("png", "eps"))
    return parser


def _inventory(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    manifest = discover_sample_manifest(args.source_root, config, include_hashes=False)
    summary = manifest.groupby("run_id", sort=False).agg(
        expected=("sample_id", "size"),
        present=("present", "sum"),
        known_missing=("known_missing", "sum"),
    )
    print(summary.to_string())
    return 0


def _build(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source_root = args.source_root.resolve()
    process_root = (
        args.process_cleaned_root.resolve()
        if args.process_cleaned_root is not None
        else source_root / "Analysis" / "cleaned"
    )
    manifest = discover_sample_manifest(source_root, config, include_hashes=True)
    if args.membership is None:
        resource = files("biopips_rna.resources").joinpath("bp2_frozen_cluster_membership.csv")
        context = as_file(resource)
    else:
        context = nullcontext(args.membership.resolve())
    with context as membership_path:
        membership = load_cluster_membership(membership_path, config)
        features, qc = build_rna_features(manifest, source_root, membership, config)
        offline = load_offline_context(process_root, config)
        aligned = align_offline_context(features, offline)
        write_cleaned_outputs(
            args.output_root,
            manifest,
            features,
            qc,
            membership,
            aligned,
            config,
            source_root=source_root,
            membership_path=membership_path,
            process_cleaned_root=process_root,
            write_rna_long=args.write_rna_long,
        )
    print(f"Wrote {len(aligned)} aligned RNA rows to {args.output_root.resolve()}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = validate_build(args.output_root, config, source_root=args.source_root)
    destination = write_validation(result, args.output_root)
    print(
        f"PASS: {result['checks_passed']} checks; {result['source_hashes_verified']} source hashes"
    )
    print(f"Wrote {destination}")
    return 0


def _model_table(args: argparse.Namespace) -> int:
    destination = build_model_table(args.output_root, load_config(args.config))
    print(f"Wrote model-ready data to {destination}")
    return 0


def _qc(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    style_resource = files("biopips_rna.resources").joinpath("journal_style.mplstyle")
    with as_file(style_resource) as style_path:
        destination = write_qc(
            args.output_root,
            config,
            export=args.export,
            formats=tuple(args.formats),
            style_path=style_path,
        )
    print(f"Wrote RNA QC to {destination}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "inventory": _inventory,
        "build": _build,
        "validate": _validate,
        "model-table": _model_table,
        "qc": _qc,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
