"""
ChemOCR Command-Line Interface
===============================

Offline batch recognition without starting the web server::

    python -m backend.cli predict aspirin.png caffeine.png -o results.sdf
    python -m backend.cli predict structures/ -f csv --clean
    python -m backend.cli predict *.png          # prints SMILES to stdout

Importing this module triggers ``backend.main.init_model()`` as a side effect
(the model singleton is loaded at module import time in ``backend.main``).
All heavy imports (torch, molscribe, rdkit, cv2) are deferred inside
``backend.main`` so the import is safe in any environment with the venv active.
"""

from __future__ import annotations

import argparse
import io
import pathlib
import sys
import traceback


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="ChemOCR — Optical Chemical Structure Recognition (CLI)",
    )
    sub = p.add_subparsers(dest="command")

    # predict ---------------------------------------------------------------
    pred = sub.add_parser(
        "predict",
        help="Recognise molecular structures in one or more images.",
    )
    pred.add_argument(
        "images",
        nargs="+",
        type=pathlib.Path,
        help="One or more image files (PNG / JPEG) or a directory.",
    )
    pred.add_argument(
        "-o", "--output",
        type=pathlib.Path,
        default=None,
        help=(
            "Output file path. The format is inferred from the extension "
            "(.sdf, .csv, .json, .mol, .inchi, .smi). When omitted, SMILES "
            "are printed to stdout."
        ),
    )
    pred.add_argument(
        "-f", "--format",
        default=None,
        choices=["smiles", "json", "sdf", "csv", "mol", "inchi"],
        help=(
            "Force a specific output format (overrides extension-based "
            "inference from --output). Default: smiles."
        ),
    )
    pred.add_argument(
        "--clean",
        action="store_true",
        help="Apply Gaussian + Otsu preprocessing (for scanned / noisy images).",
    )
    pred.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Override the compute device (default: auto-detect).",
    )

    return p


def _collect_images(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    """Flatten directories into individual image file paths."""
    images: list[pathlib.Path] = []
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    for p in paths:
        if p.is_dir():
            images.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in extensions))
        elif p.is_file():
            images.append(p)
        else:
            print(f"[ChemOCR] Warning: skipping '{p}' (not a file or directory)", file=sys.stderr)
    return images


def _infer_format(output: pathlib.Path | None, explicit: str | None) -> str:
    """Determine the output format from --format flag or output file extension."""
    if explicit:
        return explicit
    if output is not None:
        ext = output.suffix.lower().lstrip(".")
        mapping = {
            "sdf": "sdf", "csv": "csv", "json": "json",
            "mol": "mol", "inchi": "inchi", "smi": "smiles", "smiles": "smiles",
        }
        return mapping.get(ext, "smiles")
    return "smiles"


def _run_predict(args: argparse.Namespace) -> int:
    """Execute the predict sub-command. Returns an exit code."""
    # Late import — triggers model load (heavy).
    from PIL import Image  # type: ignore[import-untyped]
    from backend.main import MODEL, _preprocess_image, init_model  # noqa: F401
    from backend.converters import (
        convert_molecule,
        records_to_csv,
        records_to_json,
        records_to_sdf,
        render_single,
    )

    if MODEL is None:
        print("[ChemOCR] Error: model failed to load. Check GPU / CUDA setup.", file=sys.stderr)
        return 1

    images = _collect_images(args.images)
    if not images:
        print("[ChemOCR] Error: no image files found.", file=sys.stderr)
        return 1

    fmt = _infer_format(args.output, args.format)
    records = []

    for img_path in images:
        try:
            pil_img = Image.open(img_path)
            cv_img = _preprocess_image(pil_img, args.clean)
            result = MODEL.predict_image(
                cv_img,
                return_confidence=True,
                return_atoms_bonds=True,
            )
            if not isinstance(result, dict):
                result = {"smiles": str(result)}
            smiles = (result.get("smiles") or "").strip()
            if not smiles:
                print(f"[ChemOCR] Warning: empty prediction for {img_path.name}", file=sys.stderr)
                continue
            record = convert_molecule(
                smiles,
                molfile=result.get("molfile"),
                atoms=result.get("atoms"),
                bonds=result.get("bonds"),
                confidence=result.get("confidence"),
                name=img_path.stem,
                source=str(img_path),
            )
            records.append(record)
        except Exception:
            print(f"[ChemOCR] Error processing {img_path.name}:\n{traceback.format_exc()}", file=sys.stderr)

    if not records:
        print("[ChemOCR] No molecules recognised.", file=sys.stderr)
        return 1

    # --- Single-image, no --output: print SMILES to stdout -------------------
    if args.output is None and len(records) == 1 and fmt == "smiles":
        print(records[0].smiles)
        return 0

    # --- Multi-image, no --output: print one SMILES per line -----------------
    if args.output is None and fmt == "smiles":
        for r in records:
            print(r.name, r.smiles, sep="\t")
        return 0

    # --- No --output but a non-smiles format: print that format to stdout -----
    if args.output is None:
        if fmt == "json":
            print(records_to_json(records))
        elif fmt == "csv":
            print(records_to_csv(records), end="")
        elif fmt == "sdf":
            print(records_to_sdf(records), end="")
        elif fmt == "mol":
            print(render_single(records[0], "mol"))
        elif fmt == "inchi":
            for r in records:
                print(r.name, r.inchi, sep="\t")
        return 0

    # --- --output given: write to file --------------------------------------
    text = ""
    if fmt == "sdf":
        text = records_to_sdf(records)
    elif fmt == "csv":
        text = records_to_csv(records)
    elif fmt == "json":
        text = records_to_json(records)
    elif fmt == "mol":
        text = render_single(records[0], "mol")
    elif fmt == "inchi":
        text = "\n".join(r.inchi for r in records if r.inchi) + "\n"
    else:
        text = "\n".join(r.smiles for r in records) + "\n"

    args.output.write_text(text, encoding="utf-8")
    n = len(records)
    print(f"[ChemOCR] Wrote {n} record(s) -> {args.output} (format: {fmt})", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return _run_predict(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
