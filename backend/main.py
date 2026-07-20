"""
ChemOCR Backend API
===================
FastAPI microservice exposing chemical structure recognition endpoints.

Endpoints
---------
GET  /                          Serves the single-page web application.
GET  /api/health                Returns model status, device, and GPU information.
POST /api/predict               Accepts a molecular structure image and returns
                                SMILES + InChI + MOL + properties + SELFIES + ...
POST /api/predict/batch         Predicts multiple images, returning JSON or a
                                combined SDF / CSV / JSON download.
GET  /api/export                Stateless single-molecule download in any
                                supported chemical format.
GET  /api/render/{filename}     Renders a SMILES string to SVG (vector) or PNG (raster).

Architecture Notes
------------------
- All GPU/ML packages (torch, molscribe, rdkit, cv2, numpy) are deferred to
  function-level imports. This allows the module to be imported safely in
  environments where the virtual environment has not yet been activated.
- The model is loaded once at application startup via init_model().
- CUDA is used automatically when an NVIDIA GPU is detected; CPU is the fallback.
- All chemical-format conversion is delegated to ``backend.converters`` — a pure
  module with no FastAPI or MolScribe imports, so it is unit-testable in isolation.
"""

from __future__ import annotations

# Standard-library imports
import gc
import io
import json
import os
import pathlib
import traceback
from typing import Any, Dict, List, Optional

# Web framework (available after setup)
from fastapi import FastAPI, File, Query, UploadFile, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

# Pure conversion layer (no heavy imports — safe to load at module import time)
from backend import converters as _conv
from backend.converters import (
    ChemicalRecord,
    FORMAT_EXT,
    FORMAT_MIME,
    SUPPORTED_FORMATS,
    convert_molecule,
    records_to_csv,
    records_to_json,
    records_to_sdf,
    render_single,
)


# ---------------------------------------------------------------------------
# Application Initialisation
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ChemOCR API",
    description=(
        "Optical Chemical Structure Recognition service — converts molecular "
        "structure images to validated SMILES strings using MolScribe and RDKit."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolved path to the static web application assets
STATIC_DIR = pathlib.Path(__file__).parent.parent / "static"


# ---------------------------------------------------------------------------
# Global Model State
# ---------------------------------------------------------------------------
DEVICE: str = "cpu"
GPU_NAME: str = "CPU"
MODEL: Any = None
MODEL_TYPE: str = "not_loaded"
LOAD_ERROR: str = ""


# ---------------------------------------------------------------------------
# Device Detection
# ---------------------------------------------------------------------------
def _detect_device() -> tuple[str, str]:
    """
    Detects the available compute device.

    Returns
    -------
    tuple[str, str]
        A (device_string, gpu_name) pair — e.g. ("cuda", "NVIDIA RTX 4060")
        or ("cpu", "CPU") when no compatible GPU is found.
    """
    try:
        import torch  # type: ignore[import-untyped]  # noqa: PLC0415
        if torch.cuda.is_available():
            return "cuda", torch.cuda.get_device_name(0)
    except Exception as exc:
        print(f"[ChemOCR] GPU initialisation skipped: {exc}")
    return "cpu", "CPU"


DEVICE, GPU_NAME = _detect_device()
print(f"[ChemOCR] Compute device: {GPU_NAME}  |  mode={DEVICE}")


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def _resolve_checkpoint() -> str:
    """
    Returns the local file path to the MolScribe model checkpoint.
    If the checkpoint is not present, downloads it from Hugging Face (~380 MB).
    The download occurs only once; subsequent calls use the cached file.
    """
    local_path = "models/swin_base_char_aux_1m.pth"
    if os.path.exists(local_path):
        return local_path

    from huggingface_hub import hf_hub_download  # type: ignore[import-untyped]  # noqa: PLC0415
    print("[ChemOCR] Model checkpoint not found — downloading from Hugging Face (~380 MB, one-time)...")
    downloaded = hf_hub_download(
        repo_id="yujieq/MolScribe",
        filename="swin_base_char_aux_1m.pth",
        cache_dir="models",
    )
    print(f"[ChemOCR] Checkpoint saved at: {downloaded}")
    return downloaded


def init_model() -> bool:
    """
    Loads the MolScribe model into memory and sets module-level state variables.

    Returns
    -------
    bool
        True if the model loaded successfully, False otherwise.
    """
    global MODEL, MODEL_TYPE, LOAD_ERROR

    try:
        from molscribe import MolScribe  # type: ignore[import-untyped]  # noqa: PLC0415

        checkpoint = _resolve_checkpoint()
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint}")

        MODEL = MolScribe(checkpoint, device=DEVICE)
        MODEL_TYPE = "molscribe-swin-base"
        print(f"[ChemOCR] Model loaded successfully on [{DEVICE}]")
        return True

    except Exception:
        LOAD_ERROR = traceback.format_exc()
        MODEL = None
        MODEL_TYPE = "load_failed"
        print(f"[ChemOCR] Model failed to load:\n{LOAD_ERROR}")
        return False


# Load model at application startup
init_model()


# ---------------------------------------------------------------------------
# Image Processing Helpers
# ---------------------------------------------------------------------------
def _preprocess_image(pil_img: Image.Image, clean: bool) -> Any:
    """
    Converts a PIL image to a NumPy uint8 array suitable for MolScribe inference.

    When `clean=True`, applies Gaussian blur followed by Otsu thresholding to
    suppress background noise in scanned or low-quality images.

    Parameters
    ----------
    pil_img : PIL.Image.Image
        Input image loaded from the uploaded file.
    clean : bool
        Whether to apply binarisation preprocessing.

    Returns
    -------
    numpy.ndarray
        An (H, W, 3) uint8 RGB array.
    """
    import cv2          # type: ignore[import-untyped]  # noqa: PLC0415
    import numpy as np  # type: ignore[import-untyped]  # noqa: PLC0415

    rgb_array = np.array(pil_img.convert("RGB"))

    if clean:
        grayscale   = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        blurred     = cv2.GaussianBlur(grayscale, (3, 3), 0)
        _, threshold = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Ensure the background is white (invert if the image is predominantly dark)
        if threshold.mean() < 127:
            threshold = cv2.bitwise_not(threshold)

        rgb_array[threshold == 255] = [255, 255, 255]

    return rgb_array


def _predict_to_record(
    cv_img: Any,
    *,
    source: str = "",
) -> ChemicalRecord:
    """
    Runs MolScribe on a preprocessed image and converts the result into a fully
    populated :class:`ChemicalRecord`.

    MolScribe is called with ``return_confidence=True, return_atoms_bonds=True``
    so we capture the real confidence, the image-derived V2000 molblock, and the
    atom/bond graph in a single pass. Everything else (InChI, SELFIES, XYZ, ...)
    is derived from the SMILES by :func:`converters.convert_molecule`.
    """
    result = MODEL.predict_image(
        cv_img,
        return_confidence=True,
        return_atoms_bonds=True,
    )
    if not isinstance(result, dict):
        result = {"smiles": str(result)}

    smiles = (result.get("smiles") or "").strip()
    if not smiles:
        raise ValueError(f"Model returned an empty prediction: {result!r}")

    record = convert_molecule(
        smiles,
        molfile=result.get("molfile"),
        atoms=result.get("atoms"),
        bonds=result.get("bonds"),
        confidence=result.get("confidence"),
        name=pathlib.Path(source).stem if source else "",
        source=source,
    )
    return record


def _release_gpu_memory() -> None:
    """Releases the CUDA memory cache after inference to prevent fragmentation."""
    if DEVICE == "cuda":
        try:
            import torch  # type: ignore[import-untyped]  # noqa: PLC0415
            torch.cuda.empty_cache()
        except Exception:
            pass
    gc.collect()


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health", summary="Model and device status")
def health() -> Dict[str, Any]:
    """
    Returns the current compute device, GPU name, model type, and load status.
    Use this endpoint to verify the backend is ready before submitting predictions.
    """
    return {
        "status":     "ready" if MODEL else "model_failed",
        "device":     DEVICE,
        "gpu":        GPU_NAME,
        "model":      MODEL_TYPE,
        "load_error": LOAD_ERROR[:1000] if LOAD_ERROR else "",
    }


@app.post("/api/predict", summary="Recognise a structure and return all chemical formats")
def predict(
    file:  UploadFile = File(..., description="PNG or JPEG image of a chemical structure."),
    clean: bool       = False,
) -> Dict[str, Any]:
    """
    Accepts a molecular structure image and returns the full representation set:

    - **smiles / smiles_canonical / smiles_isomeric** — the SMILES family.
    - **inchi / inchikey** — IUPAC standard identifiers.
    - **formula / molecular_weight / exact_mass** — computed properties.
    - **molfile** — V2000 connection table (MolScribe's image-derived coords).
    - **xyz / selfies** — coordinates and ML-friendly token string.
    - **atoms / bonds** — MolScribe's detected graph (image-space).
    - **confidence** — real model score (not a placeholder).
    - **valid** — whether RDKit could parse the predicted SMILES.

    Set **clean=true** to enable Gaussian + Otsu preprocessing for scanned
    or noisy input images.
    """
    if not MODEL:
        return {
            "error":   "The model is not available.",
            "details": LOAD_ERROR[:2000],
            "device":  DEVICE,
            "gpu":     GPU_NAME,
            "model":   MODEL_TYPE,
        }

    try:
        raw_bytes = file.file.read()
        pil_img   = Image.open(io.BytesIO(raw_bytes))
        cv_img    = _preprocess_image(pil_img, clean)

        record = _predict_to_record(cv_img, source=file.filename or "")
        _release_gpu_memory()

        return {
            **record.to_dict(),
            "device": DEVICE,
            "gpu":    GPU_NAME,
            "model":  MODEL_TYPE,
        }

    except Exception:
        tb = traceback.format_exc()
        print(f"[ChemOCR] Prediction error:\n{tb}")
        return {
            "error":   "Prediction failed.",
            "details": tb[:3000],
            "device":  DEVICE,
            "gpu":     GPU_NAME,
            "model":   MODEL_TYPE,
        }


@app.get("/api/export", summary="Download a molecule in any supported format")
def export_molecule(
    smiles: str = Query(..., description="SMILES of the molecule to export."),
    format: str = Query(
        "mol",
        description=(
            "Output format. One of: " + ", ".join(SUPPORTED_FORMATS) + "."
        ),
    ),
) -> Response:
    """
    Stateless single-molecule download.

    Converts the supplied SMILES to the requested format and returns it as a
    downloadable attachment with the appropriate ``chemical/x-*`` MIME type.
    Use this for one-off exports without invoking the model.
    """
    fmt = (format or "").lower().strip()
    if fmt not in FORMAT_MIME:
        return Response(
            content=(
                f"Unsupported format '{format}'. Supported: "
                + ", ".join(SUPPORTED_FORMATS)
            ).encode(),
            media_type="text/plain",
            status_code=400,
        )

    record = convert_molecule(smiles)
    content = render_single(record, fmt)
    if not content:
        return Response(
            content=(
                f"Could not render '{smiles}' as {fmt} (invalid SMILES or "
                "RDKit unavailable)."
            ).encode(),
            media_type="text/plain",
            status_code=422,
        )

    ext = FORMAT_EXT.get(fmt, "txt")
    filename = (record.inchikey or "molecule").replace(" ", "_") + f".{ext}"
    return Response(
        content=content.encode("utf-8") if isinstance(content, str) else content,
        media_type=FORMAT_MIME[fmt],
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Hard cap on the number of files accepted by /api/predict/batch. Bounds memory
# and inference time for a single request.
_BATCH_FILE_LIMIT = 50


@app.post("/api/predict/batch", summary="Recognise multiple images and return a batch export")
def predict_batch(
    files: List[UploadFile] = File(..., description="One or more structure images."),
    clean: bool = False,
    format: Optional[str] = Query(
        None,
        description=(
            "Optional combined-output format. Omit for a JSON array of records; "
            "set to 'sdf', 'csv', or 'json' for a single downloadable file."
        ),
    ),
) -> Response:
    """
    Runs prediction over multiple uploaded images in upload order.

    - With no ``format``: returns a JSON array, one record per image (same shape
      as ``POST /api/predict``).
    - With ``format=sdf|csv|json``: returns a single combined file download
      aggregating every recognised molecule.
    """
    if not MODEL:
        return Response(
            content=b'{"error": "The model is not available."}',
            media_type="application/json",
            status_code=503,
        )

    fmt = (format or "").lower().strip() or None
    if fmt and fmt not in {"sdf", "csv", "json"}:
        return Response(
            content=(
                f"Unsupported batch format '{format}'. "
                "Use one of: sdf, csv, json (or omit for a JSON array)."
            ).encode(),
            media_type="text/plain",
            status_code=400,
        )

    uploads = list(files)
    if len(uploads) > _BATCH_FILE_LIMIT:
        return Response(
            content=(
                f"Too many files ({len(uploads)}). The limit is "
                f"{_BATCH_FILE_LIMIT} per request."
            ).encode(),
            media_type="text/plain",
            status_code=413,
        )

    records: List[ChemicalRecord] = []
    errors: List[Dict[str, Any]] = []
    for upload in uploads:
        try:
            raw = upload.file.read()
            pil_img = Image.open(io.BytesIO(raw))
            cv_img = _preprocess_image(pil_img, clean)
            records.append(_predict_to_record(cv_img, source=upload.filename or ""))
        except Exception as exc:  # one bad image must not abort the batch
            errors.append({"filename": upload.filename, "error": str(exc)})

    _release_gpu_memory()

    if fmt == "sdf":
        body = records_to_sdf(records)
        return Response(
            content=body.encode("utf-8"),
            media_type=FORMAT_MIME["sdf"],
            headers={"Content-Disposition": 'attachment; filename="chemocr_batch.sdf"'},
        )
    if fmt == "csv":
        body = records_to_csv(records)
        return Response(
            content=body.encode("utf-8"),
            media_type=FORMAT_MIME["csv"],
            headers={"Content-Disposition": 'attachment; filename="chemocr_batch.csv"'},
        )
    if fmt == "json":
        body = records_to_json(records)
        return Response(
            content=body.encode("utf-8"),
            media_type=FORMAT_MIME["json"],
            headers={"Content-Disposition": 'attachment; filename="chemocr_batch.json"'},
        )

    # Default: JSON array of records (with any per-file errors appended).
    payload = {
        "results": [r.to_dict() for r in records],
        "errors": errors,
        "count": len(records),
    }
    return Response(
        content=json.dumps(payload, default=str).encode("utf-8"),
        media_type="application/json",
    )


@app.get("/api/render/{filename}", summary="Render a SMILES string to SVG or PNG")
def render_molecule(filename: str, smiles: str) -> Response:
    """
    Generates a 2D structural diagram of the given SMILES string.

    - Append `.svg` to the filename for a transparent-background vector image.
    - Any other extension returns a white-background PNG raster image.
    """
    try:
        from rdkit import Chem                  # type: ignore[import-untyped]  # noqa: PLC0415
        from rdkit.Chem import AllChem          # type: ignore[import-untyped]  # noqa: PLC0415
        from rdkit.Chem.Draw import rdMolDraw2D # type: ignore[import-untyped]  # noqa: PLC0415
    except ImportError:
        return Response(
            content=b"RDKit is not available in this environment.",
            media_type="text/plain",
            status_code=500,
        )

    try:
        clean_smiles = smiles.replace("*.", "").replace("*", "")
        mol = Chem.MolFromSmiles(clean_smiles)  # type: ignore[attr-defined]
        if mol is None:
            return Response(
                content=b"The provided SMILES string could not be parsed.",
                media_type="text/plain",
                status_code=400,
            )

        try:
            AllChem.Compute2DCoords(mol)  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"[ChemOCR] 2D coordinate computation warning: {exc}")

        if filename.lower().endswith(".svg"):
            drawer = rdMolDraw2D.MolDraw2DSVG(500, 400)
            opts = drawer.drawOptions()
            opts.explicitMethyl  = True
            opts.clearBackground = False
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            return Response(
                content=drawer.GetDrawingText(),
                media_type="image/svg+xml",
                headers={"Content-Disposition": f"inline; filename={filename}"},
            )

        else:
            drawer = rdMolDraw2D.MolDraw2DCairo(500, 400)
            opts = drawer.drawOptions()
            opts.explicitMethyl   = True
            opts.backgroundColour = (1.0, 1.0, 1.0, 1.0)
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            return Response(
                content=drawer.GetDrawingText(),
                media_type="image/png",
                headers={"Content-Disposition": f"inline; filename={filename}"},
            )

    except Exception as exc:
        return Response(content=str(exc).encode(), media_type="text/plain", status_code=500)


# ---------------------------------------------------------------------------
# Static Web Application
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serves the ChemOCR single-page web application."""
    response = FileResponse(str(STATIC_DIR / "index.html"))
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"]        = "no-cache"
    response.headers["Expires"]       = "0"
    return response
