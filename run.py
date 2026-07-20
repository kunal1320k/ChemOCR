"""
ChemOCR — Environment Bootstrap and Server Launcher
====================================================
This script automates first-time environment setup and launches the application:

  1. Creates an isolated Python virtual environment (.venv)
  2. Installs PyTorch 2.0.1 with CUDA 11.8 support (GPU-accelerated inference)
  3. Installs all required dependencies without retaining pip's download cache
  4. Downloads and applies a compatibility patch to MolScribe for PyTorch 2.x
  5. Installs a minimal OpenNMT-py / torchtext compatibility layer
  6. Removes unnecessary runtime-irrelevant files to minimise disk usage
  7. Starts the FastAPI server and opens the browser

Usage:
  python run.py          # First run: installs everything, then starts the server
  run.bat                # Windows shortcut — equivalent to running the above

Notes:
  - The model checkpoint (~380 MB) is downloaded from Hugging Face on first run only.
  - All subsequent runs skip installation and launch immediately.
  - Requires Python 3.11 and an NVIDIA GPU with CUDA 11.8-compatible drivers.
"""

import subprocess
import pathlib
import sys
import os
import re
import shutil
import glob
import webbrowser
import threading
import time
import tarfile

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent.resolve()
VENV = ROOT / ".venv"
PY   = VENV / "Scripts" / "python.exe" if os.name == "nt" else VENV / "bin" / "python"
WD   = ROOT / "wheels"    # Temporary directory for downloaded package archives
PD   = ROOT / "patched"   # Temporary directory for extracted / patched source trees

# Resolved site-packages path inside the virtual environment
SITE = (
    VENV / "Lib" / "site-packages"
    if os.name == "nt"
    else VENV / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def run_cmd(cmd: str) -> subprocess.CompletedProcess:
    """Execute a shell command in the project root directory."""
    print(f"  > {cmd}")
    return subprocess.run(cmd, shell=True, cwd=str(ROOT))


def is_package_installed(package_name: str) -> bool:
    """Check if a package is importable from the virtual environment."""
    result = subprocess.run(
        [str(PY), "-c", f"import importlib.util; print(importlib.util.find_spec('{package_name}') is not None)"],
        capture_output=True, text=True,
    )
    return result.stdout.strip().lower() == "true"


def is_setup_done() -> bool:
    """Check if the full environment setup has already been completed."""
    marker = VENV / ".chemocr-setup-done"
    return marker.exists()


# ---------------------------------------------------------------------------
# Step 1 — Torchtext Compatibility Layer
# ---------------------------------------------------------------------------
def install_torchtext_compatibility_layer() -> None:
    """
    Installs a minimal stub package that satisfies legacy torchtext imports
    required by OpenNMT-py 2.2.0. Modern torchtext removed the legacy API
    (Field, BucketIterator, etc.), so this stub prevents import errors at
    runtime without pulling in the full torchtext dependency tree.
    """
    print("[Setup] Installing OpenNMT-py / torchtext compatibility layer...")

    # Remove any existing pip-installed torchtext to avoid conflicts
    try:
        run_cmd(f'"{PY}" -m pip uninstall torchtext torchdata -y')
    except Exception:
        pass

    tt_dir = SITE / "torchtext"
    if tt_dir.exists():
        shutil.rmtree(tt_dir, ignore_errors=True)
    tt_dir.mkdir(parents=True, exist_ok=True)

    # Package init — re-exports the two sub-modules OpenNMT-py imports
    (tt_dir / "__init__.py").write_text(
        "# torchtext compatibility stub — satisfies OpenNMT-py 2.2.0 legacy imports\n"
        "from . import data\n"
        "from . import vocab\n",
        encoding="utf-8",
    )

    # torchtext.data stubs — covers all symbols imported by OpenNMT-py
    (tt_dir / "data.py").write_text(
        "# torchtext.data compatibility stub\n\n"
        "class RawField:\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class Field(RawField):\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class LabelField(Field):\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class Iterator:\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class BucketIterator(Iterator):\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class Dataset:\n"
        "    def __init__(self, *args, **kwargs): pass\n\n"
        "class Example:\n"
        "    def __init__(self, *args, **kwargs): pass\n"
        "    @classmethod\n"
        "    def fromlist(cls, *args, **kwargs): return cls()\n",
        encoding="utf-8",
    )

    # torchtext.vocab stubs
    (tt_dir / "vocab.py").write_text(
        "# torchtext.vocab compatibility stub\n\n"
        "class Vocab:\n"
        "    def __init__(self, *args, **kwargs): pass\n",
        encoding="utf-8",
    )

    print(f"[Setup] Compatibility layer installed at {tt_dir.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Step 2 — Post-install Disk Optimisation
# ---------------------------------------------------------------------------
def optimise_disk_usage() -> None:
    """
    Reduces the virtual environment's disk footprint by removing components
    that are not required at inference time.

    Savings breakdown:
      - pip download cache purge       : 2–4 GB  (cached wheel archives)
      - torch/test removal             : ~150 MB  (PyTorch's own test suite)
      - torch internal-only dirs       : ~50 MB
      - .dist-info/RECORD files        : ~20 MB   (package manifest metadata)
      - Temporary build directories    : varies
    """
    print("\n[Setup] Optimising disk usage...")

    # Purge pip's download cache — does not affect installed packages
    try:
        run_cmd(f'"{PY}" -m pip cache purge')
    except Exception:
        pass

    # Remove PyTorch sub-directories that are only needed for development/testing
    torch_non_runtime_dirs = [
        "torch/test",
        "torch/calib_results",
        "torch/fb",
        "torch/csrc/deploy",
    ]
    for relative_path in torch_non_runtime_dirs:
        target = SITE / pathlib.Path(relative_path)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            print(f"[Setup] Removed: {relative_path}")

    # Remove temporary wheel download and source patch directories
    for temp_dir in [WD, PD]:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    # Remove per-package RECORD manifest files (used only by pip, not at runtime)
    # Exclude MolScribe's RECORD so pip can still uninstall it on future re-runs
    for record_file in glob.glob(str(SITE / "*.dist-info" / "RECORD")):
        if "molscribe" in record_file.lower():
            continue
        try:
            os.remove(record_file)
        except Exception:
            pass

    print("[Setup] Disk optimisation complete.")


# ---------------------------------------------------------------------------
# Main Bootstrap Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    # ── Virtual environment ──────────────────────────────────────────────────
    if not PY.exists():
        print("ChemOCR — Environment Setup")
        print("=" * 40)
        print("[Setup] Creating virtual environment...")
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
        _run_setup()
    elif not is_setup_done():
        print("ChemOCR — Environment Setup")
        print("=" * 40)
        _run_setup()
    else:
        print("ChemOCR — Environment already configured, starting server...")

    # ── Launch server ─────────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("ChemOCR — Starting server at http://localhost:8000")
    print("=" * 40)

    threading.Thread(
        target=lambda: (time.sleep(2), webbrowser.open("http://localhost:8000")),
        daemon=True,
    ).start()

    subprocess.check_call([
        str(PY), "-m", "uvicorn", "backend.main:app",
        "--host", "127.0.0.1",
        "--port", "8000",
    ])


def _run_setup() -> None:
    """Full environment installation — runs only once or when marker is missing."""
    print("[Setup] Upgrading build tools...")
    run_cmd(f'"{PY}" -m pip install --no-cache-dir --upgrade pip setuptools wheel')

    # ── PyTorch (CUDA 11.8) ──────────────────────────────────────────────────
    print("[Setup] Installing PyTorch 2.0.1 with CUDA 11.8 support...")
    run_cmd(
        f'"{PY}" -m pip install --no-cache-dir '
        f'torch==2.0.1 torchvision==0.15.2 '
        f'--index-url https://download.pytorch.org/whl/cu118'
    )

    # Strip PyTorch test suite immediately to reclaim ~150 MB before further installs
    torch_test_dir = SITE / "torch" / "test"
    if torch_test_dir.exists():
        shutil.rmtree(torch_test_dir, ignore_errors=True)

    # ── Core application dependencies ────────────────────────────────────────
    print("[Setup] Installing application dependencies...")
    run_cmd(
        f'"{PY}" -m pip install --no-cache-dir '
        f'fastapi uvicorn pillow python-multipart psutil "numpy<2.0" '
        f'huggingface_hub pandas einops opencv-python rdkit-pypi selfies '
        f'onnxruntime-gpu scikit-image scipy qudida'
    )

    # ── MolScribe pinned dependencies (installed without dependency resolution) ─
    print("[Setup] Installing MolScribe pinned dependencies...")
    pinned_deps = [
        "timm==0.4.12",
        "albumentations==1.1.0",
        "SmilesPE==0.0.3",
        "OpenNMT-py==2.2.0",
    ]
    for package in pinned_deps:
        run_cmd(f'"{PY}" -m pip install --no-cache-dir {package} --no-deps')

    # ── MolScribe (patched source install) ───────────────────────────────────
    print("[Setup] Downloading and patching MolScribe...")
    WD.mkdir(exist_ok=True)
    PD.mkdir(exist_ok=True)

    run_cmd(f'"{PY}" -m pip download molscribe --no-deps --no-binary :all: -d "{WD}"')

    source_archives = list(WD.glob("*.tar.gz"))
    if source_archives:
        # Extract the source distribution
        with tarfile.open(source_archives[0], "r:gz") as archive:
            archive.extractall(PD)

        extracted_root = next(d for d in PD.iterdir() if d.is_dir())

        # Relax the PyTorch version pin from <2.0 → >=1.11.0
        for source_file in extracted_root.rglob("*"):
            if source_file.is_file() and source_file.suffix in {".py", ".toml", ".cfg", ".txt"}:
                try:
                    original = source_file.read_text(encoding="utf-8", errors="ignore")
                    if "torch" in original and "<2.0" in original:
                        patched = re.sub(r'torch\s*<\s*2\.0[^"\',\n]*', 'torch>=1.11.0', original)
                        patched = patched.replace("torch<2.0,>=1.11.0", "torch>=1.11.0")
                        if patched != original:
                            source_file.write_text(patched, encoding="utf-8")
                except Exception:
                    pass

        run_cmd(f'"{PY}" -m pip install --no-deps --no-build-isolation --ignore-installed "{extracted_root}"')
    else:
        # Fall back to binary wheel if source distribution is unavailable
        print("[Setup] Source archive not found — falling back to binary wheel...")
        run_cmd(f'"{PY}" -m pip download molscribe --no-deps -d "{WD}"')
        wheels = list(WD.glob("*.whl"))
        if wheels:
            run_cmd(f'"{PY}" -m pip install --no-deps --no-build-isolation --ignore-installed "{wheels[0]}"')

    # ── Compatibility layer and disk cleanup ─────────────────────────────────
    install_torchtext_compatibility_layer()
    optimise_disk_usage()

    # Write marker file so subsequent runs skip the full setup
    marker = VENV / ".chemocr-setup-done"
    marker.write_text("done", encoding="utf-8")
    print("[Setup] Environment setup complete.\n")


if __name__ == "__main__":
    main()
