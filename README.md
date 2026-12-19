# ChemOCR

Web-based Chemical Structure OCR. Extracts molecular structures from images and converts them to **12+ chemical formats** — SMILES, InChI, InChIKey, MOL V2000/V3000, SDF, MOL2, PDB, XYZ, CML, SELFIES, and JSON — with computed properties and 2D/3D rendering.

ChemOCR uses [MolScribe](https://github.com/thomas0809/MolScribe) (Python / PyTorch) and [MolParser-Mobile-V2](https://huggingface.co/UniParser/MolParser-Mobile-V2) (Native C++ / ONNX Runtime) for image-to-SMILES prediction, paired with [RDKit](https://www.rdkit.org/) for validation, format conversion, and visualization.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue) ![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.22.0-5B21B6) ![PyTorch 2.0.1](https://img.shields.io/badge/PyTorch-2.0.1%2Bcu118-EE4C2C) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688) ![License MIT](https://img.shields.io/badge/license-MIT-green)

![ChemOCR Native Demo](native/demo.gif)

## Editions: Python (MolScribe) vs. Native C++ (MolParser)

| Feature | Python App (Root) | Native C++ Runner (`native/`) |
| :--- | :--- | :--- |
| **Model** | MolScribe 1.1.1 (Swin Transformer) | [MolParser-Mobile-V2](https://huggingface.co/UniParser/MolParser-Mobile-V2) (ONNX) |
| **Inference Runtime** | PyTorch (CUDA GPU or CPU) | C++20 + ONNX Runtime (CPU, float32) |
| **Setup / Footprint** | Automated `.venv` via `run.py` | Self-contained Windows x64 portable build (~185 MB) |
| **Web UI** | FastAPI + Cropper/Paint UI (`:8000`) | Embedded `cpp-httplib` + MolParser Studio (`:8001`) |
| **Extras** | Batch API, CLI, GPU acceleration | Multi-region splitting, ChemDraw CDX/CDXML & clipboard |

## Overview
ChemOCR provides an end-to-end pipeline for Optical Chemical Structure Recognition. Upload a chemical diagram and receive a validated SMILES string along with **InChI, InChIKey, molecular formula, weight, MOL, XYZ, PDB, SELFIES, and more** — plus a clean, re-rendered structure. It is designed to be reproducible, GPU accelerated, and easy to run locally without manual environment configuration.

## Features
- **Image to SMILES:** High-accuracy recognition from hand-drawn or published diagrams
- **Multi-Format Export:** 12+ chemical formats — SMILES (canonical/isomeric), InChI/InChIKey, MOL V2000/V3000, SDF, MOL2, PDB, XYZ, CML, SELFIES, JSON, CSV
- **Computed Properties:** Molecular formula, weight, exact mass — all derived via RDKit
- **Batch Processing:** Upload multiple images at once; export as combined SDF, CSV, or JSON
- **CLI:** Offline batch recognition via `python -m backend.cli predict <images...>`
- **Paint while Cropping:** Draw or erase pixels directly on the image with a custom brush (color picker, preset swatches, brush size slider, undo/redo) to clean up artifacts or draw connections
- **GPU Accelerated:** Automatic CUDA detection with graceful fallback to CPU
- **Robust Preprocessing:** Optional binarization using Gaussian blur and Otsu thresholding for noisy inputs
- **Validation and Rendering:** RDKit-based SMILES validation and SVG / PNG generation
- **Zero-Config Setup:** Automated bootstrap script handles venv, dependencies, patching, and model download
- **Lightweight Web UI:** Single-page interface for drag-and-drop inference with download buttons and format picker

## Tech Stack
- **Backend:** FastAPI, Uvicorn
- **ML Model:** MolScribe 1.1.1 (Swin Transformer backbone)
- **Chemistry Toolkit:** RDKit 2022.09.5, SELFIES 2.2
- **Computer Vision:** OpenCV, Pillow
- **Runtime:** PyTorch 2.0.1 with CUDA 11.8 support

## Quick Start (Windows)
This is the recommended method. No manual setup is required.

1. Clone the repository:
   ```bash
   git clone https://github.com/kunal1320k/ChemOCR.git
   cd chemocr
   ```

2. Launch the application:
   - Double-click `run.bat`, or
   - Run `python run.py` in your terminal

The bootstrap script will automatically:
1. Create a local Python virtual environment in `.venv`
2. Upgrade `pip`, `setuptools`, and `wheel`
3. Install PyTorch 2.0.1 and TorchVision 0.15.2 with CUDA 11.8 support
4. Install remaining dependencies (FastAPI, Uvicorn, RDKit, OpenCV, etc.)
5. Download and patch MolScribe 1.1.1 to allow PyTorch 2.x compatibility
6. Download the model checkpoint `swin_base_char_aux_1m.pth` (~380MB) from Hugging Face on first run
7. Open `http://localhost:8000` and start the server

## Manual Installation
For Linux, macOS, or custom environments.
```bash
# 1. Create and activate environment
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install PyTorch with CUDA 11.8
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install MolScribe
pip install molscribe==1.1.1 --no-deps
# Note: If you install manually, update its torch pin to allow torch>=2.0

# 5. Run the server
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

## Usage
1. Open `http://localhost:8000` in your browser
2. Upload a PNG or JPG image of a chemical structure
3. Enable preprocessing if the image is noisy or scanned
4. Click Predict to view the SMILES string, confidence score, and rendered diagram

## API Reference
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web UI |
| `POST` | `/api/predict` | Recognises a structure image; returns full format set |
| `POST` | `/api/predict/batch` | Recognises multiple images; returns JSON array or SDF/CSV/JSON download |
| `GET` | `/api/export` | Stateless single-molecule download in any supported format |
| `GET` | `/api/render/{filename}` | Renders a SMILES to SVG or PNG |
| `GET` | `/api/health` | Returns model load status and CUDA availability |

### `POST /api/predict`
Accepts a single image file and returns the complete representation set:

```bash
curl -X POST http://localhost:8000/api/predict -F "file=@aspirin.png"
```

```json
{
  "smiles": "CC(=O)Oc1ccccc1C(=O)O",
  "smiles_canonical": "CC(=O)Oc1ccccc1C(=O)O",
  "smiles_isomeric": "CC(=O)Oc1ccccc1C(=O)O",
  "inchi": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11,12)h2-5H,1H3,(H,11,12)",
  "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
  "formula": "C9H8O4",
  "molecular_weight": 180.159,
  "exact_mass": 180.0423,
  "molfile": "...",
  "xyz": "...",
  "selfies": "[C][C][=Branch1][C][=O][O][C]...",
  "confidence": 0.896,
  "valid": true,
  "atoms": [...],
  "bonds": [...]
}
```

### `GET /api/export`
Downloads a single molecule in any format (no model inference required):

```bash
curl "http://localhost:8000/api/export?smiles=CC(=O)Oc1ccccc1C(=O)O&format=inchi" -o aspirin.inchi
```

Supported `format` values: `mol`, `sdf`, `inchi`, `inchikey`, `smiles`, `pdb`, `xyz`, `mol2`, `cml`, `selfies`, `json`, `csv`.

### `POST /api/predict/batch`
Recognises multiple images; returns JSON by default, or a combined download:

```bash
# JSON array (default)
curl -X POST http://localhost:8000/api/predict/batch -F "files=@a.png" -F "files=@b.png"

# Combined SDF download
curl -X POST "http://localhost:8000/api/predict/batch?format=sdf" -F "files=@a.png" -F "files=@b.png" -o batch.sdf
```

## Supported Output Formats

| Format | MIME Type | Use Case |
| :--- | :--- | :--- |
| SMILES (canonical) | `chemical/x-daylight-smiles` | Text representation, PubChem lookup |
| SMILES (isomeric) | — | Chirality-preserving representation |
| InChI | `chemical/x-inchi` | IUPAC standard, database unique key |
| InChIKey | `chemical/x-inchikey` | Compact 27-char identifier |
| MOL V2000 | `chemical/x-mdl-molfile` | Connection table, ChemDraw compatible |
| MOL V3000 | — | Extended connection table |
| SDF | `chemical/x-mdl-sdfile` | Multi-molecule dataset + properties |
| MOL2 | `chemical/x-mol2` | Tripos format (AutoDock, OpenBabel) |
| PDB | `chemical/x-pdb` | Protein Data Bank 3D coordinates |
| XYZ | `chemical/x-xyz` | Simple 3D coordinate file (Gaussian, ORCA) |
| CML | `chemical/x-cml` | Chemical Markup Language (workflow XML) |
| SELFIES | `text/plain` | 100% robust SMILES for ML training |
| JSON / CSV | `application/json` / `text/csv` | Batch data export for scripts and notebooks |

## Native C++ Runner (`native/` — MolParser-Mobile-V2)
For a lightweight, standalone Windows x64 CPU runner without PyTorch or Transformers at runtime, download the prebuilt portable package from [**Releases (`native-v1.0`)**](https://github.com/kunal1320k/ChemOCR/releases/tag/native-v1.0) or see [`native/README.md`](native/README.md) to build from source.

### Highlights
- **Native ONNX Inference:** C++20 encoder + incremental KV-cached decoder using ONNX Runtime (`1.22.0`) and Windows Imaging Component (WIC)
- **MolParser Studio UI:** Interactive crop, brush/eraser, color picker, zoom/pan, background cleaning, and multi-region structure splitting
- **Full Chemistry Exports:** Bundled minimal CPython/RDKit worker supporting SMILES, MOL, SDF, InChI, InChIKey, MOL2, PDB, XYZ, CML, SELFIES, JSON, CSV, CDXML, CDX, and ChemDraw clipboard copy

### Build & Run (Windows x64)
Requires CMake, Ninja, a Windows C++20 compiler, and Python 3.12 with `pip`:

```powershell
python native/tools/bootstrap_deps.py
python -m pip install -r native/requirements-chemistry.txt
$env:MOLPARSER_PACK_PYTHON = (Get-Command python).Source
.\native\build.ps1
```

Then start the native server (`http://127.0.0.1:8001`) or run CLI recognition:
```powershell
.\native\dist\MolParser.exe
.\native\dist\MolParser.exe .\native\static\aspirin.png
```

## Project Structure
```
.
├── backend/
│   ├── main.py          # FastAPI application and MolScribe inference endpoints
│   ├── converters.py    # Pure format-conversion layer (ChemicalRecord, batch writers)
│   ├── cli.py           # Command-line interface (python -m backend.cli predict ...)
│   └── __main__.py      # Allows python -m backend
├── native/              # Standalone C++20 + ONNX Runtime MolParser-Mobile-V2 runner
│   ├── src/main.cpp     # C++ inference engine, WIC decoder, and HTTP server
│   ├── models/          # Exported MolParser ONNX graphs (encoder, decoder) & vocab
│   ├── chemistry/       # Minimal RDKit/SELFIES stdio worker
│   ├── static/          # MolParser Studio web UI
│   ├── tools/           # Dependency bootstrap, ONNX export, comparison, & HTTP tests
│   ├── licenses/        # Third-party and model notices
│   ├── CMakeLists.txt   # CMake build configuration
│   ├── build.ps1        # Portable Windows distribution builder
│   └── README.md        # Detailed native build & verification guide
├── tests/
│   └── test_formats.py  # Unit tests for converters (pytest, no model required)
├── static/
│   ├── index.html       # Single-page frontend for the Python/MolScribe app
│   └── *.png            # Sample images (benzene, aspirin, caffeine)
├── run.py               # Automated environment setup and launcher (Python app)
├── run.bat              # Windows wrapper for run.py
├── requirements.txt     # Python dependency reference
└── README.md            # Project documentation
```

## Tested Environment
This configuration has been verified for stability and compatibility with RTX 40-series GPUs.
| Component | Version | Notes |
| :--- | :--- | :--- |
| **Python** | 3.11.9 64-bit | Required for RDKit wheel compatibility |
| **CUDA Toolkit** | 11.8 | Recommended for modern NVIDIA GPUs |
| **PyTorch** | 2.0.1+cu118 | CUDA-enabled build |
| **TorchVision** | 0.15.2+cu118 | Matched to PyTorch 2.0.1 |
| **MolScribe** | 1.1.1 | Patched dynamically to support Torch 2.x |
| **OpenCV** | 4.11.0 | Used for image preprocessing |
| **RDKit** | 2022.09.5 | Used for validation and rendering |

## Troubleshooting
- **CUDA not detected:** The application will run on CPU. Verify your NVIDIA driver supports CUDA 11.8 and that `torch.cuda.is_available()` returns True in your venv.
- **RDKit installation fails:** Ensure you are using Python 3.11. RDKit 2022.09.5 does not provide wheels for Python 3.12 or newer.
- **Model download fails:** Manually download `swin_base_char_aux_1m.pth` from the official MolScribe Hugging Face repository and place it in the model cache directory defined in `backend/main.py`.

## Roadmap
- [x] Batch processing for multiple images
- [x] Export to MOL and InChI formats
- [ ] Docker image for cross-platform deployment
- [x] Improved confidence scoring and error highlighting

## Contributing
Contributions are welcome. Please open an issue to discuss proposed changes or submit a pull request with a clear description of your improvements.

## Acknowledgments
- [MolScribe](https://github.com/thomas0809/MolScribe) by Qian et al. for the PyTorch recognition model
- [UniParser / MolParser-Mobile-V2](https://huggingface.co/UniParser/MolParser-Mobile-V2) by the Uni-Parser Team for the lightweight ONNX-exported model
- [RDKit](https://www.rdkit.org/) for cheminformatics utilities
- ONNX Runtime, cpp-httplib, nlohmann/json, PyTorch, and FastAPI communities

## License
- ChemOCR application code is distributed under the MIT License. See `LICENSE` for more information.
- The `UniParser/MolParser-Mobile-V2` model weights and exported ONNX graphs in `native/models/` are subject to **CC BY-NC-SA 4.0** (non-commercial share-alike; see [`native/licenses/NOTICE.txt`](native/licenses/NOTICE.txt)).
