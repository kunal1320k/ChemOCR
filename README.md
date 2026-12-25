# ChemOCR

Optical Chemical Structure Recognition for Windows. Converts chemical structure images into **SMILES** and **14 export formats** — SMILES, InChI, InChIKey, MOL (V2000/V3000), SDF, CDX, CDXML, MOL2, PDB, XYZ, CML, SELFIES, JSON, and CSV — with 2D RDKit previews and direct ChemDraw clipboard copy.

ChemOCR is powered by [**MolParser-Mobile-V2**](https://huggingface.co/UniParser/MolParser-Mobile-V2) running natively in **C++20 + ONNX Runtime** (`native/`). The older **MolScribe** (Python / PyTorch) edition remains available at the repo root for legacy GPU/batch workflows.

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.22.0-5B21B6) ![MolParser-Mobile-V2](https://img.shields.io/badge/Model-MolParser--Mobile--V2-111111) ![Python 3.11](https://img.shields.io/badge/Legacy-MolScribe_Python-555555) ![License MIT](https://img.shields.io/badge/license-MIT-green)

![ChemOCR Native Demo](native/demo.gif)

## Quick Start (Primary — Native C++ / MolParser-Mobile-V2)

No `git clone`, Python, or PyTorch installation required.

1. Download **`ChemOCR-MolParser-Native-win64-v1.1.zip`** from [**Releases (`native-v1.1`)**](https://github.com/kunal1320k/ChemOCR/releases/tag/native-v1.1).
2. Extract the full `ChemOCR-MolParser-Native` folder (keep `MolParser.exe`, `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `models/`, `static/`, `chem-runtime/`, and `chemistry/` together).
3. Double-click **`MolParser.exe`** and open **`http://127.0.0.1:8001`**.

CLI usage:
```powershell
.\MolParser.exe path\to\molecule.png
.\MolParser.exe --serve 8002
```

> **Prerequisite:** Windows 10/11 x64 and the [Microsoft Visual C++ 2015–2022 x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) (required by `onnxruntime.dll`).

## Highlights
- **Native ONNX Inference:** C++20 encoder and incremental KV-cached decoder using ONNX Runtime `1.22.0` (CPU, float32) and Windows Imaging Component (WIC).
- **Web Workspace:** Sharp Swiss-grid UI (light default + dark mode), page zoom (`− / +`, default `110%`), drag/drop and `Paste image` button, `Clean background` toggle (off by default, with tooltip for noisy/scanned diagrams), and multi-region structure splitting.
- **Image Editor:** Crop, pan, zoom, undo/redo, reset, eraser, color picker/hex input, live 1:1 brush size preview, and zoom-safe black-outlined cursor.
- **Copy & Export:** One-click `Copy SMILES`, `Copy SVG`, `Copy for ChemDraw` (CDX + MDL Molfile on Windows clipboard), plus downloads in 14 formats via the bundled RDKit/SELFIES worker.

## Build from Source (`native/`)
Requires CMake, Ninja, a Windows C++20 compiler, and Python 3.12 with `pip`:

```powershell
git clone https://github.com/kunal1320k/ChemOCR.git
cd ChemOCR
python native/tools/bootstrap_deps.py
python -m pip install -r native/requirements-chemistry.txt
$env:MOLPARSER_PACK_PYTHON = (Get-Command python).Source
.\native\build.ps1
```

See [`native/README.md`](native/README.md) for verification (`compare.py`, `test_http.py`) and ONNX export details.

## Legacy Edition — MolScribe (Python / PyTorch)
Older ChemOCR releases (`v1` / `v2`) used [MolScribe 1.1.1](https://github.com/thomas0809/MolScribe) with FastAPI and PyTorch (`CUDA 11.8` GPU support, batch `/api/predict/batch` endpoint, and CLI). Those files remain at the repository root:

```powershell
# Windows launcher (creates .venv, installs PyTorch + MolScribe, opens :8000)
python run.py
# or double-click run.bat
```

| Aspect | MolParser Native (`native/`, Primary) | MolScribe (Root, Legacy) |
| :--- | :--- | :--- |
| **Model** | [MolParser-Mobile-V2](https://huggingface.co/UniParser/MolParser-Mobile-V2) (ONNX) | MolScribe 1.1.1 (Swin Transformer) |
| **Runtime** | C++20 + ONNX Runtime (CPU, float32) | Python 3.11 + PyTorch (CUDA 11.8 / CPU) |
| **Setup** | Portable zip (`MolParser.exe`) | Automated `.venv` via `run.py` |
| **Port** | `8001` | `8000` |
| **Notable Extras** | ChemDraw CDX/CDXML + clipboard, multi-region splitting | GPU inference, batch API (`/api/predict/batch`), `python -m backend.cli` |

## Supported Output Formats

| Format | MIME Type | Use Case |
| :--- | :--- | :--- |
| SMILES (canonical / isomeric) | `chemical/x-daylight-smiles` | Text representation, database lookup |
| InChI / InChIKey | `chemical/x-inchi` / `chemical/x-inchikey` | IUPAC standard identifiers |
| MOL (V2000 / V3000) | `chemical/x-mdl-molfile` | Connection table, ChemDraw compatible |
| SDF | `chemical/x-mdl-sdfile` | Multi-molecule dataset + properties |
| CDX / CDXML | — | Native ChemDraw interchange (MolParser Native) |
| MOL2 | `chemical/x-mol2` | Tripos format (AutoDock, OpenBabel) |
| PDB | `chemical/x-pdb` | Protein Data Bank 3D coordinates |
| XYZ | `chemical/x-xyz` | Simple 3D coordinates (Gaussian, ORCA) |
| CML | `chemical/x-cml` | Chemical Markup Language XML |
| SELFIES | `text/plain` | Robust molecular strings for ML |
| JSON / CSV | `application/json` / `text/csv` | Structured export for scripts and notebooks |

## Project Structure
```
.
├── native/              # Primary: C++20 + ONNX Runtime MolParser-Mobile-V2 runner
│   ├── src/main.cpp     # Inference engine, WIC decoder, HTTP server, Win32 clipboard
│   ├── models/          # Exported MolParser ONNX graphs (encoder, decoder) & vocab
│   ├── chemistry/       # Minimal RDKit/SELFIES stdio worker
│   ├── static/          # Web UI (HTML/CSS/JS + sample structures)
│   ├── tools/           # Dependency bootstrap, ONNX export, compare, & HTTP tests
│   ├── licenses/        # Third-party and model notices
│   ├── CMakeLists.txt   # CMake build configuration
│   ├── build.ps1        # Portable Windows distribution builder
│   └── README.md        # Detailed native build & verification guide
├── backend/             # Legacy: FastAPI + MolScribe backend & converters
├── static/              # Legacy: MolScribe single-page frontend
├── tests/               # Unit tests for format converters (pytest)
├── run.py / run.bat     # Legacy: Automated Python/MolScribe launcher
├── requirements.txt     # Legacy: Python dependency reference
└── README.md            # Project documentation
```

## Contributing
Contributions are welcome. Open an issue to discuss changes or submit a pull request.

## Acknowledgments
- [UniParser / MolParser-Mobile-V2](https://huggingface.co/UniParser/MolParser-Mobile-V2) by the Uni-Parser Team (primary model)
- [MolScribe](https://github.com/thomas0809/MolScribe) by Qian et al. (legacy model)
- [RDKit](https://www.rdkit.org/), ONNX Runtime, cpp-httplib, nlohmann/json, PyTorch, and FastAPI communities

## License
- ChemOCR application code is distributed under the **MIT License**.
- The `UniParser/MolParser-Mobile-V2` model weights and exported ONNX graphs in `native/models/` are licensed under **CC BY-NC-SA 4.0** (non-commercial share-alike; see [`native/licenses/NOTICE.txt`](native/licenses/NOTICE.txt)).
