# ChemOCR v4 REAL - No More Fake Ethanol

ChemOCR is a web-based chemical structure OCR (Optical Character Recognition) tool that extracts molecular structures (SMILES representations) from images of chemical structures. It uses the MolScribe model and RDKit for visualization and validation.

---

## How to Run the Project (Windows Quick Start)

The project includes an automatic bootstrap script (`run.py`) and a batch file wrapper (`run.bat`). You don't need to manually configure the virtual environment or download model weights.

1. **Double-click `run.bat`** (or open a terminal and run `python run.py`).
2. The script will automatically:
   - Create a local Python virtual environment (`.venv`).
   - Upgrade `pip`, `setuptools`, and `wheel`.
   - Install the correct versions of **PyTorch** and **Torchvision** with CUDA 11.8 support.
   - Install other dependencies (`fastapi`, `uvicorn`, `pillow`, `rdkit`, `opencv-python`, etc.).
   - Download the official `molscribe` source distribution, patch its strict `torch<2.0` pin to make it compatible with PyTorch 2.0.1, and install it.
   - Download the 380MB model checkpoint (`swin_base_char_aux_1m.pth`) from Hugging Face on the first run.
   - Open your web browser to `http://localhost:8000`.
   - Run the FastAPI application.

---

## Tested & Verified Versions

Through extensive troubleshooting, this project has been optimized and verified with the following configuration (ideal for RTX 4060 GPU compatibility and MolScribe stability):

| Software / Library | Version | Note |
| :--- | :--- | :--- |
| **Python** | `3.11.9` (64-bit) | Essential for package compatibility. |
| **CUDA Toolkit** | `11.8` | Highly recommended for modern GPUs like RTX 4060. |
| **PyTorch** | `2.0.1+cu118` | CUDA 11.8 enabled PyTorch build. |
| **TorchVision** | `0.15.2+cu118` | Matches PyTorch 2.0.1. |
| **MolScribe** | `1.1.1` | Patched dynamically via `run.py` to allow execution on PyTorch 2.0+. |
| **OpenCV** | `4.11.0` | Used for optional image binarization preprocessing. |
| **RDKit** | `2022.09.5` | Used for SMILES validation and 2D chemical structure rendering. |

---

## Project Directory Structure

```
github_export/
├── backend/
│   └── main.py       # FastAPI application and prediction endpoints
├── static/
│   ├── index.html    # Single-page web UI
│   └── *.png         # Example chemical diagrams (aspirin, benzene, caffeine)
├── run.bat           # Executable batch script for Windows users
├── run.py            # Automatic environment setup, patching, and runner script
├── requirements.txt  # Reference requirements file
└── README.md         # This documentation file
```

---

## Key Features
- **GPU Acceleration**: Runs prediction via PyTorch CUDA if a compatible GPU is found. Fallbacks to CPU if CUDA is unavailable.
- **Image Preprocessing**: Optional image binarization (Gaussian blur + Otsu thresholding) to clean up noisy inputs.
- **Skeletal Rendering**: Generates high-quality vector SVGs or PNG drawings of identified SMILES strings using RDKit.
