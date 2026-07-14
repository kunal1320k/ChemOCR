# ChemOCR

Web-based Chemical Structure OCR. Extracts molecular structures from images and converts them to SMILES, with validation and 2D rendering.

ChemOCR uses [MolScribe](https://github.com/thomas0809/MolScribe) for image-to-SMILES prediction and [RDKit](https://www.rdkit.org/) for chemical validation and visualization, served via a FastAPI backend.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue) ![PyTorch 2.0.1](https://img.shields.io/badge/PyTorch-2.0.1%2Bcu118-EE4C2C) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688) ![License MIT](https://img.shields.io/badge/license-MIT-green)

## Overview
ChemOCR provides an end-to-end pipeline for Optical Chemical Structure Recognition. Upload a chemical diagram and receive a validated SMILES string along with a clean, re-rendered structure. It is designed to be reproducible, GPU accelerated, and easy to run locally without manual environment configuration.

## Features
- **Image to SMILES:** High-accuracy recognition from hand-drawn or published diagrams
- **GPU Accelerated:** Automatic CUDA detection with graceful fallback to CPU
- **Robust Preprocessing:** Optional binarization using Gaussian blur and Otsu thresholding for noisy inputs
- **Validation and Rendering:** RDKit-based SMILES validation and SVG / PNG generation
- **Zero-Config Setup:** Automated bootstrap script handles venv, dependencies, patching, and model download
- **Lightweight Web UI:** Single-page interface for drag-and-drop inference

### Next Update
- I will try to add paint tool with color picker while croping (can help for better recognition)
## Tech Stack
- **Backend:** FastAPI, Uvicorn
- **ML Model:** MolScribe 1.1.1 (Swin Transformer backbone)
- **Chemistry Toolkit:** RDKit 2022.09.5
- **Computer Vision:** OpenCV, Pillow
- **Runtime:** PyTorch 2.0.1 with CUDA 11.8 support

## Quick Start (Windows)
This is the recommended method. No manual setup is required.

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/chemocr.git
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
| `POST` | `/api/predict` | Accepts an image file and returns SMILES and visualization |
| `GET` | `/api/health` | Returns model load status and CUDA availability |

Example request:
```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@aspirin.png"
```

Example response:
```json
{
  "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
  "confidence": 0.98,
  "svg": "<svg>...</svg>"
}
```

## Project Structure
```
.
├── backend/
│   └── main.py          # FastAPI application and inference logic
├── static/
│   ├── index.html       # Single-page frontend
│   └── examples/        # Sample images (benzene, aspirin, caffeine)
├── run.py               # Automated environment setup and launcher
├── run.bat              # Windows wrapper for run.py
├── requirements.txt     # Dependency reference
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
- [ ] Batch processing for multiple images
- [ ] Export to MOL and InChI formats
- [ ] Docker image for cross-platform deployment
- [ ] Improved confidence scoring and error highlighting

## Contributing
Contributions are welcome. Please open an issue to discuss proposed changes or submit a pull request with a clear description of your improvements.

## Acknowledgments
- MolScribe by Qian et al. for the core recognition model
- RDKit for cheminformatics utilities
- PyTorch and FastAPI communities

## License
Distributed under the MIT License. See `LICENSE` for more information.
