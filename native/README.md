# MolParser Native

Windows x64 CPU runner for MolParser-Mobile-V2. The executable uses ONNX Runtime
and Windows Imaging Component. A bundled CPython/RDKit worker supplies chemical
validation, rendering, and exports. No separate Python installation, PyTorch,
or Transformers is needed to run the distribution.

![MolParser Native Demo](demo.gif)

## Run

Open `dist/MolParser.exe` and visit http://127.0.0.1:8001.
The original Python app can continue running on port 8000.

To recognize a file from the command line, run

```powershell
.\native\dist\MolParser.exe .\native\static\aspirin.png
```

To select a server port, run

```powershell
.\native\dist\MolParser.exe --serve 8002
```

Windows 10/11 x64 and the Microsoft Visual C++ 2015–2022 x64 runtime are
required by the upstream ONNX Runtime DLL. The runner itself is statically
linked to its C++ runtime. The VC++ redistributable is available from
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist

## Included features

- Native CPU encoder and incremental decoder with cached attention.
- PNG/JPEG decoding through Windows Imaging Component.
- Optional background cleaning and multi-region detection.
- SMILES, raw extended output, confidence, and timing.
- Existing browser editor, including crop, paint, eraser, color picker,
  zoom, pan, undo, redo, and editing after recognition.
- Local HTTP interface, SVG/PNG previews, and ChemDraw clipboard support.
- SMILES, MOL, SDF, InChI, InChIKey, MOL2, PDB, XYZ, CML, SELFIES, JSON,
  CSV, CDXML, and CDX exports when supported by the bundled RDKit build.

The native runner reports the formats supported by its chemistry worker.
If the bundled worker cannot start, recognition remains available with limited
exports. GPU inference is not included.

The model runs in float32. Image resizing, cleaning, and region detection
are native implementations and can differ slightly from the Python pipeline.
Inspect important predictions, especially complex or low-quality images.

## Build

Install CMake, Ninja, a Windows C++20 compiler, and Python 3.12 with pip.
The packaging interpreter needs RDKit, NumPy, and SELFIES. From the project
root run

```powershell
python native/tools/bootstrap_deps.py
python -m pip install -r native/requirements-chemistry.txt
$env:MOLPARSER_PACK_PYTHON = (Get-Command python).Source
.\native\build.ps1
```

The build creates `native/dist` and checks the unpacked size against 200 MB.
The bundled chemistry runtime brings the current build to approximately 184.5 MB.
For an existing Python environment, set `MOLPARSER_PACK_PYTHON` to its
Python 3.12 executable. The script otherwise prefers the project's `.venv`.
The generated ONNX graphs are already in `native/models`. To regenerate them,
use the existing Python reference environment with PyTorch, Transformers,
timm, ONNX, and protobuf installed. The exporter uses the cached Hugging Face
checkpoint by default and also accepts a snapshot directory argument.

```powershell
.\.venv\Scripts\python.exe native/tools/export_model.py
```

The bootstrap script installs the ONNX Runtime Python wheel for the native DLL.
For export, install `onnx==1.17.0` and its Python dependencies in the reference
environment or in `native/.deps`.

## Verification

```powershell
.\.venv\Scripts\python.exe native/tools/compare.py
.\.venv\Scripts\python.exe native/tools/test_http.py
```

The comparison writes `native/comparison.json`. The initial three sample
images produced identical raw outputs in the native and PyTorch CPU runners.
This is a smoke test, and broader evaluation is needed for complex structures.
The HTTP test starts and stops its own temporary server.

## Licensing

The model weights and converted graphs are subject to CC BY-NC-SA 4.0.
Commercial use requires separate permission from the model publisher.
See the [model card](https://huggingface.co/UniParser/MolParser-Mobile-V2)
and `licenses/NOTICE.txt`. Third-party notices are in `licenses`.
