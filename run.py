
import subprocess, pathlib, sys, os, tarfile, re, shutil

ROOT = pathlib.Path(__file__).parent
VENV = ROOT / ".venv"
PY = VENV / "Scripts" / "python.exe" if os.name == "nt" else VENV / "bin" / "python"
WD = ROOT / "wheels"
PD = ROOT / "patched"

def run(cmd, check=False):
    print(f"> {cmd}")
    return subprocess.run(cmd, shell=True, cwd=str(ROOT))

print("=== ChemOCR v4 REAL - No more fake ethanol ===")
if not PY.exists():
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])

run(f'"{PY}" -m pip install --upgrade pip setuptools wheel')

print("Torch 2.0.1 cu118 - best compatibility for MolScribe 1.1.1 + RTX 4060")
# torch 2.0.1 supports 4060 (Ada) via cu118 and is closest to <2.0 pin, reduces breaking changes
run(f'"{PY}" -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118')

print("Base deps...")
run(f'"{PY}" -m pip install fastapi uvicorn pillow python-multipart psutil "numpy<2.0" huggingface_hub pandas einops opencv-python rdkit-pypi onnxruntime-gpu scikit-image scipy qudida')

print("MolScribe exact deps with --no-deps to bypass pin...")
run(f'"{PY}" -m pip install timm==0.4.12 --no-deps')
run(f'"{PY}" -m pip install albumentations==1.1.0 --no-deps')
run(f'"{PY}" -m pip install SmilesPE==0.0.3 --no-deps')
run(f'"{PY}" -m pip install OpenNMT-py==2.2.0 --no-deps')

print("Patch and install molscribe...")
WD.mkdir(exist_ok=True); PD.mkdir(exist_ok=True)
for p in WD.glob("*"):
    try: p.unlink()
    except: pass
shutil.rmtree(PD, ignore_errors=True); PD.mkdir()
run(f'"{PY}" -m pip download molscribe --no-deps --no-binary :all: -d "{WD}"')
import tarfile
tars=list(WD.glob("*.tar.gz"))
if tars:
    with tarfile.open(tars[0],"r:gz") as tf:
        tf.extractall(PD)
    ext=[d for d in PD.iterdir() if d.is_dir()][0]
    for fp in ext.rglob("*"):
        if fp.is_file() and fp.suffix in {".py",".toml",".cfg",".txt"}:
            try:
                txt=fp.read_text(encoding="utf-8", errors="ignore")
                if "torch" in txt and "<2.0" in txt:
                    new=re.sub(r'torch\s*<\s*2\.0[^"\',\n]*', 'torch>=1.11.0', txt)
                    new=new.replace("torch<2.0,>=1.11.0","torch>=1.11.0")
                    if new!=txt:
                        fp.write_text(new, encoding="utf-8")
            except: pass
    run(f'"{PY}" -m pip install --no-deps --no-build-isolation "{ext}"')
else:
    print("tar.gz not found, trying wheel")
    run(f'"{PY}" -m pip download molscribe --no-deps -d "{WD}"')
    whls=list(WD.glob("*.whl"))
    if whls:
        run(f'"{PY}" -m pip install --no-deps --no-build-isolation "{whls[0]}"')

# === Create torchtext compatibility shim ===
# OpenNMT-py 2.2.0 imports legacy torchtext.data.Field etc. which were removed
# in modern torchtext versions. We replace the torchtext package with a minimal
# mock that satisfies these imports without loading the real (broken) package.
print("Installing torchtext compatibility shim...")
import shutil as _shutil
SITE = VENV / "Lib" / "site-packages" if os.name == "nt" else VENV / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
TT = SITE / "torchtext"

# Remove any pip-installed torchtext (incompatible with our setup)
run(f'"{PY}" -m pip uninstall torchtext torchdata -y')
if TT.exists():
    _shutil.rmtree(TT, ignore_errors=True)
TT.mkdir(parents=True, exist_ok=True)

(TT / "__init__.py").write_text(
    "# Dummy torchtext package for OpenNMT-py compatibility\n"
    "from . import data\n"
    "from . import vocab\n",
    encoding="utf-8"
)

(TT / "data.py").write_text(
    "# Dummy torchtext.data for OpenNMT-py compatibility\n\n"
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
    encoding="utf-8"
)

(TT / "vocab.py").write_text(
    "# Dummy torchtext.vocab for OpenNMT-py compatibility\n\n"
    "class Vocab:\n"
    "    def __init__(self, *args, **kwargs): pass\n",
    encoding="utf-8"
)
print(f"Torchtext shim installed at {TT}")

print("\nStarting server...")
import webbrowser, threading, time
threading.Thread(target=lambda:(time.sleep(2), webbrowser.open("http://localhost:8000")), daemon=True).start()
import subprocess as sp
sp.check_call([str(PY), "-m", "uvicorn", "backend.main:app", "--host","127.0.0.1","--port","8000"])
