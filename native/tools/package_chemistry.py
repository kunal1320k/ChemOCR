"""Bundle the Windows CPython and RDKit chemistry runtime beside the C++ app."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import importlib.metadata as metadata
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
    raise SystemExit("Packaging requires Windows x64 Python 3.12 with rdkit, numpy and selfies installed.")
archive = ROOT / ".deps/python-3.12.10-embed-amd64.zip"
archive.parent.mkdir(exist_ok=True)
if not archive.exists():
    urlretrieve("https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip", archive)
runtime = ROOT / "dist/chem-runtime"
runtime.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as z:
    z.extractall(runtime)
(runtime / "python312._pth").write_text(
    "python312.zip\n.\nLib\\site-packages\n..\\chemistry\n", encoding="ascii")
site = runtime / "Lib/site-packages"
site.mkdir(parents=True, exist_ok=True)
ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
for package in ("rdkit", "rdkit.libs", "numpy", "numpy.libs", "selfies"):
    import rdkit
    src = Path(rdkit.__file__).resolve().parent.parent / package
    if not src.is_dir():
        raise SystemExit(f"Missing package directory {src}")
    shutil.copytree(src, site / package, dirs_exist_ok=True, ignore=ignore)
for name in ("rdkit", "numpy", "selfies"):
    info = Path(metadata.distribution(name)._path)
    shutil.copytree(info, site / info.name, dirs_exist_ok=True, ignore=ignore)
chemistry = ROOT / "dist/chemistry"
chemistry.mkdir(exist_ok=True)
shutil.copy2(ROOT / "chemistry/worker.py", chemistry / "worker.py")
converters_src = ROOT / "chemistry/converters.py"
if not converters_src.exists():
    converters_src = ROOT.parent / "backend/converters.py"
shutil.copy2(converters_src, chemistry / "converters.py")
print("Bundled chemistry runtime in", runtime)
