"""Fetch pinned Windows build dependencies. Requires Python and pip for development."""
from pathlib import Path
from urllib.request import urlretrieve
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
deps = root / ".deps"
include = deps / "include"
include.mkdir(parents=True, exist_ok=True)
base = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/include/onnxruntime/core/session/"
files = {name: base + name for name in (
    "onnxruntime_c_api.h", "onnxruntime_cxx_api.h", "onnxruntime_cxx_inline.h", "onnxruntime_float16.h")}
files.update({
    "httplib.h": "https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.18.7/httplib.h",
    "json.hpp": "https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp",
})
for name, url in files.items():
    if not (include / name).exists():
        print("Downloading", name, flush=True)
        urlretrieve(url, include / name)
if not (deps / "onnxruntime/capi/onnxruntime.dll").exists():
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(deps),
                    "--no-deps", "onnxruntime==1.22.0"], check=True)
print("Native build dependencies ready.")
