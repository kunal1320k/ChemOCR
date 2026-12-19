"""Start the native server for a bounded local integration test."""
from pathlib import Path
import json
import io
import subprocess
import time
import urllib.request
import urllib.error
import urllib.parse
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static" if (ROOT / "static").is_dir() else ROOT.parent / "static"
url = "http://127.0.0.1:18001"
proc = subprocess.Popen([str(ROOT / "dist/MolParser.exe"), "--serve", "18001"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        creationflags=subprocess.CREATE_NO_WINDOW)
try:
    for _ in range(50):
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace"))
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=1) as r:
                print("Health", r.read().decode())
            break
        except OSError:
            time.sleep(.1)
    else:
        raise RuntimeError("Server did not start")
    with urllib.request.urlopen(url + "/", timeout=3) as r:
        assert b"MolParser Studio" in r.read()
    boundary = "MolParserTestBoundary"
    def predict(image, split=False):
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"input.png\"\r\n"
                "Content-Type: image/png\r\n\r\n").encode() + image + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(url + "/api/predict?clean=true&split=" + str(split).lower(), data=body,
            headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
        with urllib.request.urlopen(request, timeout=30) as r:
            return json.load(r)
    image = (STATIC_DIR / "aspirin.png").read_bytes()
    result = predict(image)
    assert result["smiles"] == "CC(=O)Oc1ccccc1C(=O)O", result
    assert result["valid"] and result["formula"] == "C9H8O4", result
    print("HTTP recognition passed", result["timings"])
    query = urllib.parse.urlencode({"smiles": result["smiles"]})
    for suffix in ("svg", "png"):
        with urllib.request.urlopen(url + "/api/render/molecule." + suffix + "?" + query, timeout=15) as r:
            data = r.read()
        assert len(data) > 100 and (b"<svg" in data if suffix == "svg" else data.startswith(b"\x89PNG"))
        print("Rendered", suffix, len(data), "bytes")
    with urllib.request.urlopen(url + "/api/health", timeout=3) as r:
        formats = json.load(r)["capabilities"]["formats"]
    for fmt in formats:
        export_query = urllib.parse.urlencode({"smiles": result["smiles"], "format": fmt})
        with urllib.request.urlopen(url + "/api/export?" + export_query, timeout=45) as r:
            data = r.read()
        assert data, fmt
        if fmt == "cdx":
            assert data.startswith(b"VjCD"), data[:16]
        print("Exported", fmt, len(data), "bytes")
    board = Image.new("RGB", (1100, 440), "white")
    for name, x in (("aspirin", 20), ("caffeine", 750)):
        with Image.open(STATIC_DIR / (name + ".png")) as sample:
            board.paste(sample.convert("RGB"), (x, 60))
    buffer = io.BytesIO()
    board.save(buffer, format="PNG")
    parts = predict(buffer.getvalue(), split=True)
    assert len(parts.get("results", [])) >= 2, parts
    print("Multi-region recognition passed", len(parts["results"]))
    try:
        predict(b"not an image")
        raise AssertionError("Invalid image accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 400
        print("Invalid image rejected")
finally:
    proc.terminate()
    proc.communicate(timeout=5)
