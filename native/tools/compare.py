"""Compare native predictions with the installed PyTorch checkpoint on CPU."""
from pathlib import Path
import json
import subprocess
import sys
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = Path.home() / ".cache/huggingface/hub/models--UniParser--MolParser-Mobile-V2/snapshots"
snapshot = next(SNAPSHOTS.iterdir())
torch.set_num_threads(4)
processor = AutoProcessor.from_pretrained(str(snapshot), trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    str(snapshot), trust_remote_code=True, dtype=torch.float32,
    attn_implementation="eager").eval()
STATIC_DIR = ROOT / "static" if (ROOT / "static").is_dir() else ROOT.parent / "static"
images = [Path(p) for p in sys.argv[1:]] or [
    STATIC_DIR / (name + ".png") for name in ("aspirin", "benzene", "caffeine")]
rows = []
for image in images:
    with Image.open(image) as im, torch.inference_mode():
        inputs = processor(images=im.convert("RGB"), return_tensors="pt")
        start = time.perf_counter()
        ids = model.generate(**inputs, max_new_tokens=384, num_beams=1, do_sample=False, use_cache=False)
        elapsed = (time.perf_counter() - start) * 1000
        reference = processor.batch_decode(ids, skip_special_tokens=True)[0]
    native = json.loads(subprocess.check_output(
        [str(ROOT / "dist/MolParser.exe"), str(image.resolve())], text=True))
    row = {"image": image.name, "match": reference == native["raw_output"],
           "torch_ms": round(elapsed, 1), "native_ms": round(native["timings"]["total_ms"], 1),
           "reference": reference, "native": native["raw_output"]}
    rows.append(row)
    print(json.dumps(row), flush=True)
report = {"matches": sum(r["match"] for r in rows), "total": len(rows), "images": rows}
(ROOT / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"Exact output agreement: {report['matches']}/{report['total']}")
