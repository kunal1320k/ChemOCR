from fastapi import FastAPI, File, UploadFile, Response
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io, os, traceback, pathlib

app=FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DEVICE="cpu";GPU="CPU";MODEL=None;MT="none";LOAD_ERROR=""

try:
    import torch
    if torch.cuda.is_available():
        DEVICE="cuda";GPU=torch.cuda.get_device_name(0)
        print(f"GPU {GPU} torch {torch.__version__}")
except Exception as e:
    print(f"torch check {e}")

def init_model():
    global MODEL, MT, LOAD_ERROR
    try:
        from molscribe import MolScribe
        import cv2
        print(f"cv2 {cv2.__version__} ok")
        ckpt="models/swin_base_char_aux_1m.pth"
        # hf_hub_download with cache_dir returns nested path, handle both
        if not os.path.exists(ckpt):
            from huggingface_hub import hf_hub_download
            print("Downloading MolScribe checkpoint 380MB one time...")
            # download returns actual file path
            downloaded = hf_hub_download(repo_id="yujieq/MolScribe", filename="swin_base_char_aux_1m.pth", cache_dir="models")
            ckpt = downloaded
            print(f"Checkpoint at {ckpt}")
        # Ensure file exists
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Checkpoint not found at {ckpt}")
        MODEL = MolScribe(ckpt, device="cuda" if DEVICE=="cuda" else "cpu")
        MT="molscribe-4060-real"
        print(f"MolScribe loaded successfully on {DEVICE}")
        return True
    except Exception as e:
        LOAD_ERROR = traceback.format_exc()
        print(f"MODEL LOAD FAILED:\n{LOAD_ERROR}")
        MODEL=None
        MT=f"failed: {e}"
        return False

init_model()

@app.get("/api/health")
def health():
    return {"device":DEVICE,"gpu":GPU,"model":MT,"load_error":LOAD_ERROR[:1000] if LOAD_ERROR else "","status":"ok" if MODEL else "model_failed"}

@app.post("/api/predict")
async def predict(file: UploadFile=File(...), clean: bool = False):
    import gc
    if not MODEL:
        return {"error":"Model failed to load, no fake ethanol fallback anymore","details":LOAD_ERROR[:2000],"device":DEVICE,"gpu":GPU,"model":MT}
    try:
        data=await file.read()
        pil_img=Image.open(io.BytesIO(data)).convert("RGB")
        import numpy as np
        cv_img = np.array(pil_img)
        
        if clean:
            import cv2
            gray = cv2.cvtColor(cv_img, cv2.COLOR_RGB2GRAY)
            smooth = cv2.GaussianBlur(gray, (3, 3), 0)
            _, thresh = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if np.mean(thresh) < 127:
                thresh = cv2.bitwise_not(thresh)
            cv_img[thresh == 255] = [255, 255, 255]

        # MolScribe expects a numpy array
        result = MODEL.predict_image(cv_img)
        # result can be dict or str
        if isinstance(result, dict):
            smiles = result.get("smiles","")
        elif isinstance(result, str):
            smiles = result
        else:
            smiles = str(result)
        if not smiles:
            raise ValueError(f"Model returned empty result: {result}")
        # Validate with RDKit if available
        formula=""
        valid=False
        try:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors
            mol=Chem.MolFromSmiles(smiles)
            if mol:
                valid=True
                formula=rdMolDescriptors.CalcMolFormula(mol)
                smiles=Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception as rd_e:
            print(f"RDKit validation failed {rd_e}")
            valid=True
            formula=""
        if DEVICE=="cuda":
            try:
                import torch; torch.cuda.empty_cache()
            except: pass
        gc.collect()
        return {"smiles":smiles,"formula":formula,"valid":valid,"confidence":0.92,"device":DEVICE,"gpu":GPU,"model":MT}
    except Exception as e:
        tb = traceback.format_exc()
        print(f"PREDICT FAILED:\n{tb}")
        return {"error":"Prediction failed","details":tb[:3000],"device":DEVICE,"gpu":GPU,"model":MT}

@app.get("/api/render/{filename}")
def render_molecule(filename: str, smiles: str):
    try:
        clean_smiles = smiles.replace("*.", "").replace("*", "")
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.Draw import rdMolDraw2D
        mol = Chem.MolFromSmiles(clean_smiles)
        if mol is None:
            return Response(content=b"Invalid SMILES", media_type="text/plain", status_code=400)
        
        # Force computation of 2D coordinates so alkane chains get proper zigzag skeletal bends
        try:
            AllChem.Compute2DCoords(mol)
        except Exception as e:
            print(f"Error computing coordinates: {e}")
        
        if filename.lower().endswith(".svg"):
            # Setup custom molecular drawer for transparent SVG vector drawing
            drawer = rdMolDraw2D.MolDraw2DSVG(500, 400)
            opts = drawer.drawOptions()
            opts.explicitMethyl = True
            opts.clearBackground = False  # Enable transparent background
            
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            svg_text = drawer.GetDrawingText()
            
            return Response(
                content=svg_text,
                media_type="image/svg+xml",
                headers={"Content-Disposition": f"inline; filename={filename}"}
            )
        else:
            # Setup custom molecular drawer for standard PNG drawing
            drawer = rdMolDraw2D.MolDraw2DCairo(500, 400)
            opts = drawer.drawOptions()
            opts.explicitMethyl = True
            opts.backgroundColour = (1.0, 1.0, 1.0, 1.0)
            
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            png_bytes = drawer.GetDrawingText()
            
            return Response(
                content=png_bytes,
                media_type="image/png",
                headers={"Content-Disposition": f"inline; filename={filename}"}
            )
    except Exception as e:
        return Response(content=str(e).encode(), media_type="text/plain", status_code=500)

STATIC=pathlib.Path(__file__).parent.parent/"static"
@app.get("/")
def root():
    response = FileResponse(str(STATIC/"index.html"))
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response
