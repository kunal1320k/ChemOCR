"""Line-oriented chemistry worker for the native runner's bundled runtime."""
import base64
import json
import sys

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from converters import convert_molecule, render_single, SUPPORTED_FORMATS

FORMATS = list(SUPPORTED_FORMATS) + ["cdxml"]
try:
    if Chem.HasChemDrawCDXSupport():
        FORMATS.append("cdx")
except AttributeError:
    pass


def molecule(smiles, name=""):
    if not smiles or len(smiles) > 4096:
        raise ValueError("A SMILES string of at most 4096 characters is required.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("The SMILES could not be parsed.")
    if name:
        mol.SetProp("_Name", name[:200])
    AllChem.Compute2DCoords(mol)
    return mol


def encode(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return base64.b64encode(data).decode("ascii")


def handle(request):
    op = request.get("op")
    if op == "health":
        return {"formats": FORMATS, "version": Chem.rdBase.rdkitVersion}
    smiles = request.get("smiles", "")
    if op == "enrich":
        record = convert_molecule(smiles, fast=True, confidence=request.get("confidence"))
        result = record.to_dict()
        # Retain the model's original spelling and extended output separately.
        return result
    if op == "render":
        # Match the Python app's handling of wildcard placeholders.
        clean = smiles.replace("*.", "").replace("*", "")
        try:
            mol = molecule(clean)
        except ValueError:
            mol = molecule(smiles)
        vector = request.get("format", "svg") == "svg"
        drawer = rdMolDraw2D.MolDraw2DSVG(500, 400) if vector else rdMolDraw2D.MolDraw2DCairo(500, 400)
        drawer.drawOptions().explicitMethyl = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return {"data": encode(drawer.GetDrawingText())}
    if op == "export":
        fmt = request.get("format", "").lower()
        if fmt not in FORMATS:
            raise ValueError("This export format is unavailable.")
        if fmt in ("cdx", "cdxml"):
            mol = molecule(smiles)
            kind = Chem.CDXMLFormat.CDX if fmt == "cdx" else Chem.CDXMLFormat.CDXML
            data = Chem.MolToCDXMLBlock(mol, kind)
        else:
            record = convert_molecule(smiles, fields={fmt, "smiles_canonical", "smiles_isomeric",
                "molfile", "inchi", "inchikey", "formula"} if fmt in ("json", "csv", "sdf") else {fmt},
                fast=fmt not in ("mol2", "pdb", "xyz", "sdf", "json", "csv"))
            if not record.valid:
                raise ValueError("The SMILES could not be parsed.")
            data = render_single(record, fmt)
        if not data:
            raise ValueError("The format could not be generated for this structure.")
        return {"data": encode(data)}
    if op == "clipboard":
        mol = molecule(smiles, request.get("name", ""))
        result = {"molfile": Chem.MolToMolBlock(mol)}
        if "cdx" in FORMATS:
            result["cdx"] = encode(Chem.MolToCDXMLBlock(mol, Chem.CDXMLFormat.CDX))
        return result
    raise ValueError("Unknown chemistry operation.")


for line in sys.stdin.buffer:
    try:
        response = {"ok": True, "result": handle(json.loads(line))}
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    sys.stdout.buffer.write((json.dumps(response, ensure_ascii=True) + "\n").encode("ascii"))
    sys.stdout.buffer.flush()
