"""
ChemOCR Chemical-Format Conversion Layer
=========================================

A pure module that turns a SMILES string (plus optional MolScribe metadata)
into every representation ChemOCR exposes:

    Tier 1 — InChI / InChIKey / MOL V2000 / MOL V3000 / SDF /
             canonical + isomeric SMILES
    Tier 2 — MOL2 / PDB / XYZ / CML
    Tier 3 — SELFIES / properties (formula, MW, exact mass) /
             graph (atoms + bonds) / batch CSV + JSON

Design
------
- **No FastAPI or MolScribe imports** — the module is unit-testable without
  loading the model or starting the web server.
- **One RDKit parse per molecule**; the resulting ``Mol`` is reused for every
  format so we never re-parse the same SMILES.
- **Graceful degradation**: every field collapses to ``""`` / ``0.0`` / ``None``
  on failure, so a single flaky format (e.g. 3D embedding) never breaks the
  whole response. Invalid SMILES returns a record with ``valid=False`` rather
  than raising — matching the behaviour of the previous ``_validate_smiles``.
"""

from __future__ import annotations

import csv
import io
import json
import xml.sax.saxutils as _sax
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# RDKit is a hard dependency (requirements.txt), but importing this module must
# never crash the process — degrade per-call instead.
try:  # pragma: no cover - exercised only in RDKit-less environments
    from rdkit import Chem  # type: ignore[import-untyped]
    from rdkit.Chem import AllChem, Descriptors, inchi, rdMolDescriptors  # type: ignore[import-untyped]
    _HAS_RDKIT = True
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    AllChem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    inchi = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    _HAS_RDKIT = False

# SELFIES is optional — return "" when unavailable.
try:
    import selfies as _selfies  # type: ignore[import-untyped]
    _HAS_SELFIES = True
except Exception:  # pragma: no cover
    _selfies = None
    _HAS_SELFIES = False


__all__ = [
    "ChemicalRecord",
    "convert_molecule",
    "render_single",
    "records_to_sdf",
    "records_to_csv",
    "records_to_json",
    "FORMAT_MIME",
    "FORMAT_EXT",
    "SUPPORTED_FORMATS",
]


# ---------------------------------------------------------------------------
# Format registry — MIME types + filename extensions
# ---------------------------------------------------------------------------
FORMAT_MIME: Dict[str, str] = {
    "sdf":      "chemical/x-mdl-sdfile",
    "mol":      "chemical/x-mdl-molfile",
    "mol2":     "chemical/x-mol2",
    "pdb":      "chemical/x-pdb",
    "xyz":      "chemical/x-xyz",
    "cml":      "chemical/x-cml",
    "csv":      "text/csv",
    "json":     "application/json",
    "inchi":    "chemical/x-inchi",
    "inchikey": "chemical/x-inchikey",
    "selfies":  "text/plain",
    "smiles":   "chemical/x-daylight-smiles",
}

# Filename extension for each downloadable format.
FORMAT_EXT: Dict[str, str] = {
    "sdf": "sdf", "mol": "mol", "mol2": "mol2", "pdb": "pdb",
    "xyz": "xyz", "cml": "cml", "csv": "csv", "json": "json",
    "inchi": "inchi", "inchikey": "txt", "selfies": "selfies", "smiles": "smi",
}

# Formats exposed by ``GET /api/export`` (sorted for display).
SUPPORTED_FORMATS: List[str] = sorted(FORMAT_MIME.keys())


# ---------------------------------------------------------------------------
# Record dataclass
# ---------------------------------------------------------------------------
@dataclass
class ChemicalRecord:
    """Holds every chemical representation for a single recognised molecule."""

    # Tier 1 — SMILES family
    smiles: str = ""
    smiles_canonical: str = ""
    smiles_isomeric: str = ""

    # Tier 1 — IUPAC identifiers
    inchi: str = ""
    inchikey: str = ""

    # Tier 3 — computed properties
    formula: str = ""
    molecular_weight: float = 0.0
    exact_mass: float = 0.0

    # Tier 1/2 — connection tables and coordinate formats
    molfile: str = ""        # V2000 (MolScribe's preferred output)
    molfile_v3000: str = ""  # V3000 variant
    mol2: str = ""           # Tripos MOL2 (docking / OpenBabel)
    pdb: str = ""            # Protein Data Bank
    xyz: str = ""            # simple 3D coordinates (Gaussian / ORCA)
    cml: str = ""            # Chemical Markup Language

    # Tier 3 — ML-friendly
    selfies: str = ""

    # Provenance + model outputs
    confidence: Optional[float] = None
    atoms: Any = None         # MolScribe atom list (image-space coords)
    bonds: Any = None         # MolScribe bond list
    name: str = ""
    source: str = ""
    valid: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dict suitable for JSON responses."""
        out: Dict[str, Any] = {
            "smiles":            self.smiles,
            "smiles_canonical":  self.smiles_canonical,
            "smiles_isomeric":   self.smiles_isomeric,
            "inchi":             self.inchi,
            "inchikey":          self.inchikey,
            "formula":           self.formula,
            "molecular_weight":  round(self.molecular_weight, 4),
            "exact_mass":        round(self.exact_mass, 4),
            "molfile":           self.molfile,
            "molfile_v3000":     self.molfile_v3000,
            "xyz":               self.xyz,
            "selfies":           self.selfies,
            "confidence":        self.confidence,
            "atoms":             self.atoms,
            "bonds":             self.bonds,
            "valid":             self.valid,
        }
        return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _safe(fn: Any, *args: Any, **kwargs: Any) -> str:
    """Call an RDKit serializer and coerce to ``str``; "" on any failure."""
    try:
        value = fn(*args, **kwargs)
        return value if isinstance(value, str) else (str(value) if value else "")
    except Exception:
        return ""


def _parse_smiles(smiles: str) -> Any:
    """Parse a SMILES string into an RDKit ``Mol``; ``None`` on failure."""
    if not _HAS_RDKIT or not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)  # type: ignore[union-attr]
    except Exception:
        return None


def _compute_2d(mol: Any) -> None:
    """Attach a 2D conformer in place (used by molfile / XYZ fallback)."""
    if not _HAS_RDKIT or mol is None:
        return
    try:
        AllChem.Compute2DCoords(mol)  # type: ignore[union-attr]
    except Exception:
        pass


def _mol_with_3d(mol: Any) -> Any:
    """
    Return a copy of *mol* with an embedded, MMFF-optimised 3D conformer
    (hydrogens added for chemically useful geometry), or ``None`` if 3D
    embedding fails. The caller falls back to the 2D conformer in that case.
    """
    if not _HAS_RDKIT or mol is None:
        return None
    try:
        m = Chem.AddHs(mol)  # type: ignore[union-attr]
        params = AllChem.ETKDGv3()  # type: ignore[union-attr]
        params.randomSeed = 0xC0FFEE
        if AllChem.EmbedMolecule(m, params) == 0:  # type: ignore[union-attr]
            try:
                AllChem.MMFFOptimizeMolecule(m)  # type: ignore[union-attr]
            except Exception:
                pass
            return m
    except Exception:
        return None
    return None


_MOL2_BOND_ORDERS: Dict[Any, str] = (
    {
        Chem.BondType.SINGLE: "1",       # type: ignore[union-attr]
        Chem.BondType.DOUBLE: "2",       # type: ignore[union-attr]
        Chem.BondType.TRIPLE: "3",       # type: ignore[union-attr]
        Chem.BondType.AROMATIC: "ar",    # type: ignore[union-attr]
    }
    if _HAS_RDKIT else {}
)


def _mol_to_mol2(mol: Any) -> str:
    """
    Minimal Tripos MOL2 serializer.

    The installed RDKit build (``rdkit-pypi`` 2022.09.5) ships no Mol2 *writer*
    (only a parser), so we emit the subset of the format that docking / OpenBabel
    tooling actually consumes: ``@<TRIPOS>MOLECULE`` / ``ATOM`` / ``BOND``
    records with 2D or 3D coordinates. Atom typing is best-effort SYBYL — for
    plain-atom use this is sufficient; full per-element SYBYL typing would
    require a more elaborate heuristic and is out of scope.
    """
    if not _HAS_RDKIT or mol is None:
        return ""
    try:
        if mol.GetNumConformers() == 0:
            return ""
        conf = mol.GetConformer()
        n_atoms = mol.GetNumAtoms()
        n_bonds = mol.GetNumBonds()

        def _sybyl(atom: Any) -> str:
            sym = atom.GetSymbol()
            if sym == "C":
                return "C.ar" if atom.GetIsAromatic() else "C.3"
            if sym == "O":
                return "O.2" if atom.GetIsAromatic() else "O.3"
            if sym == "N":
                return "N.ar" if atom.GetIsAromatic() else "N.3"
            return sym

        lines: List[str] = [
            "@<TRIPOS>MOLECULE",
            mol.GetProp("_Name") if mol.HasProp("_Name") else "ChemOCR",
            f"{n_atoms} {n_bonds} SMALL",
            "NO_CHARGES",
            "",
            "@<TRIPOS>ATOM",
        ]
        for i, atom in enumerate(mol.GetAtoms()):
            p = conf.GetAtomPosition(i)
            lines.append(
                f"{i + 1:>6} {atom.GetSymbol():<3} {p.x:10.4f} {p.y:10.4f} {p.z:10.4f} "
                f"{_sybyl(atom):<5} 1 LIG {i + 1}"
            )
        lines.append("@<TRIPOS>BOND")
        for j, bond in enumerate(mol.GetBonds()):
            order = _MOL2_BOND_ORDERS.get(bond.GetBondType(), "1")
            lines.append(
                f"{j + 1:>6} {bond.GetBeginAtomIdx() + 1:>4} "
                f"{bond.GetEndAtomIdx() + 1:>4} {order}"
            )
        return "\n".join(lines) + "\n"
    except Exception:
        return ""


def _bond_order_cml(bond: Any) -> str:
    """Map an RDKit bond to a CML ``order`` string."""
    try:
        d = bond.GetBondTypeAsDouble()
        if d == 1.5:
            return "A"
        return str(int(d)) if d else "1"
    except Exception:
        return "1"


def _attr_str(attrs: Dict[str, Any]) -> str:
    return " ".join(f'{k}={_sax.quoteattr(str(v))}' for k, v in attrs.items())


def _mol_to_cml(mol: Any) -> str:
    """
    Minimal CML serializer (RDKit ships no CML writer and we are not adding
    OpenBabel). Emits ``<molecule><atomArray>…<bondArray>…</molecule>`` with
    2D coordinates when available — enough for workflow tools that just need
    a parsed structure.
    """
    if not _HAS_RDKIT or mol is None:
        return ""
    try:
        conf = mol.GetConformer() if mol.GetNumConformers() else None
        atom_lines: List[str] = []
        for i, atom in enumerate(mol.GetAtoms()):
            attrs: Dict[str, Any] = {"id": f"a{i}", "elementType": atom.GetSymbol()}
            if conf is not None:
                p = conf.GetAtomPosition(i)
                attrs["x2"] = f"{p.x:.4f}"
                attrs["y2"] = f"{p.y:.4f}"
            atom_lines.append(f"    <atom {_attr_str(attrs)}/>")
        bond_lines: List[str] = []
        for j, bond in enumerate(mol.GetBonds()):
            order = _bond_order_cml(bond)
            bond_lines.append(
                f'    <bond id="b{j}" '
                f'atomRefs2="a{bond.GetBeginAtomIdx()} a{bond.GetEndAtomIdx()}" '
                f'order="{order}"/>'
            )
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<molecule xmlns="http://www.xml-cml.org/schema">',
            "  <atomArray>",
            *atom_lines,
            "  </atomArray>",
            "  <bondArray>",
            *bond_lines,
            "  </bondArray>",
            "</molecule>",
            "",
        ]
        return "\n".join(parts)
    except Exception:
        return ""


def _to_selfies(smiles: str) -> str:
    """Encode a SMILES to SELFIES; "" if the library is missing or encoding fails."""
    if not _HAS_SELFIES or not smiles:
        return ""
    try:
        return _selfies.encoder(smiles) or ""  # type: ignore[union-attr]
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Public API — single molecule
# ---------------------------------------------------------------------------
def convert_molecule(
    smiles: str,
    *,
    molfile: Optional[str] = None,
    atoms: Any = None,
    bonds: Any = None,
    confidence: Optional[float] = None,
    name: str = "",
    source: str = "",
) -> ChemicalRecord:
    """
    Build a fully-populated :class:`ChemicalRecord` from a SMILES string.

    Parameters
    ----------
    smiles
        The SMILES to convert (typically the model's prediction).
    molfile
        Optional V2000 molblock supplied by MolScribe. When present it is
        preferred over the RDKit-generated molfile because it preserves the
        coordinates actually drawn in the source image.
    atoms, bonds
        MolScribe's atom / bond lists (image-space), exposed verbatim for the
        graph-JSON export.
    confidence
        Model confidence (``overall_score``); may be ``None``.
    name, source
        Free-text provenance, used as the molblock title and CSV filename.
    """
    rec = ChemicalRecord(
        smiles=(smiles or "").strip(),
        molfile=(molfile or "").strip(),
        atoms=atoms,
        bonds=bonds,
        confidence=confidence,
        name=(name or "").strip(),
        source=(source or "").strip(),
    )
    # SELFIES does not require RDKit — attempt it even for borderline SMILES.
    rec.selfies = _to_selfies(rec.smiles)

    if not rec.smiles:
        return rec

    mol = _parse_smiles(rec.smiles)
    if mol is None:
        return rec

    rec.valid = True
    if rec.name:
        try:
            mol.SetProp("_Name", rec.name)
        except Exception:
            pass

    # 2D conformer — needed for the molfile and as a 3D fallback.
    _compute_2d(mol)

    # --- SMILES family -------------------------------------------------------
    rec.smiles_canonical = _safe(Chem.MolToSmiles, mol, isomericSmiles=False) if _HAS_RDKIT else ""
    rec.smiles_isomeric   = _safe(Chem.MolToSmiles, mol, isomericSmiles=True)  if _HAS_RDKIT else ""

    # --- IUPAC identifiers ---------------------------------------------------
    if _HAS_RDKIT:
        rec.inchi    = _safe(inchi.MolToInchi, mol).strip()        # type: ignore[union-attr]
        rec.inchikey = _safe(inchi.MolToInchiKey, mol).strip()     # type: ignore[union-attr]

    # --- Properties ----------------------------------------------------------
    if _HAS_RDKIT:
        rec.formula = _safe(rdMolDescriptors.CalcMolFormula, mol)  # type: ignore[union-attr]
        mw = _safe_float(Descriptors.MolWt, mol)                   # type: ignore[union-attr]
        em = _safe_float(Descriptors.ExactMolWt, mol)              # type: ignore[union-attr]
        rec.molecular_weight = mw
        rec.exact_mass = em

    # --- Connection tables ---------------------------------------------------
    if _HAS_RDKIT:
        # Prefer MolScribe's molfile (truer to the image); fall back to RDKit.
        if not rec.molfile:
            rec.molfile = _safe(Chem.MolToMolBlock, mol)
        rec.molfile_v3000 = _safe(Chem.MolToMolBlock, mol, forceV3000=True)

        # 3D formats — use an embedded 3D conformer when possible, else the
        # 2D conformer (z=0) so we always emit a usable file.
        mol3d = _mol_with_3d(mol)
        base3d = mol3d if mol3d is not None else mol
        rec.mol2 = _mol_to_mol2(base3d)
        rec.pdb  = _safe(Chem.MolToPDBBlock, base3d)
        rec.xyz  = _safe(Chem.MolToXYZBlock, base3d)

        rec.cml = _mol_to_cml(mol)

    return rec


def _safe_float(fn: Any, mol: Any) -> float:
    try:
        value = fn(mol)
        return float(value) if value is not None else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Public API — single-format rendering (used by GET /api/export)
# ---------------------------------------------------------------------------
def render_single(record: ChemicalRecord, fmt: str) -> str:
    """
    Return the textual content of *record* in the requested format.

    Supports every key in :data:`FORMAT_MIME` plus the convenience aliases
    ``smiles_canonical`` / ``smiles_isomeric`` / ``molfile``.
    """
    fmt = (fmt or "").lower().strip()
    mapping: Dict[str, str] = {
        "smiles":            record.smiles_canonical or record.smiles,
        "smiles_canonical":  record.smiles_canonical,
        "smiles_isomeric":   record.smiles_isomeric,
        "inchi":             record.inchi,
        "inchikey":          record.inchikey,
        "mol":               record.molfile,
        "molfile":           record.molfile,
        "mol2":              record.mol2,
        "pdb":               record.pdb,
        "xyz":               record.xyz,
        "cml":               record.cml,
        "selfies":           record.selfies,
        "sdf":               records_to_sdf([record]),
        "csv":               records_to_csv([record]),
        "json":              records_to_json([record]),
    }
    return mapping.get(fmt, "")


# ---------------------------------------------------------------------------
# Public API — batch writers
# ---------------------------------------------------------------------------
def records_to_sdf(records: List[ChemicalRecord]) -> str:
    """
    Concatenate records into a single SDF string.

    Each record emits its V2000 molblock (falling back to V3000), followed by
    the standard ``> <PROPERTY>`` blocks and a ``$$$$`` terminator.
    Records without a molblock are skipped.
    """
    blocks: List[str] = []
    for r in records:
        molblock = r.molfile or r.molfile_v3000
        if not molblock:
            continue
        chunk = molblock if molblock.endswith("\n") else molblock + "\n"
        if not chunk.endswith("\n\n"):
            chunk += "\n"
        props = [
            ("SMILES",            r.smiles),
            ("SMILES Canonical",  r.smiles_canonical),
            ("InChI",             r.inchi),
            ("InChIKey",          r.inchikey),
            ("Formula",           r.formula),
            ("Molecular Weight",  f"{r.molecular_weight:.4f}" if r.molecular_weight else ""),
            ("Exact Mass",        f"{r.exact_mass:.4f}" if r.exact_mass else ""),
            ("Confidence",        f"{r.confidence:.4f}" if r.confidence is not None else ""),
        ]
        for key, value in props:
            if value:
                chunk += f">  <{key}>\n{value}\n\n"
        chunk += "$$$$\n"
        blocks.append(chunk)
    return "".join(blocks)


def records_to_csv(records: List[ChemicalRecord]) -> str:
    """
    Serialise records to CSV with one row per molecule.

    Columns: ``filename, smiles, smiles_canonical, inchi, inchikey, formula,
    molecular_weight, exact_mass, confidence``.
    """
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "filename", "smiles", "smiles_canonical", "inchi", "inchikey",
        "formula", "molecular_weight", "exact_mass", "confidence",
    ])
    for r in records:
        writer.writerow([
            r.name or r.source or "",
            r.smiles,
            r.smiles_canonical,
            r.inchi,
            r.inchikey,
            r.formula,
            f"{r.molecular_weight:.4f}" if r.molecular_weight else "",
            f"{r.exact_mass:.4f}" if r.exact_mass else "",
            f"{r.confidence:.4f}" if r.confidence is not None else "",
        ])
    return buf.getvalue()


def records_to_json(records: List[ChemicalRecord]) -> str:
    """Serialise records to a pretty-printed JSON array."""
    return json.dumps([r.to_dict() for r in records], indent=2, default=str)
