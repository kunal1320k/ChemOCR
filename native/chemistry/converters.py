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
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Set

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
    "parse_fields",
    "FAST_FIELDS",
    "HEAVY_3D_FIELDS",
    "render_single",
    "records_to_sdf",
    "records_to_csv",
    "records_to_json",
    "FORMAT_MIME",
    "FORMAT_EXT",
    "SUPPORTED_FORMATS",
]


#: Fields that require an embedded 3D conformer (slow: ETKDG embed, ~20-200ms).
HEAVY_3D_FIELDS: FrozenSet[str] = frozenset({"mol2", "pdb", "xyz"})

#: Minimal field set for the fastest preview path (no 3D embed, no MMFF).
#: Covers what the web UI needs for an instant first paint. XYZ/CML here use
#: the cheap 2D fallback (z=0), not the ETKDG embed.
FAST_FIELDS: FrozenSet[str] = frozenset({
    "smiles", "smiles_canonical", "smiles_isomeric",
    "inchi", "inchikey", "formula", "molecular_weight", "exact_mass",
    "molfile", "molfile_v3000", "xyz", "cml", "selfies",
})


def parse_fields(raw: Optional[str]) -> Optional[Set[str]]:
    """Parse a ``?fields=a,b,c`` selector into a lowercase field set.

    Returns ``None`` when *raw* is empty (meaning: all fields, legacy
    behaviour). Unknown names are kept — callers ignore what they don't
    know so clients can request e.g. ``fields=fast`` as an alias.
    """
    if not raw or not raw.strip():
        return None
    parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
    if not parts:
        return None
    if parts == {"fast"}:
        return set(FAST_FIELDS)
    return parts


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

    def to_dict(self, *, include_3d: bool = False) -> Dict[str, Any]:
        """Serialise to a plain dict suitable for JSON responses.

        The default payload stays lean (no ``mol2``/``pdb``/``cml``) so the
        first paint is fast; pass ``include_3d=True`` to embed the heavy
        coordinate blocks as well.
        """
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
        if include_3d:
            out["mol2"] = self.mol2
            out["pdb"] = self.pdb
            out["cml"] = self.cml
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


def _mol_with_3d(mol: Any, *, optimize: bool = False) -> Any:
    """
    Return a copy of *mol* with an embedded 3D conformer (hydrogens added),
    or ``None`` if 3D embedding fails. The caller falls back to the 2D
    conformer in that case.

    Speed notes: ETKDG embedding alone is ~20-200ms; the MMFF force-field
    optimisation on top can double that, so it is **off by default** and only
    enabled when ``optimize=True`` (e.g. for final XYZ/PDB export quality).
    """
    if not _HAS_RDKIT or mol is None:
        return None
    try:
        m = Chem.AddHs(mol)  # type: ignore[union-attr]
        params = AllChem.ETKDGv3()  # type: ignore[union-attr]
        params.randomSeed = 0xC0FFEE
        # Fast preset: fewer attempts + random coords converge quicker.
        try:
            params.maxAttempts = 10
            params.useRandomCoords = True
            params.numThreads = 1
        except Exception:
            pass
        if AllChem.EmbedMolecule(m, params) == 0:  # type: ignore[union-attr]
            if optimize:
                try:
                    AllChem.MMFFOptimizeMolecule(m, maxIters=200)  # type: ignore[union-attr]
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
    fields: Optional[Set[str]] = None,
    fast: bool = False,
    optimize_3d: bool = False,
    _use_cache: bool = True,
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
    fields
        Optional subset of record attributes to compute (e.g.
        ``{"smiles", "formula"}`` or ``FAST_FIELDS``). ``None`` computes
        everything (legacy behaviour). Anything in :data:`HEAVY_3D_FIELDS`
        triggers the ETKDG 3D embed; omitting those fields skips it entirely
        (~20-200ms saved).
    fast
        Shorthand for ``fields=FAST_FIELDS`` — instant preview path that
        never embeds 3D and never runs MMFF.
    optimize_3d
        Run MMFF optimisation after embedding (slower, better geometry).
        Default ``False`` for speed; export endpoints may opt in.
    """
    want: Optional[Set[str]] = set(FAST_FIELDS) if fast else fields
    if want is not None:
        want = {w.lower() for w in want}

    def _wants(*names: str) -> bool:
        return want is None or any(n in want for n in names)

    # Fast LRU path: pure SMILES without provenance/graph metadata.
    if (
        _use_cache
        and molfile is None and atoms is None and bonds is None
        and confidence is None and not name and not source
        and _HAS_RDKIT
    ):
        try:
            key = ",".join(sorted(want)) if want is not None else ""
            cached = _convert_cached(smiles, key, bool(fast), bool(optimize_3d))
            if cached is not None:
                import copy as _copy
                try:
                    return _copy.deepcopy(cached)
                except Exception:
                    return cached
        except Exception:
            pass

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
    if _wants("selfies"):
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
    if _wants("molfile", "mol", "molfile_v3000", "mol2", "pdb", "xyz", "cml", "sdf"):
        _compute_2d(mol)

    # --- SMILES family -------------------------------------------------------
    if _wants("smiles", "smiles_canonical"):
        rec.smiles_canonical = _safe(Chem.MolToSmiles, mol, isomericSmiles=False) if _HAS_RDKIT else ""
    if _wants("smiles", "smiles_isomeric"):
        rec.smiles_isomeric   = _safe(Chem.MolToSmiles, mol, isomericSmiles=True)  if _HAS_RDKIT else ""

    # --- IUPAC identifiers ---------------------------------------------------
    if _HAS_RDKIT and _wants("inchi"):
        rec.inchi    = _safe(inchi.MolToInchi, mol).strip()        # type: ignore[union-attr]
    if _HAS_RDKIT and _wants("inchikey"):
        rec.inchikey = _safe(inchi.MolToInchiKey, mol).strip()     # type: ignore[union-attr]

    # --- Properties ----------------------------------------------------------
    if _HAS_RDKIT and _wants("formula"):
        rec.formula = _safe(rdMolDescriptors.CalcMolFormula, mol)  # type: ignore[union-attr]
    if _HAS_RDKIT and _wants("molecular_weight", "exact_mass", "formula"):
        mw = _safe_float(Descriptors.MolWt, mol)                   # type: ignore[union-attr]
        em = _safe_float(Descriptors.ExactMolWt, mol)              # type: ignore[union-attr]
        rec.molecular_weight = mw
        rec.exact_mass = em

    # --- Connection tables ---------------------------------------------------
    if _HAS_RDKIT:
        # Prefer MolScribe's molfile (truer to the image); fall back to RDKit.
        if not rec.molfile and _wants("molfile", "mol", "sdf"):
            rec.molfile = _safe(Chem.MolToMolBlock, mol)
        if _wants("molfile_v3000"):
            rec.molfile_v3000 = _safe(Chem.MolToMolBlock, mol, forceV3000=True)

        # 3D formats — only embed when a heavy field was requested.
        # This is the slow step (~20-200ms), skipped on the fast path
        # (fast forces the cheap 2D fallback even for xyz).
        need_3d = (want is None or bool(want & HEAVY_3D_FIELDS)) and not fast
        if need_3d:
            mol3d = _mol_with_3d(mol, optimize=optimize_3d)
            base3d = mol3d if mol3d is not None else mol
            if _wants("mol2"):
                rec.mol2 = _mol_to_mol2(base3d)
            if _wants("pdb"):
                rec.pdb  = _safe(Chem.MolToPDBBlock, base3d)
            if _wants("xyz"):
                rec.xyz  = _safe(Chem.MolToXYZBlock, base3d)
        elif _wants("xyz"):
            # Fast preview still wants *some* XYZ: emit cheap 2D (z=0).
            rec.xyz = _safe(Chem.MolToXYZBlock, mol)

        if _wants("cml"):
            rec.cml = _mol_to_cml(mol)

    return rec


@lru_cache(maxsize=512)
def _convert_cached(
    smiles: str, fields_key: str, fast: bool, optimize_3d: bool
) -> Optional[ChemicalRecord]:
    """LRU-cached pure-SMILES conversion (no provenance/graph attached).

    Cache key is ``(smiles, fields_key, fast, optimize_3d)``. Records are
    treated as immutable here — callers needing ``name``/``atoms``/``bonds``
    bypass this path (see :func:`convert_molecule`).
    """
    fields: Optional[Set[str]] = (
        set(fields_key.split(",")) if fields_key else None
    )
    if fields == {""}:
        fields = None
    # Re-enter the uncached path with provenance empty; _use_cache=False
    # guards against infinite recursion.
    rec = convert_molecule(
        smiles,
        fields=fields,
        fast=fast,
        optimize_3d=optimize_3d,
        _use_cache=False,
    )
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
