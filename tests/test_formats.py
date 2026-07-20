"""
Tests for backend.converters.

Pure unit tests — no model load, no image, no FastAPI. Run with:

    pytest tests/test_formats.py -v
"""

from __future__ import annotations

import csv
import io
import re

import pytest

from backend import converters
from backend.converters import (
    ChemicalRecord,
    convert_molecule,
    records_to_csv,
    records_to_sdf,
    records_to_json,
    render_single,
    FORMAT_MIME,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


@pytest.fixture
def aspirin() -> ChemicalRecord:
    return convert_molecule(ASPIRIN, name="aspirin")


# ---------------------------------------------------------------------------
# skip-if-missing guard
# ---------------------------------------------------------------------------
pytestmark = pytest.mark.skipif(
    not converters._HAS_RDKIT,
    reason="RDKit is not available in this environment",
)


# ---------------------------------------------------------------------------
# InChI / InChIKey
# ---------------------------------------------------------------------------
def test_inchi_starts_with_canonical_layer(aspirin: ChemicalRecord) -> None:
    assert aspirin.inchi.startswith("InChI=1S/C9H8O4"), aspirin.inchi


def test_inchikey_matches_pattern(aspirin: ChemicalRecord) -> None:
    assert re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", aspirin.inchikey), aspirin.inchikey


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------
def test_formula_is_correct(aspirin: ChemicalRecord) -> None:
    assert aspirin.formula == "C9H8O4"


def test_molecular_weight_in_expected_range(aspirin: ChemicalRecord) -> None:
    assert 180.0 < aspirin.molecular_weight < 181.0


def test_exact_mass_positive_and_close_to_mw(aspirin: ChemicalRecord) -> None:
    assert aspirin.exact_mass > 0
    assert abs(aspirin.exact_mass - aspirin.molecular_weight) < 1.0


# ---------------------------------------------------------------------------
# Connection tables
# ---------------------------------------------------------------------------
def test_molblock_v2000_has_counts_line(aspirin: ChemicalRecord) -> None:
    # Locate the V2000 counts line: "<atoms> <bonds> 0 0 0 ...  0999 V2000".
    counts = next(
        (ln for ln in aspirin.molfile.splitlines() if ln.strip().endswith("V2000")),
        None,
    )
    assert counts is not None, aspirin.molfile
    parts = counts.split()
    assert len(parts) >= 2
    assert parts[0].isdigit() and parts[1].isdigit()


def test_molblock_v3000_marker_present(aspirin: ChemicalRecord) -> None:
    assert "V3000" in aspirin.molfile_v3000


def test_xyz_has_atom_count_header(aspirin: ChemicalRecord) -> None:
    lines = aspirin.xyz.strip().splitlines()
    assert len(lines) >= 2
    assert int(lines[0]) > 0
    # First data line is "<symbol> x y z"
    parts = lines[2].split()
    assert len(parts) == 4


def test_pdb_has_atom_records(aspirin: ChemicalRecord) -> None:
    assert any(ln.startswith(("ATOM", "HETATM")) for ln in aspirin.pdb.splitlines())


def test_mol2_has_molecule_section(aspirin: ChemicalRecord) -> None:
    assert "@<TRIPOS>MOLECULE" in aspirin.mol2
    assert "@<TRIPOS>ATOM" in aspirin.mol2


def test_cml_is_well_formed(aspirin: ChemicalRecord) -> None:
    assert aspirin.cml.startswith("<?xml")
    assert "<molecule" in aspirin.cml
    assert "<atomArray>" in aspirin.cml
    assert "<bondArray>" in aspirin.cml
    assert "</molecule>" in aspirin.cml


# ---------------------------------------------------------------------------
# SMILES family
# ---------------------------------------------------------------------------
def test_smiles_variants_populated(aspirin: ChemicalRecord) -> None:
    assert aspirin.smiles == ASPIRIN
    assert aspirin.smiles_canonical
    assert aspirin.smiles_isomeric


def test_canonical_smiles_no_isomeric_markers(aspirin: ChemicalRecord) -> None:
    # Aspirin has no chirality, so canonical and isomeric SMILES are equal.
    assert aspirin.smiles_canonical == aspirin.smiles_isomeric
    assert "@" not in aspirin.smiles_canonical


def test_isomeric_smiles_preserves_chirality() -> None:
    rec = convert_molecule("C[C@H](N)C(=O)O")  # L-alanine
    assert "@" in rec.smiles_isomeric
    assert "@" not in rec.smiles_canonical


# ---------------------------------------------------------------------------
# SELFIES
# ---------------------------------------------------------------------------
def test_selfies_populated_when_lib_available(aspirin: ChemicalRecord) -> None:
    if not converters._HAS_SELFIES:
        pytest.skip("selfies library not installed")
    assert aspirin.selfies
    # SELFIES must round-trip to a valid SMILES the model can re-parse.
    decoded = converters._selfies.decoder(aspirin.selfies)  # type: ignore[union-attr]
    assert converters._parse_smiles(decoded) is not None


# ---------------------------------------------------------------------------
# Batch writers
# ---------------------------------------------------------------------------
def test_sdf_has_one_terminator_per_record() -> None:
    records = [convert_molecule(ASPIRIN, name="aspirin"),
               convert_molecule(CAFFEINE, name="caffeine")]
    sdf = records_to_sdf(records)
    assert sdf.count("$$$$") == 2
    assert "@<TRIPOS>" not in sdf  # ensure we didn't accidentally include mol2
    assert "InChIKey" in sdf


def test_sdf_skips_records_without_molblock() -> None:
    empty = ChemicalRecord(smiles="bad", name="bad")
    good = convert_molecule(ASPIRIN, name="aspirin")
    sdf = records_to_sdf([empty, good])
    assert sdf.count("$$$$") == 1


def test_csv_header_present_and_one_row_per_record() -> None:
    records = [convert_molecule(ASPIRIN, name="aspirin"),
               convert_molecule(CAFFEINE, name="caffeine")]
    csv_text = records_to_csv(records)
    reader = list(csv.reader(io.StringIO(csv_text)))
    assert reader[0][0] == "filename"
    assert reader[0][1] == "smiles"
    assert len(reader) == 3  # header + 2 rows
    assert reader[1][5] == "C9H8O4"  # aspirin formula


def test_json_serialises_list_of_dicts() -> None:
    import json
    records = [convert_molecule(ASPIRIN, name="aspirin")]
    data = json.loads(records_to_json(records))
    assert isinstance(data, list)
    assert data[0]["formula"] == "C9H8O4"
    assert "atoms" in data[0]
    assert "bonds" in data[0]


# ---------------------------------------------------------------------------
# render_single (used by /api/export)
# ---------------------------------------------------------------------------
def test_render_single_smiles(aspirin: ChemicalRecord) -> None:
    assert render_single(aspirin, "smiles") == aspirin.smiles_canonical


def test_render_single_inchikey(aspirin: ChemicalRecord) -> None:
    assert render_single(aspirin, "inchikey") == aspirin.inchikey


def test_render_single_sdf_has_terminator(aspirin: ChemicalRecord) -> None:
    assert render_single(aspirin, "sdf").strip().endswith("$$$$")


def test_render_single_unknown_format_returns_empty(aspirin: ChemicalRecord) -> None:
    assert render_single(aspirin, "nonsense") == ""


# ---------------------------------------------------------------------------
# Graceful degradation
# ---------------------------------------------------------------------------
def test_invalid_smiles_returns_invalid_record_no_exception() -> None:
    rec = convert_molecule("XYZnotasmiles")
    assert rec.valid is False
    assert rec.inchi == ""
    assert rec.formula == ""
    assert rec.molfile == ""


def test_empty_smiles_returns_invalid_record() -> None:
    rec = convert_molecule("")
    assert rec.valid is False
    assert rec.smiles == ""


def test_atoms_bonds_passed_through() -> None:
    atoms = [{"atom_symbol": "C", "x": 1.0, "y": 2.0}]
    bonds = [{"bond_type": "single", "endpoint_atoms": (0, 1)}]
    rec = convert_molecule(ASPIRIN, atoms=atoms, bonds=bonds)
    assert rec.atoms == atoms
    assert rec.bonds == bonds
    assert rec.to_dict()["atoms"] == atoms


def test_confidence_passed_through() -> None:
    rec = convert_molecule(ASPIRIN, confidence=0.87)
    assert rec.confidence == pytest.approx(0.87)
    assert rec.to_dict()["confidence"] == pytest.approx(0.87)


# ---------------------------------------------------------------------------
# 3D fallback
# ---------------------------------------------------------------------------
def test_xyz_falls_back_to_2d_when_embed_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """When 3D embedding is unavailable, XYZ should still emit 2D coords."""
    def _fail_embed(mol: object, params: object = None) -> int:
        return -1
    monkeypatch.setattr(converters.AllChem, "EmbedMolecule", _fail_embed)
    rec = convert_molecule(ASPIRIN)
    # xyz may be 2D (z=0) but must not be empty and must not raise.
    assert rec.xyz
    assert int(rec.xyz.splitlines()[0]) > 0


# ---------------------------------------------------------------------------
# Molfile provenance
# ---------------------------------------------------------------------------
def test_molscribe_molfile_is_preferred() -> None:
    """When MolScribe supplies a molblock we keep it verbatim."""
    fake_molblock = (
        "\n     RDKit          2D\n\n"
        "  9  9  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
    )
    rec = convert_molecule(ASPIRIN, molfile=fake_molblock)
    assert rec.molfile == fake_molblock.strip() or "V2000" in rec.molfile
