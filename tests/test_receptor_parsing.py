"""Tests for receptor_parsing.py - Increment 020, Checkpoint 1.

Covers T-001-012 (preserved/rewritten) and T-095-105 (new) from the frozen
final specification's normative matrix (Section 35.1). Each test is
labeled with its exact scenario id. No network access; every mmCIF/PDB
fixture is a minimal literal written under `tmp_path`.
"""

import gzip
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from molecular.atomic import compute_sha256
from molecular.receptor_inspection import build_receptor_inspection_report
from molecular.receptor_parsing import (
    CompressedExtensionRejectedError,
    CompressedRawContentError,
    ParsedReceptorDocument,
    RawArtifactTooLargeError,
    RawChecksumMismatchError,
    ReceptorParseFailureError,
    UnsupportedStructureFormatError,
    parse_receptor_raw,
)

# --- fixture helpers ------------------------------------------------------

_ATOM_SITE_HEADER = """\
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
"""


def _minimal_cif(*, extra_blocks: str = "", model_num: int = 1) -> str:
    return f"""\
data_TEST
#
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer 'Test protein'
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A {model_num}
ATOM 2 C CA . ALA A 1 1 ? 2.0 1.0 1.0 1.00 10.0 1 A {model_num}
#
{extra_blocks}
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def _parse(path: Path) -> ParsedReceptorDocument:
    return parse_receptor_raw(path, expected_checksum=compute_sha256(path))


# --- T-001-012 -------------------------------------------------------------


def test_mmcif_single_model_no_assembly_parses_successfully(tmp_path):  # T-001
    path = _write(tmp_path, "receptor.cif", _minimal_cif())

    document = _parse(path)

    assert document.structure_format == "mmcif"
    assert len(document.residues) == 1


def test_mmcif_multiple_models_all_listed(tmp_path):  # T-002
    content = f"""\
data_TEST
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 1
ATOM 2 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 2
#
"""
    path = _write(tmp_path, "multi_model.cif", content)

    document = _parse(path)

    assert {model.model_number for model in document.models} == {1, 2}


def test_mmcif_assembly_declared_preserves_raw_text_never_evaluated(tmp_path):  # T-003
    extra = """\
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
1 'complete icosahedral assembly'
#
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 '(1-60)' A,B
#
"""
    path = _write(tmp_path, "assembly.cif", _minimal_cif(extra_blocks=extra))

    document = _parse(path)

    assert len(document.assemblies) == 1
    assembly = document.assemblies[0]
    assert assembly.assembly_id == "1"
    assert assembly.details == "complete icosahedral assembly"
    assert len(assembly.generation) == 1
    assert assembly.generation[0].expression == "(1-60)"
    assert assembly.generation[0].asym_id_list == ("A", "B")


def test_legacy_pdb_valid_identity_is_honest(tmp_path):  # T-004
    content = (
        "ATOM      1  N   ALA A   1       1.000   1.000   1.000  1.00 10.00           N\n"
        "ATOM      2  CA  ALA A   1       2.000   1.000   1.000  1.00 10.00           C\n"
        "END\n"
    )
    path = _write(tmp_path, "legacy.pdb", content)

    document = _parse(path)
    report = build_receptor_inspection_report(
        document, protein_input_id="demo-protein", raw_format_declared="pdb"
    )

    assert document.structure_format == "pdb"
    assert report.selection_capability == "inspection-only"
    for chain in report.chains:
        assert chain.label_asym_id is None
        assert chain.label_asym_id_origin == "unavailable"
        assert chain.label_entity_id is None
        assert chain.label_entity_id_origin == "unavailable"
        assert chain.auth_asym_id == "A"


def test_unrecognized_format_raises(tmp_path):  # T-005
    path = _write(tmp_path, "bogus.cif", "this is not a structure file at all\njust text\n")

    with pytest.raises(UnsupportedStructureFormatError):
        _parse(path)


def test_malformed_cif_syntax_raises_with_cause(tmp_path):  # T-006
    path = _write(tmp_path, "malformed.cif", "data_X\nloop_\n_atom_site.id\n_atom_site.label\n1 2 3\n")

    with pytest.raises(ReceptorParseFailureError) as exc_info:
        _parse(path)
    assert exc_info.value.__cause__ is not None


def test_truncated_mid_category_raises(tmp_path):  # T-007
    path = _write(tmp_path, "truncated.cif", "data_X\nloop_\n_atom_site.id\n_atom_site.label\n1 ")

    with pytest.raises(ReceptorParseFailureError) as exc_info:
        _parse(path)
    assert exc_info.value.__cause__ is not None


def test_missing_assembly_category_reported_unavailable(tmp_path):  # T-008
    path = _write(tmp_path, "no_assembly.cif", _minimal_cif())

    document = _parse(path)

    assert document.assemblies == ()
    assert "pdbx_struct_assembly" in document.unavailable_categories


def test_missing_struct_conn_category_all_connection_tuples_empty(tmp_path):  # T-009
    path = _write(tmp_path, "no_struct_conn.cif", _minimal_cif())

    document = _parse(path)
    report = build_receptor_inspection_report(
        document, protein_input_id="demo-protein", raw_format_declared="mmcif"
    )

    assert report.disulfide_bonds == ()
    assert report.covalent_connections == ()
    assert report.metal_coordinations == ()
    assert "struct_conn" in document.unavailable_categories


def test_parser_version_is_runtime_observed(tmp_path):  # T-010
    import gemmi

    path = _write(tmp_path, "version.cif", _minimal_cif())

    document = _parse(path)

    assert document.parser_version == gemmi.__version__


def test_no_gemmi_type_escapes_parse_receptor_raw(tmp_path):  # T-011
    import dataclasses

    path = _write(tmp_path, "boundary.cif", _minimal_cif())
    document = _parse(path)

    def check(value, seen=None):
        seen = seen if seen is not None else set()
        if id(value) in seen:
            return
        seen.add(id(value))

        module = type(value).__module__
        assert not module.startswith("gemmi"), f"gemmi type escaped: {type(value)!r}"

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                check(getattr(value, field.name), seen)
        elif isinstance(value, (tuple, list)):
            for item in value:
                check(item, seen)

    check(document)


def test_declared_vs_detected_format_divergence_is_content_authoritative(tmp_path):  # T-012
    path = _write(tmp_path, "declared_as_pdb.cif", _minimal_cif())

    document = _parse(path)
    report = build_receptor_inspection_report(
        document, protein_input_id="demo-protein", raw_format_declared="pdb"
    )

    assert report.structure_format == "mmcif"
    assert any(w.code == "declared-format-mismatch" for w in report.warnings)


# --- T-095-105 -------------------------------------------------------------


def test_setup_entities_and_mutating_methods_never_invoked():  # T-095
    import ast

    source = Path("src/molecular/receptor_parsing.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden = {
        "setup_entities",
        "add_entity_types",
        "assign_subchains",
        "ensure_entities",
        "deduplicate_entities",
        "remove_hydrogens",
        "remove_waters",
        "remove_ligands_and_waters",
        "remove_alternative_conformations",
    }
    called_names = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not (called_names & forbidden), called_names & forbidden


def test_gz_extension_rejected_before_open(tmp_path):  # T-096
    path = _write(tmp_path, "receptor.cif.gz", "irrelevant content")

    with pytest.raises(CompressedExtensionRejectedError):
        parse_receptor_raw(path, expected_checksum="0" * 64)


def test_gzip_magic_bytes_rejected(tmp_path):  # T-097
    path = tmp_path / "receptor.cif"
    path.write_bytes(gzip.compress(b"data_X\n"))

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_bzip2_magic_bytes_rejected(tmp_path):  # T-098
    path = tmp_path / "receptor.cif"
    path.write_bytes(b"BZh91AY&SY\x00\x00\x00\x00")

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_xz_magic_bytes_rejected(tmp_path):  # T-099
    path = tmp_path / "receptor.cif"
    path.write_bytes(b"\xfd7zXZ\x00\x00\x00\x00\x00")

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_zip_magic_bytes_rejected(tmp_path):  # T-100
    path = tmp_path / "receptor.cif"
    path.write_bytes(b"PK\x03\x04\x00\x00\x00\x00")

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_cif_named_file_with_gzip_content_rejected(tmp_path):  # T-101
    path = tmp_path / "estrutura.cif"
    path.write_bytes(gzip.compress(_minimal_cif().encode("utf-8")))

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_originally_gz_file_renamed_to_cif_rejected(tmp_path):  # T-102
    gz_bytes = gzip.compress(_minimal_cif().encode("utf-8"))
    renamed = tmp_path / "was_a_gz.cif"
    renamed.write_bytes(gz_bytes)

    with pytest.raises(CompressedRawContentError):
        parse_receptor_raw(renamed, expected_checksum=compute_sha256(renamed))


def test_gz_extension_rejected_even_when_content_not_compressed(tmp_path):  # T-103
    path = tmp_path / "not_actually_gz.gz"
    path.write_text(_minimal_cif(), encoding="utf-8")

    with pytest.raises(CompressedExtensionRejectedError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_oversized_raw_artifact_rejected(tmp_path, monkeypatch):  # T-104
    path = _write(tmp_path, "receptor.cif", _minimal_cif())

    import molecular.receptor_parsing as receptor_parsing_module

    monkeypatch.setattr(receptor_parsing_module, "MAX_RAW_ARTIFACT_SIZE_BYTES", 10)

    with pytest.raises(RawArtifactTooLargeError):
        parse_receptor_raw(path, expected_checksum=compute_sha256(path))


def test_altered_raw_artifact_checksum_mismatch_rejected(tmp_path):  # T-105
    path = _write(tmp_path, "receptor.cif", _minimal_cif())
    stale_checksum = compute_sha256(path)

    path.write_text(_minimal_cif(model_num=2), encoding="utf-8")

    with pytest.raises(RawChecksumMismatchError):
        parse_receptor_raw(path, expected_checksum=stale_checksum)


# --- CP1 Checkpoint 1 micro-review regression tests (non-normative) -------
# Added to close CP1-MAJOR-02 (NFC normalization at the parser boundary,
# Section 33.2) found by the Checkpoint 1 micro-review. These intentionally
# are not T-numbered - they do not renumber or reuse any of T-001-042 or
# T-095-105 above.

_NFD_DESCRIPTION = unicodedata.normalize("NFD", "café protein")
_NFC_DESCRIPTION = unicodedata.normalize("NFC", "café protein")


def test_cp1_major02_entity_description_simple_field_normalized_to_nfc(tmp_path):  # CP1-MAJOR-02
    content = f"""\
data_TEST
#
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer '{_NFD_DESCRIPTION}'
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 1
#
"""
    path = _write(tmp_path, "nfd_description.cif", content)

    document = _parse(path)

    assert document.entities[0].description == _NFC_DESCRIPTION
    assert document.entities[0].description != _NFD_DESCRIPTION
    assert unicodedata.is_normalized("NFC", document.entities[0].description)


def test_cp1_major02_assembly_details_optional_field_normalized_to_nfc(tmp_path):  # CP1-MAJOR-02
    extra = f"""\
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
1 '{_NFD_DESCRIPTION}'
#
"""
    path = _write(tmp_path, "nfd_assembly.cif", _minimal_cif(extra_blocks=extra))

    document = _parse(path)

    assert document.assemblies[0].details == _NFC_DESCRIPTION
    assert document.assemblies[0].details != _NFD_DESCRIPTION


def test_cp1_major02_struct_conn_details_nested_field_normalized_to_nfc(tmp_path):  # CP1-MAJOR-02
    content = f"""\
data_TEST
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . CYS A 1 7 ? 1.0 1.0 1.0 1.00 10.0 7 A 1
ATOM 2 SG SG . CYS A 1 7 ? 1.5 1.0 1.0 1.00 10.0 7 A 1
ATOM 3 N N . CYS A 1 20 ? 2.0 2.0 1.0 1.00 10.0 20 A 1
ATOM 4 SG SG . CYS A 1 20 ? 2.5 2.0 1.0 1.00 10.0 20 A 1
#
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.details
c1 disulf A A 7 SG A A 20 SG '{_NFD_DESCRIPTION}'
#
"""
    path = _write(tmp_path, "nfd_struct_conn.cif", content)

    document = _parse(path)

    assert document.connections[0].details == _NFC_DESCRIPTION
    assert document.connections[0].details != _NFD_DESCRIPTION


def test_cp1_major02_atom_name_in_nested_atoms_tuple_normalized_to_nfc(tmp_path):  # CP1-MAJOR-02
    nfd_atom_name = unicodedata.normalize("NFD", "Nấ")
    nfc_atom_name = unicodedata.normalize("NFC", "Nấ")
    content = f"""\
data_TEST
#
{_ATOM_SITE_HEADER}\
ATOM 1 N '{nfd_atom_name}' . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 1
#
"""
    path = _write(tmp_path, "nfd_atom_name.cif", content)

    document = _parse(path)

    assert document.residues[0].atoms[0].atom_name == nfc_atom_name
    assert document.residues[0].atoms[0].atom_name != nfd_atom_name


def test_cp1_major02_ascii_only_content_unaffected(tmp_path):  # CP1-MAJOR-02
    path = _write(tmp_path, "ascii.cif", _minimal_cif())

    document = _parse(path)

    assert document.entities[0].description == "Test protein"


def test_cp1_major02_none_preserved_not_converted_to_empty_string(tmp_path):  # CP1-MAJOR-02
    extra = """\
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
1 .
#
"""
    path = _write(tmp_path, "nfd_none.cif", _minimal_cif(extra_blocks=extra))

    document = _parse(path)

    assert document.assemblies[0].details is None


def test_cp1_major02_raw_checksum_and_file_bytes_unaffected_by_normalization(tmp_path):  # CP1-MAJOR-02
    content = f"""\
data_TEST
#
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer '{_NFD_DESCRIPTION}'
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 1
#
"""
    path = _write(tmp_path, "nfd_checksum.cif", content)
    raw_bytes_before = path.read_bytes()
    expected_checksum = compute_sha256(path)

    document = parse_receptor_raw(path, expected_checksum=expected_checksum)

    assert document.raw_checksum == expected_checksum
    assert path.read_bytes() == raw_bytes_before
    assert document.entities[0].description == _NFC_DESCRIPTION


def test_cp1_major02_nfc_and_nfd_equivalent_inputs_produce_identical_parsed_domain_value(tmp_path):  # CP1-MAJOR-02
    def cif_with(description: str) -> str:
        return f"""\
data_TEST
#
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer '{description}'
#
{_ATOM_SITE_HEADER}\
ATOM 1 N N . ALA A 1 1 ? 1.0 1.0 1.0 1.00 10.0 1 A 1
#
"""

    nfc_path = _write(tmp_path, "nfc_variant.cif", cif_with(_NFC_DESCRIPTION))
    nfd_path = _write(tmp_path, "nfd_variant.cif", cif_with(_NFD_DESCRIPTION))

    nfc_document = _parse(nfc_path)
    nfd_document = _parse(nfd_path)

    assert nfc_document.entities[0].description == nfd_document.entities[0].description
    assert nfc_document.raw_checksum != nfd_document.raw_checksum


# ==========================================================================
# Increment 021, Checkpoint 2: the real-Gemmi DOM adapter
# (`parse_receptor_cif_dom021`/`serialize_cif_document021`/
# `reparse_and_extract_cif_dom021`) and the full
# `materialize_receptor_cif021` pipeline. Every test below runs against
# real Gemmi 0.7.5 - no stub/sentinel ever stands in for the native
# library. Scenario ids are the CP2 subset of CP2_SCENARIO_SCOPE.csv.
# ==========================================================================

import hashlib
import yaml
from datetime import datetime, timezone

import gemmi

from molecular.inputs import AcquisitionRecord, ProteinInput, RawArtifact
from molecular.receptor_inspection import ModelDescriptor, ParserProvenance, ReceptorInspectionReport, compute_inspection_id
from molecular.receptor_materialization import RecordSnapshot, build_source_context
from molecular.receptor_materialization import CategoryDecision, MaterializationExecutionError
from molecular.receptor_materialization import MaterializationConfigurationError
from molecular.receptor_materialization import resolve_connection_decisions
from molecular.receptor_resolution import ResolvedChainSelection, ResolvedComponentDisposition, ResolvedReceptorSelection
from molecular.receptor_selection import ReceptorSelectionPolicy
from molecular.receptor_parsing import (
    CifSaveFrameRejectedError,
    CifStructuralLimitExceededError,
    InvalidCifEncodingError,
    MAX_CIF_RAW_ARTIFACT_SIZE_BYTES,
    MaterializationAdapterError,
    MultipleDataBlocksError,
    materialize_receptor_cif021,
    parse_receptor_cif_dom021,
    raw_cif_null_to_optional_str,
    reparse_and_extract_cif_dom021,
    serialize_cif_document021,
)

_CP2_PROTEIN_ID = "protein-cp2"
_CP2_SELECTION_ID = "sel-cp2"
# MINOR-2: a fixed, real timestamp - never `datetime.now()` - so the
# real YAML-serialized document bytes `_real_record_snapshot` hashes
# stay identical across repeated calls, preserving the determinism
# tests that compare `plan_key` across two separately-built contexts.
_CP2_FIXED_TIMESTAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)
# C-04: a real SHA-256/size of the actual fixture bytes below - never a
# fictitious constant - since `materialize_receptor_cif021` now checks
# the received RAW bytes against exactly these SourceContext fields
# before parsing. Computed once `_MINIMAL_CIF` is defined (Python module
# execution is top-to-bottom, so by the time any test calls
# `_cp2_source_context()` this is already the real digest/size, even
# though a few helper *definitions* above reference the name first).


def _cp2_inspection_id() -> str:
    return compute_inspection_id(
        parser_name="gemmi", parser_version="0.7.5", protein_input_id=_CP2_PROTEIN_ID,
        raw_checksum=_CP2_RAW_SHA, raw_format="mmcif",
    )


def _real_record_snapshot(*, kind, id, model, schema_version):
    # MINOR-2 (adversarial review 20261125): the real 020 persistence
    # layer (receptor_registry.py/registry.py) always writes a record as
    # `yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False)`,
    # UTF-8 encoded - the exact bytes a future CP3 storage reader would
    # capture and hash. Hashing/sizing those real bytes here, instead of
    # a fixed repeated-hex placeholder, means a genuinely changed
    # document actually changes this snapshot (and the plan_key it feeds
    # into), never a value the adapter could silently ignore either way.
    serialized = yaml.safe_dump(model.model_dump(mode="json"), sort_keys=False).encode("utf-8")
    return RecordSnapshot(
        kind=kind, id=id, sha256=hashlib.sha256(serialized).hexdigest(),
        size_bytes=len(serialized), schema_version=schema_version,
    )


def _cp2_source_context():
    inspection_id = _cp2_inspection_id()
    protein_input = ProteinInput(
        id=_CP2_PROTEIN_ID, name="P",
        acquisition=AcquisitionRecord(
            method="uploaded", acquired_at=_CP2_FIXED_TIMESTAMP,
            raw_artifact=RawArtifact(path="x", format="mmcif", checksum=_CP2_RAW_SHA),
        ),
    )
    report = ReceptorInspectionReport(
        inspection_id=inspection_id, inspection_schema_version="1.0", inspection_profile_version="1.0",
        protein_input_id=_CP2_PROTEIN_ID, raw_checksum=_CP2_RAW_SHA, raw_format_declared="mmcif",
        structure_format="mmcif", parser=ParserProvenance(name="gemmi", version="0.7.5"),
        selection_capability="full", models=(ModelDescriptor(model_number=1),), assemblies=(), entities=(),
        chains=(), altloc_observations=(), occupancy_observations=(), missing_residues=(), missing_atoms=(),
        disulfide_bonds=(), covalent_connections=(), metal_coordinations=(), non_polymer_components=(),
        explicit_hydrogens_present=False, explicit_hydrogen_count=0, unavailable_categories=(), warnings=(),
    )
    policy = ReceptorSelectionPolicy(
        schema_version="1.0", selection_id=_CP2_SELECTION_ID, protein_input_id=_CP2_PROTEIN_ID,
        inspection_id=inspection_id, raw_checksum_observed=_CP2_RAW_SHA, declared_by="s",
        declared_at=_CP2_FIXED_TIMESTAMP,
    )
    resolution = _cp2_resolution()
    # MINOR-2 (adversarial review 20261125): real YAML-encoded UTF-8
    # bytes of the exact four 020 documents just built above - never a
    # fixed repeated-hex placeholder - hashed/sized the same way the
    # real 020 persistence layer (receptor_registry.py) would.
    records = (
        _real_record_snapshot(kind="protein", id=_CP2_PROTEIN_ID, model=protein_input, schema_version=None),
        _real_record_snapshot(kind="inspection", id=inspection_id, model=report, schema_version="1.0"),
        _real_record_snapshot(kind="selection", id=_CP2_SELECTION_ID, model=policy, schema_version="1.0"),
        _real_record_snapshot(kind="resolution", id=_CP2_SELECTION_ID, model=resolution, schema_version="1.0"),
    )
    return build_source_context(
        protein_input=protein_input, inspection_report=report, policy=policy,
        resolved_selection=resolution, raw_size_bytes=_CP2_RAW_SIZE, records=records,
    )


def _cp2_resolution() -> ResolvedReceptorSelection:
    return ResolvedReceptorSelection(
        schema_version="1.0", resolved_selection_id=_CP2_SELECTION_ID, policy_selection_id=_CP2_SELECTION_ID,
        protein_input_id=_CP2_PROTEIN_ID, inspection_id=_cp2_inspection_id(), raw_checksum=_CP2_RAW_SHA,
        structure_format="mmcif", parser=ParserProvenance(name="gemmi", version="0.7.5"), resolved_model=1,
        model_resolution_basis="only-model-present", resolved_assembly=None,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="E1", model_number=1),),
        resolved_component_dispositions=(), resolved_at=_CP2_FIXED_TIMESTAMP,
    )


_MINIMAL_CIF = """\
data_5XYZ
#
_entry.id 5XYZ
#
loop_
_entity.id
_entity.type
E1 polymer
E2 polymer
#
loop_
_struct_asym.id
_struct_asym.entity_id
A E1
B E2
#
loop_
_entity_poly.entity_id
_entity_poly.type
E1 polypeptide(L)
#
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
E1 1 ALA
E1 2 CYS
#
loop_
_pdbx_poly_seq_scheme.asym_id
_pdbx_poly_seq_scheme.entity_id
_pdbx_poly_seq_scheme.seq_id
_pdbx_poly_seq_scheme.mon_id
A E1 1 ALA
A E1 2 CYS
#
loop_
_chem_comp.id
_chem_comp.type
ALA 'L-peptide linking'
CYS 'L-peptide linking'
MET 'L-peptide linking'
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 C CA . ALA A E1 1 A 1 ? 1 1.000 2.000 3.000 1.00 10.00
ATOM 2 S SG . CYS A E1 2 A 2 ? 1 1.500 2.500 3.500 1.00 11.00
ATOM 3 C CB . ALA A E1 1 A 1 ? 1 1.100 2.100 3.100 1.00 10.10
ATOM 4 N N  . ALA A E1 1 A 1 ? 1 1.200 2.200 3.200 1.00 10.20
ATOM 5 S SD . MET B E2 1 B 1 ? 1 9.000 9.000 9.000 1.00 12.00
#
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_symmetry
conn1 disulf A ALA 1 CA 1_555 A ALA 1 N 1_555
conn2 metalc A CYS 2 SG 1_555 B MET 1 SD 1_555
#
loop_
_struct_conn_type.id
disulf
metalc
#
loop_
_atom_type.symbol
C
N
S
#
_cell.entry_id      5XYZ
_cell.length_a       10.000
_cell.length_b       10.000
_cell.length_c       10.000
_cell.angle_alpha    90.00
_cell.angle_beta     90.00
_cell.angle_gamma    90.00
#
_symmetry.entry_id              5XYZ
_symmetry.space_group_name_H-M  'P 1'
#
loop_
_audit_author.name
'Doe, J.'
#
"""

_CP2_RAW_BYTES = _MINIMAL_CIF.encode("utf-8")
_CP2_RAW_SHA = hashlib.sha256(_CP2_RAW_BYTES).hexdigest()
_CP2_RAW_SIZE = len(_CP2_RAW_BYTES)


def test_real_gemmi_version_pinned():
    assert gemmi.__version__ == "0.7.5"


def test_parse_cif_dom021_extracts_real_categories():  # T021-061/063/064/067
    dom = parse_receptor_cif_dom021(_MINIMAL_CIF.encode("utf-8"))
    assert dom.parser_name == "gemmi"
    assert dom.parser_version == "0.7.5"
    assert "atom_site" in dom.categories
    assert dom.categories["atom_site"].row_count == 5
    assert raw_cif_null_to_optional_str(dom.categories["atom_site"].get(0, "pdbx_pdb_ins_code")) is None
    assert dom.categories["atom_site"].get(0, "id") == "1"


def test_parse_cif_dom021_rejects_bom():
    with pytest.raises(InvalidCifEncodingError):
        parse_receptor_cif_dom021(b"\xef\xbb\xbf" + _MINIMAL_CIF.encode("utf-8"))


def test_parse_cif_dom021_rejects_save_frames():
    text = _MINIMAL_CIF + "\nsave_frame_x\n_x.y 1\nsave_\n"
    with pytest.raises(CifSaveFrameRejectedError):
        parse_receptor_cif_dom021(text.encode("utf-8"))


def test_parse_cif_dom021_rejects_save_frame_case_and_indentation_variants():  # MAJOR-1 (adversarial review 20261125)
    # The real Gemmi 0.7.5 grammar recognizes the `save_` keyword
    # case-insensitively and regardless of indentation (verified against
    # the pinned grammar's own source) - the previous `^save_\S`,
    # column-0-only, lowercase-only regex missed both variants entirely,
    # and `get_mmcif_category_names()` never enumerates a frame's nested
    # content at all (an unaudited loss, not a parse failure). Native
    # Gemmi detection (`Item.frame`) must catch every variant it does.
    for variant in (
        "\nSAVE_frame_x\n_x.y 1\nsave_\n",            # uppercase keyword
        "\n  save_frame_x\n_x.y 1\n  save_\n",         # indented, lowercase
        "\n  SAVE_frame_x\n_x.y 1\n  SAVE_\n",          # indented, uppercase
    ):
        text = _MINIMAL_CIF + variant
        with pytest.raises(CifSaveFrameRejectedError):
            parse_receptor_cif_dom021(text.encode("utf-8"))


def test_parse_cif_dom021_accepts_multiline_text_field_containing_save_substring():  # C-06, real Gemmi proof
    # A multiline (semicolon-delimited) text field whose literal content
    # happens to contain the substring "save_" is real CIF syntax for a
    # text value, never a save frame - proven with real Gemmi 0.7.5: the
    # category parses, and the raw value Gemmi returns still carries the
    # literal "save_..." text (never stripped/misinterpreted as syntax).
    text = "data_x\n_my_test.value\n;\nsave_literal_inside_text\n;\n"
    dom = parse_receptor_cif_dom021(text.encode("utf-8"))
    assert "my_test" in dom.categories
    value = dom.categories["my_test"].get(0, "value")
    assert value is not None and "save_literal_inside_text" in value


def test_parse_cif_dom021_accepts_quoted_token_equal_to_save_prefix():  # C-06, real Gemmi proof
    # A *quoted* string that is lexically "save_x" is a genuine token
    # value (e.g. an unusual but valid free-text description), never
    # save-frame syntax - the quote marks keep it out of column 0.
    text = "data_x\n_my_test.value 'save_x'\n"
    dom = parse_receptor_cif_dom021(text.encode("utf-8"))
    assert "my_test" in dom.categories
    value = dom.categories["my_test"].get(0, "value")
    assert value == "'save_x'"  # raw=True access keeps the quote marks
    assert gemmi.cif.as_string(value) == "save_x"


def test_parse_cif_dom021_rejects_multiple_blocks():
    text = _MINIMAL_CIF + "\ndata_SECOND\n_entry.id SECOND\n"
    with pytest.raises(MultipleDataBlocksError):
        parse_receptor_cif_dom021(text.encode("utf-8"))


def test_parse_cif_dom021_rejects_duplicate_canonical_tag():  # T021-087
    # Gemmi's own `read_string` parser raises a native `RuntimeError` for a
    # duplicate tag *during parsing*, before this function's own explicit
    # `document.check_for_duplicates()` call ever runs - so the rejection is
    # real and immediate, just surfaced as `ReceptorParseFailureError`
    # (the generic parse-failure wrapper) rather than the dedicated
    # `DuplicateCanonicalTagError`, which stays defense-in-depth for a
    # duplicate Gemmi's own parser does not itself catch (e.g. across two
    # distinctly-cased spellings of the same canonical tag).
    text = "data_X\n_entry.id X\n_entry.id Y\n"
    with pytest.raises(ReceptorParseFailureError):
        parse_receptor_cif_dom021(text.encode("utf-8"))


def test_parse_cif_dom021_rejects_too_many_tags_per_category():
    columns = "\n".join(f"_x.col{i}" for i in range(200))
    row = " ".join(str(i) for i in range(200))
    text = f"data_X\nloop_\n{columns}\n{row}\n"
    with pytest.raises(CifStructuralLimitExceededError):
        parse_receptor_cif_dom021(text.encode("utf-8"))


def test_serialize_and_reparse_round_trip_with_real_gemmi():
    output = serialize_cif_document021(
        block_name="tbmp_test", categories={"entry": {"id": ["TBMP_TEST"]}}, category_order=("entry",),
    )
    reparsed = reparse_and_extract_cif_dom021(output)
    assert reparsed.categories["entry"].get(0, "id") == "TBMP_TEST"


def test_materialize_receptor_cif021_real_gemmi_end_to_end():  # T021-090 (binding-real)
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    result = materialize_receptor_cif021(
        source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )
    plan = result.plan

    atom_by_id = {d.atom_id: d for d in plan.atom_decisions}
    assert atom_by_id["1"].retained is True
    assert atom_by_id["2"].retained is True
    assert atom_by_id["5"].retained is False
    assert atom_by_id["5"].reason == "chain-complement"

    conn_by_id = {d.id: d for d in plan.connection_decisions}
    assert conn_by_id["conn1"].action == "preserve"
    assert conn_by_id["conn1"].symmetry_class == "both-identity"
    assert conn_by_id["conn2"].action == "omit"
    assert conn_by_id["conn2"].reason == "whole-partner-removed-metalc"

    cat_by_name = {d.category: d for d in plan.category_decisions}
    assert cat_by_name["_atom_site"].kept_row_ordinals == (0, 1, 2, 3)
    assert cat_by_name["_struct_conn"].kept_row_ordinals == (0,)
    assert cat_by_name["_chem_comp"].kept_row_ordinals == (0, 1)
    assert cat_by_name["_audit_author"].action == "omit"
    assert cat_by_name["_entry"].action == "generate"

    # Independent reparse of the real serialized bytes (Section 18) - never
    # trusting the writer/reader of the same library alone.
    reparsed_atom_site = result.reparsed.categories["atom_site"]
    assert reparsed_atom_site.row_count == 4
    reparsed_entry = result.reparsed.categories["entry"]
    assert reparsed_entry.get(0, "id") == f"tbmp_{plan.plan_key}"  # C-06: lowercase tbmp_ prefix
    assert result.output_bytes.startswith(f"data_tbmp_{plan.plan_key}".encode("utf-8"))


def test_materialize_receptor_cif021_output_tags_in_alphabetical_order():  # MINOR-1 (adversarial review 20261125)
    # §11/brief §7 require alphabetical *tag* order within each output
    # category, not merely alphabetical category order - the catalogue's
    # own preserve_tags order (group_PDB, id, type_symbol, ...) was
    # previously written through verbatim. Checked against the real
    # Gemmi-decoded output bytes, never the pre-serialization dict.
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    result = materialize_receptor_cif021(
        source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )
    doc = gemmi.cif.read_string(result.output_bytes.decode("utf-8"))
    output_block = doc.sole_block()
    for category_name in output_block.get_mmcif_category_names():
        tags = tuple(output_block.get_mmcif_category(category_name, raw=True).keys())
        assert tags == tuple(sorted(tags)), category_name


def test_materialize_receptor_cif021_is_deterministic_across_runs():  # Section 13: same bytes -> same plan_key
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    result_a = materialize_receptor_cif021(
        source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )
    result_b = materialize_receptor_cif021(
        source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )
    assert result_a.plan.plan_key == result_b.plan.plan_key
    assert result_a.output_bytes == result_b.output_bytes


def test_cp2_source_context_record_snapshots_are_real_document_bytes():  # MINOR-2 (adversarial review 20261125)
    # The four RecordSnapshot hashes/sizes are the real YAML-encoded
    # bytes of the actual ProteinInput/report/policy/resolution objects
    # - never a fixed repeated-hex placeholder a changed document could
    # not possibly affect. Proven two ways: the sizes/hashes are never
    # the old 1-byte/"n"*64 placeholders, and a genuinely different
    # document (here, a differently-named ProteinInput) changes the
    # bound source_context_key/plan_key.
    baseline = _cp2_source_context()
    for record in baseline.records:
        assert record.size_bytes > 1
        assert record.sha256 not in {digit * 64 for digit in "1234"}

    result_baseline = materialize_receptor_cif021(
        source_context=baseline, resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=_MINIMAL_CIF.encode("utf-8"),
    )

    inspection_id = _cp2_inspection_id()
    different_protein_input = ProteinInput(
        id=_CP2_PROTEIN_ID, name="DIFFERENT_NAME",
        acquisition=AcquisitionRecord(
            method="uploaded", acquired_at=_CP2_FIXED_TIMESTAMP,
            raw_artifact=RawArtifact(path="x", format="mmcif", checksum=_CP2_RAW_SHA),
        ),
    )
    different_records = tuple(
        _real_record_snapshot(kind=r.kind, id=r.id, model=different_protein_input, schema_version=r.schema_version)
        if r.kind == "protein" else r
        for r in baseline.records
    )
    mutated = baseline.model_copy(update={"records": different_records})
    assert mutated.model_dump(mode="json") != baseline.model_dump(mode="json")

    result_mutated = materialize_receptor_cif021(
        source_context=mutated, resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=_MINIMAL_CIF.encode("utf-8"),
    )
    assert result_mutated.plan.plan_key != result_baseline.plan.plan_key


def _materialize_mutated_minimal_cif(mutated_text: str):
    raw_bytes = mutated_text.encode("utf-8")
    source_context = _cp2_source_context().model_copy(update={
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "raw_size_bytes": len(raw_bytes),
    })
    return materialize_receptor_cif021(
        source_context=source_context, resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )


def test_materialize_receptor_cif021_rejects_quoted_coordinate():  # MAJOR-2, native Gemmi proof
    # §6 requires an *unquoted* numeric token; the previous validators
    # read the already Gemmi-decoded view, where a quoted '1.000'
    # indistinguishably becomes the bare string 1.000. Real Gemmi 0.7.5
    # decoding: raw token "'1.000'", decoded "1.000" - the fix must read
    # the former.
    assert "1 1.000 2.000 3.000 1.00 10.00" in _MINIMAL_CIF
    mutated = _MINIMAL_CIF.replace(
        "1 1.000 2.000 3.000 1.00 10.00", "1 '1.000' 2.000 3.000 1.00 10.00", 1,
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _materialize_mutated_minimal_cif(mutated)
    assert excinfo.value.code == "INVALID_CIF"
    assert excinfo.value.phase == "plan"


def test_materialize_receptor_cif021_model_num_integer_spellings():  # MAJOR-2/MINOR-5, native Gemmi proof
    # "+1"/"01" are valid unquoted ASCII decimal integer spellings of
    # model 1 (frozen §6 type [+-]?[0-9]+) - never rejected merely for
    # their written form; a quoted or non-integer model token must
    # still refuse.
    assert "A 1 ? 1 1.000 2.000 3.000 1.00 10.00" in _MINIMAL_CIF
    for spelling in ("+1", "01"):
        mutated = _MINIMAL_CIF.replace(
            "A 1 ? 1 1.000 2.000 3.000 1.00 10.00", f"A 1 ? {spelling} 1.000 2.000 3.000 1.00 10.00", 1,
        )
        result = _materialize_mutated_minimal_cif(mutated)
        atom_by_id = {d.atom_id: d for d in result.plan.atom_decisions}
        assert atom_by_id["1"].retained is True  # still recognized as model 1, never a different/no model

    for bad_spelling in ("'1'", "1.0", "abc"):
        mutated = _MINIMAL_CIF.replace(
            "A 1 ? 1 1.000 2.000 3.000 1.00 10.00", f"A 1 ? {bad_spelling} 1.000 2.000 3.000 1.00 10.00", 1,
        )
        with pytest.raises(MaterializationExecutionError) as excinfo:
            _materialize_mutated_minimal_cif(mutated)
        assert excinfo.value.code == "INVALID_CIF"


# ==========================================================================
# C-07 / real fixtures (Section 23): six real, publicly deposited PDB
# entries (never a hand-authored synthetic file), downloaded verbatim and
# documented in tests/fixtures/receptor_materialization/*/PROVENANCE.json
# - origin URL, retrieval date, SHA-256 of the untouched original, and
# (where applicable) the exact, listed edit producing the `_trimmed.cif`
# derivative actually fed to Gemmi. Every checksum/size below is the real
# digest/length of those bytes, never a placeholder.
# ==========================================================================

_FIXTURES_ROOT = Path(__file__).parent / "fixtures" / "receptor_materialization"


def _real_fixture_bytes(subdir: str, filename: str) -> bytes:
    return (_FIXTURES_ROOT / subdir / filename).read_bytes()


def _real_fixture_materialize(
    *, pdbid: str, raw_bytes: bytes, resolved_model: int, resolved_chains,
    model_basis: str = "only-model-present", unaddressed: str = "preserve", dispositions=(),
):
    protein_id = f"protein-{pdbid.lower()}"
    selection_id = f"sel-{pdbid.lower()}"
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    inspection_id = compute_inspection_id(
        parser_name="gemmi", parser_version="0.7.5", protein_input_id=protein_id,
        raw_checksum=raw_sha, raw_format="mmcif",
    )
    protein_input = ProteinInput(
        id=protein_id, name=pdbid,
        acquisition=AcquisitionRecord(
            method="uploaded", acquired_at=_CP2_FIXED_TIMESTAMP,
            raw_artifact=RawArtifact(path=pdbid, format="mmcif", checksum=raw_sha),
        ),
    )
    report = ReceptorInspectionReport(
        inspection_id=inspection_id, inspection_schema_version="1.0", inspection_profile_version="1.0",
        protein_input_id=protein_id, raw_checksum=raw_sha, raw_format_declared="mmcif",
        structure_format="mmcif", parser=ParserProvenance(name="gemmi", version="0.7.5"),
        selection_capability="full", models=(ModelDescriptor(model_number=resolved_model),), assemblies=(),
        entities=(), chains=(), altloc_observations=(), occupancy_observations=(), missing_residues=(),
        missing_atoms=(), disulfide_bonds=(), covalent_connections=(), metal_coordinations=(),
        non_polymer_components=(), explicit_hydrogens_present=False, explicit_hydrogen_count=0,
        unavailable_categories=(), warnings=(),
    )
    policy = ReceptorSelectionPolicy(
        schema_version="1.0", selection_id=selection_id, protein_input_id=protein_id,
        inspection_id=inspection_id, raw_checksum_observed=raw_sha, declared_by="s",
        declared_at=_CP2_FIXED_TIMESTAMP,
    )
    resolution = ResolvedReceptorSelection(
        schema_version="1.0", resolved_selection_id=selection_id, policy_selection_id=selection_id,
        protein_input_id=protein_id, inspection_id=inspection_id, raw_checksum=raw_sha,
        structure_format="mmcif", parser=ParserProvenance(name="gemmi", version="0.7.5"),
        resolved_model=resolved_model, model_resolution_basis=model_basis, resolved_assembly=None,
        resolved_chains=resolved_chains, resolved_component_dispositions=dispositions,
        resolved_at=_CP2_FIXED_TIMESTAMP,
    )
    # MINOR-2 (adversarial review 20261125): real YAML-encoded UTF-8
    # bytes of the exact four 020 documents just built above - never a
    # fixed repeated-hex placeholder.
    records = (
        _real_record_snapshot(kind="protein", id=protein_id, model=protein_input, schema_version=None),
        _real_record_snapshot(kind="inspection", id=inspection_id, model=report, schema_version="1.0"),
        _real_record_snapshot(kind="selection", id=selection_id, model=policy, schema_version="1.0"),
        _real_record_snapshot(kind="resolution", id=selection_id, model=resolution, schema_version="1.0"),
    )
    source_context = build_source_context(
        protein_input=protein_input, inspection_report=report, policy=policy,
        resolved_selection=resolution, raw_size_bytes=len(raw_bytes), records=records,
    )
    return materialize_receptor_cif021(
        source_context=source_context, resolved_selection=resolution,
        unaddressed_components=unaddressed, raw_bytes=raw_bytes,
    )


def _remove_dispositions(pairs, classification):
    return tuple(
        ResolvedComponentDisposition(label_asym_id=asym, ccd_code=ccd, classification=classification, disposition="remove")
        for asym, ccd in pairs
    )


def test_real_fixture_5i55_rejects_missing_parent_ccd_closure_row():  # T021-147, real honest negative (governance addendum 2026-11-24 §3.1)
    # 5I55 is a selenomethionine (MSE) phasing construct: _pdbx_struct_mod_residue
    # names parent_comp_id='MET', but the real deposition's own _chem_comp
    # never carries a MET row (MET is never physically instantiated - only
    # MSE is). The frozen REFERENCED_CCD_CLOSURE rule requires a real
    # _chem_comp row for every closure member, including a *preserved*
    # parent_comp_id - "sem nova busca CCD" forbids fabricating one, so the
    # only correct outcome is a declared rejection, never a silent pass.
    raw_bytes = _real_fixture_bytes("5i55", "5I55_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "eba9584da11b29537c0ec30f23fa01fd27ad5ccc96ce8649450eb457530b9567"
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="5I55", raw_bytes=raw_bytes, resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        )
    assert excinfo.value.code == "INVALID_CIF"
    assert "MET" in str(excinfo.value)


def test_real_fixture_5i55_covale_connection_identity_basis_from_real_data():  # T021-090/141, real connection resolution in isolation
    # Proves the real covale1 connection's IdentityBasis/SymmetryClass
    # independent of the (unrelated) chem_comp-closure rejection above -
    # the connection resolver itself is exercised against real tokens.
    raw_bytes = _real_fixture_bytes("5i55", "5I55_trimmed.cif")
    dom = parse_receptor_cif_dom021(raw_bytes)
    from molecular.receptor_parsing import (
        _build_atom_observations, _build_connection_rows, _build_entity_type_lookup, _build_symmetry_operator_tables,
    )
    entity_type_by_id = _build_entity_type_lookup(dom)
    atoms = _build_atom_observations(dom, entity_type_by_id)
    atoms_in_model = tuple(a for a in atoms if a.model == 1)
    tables = _build_symmetry_operator_tables(dom)
    raw_connections = _build_connection_rows(dom)
    # Every atom is retained (chain A is the structure's only polymer and
    # the only chain selected) - a direct, real atom-decision vector.
    from molecular.receptor_materialization import AtomDecision, compute_occurrence_key, _build_occurrence_identity
    atom_decisions_by_ordinal = {
        atom.ordinal: AtomDecision(
            ordinal=atom.ordinal, atom_id=atom.atom_id,
            occurrence_key=compute_occurrence_key(_build_occurrence_identity(atom)),
            retained=True, reason="selected-asym",
        )
        for atom in atoms
    }
    decisions = resolve_connection_decisions(
        source_context_key="a" * 64, atoms_in_model=atoms_in_model,
        atom_decisions_by_ordinal=atom_decisions_by_ordinal, raw_connections=raw_connections, tables=tables,
    )
    conn_by_id = {d.id: d for d in decisions}
    assert conn_by_id["covale1"].action == "preserve"
    # T021-141: the real deposition declares ptnr1_symmetry=ptnr2_symmetry=
    # '1_555' with no _symmetry_equiv/_space_group_symop tables present -
    # the pdbx-1_555-convention recognized without fabricating an operator.
    assert conn_by_id["covale1"].identity_basis == ("pdbx-1_555-convention", "pdbx-1_555-convention")
    assert conn_by_id["covale1"].symmetry_class == "both-identity"


def test_real_fixture_1pfe_rejects_hydrog_nonidentity_symmetry_gate():  # T021-144/147, real negative gate
    raw_bytes = _real_fixture_bytes("1pfe", "1PFE_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "e0653ce8e25e4ef8cc5e37b08d6a4f6cab19eb6928e18e462a3a91f83139dc73"
    dispositions = (
        _remove_dispositions([("C", "CL")], "other-non-polymer")
        + _remove_dispositions([("D", "QUI"), ("E", "QUI")], "other-non-polymer")
        + _remove_dispositions([("F", "HOH"), ("G", "HOH")], "water")
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="1PFE", raw_bytes=raw_bytes, resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
            dispositions=dispositions,
        )
    assert excinfo.value.code == "UNSUPPORTED_SYMMETRY"


def test_real_fixture_1pfe_anisotrop_field_agreement_against_real_gemmi_tokens():  # R-CP2-02, native Gemmi proof
    # 1PFE's real _atom_site_anisotrop declares pdbx_label_seq_id,
    # pdbx_label_alt_id, pdbx_auth_seq_id/comp_id/asym_id/atom_id and
    # type_symbol - exactly the fields the expanded
    # _ANISOTROP_LABEL_AGREEMENT_COLUMNS mapping now checks, several of
    # them (alt_id, auth_*) never exercised by the full pipeline (which
    # rejects this fixture earlier, at the unrelated symmetry gate). This
    # proves the new mapping against real Gemmi-decoded tokens directly.
    raw_bytes = _real_fixture_bytes("1pfe", "1PFE_trimmed.cif")
    dom = parse_receptor_cif_dom021(raw_bytes)
    from molecular.receptor_parsing import _build_category_tables
    from molecular.receptor_materialization import _validate_anisotrop_field_agreement, _validate_anisotrop_tensor_row

    tables = _build_category_tables(dom)
    atom_site_table = tables["_atom_site"]
    anisotrop_table = tables["_atom_site_anisotrop"]
    assert anisotrop_table.row_count > 0

    atom_site_id_to_ordinal = {atom_site_table.value("id", i): i for i in range(atom_site_table.row_count)}
    present_columns = frozenset(anisotrop_table.columns.keys())

    # Every real row genuinely agrees with its own referenced real atom -
    # the expanded mapping must never false-positive on self-consistent
    # real deposition data.
    for row_index in range(anisotrop_table.row_count):
        _validate_anisotrop_tensor_row("_atom_site_anisotrop", anisotrop_table, row_index, present_columns)
        atom_site_ordinal = atom_site_id_to_ordinal[anisotrop_table.value("id", row_index)]
        _validate_anisotrop_field_agreement(
            "_atom_site_anisotrop", anisotrop_table, row_index, atom_site_table, atom_site_ordinal, present_columns,
        )

    # Corrupting one real row's pdbx_label_seq_id against its own
    # referenced real atom must now be caught - mutating the genuinely
    # Gemmi-decoded columns dict directly, never a hand-typed DTO.
    mutated_columns = dict(anisotrop_table.columns)
    original_seq_ids = mutated_columns["pdbx_label_seq_id"]
    mutated_columns["pdbx_label_seq_id"] = ("99999",) + original_seq_ids[1:]
    mutated_table = anisotrop_table._replace(columns=mutated_columns)
    atom_site_ordinal = atom_site_id_to_ordinal[mutated_table.value("id", 0)]
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _validate_anisotrop_field_agreement(
            "_atom_site_anisotrop", mutated_table, 0, atom_site_table, atom_site_ordinal, present_columns,
        )
    assert excinfo.value.code == "INVALID_CIF"


def test_real_fixture_3dg1_positive_materialization_with_real_special_symmetry():  # T021-147/158
    raw_bytes = _real_fixture_bytes("3dg1", "3DG1_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "49926dfc5f524634bcc8e5c7b23aba352ce0ac32431f3621b02e022b267ebf58"
    result = _real_fixture_materialize(
        pdbid="3DG1", raw_bytes=raw_bytes, resolved_model=1,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
    )
    assert len(result.plan.atom_decisions) == 41
    assert all(d.retained for d in result.plan.atom_decisions)
    cat_by_name = {d.category: d for d in result.plan.category_decisions}
    assert cat_by_name["_pdbx_struct_special_symmetry"].action == "guard_then_omit"
    assert "special-position-annotations-omitted" in result.plan.plan.warnings
    # R-CP2-01: the real deposition's one HOH special-position annotation
    # (label_asym_id=B, auth_seq_id=7, no label_seq_id - a non-polymer
    # water) resolves to exactly one real, retained atom (its single
    # oxygen) - never a fabricated/approximate count.
    assert result.plan.special_positions.source_annotation_count == 1
    assert result.plan.special_positions.retained_annotation_count == 1
    assert result.plan.special_positions.retained_unique_atom_count == 1


def test_real_fixture_3dg1_special_position_rejects_contradicting_real_component():  # R-CP2-01 residual, native Gemmi proof
    # The real 3DG1 special-position row names auth_comp_id='HOH' for the
    # same real residue (label_asym_id=B, auth_seq_id=7) the positive test
    # above resolves against. Mutating that one genuinely Gemmi-decoded
    # value to a contradicting component must now refuse - proving the
    # fix against real tokens, not only a hand-built DTO.
    raw_bytes = _real_fixture_bytes("3dg1", "3DG1_trimmed.cif")
    dom = parse_receptor_cif_dom021(raw_bytes)
    from molecular.receptor_parsing import _build_atom_observations, _build_category_tables, _build_entity_type_lookup
    from molecular.receptor_materialization import (
        build_materialization_plan, compute_special_position_summary, MaterializationExecutionError,
    )

    entity_type_by_id = _build_entity_type_lookup(dom)
    atoms = _build_atom_observations(dom, entity_type_by_id)
    atoms_by_ordinal = {a.ordinal: a for a in atoms}
    resolution = _cp2_resolution().model_copy(update={
        "resolved_chains": (ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
    })
    plan = build_materialization_plan(
        source_context=_cp2_source_context(), resolved_selection=resolution,
        unaddressed_components="preserve", atoms=atoms,
    )
    atom_decisions_by_ordinal = {d.ordinal: d for d in plan.atom_decisions}
    tables = _build_category_tables(dom)

    # Positive control: the real, unmutated row resolves exactly as the
    # full-pipeline test above already proves (1/1/1).
    real_summary = compute_special_position_summary(
        categories=tables, atoms_by_ordinal=atoms_by_ordinal, atom_decisions_by_ordinal=atom_decisions_by_ordinal,
    )
    assert (
        real_summary.source_annotation_count, real_summary.retained_annotation_count,
        real_summary.retained_unique_atom_count,
    ) == (1, 1, 1)

    special_table = tables["_pdbx_struct_special_symmetry"]
    mutated_columns = dict(special_table.columns)
    mutated_columns["auth_comp_id"] = ("XXX",)
    mutated_table = special_table._replace(columns=mutated_columns)
    mutated_tables = dict(tables, _pdbx_struct_special_symmetry=mutated_table)
    with pytest.raises(MaterializationExecutionError) as excinfo:
        compute_special_position_summary(
            categories=mutated_tables, atoms_by_ordinal=atoms_by_ordinal,
            atom_decisions_by_ordinal=atom_decisions_by_ordinal,
        )
    assert excinfo.value.code == "INVALID_CIF"


def test_real_fixture_2jof_nmr_selects_exact_model_not_first():  # T021-149/162, real multi-model NMR
    raw_bytes = _real_fixture_bytes("nmr_2jof", "2JOF_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "837023fd1b0fc1bf5676a24fcc56f97c50346e6d5871ea65f1c6d76d98144c9b"
    result = _real_fixture_materialize(
        pdbid="2JOF", raw_bytes=raw_bytes, resolved_model=3,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=3),),
        model_basis="explicitly-selected",
    )
    assert len(result.plan.atom_decisions) == 7952  # every real atom_site row, across all 28 models
    assert "other-models-excluded" in result.plan.plan.warnings
    # None of the 27 other real conformers' atoms are retained.
    retained_count = sum(1 for d in result.plan.atom_decisions if d.retained)
    assert retained_count == 284


def test_real_fixture_7dwu_em_positive_materialization():  # T021-149, real cryo-EM deposition
    raw_bytes = _real_fixture_bytes("em_7dwu", "7DWU_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "3da1fed528cee1e0c4db53b47f0155aceaf012bd9a334d0f8219929eefa22e8e"
    result = _real_fixture_materialize(
        pdbid="7DWU", raw_bytes=raw_bytes, resolved_model=1,
        resolved_chains=(
            ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),
            ResolvedChainSelection(label_asym_id="D", label_entity_id="2", model_number=1),
            ResolvedChainSelection(label_asym_id="E", label_entity_id="3", model_number=1),
        ),
    )
    retained_count = sum(1 for decision in result.plan.atom_decisions if decision.retained)
    assert retained_count > 0
    cat_by_name = {d.category: d for d in result.plan.category_decisions}
    assert "_pdbx_unobs_or_zero_occ_residues" in cat_by_name


def test_real_fixture_1a2p_ncs_given_rows_resolved_from_real_deposition():  # T021-150-154, real NCS operator values
    raw_bytes = _real_fixture_bytes("ncs_1a2p", "1A2P_trimmed.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "7a6f3d3e0f958d6be34a4b28fe869d024b3cdadf409d821b70dcde6a68b53431"
    dom = parse_receptor_cif_dom021(raw_bytes)
    ncs = dom.categories["struct_ncs_oper"]
    assert ncs.row_count == 2
    assert [raw_cif_null_to_optional_str(ncs.get(i, "code")) for i in range(2)] == ["given", "given"]

    from molecular.receptor_materialization import RawCategoryTable, _guard_ncs_row  # pure-domain guard, real tokens

    columns = {column: tuple(ncs.get(i, column) for i in range(ncs.row_count)) for column in ncs.columns}
    table = RawCategoryTable(columns=columns)
    for row_index in range(2):
        _guard_ncs_row("_struct_ncs_oper", table, row_index)  # must not raise for either real row


def test_real_fixture_1a2p_full_pipeline_blocked_by_unrelated_real_symmetry_operator():  # honest limitation, documented in PROVENANCE.json
    raw_bytes = _real_fixture_bytes("ncs_1a2p", "1A2P_trimmed.cif")
    dispositions = (
        _remove_dispositions([("D", "ZN"), ("E", "ZN"), ("F", "ZN")], "metal-ion")
        + _remove_dispositions([("G", "HOH"), ("H", "HOH"), ("I", "HOH")], "water")
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="1A2P", raw_bytes=raw_bytes, resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
            dispositions=dispositions,
        )
    assert excinfo.value.code == "UNSUPPORTED_SYMMETRY"  # metalc2 (A-D, ptnr1_symmetry=3_675), not NCS-related


def test_real_fixture_1a2p_ncs_isolated_full_pipeline_reaches_real_ncs_guard():  # MINOR-6 (adversarial review 20261125)
    # §23 lineage allowance: 1A2P_ncs_isolated.cif removes exactly the
    # one real struct_conn row (metalc2, A-D, ptnr1_symmetry='3_675')
    # that blocks 1A2P_trimmed.cif's own full pipeline before it ever
    # reaches _struct_ncs_oper (proven above, that negative is
    # preserved and still tested against 1A2P_trimmed.cif itself,
    # unchanged) - every other real row, including both genuine NCS
    # operators, is untouched. This is the first real-source test that
    # reaches the NCS guard through the full, real production pipeline,
    # not only the isolated guard call.
    raw_bytes = _real_fixture_bytes("ncs_1a2p", "1A2P_ncs_isolated.cif")
    assert hashlib.sha256(raw_bytes).hexdigest() == "e470c25f8f002958955f2d97656b41e90609796d5836a8f7340a030b54d5774d"
    dispositions = (
        _remove_dispositions([("D", "ZN"), ("E", "ZN"), ("F", "ZN")], "metal-ion")
        + _remove_dispositions([("G", "HOH"), ("H", "HOH"), ("I", "HOH")], "water")
    )
    result = _real_fixture_materialize(
        pdbid="1A2P", raw_bytes=raw_bytes, resolved_model=1,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        dispositions=dispositions,
    )
    cat_by_name = {d.category: d for d in result.plan.category_decisions}
    ncs_decision = cat_by_name["_struct_ncs_oper"]
    assert ncs_decision.action == "guard_then_omit"
    assert ncs_decision.kept_row_ordinals == ()
    # Both real deposited operators (id 1/2, code='given') are
    # omitted-audited, never rejected - the frozen rule that 'given'
    # never requires an identity check, proven here against the real
    # production pipeline rather than only the isolated guard function.
    assert ncs_decision.omitted_row_ordinals == (0, 1)
    assert ncs_decision.source_rows_key is not None


def test_raw_vs_quoted_null_marker_distinction_is_preserved():  # T021-041
    # A bare, unquoted '.'/'?' is a real CIF null; Gemmi's own raw=True
    # category access never de-quotes a value, so a *quoted* '.'/'?'
    # string (gemmi.cif.as_string() strips the quote marks but leaves the
    # content) remains the literal text "." / "?" after cooking - the
    # caller must tell these apart by whether the token was quoted in the
    # source, not merely by comparing the decoded string to '.'/'?' again.
    text = "data_x\nloop_\n_x.a\n_x.b\n. '.'\n"
    doc = gemmi.cif.read_string(text)
    block = doc.sole_block()
    raw = block.get_mmcif_category("_x.", raw=True)
    assert raw["a"][0] == "."  # unquoted null marker, raw token is the bare dot
    assert raw["b"][0] == "'.'"  # quoted literal string, raw token keeps its quotes
    # The null check must run on the *raw* (still-quoted) token, never on an
    # already as_string()-decoded one - decoding a quoted "'.'" first would
    # strip the very quote marks that distinguish it from a real null,
    # collapsing both to the same bare "." and losing the distinction.
    assert raw_cif_null_to_optional_str(raw["a"][0]) is None
    non_null = raw_cif_null_to_optional_str(raw["b"][0])
    assert non_null == "'.'"  # still quoted - correctly not treated as null
    assert gemmi.cif.as_string(non_null) == "."  # decode only after the null check confirms a real token


def test_decoded_view_cooks_quoted_identifiers_and_multiline_operator_expressions():  # governance addendum 2026-11-24 §3.4
    # The Checkpoint 2 adapter boundary builds two views from one real
    # Gemmi DOM: `raw_columns` (the literal source token, untouched - a
    # quoted string keeps its quote marks, a multiline operator
    # expression keeps its semicolon delimiters) and `columns` (the
    # *decoded* view every lookup/identity computation reads - a real
    # null collapses to None, a quoted non-null token is Gemmi-decoded to
    # its cooked content, and a quoted null-look-alike like `'.'` decodes
    # to the literal string "." rather than ever being treated as null).
    # This must hold for ordinary identifiers (`_entity.type`) and for
    # symmetry operator expressions, including a genuine multiline
    # (semicolon-delimited) one - not merely the single quoted-dot case
    # already proven above at the raw Gemmi primitive level.
    text = (
        "data_x\n"
        "loop_\n"
        "_entity.id\n"
        "_entity.type\n"
        "1 'polymer'\n"
        "2 non-polymer\n"
        "loop_\n"
        "_symmetry_equiv.id\n"
        "_symmetry_equiv.pos_as_xyz\n"
        "1 'x,-y,-z'\n"
        "2\n"
        ";x,y,z\n"
        ";\n"
        "3 .\n"
        "4 '.'\n"
    )
    dom = parse_receptor_cif_dom021(text.encode("utf-8"))

    from molecular.receptor_parsing import _build_category_tables, _build_entity_type_lookup, _build_symmetry_operator_tables

    entity_type_by_id = _build_entity_type_lookup(dom)
    # A quoted entity type token is Gemmi-decoded (quotes stripped) before
    # the lowercase/vocabulary check, exactly like an unquoted one.
    assert entity_type_by_id == {"1": "polymer", "2": "non-polymer"}

    operators = _build_symmetry_operator_tables(dom)
    assert operators.symmetry_equiv == {
        "1": "x,-y,-z",  # quoted single-line expression, decoded (quotes stripped)
        "2": "x,y,z",    # genuine multiline (semicolon-delimited) expression, decoded
        "3": None,       # real, unquoted CIF null
        "4": ".",        # quoted null-look-alike - a genuine token, never None
    }

    tables = _build_category_tables(dom)
    symmetry_table = tables["_symmetry_equiv"]
    # The decoded view never retains quote marks or semicolon delimiters.
    assert symmetry_table.columns["pos_as_xyz"] == ("x,-y,-z", "x,y,z", None, ".")
    # The raw view preserves the exact literal source tokens, quote marks
    # and semicolon delimiters intact - never collapsed or de-quoted.
    assert symmetry_table.raw_columns["pos_as_xyz"] == (
        "'x,-y,-z'", ";x,y,z\n;", ".", "'.'",
    )


def test_loss_audit_raw_bytes_unchanged_and_every_omission_hashed():  # T021-088
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    raw_bytes_copy = bytes(raw_bytes)
    result = materialize_receptor_cif021(
        source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )
    assert raw_bytes == raw_bytes_copy  # the adapter never mutates the RAW bytes it was handed
    for decision in result.plan.category_decisions:
        if decision.action in ("omit", "guard_then_omit", "filter"):
            assert decision.source_rows_key is not None  # every real/omitted category's rows are hashed, never a null audit


def test_output_verification_rejects_mutated_token_before_commit():  # T021-089
    decision = CategoryDecision(
        category="_atom_site", action="filter", kept_row_ordinals=(0,), omitted_row_ordinals=(),
        preserved_tags=("id", "cartn_x"), source_rows_key="1" * 64,
    )
    output_categories = {"atom_site": {"id": ["REAL_ID"], "cartn_x": ["1.0"]}}
    from molecular.receptor_parsing import ParsedCifDom021, RawCifCategory, _verify_output_reparse
    mutated = ParsedCifDom021(
        category_names=("atom_site",),
        categories={"atom_site": RawCifCategory(name="atom_site", row_count=1, columns={"id": ("CHANGED_ID",), "cartn_x": ("NaN",)})},
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_test",
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _verify_output_reparse(
            category_decisions=(decision,), entry_id="tbmp_test", block_name="tbmp_test",
            output_categories=output_categories, reparsed=mutated,
        )
    assert excinfo.value.code == "INVALID_OUTPUT"
    assert excinfo.value.phase == "verify"  # R-CP2-03: never 'plan' - this is the post-serialize verify step


def test_output_verification_rejects_entirely_unplanned_extra_category():  # R-CP2-03
    # The previous verifier only ever reasoned about categories a
    # CategoryDecision *named* - a category present in the reparsed
    # output that no decision mentions at all (never decided upon,
    # whether fabricated by the writer or leaked from elsewhere) slipped
    # through entirely unnoticed. The closed expected universe ("entry"
    # plus every category with a real decided, nonempty table) must
    # reject any category outside it.
    decision = CategoryDecision(
        category="_atom_site", action="filter", kept_row_ordinals=(0,), omitted_row_ordinals=(),
        preserved_tags=("id", "cartn_x"), source_rows_key="1" * 64,
    )
    output_categories = {"atom_site": {"id": ["REAL_ID"], "cartn_x": ["1.0"]}}
    from molecular.receptor_parsing import ParsedCifDom021, RawCifCategory, _verify_output_reparse
    reparsed_with_extra = ParsedCifDom021(
        category_names=("atom_site", "unplanned_category"),
        categories={
            "atom_site": RawCifCategory(name="atom_site", row_count=1, columns={"id": ("REAL_ID",), "cartn_x": ("1.0",)}),
            "unplanned_category": RawCifCategory(name="unplanned_category", row_count=1, columns={"x": ("1",)}),
        },
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_test",
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _verify_output_reparse(
            category_decisions=(decision,), entry_id="tbmp_test", block_name="tbmp_test",
            output_categories=output_categories, reparsed=reparsed_with_extra,
        )
    assert excinfo.value.code == "INVALID_OUTPUT"
    assert excinfo.value.phase == "verify"
    assert "unplanned_category" in str(excinfo.value)

    # The exact same reparse, minus the unplanned category, must pass -
    # proving the new check is additive, never stricter than necessary.
    reparsed_without_extra = ParsedCifDom021(
        category_names=("atom_site",),
        categories={"atom_site": reparsed_with_extra.categories["atom_site"]},
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_test",
    )
    _verify_output_reparse(
        category_decisions=(decision,), entry_id="tbmp_test", block_name="tbmp_test",
        output_categories=output_categories, reparsed=reparsed_without_extra,
    )


def test_output_verification_rejects_unplanned_entry_tag_and_wrong_block_name():  # R-CP2-03 residual
    # The previous `_entry` check only ever confirmed row count and id -
    # an extra, never-decided _entry tag passed unnoticed alongside a
    # correct id, and ParsedCifDom021 carried no block name at all, so
    # the generated block identity (tbmp_<plan_key>) was never verified
    # against the real reparsed block, only _entry.id.
    decision = CategoryDecision(category="_entry", action="generate", generated_tags=("id",))
    output_categories = {"entry": {"id": ["tbmp_real"]}}
    from molecular.receptor_parsing import ParsedCifDom021, RawCifCategory, _verify_output_reparse

    reparsed_with_extra_tag = ParsedCifDom021(
        category_names=("entry",),
        categories={"entry": RawCifCategory(name="entry", row_count=1, columns={"id": ("tbmp_real",), "unplanned": ("x",)})},
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_real",
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _verify_output_reparse(
            category_decisions=(decision,), entry_id="tbmp_real", block_name="tbmp_real",
            output_categories=output_categories, reparsed=reparsed_with_extra_tag,
        )
    assert excinfo.value.code == "INVALID_OUTPUT"
    assert excinfo.value.phase == "verify"
    assert "unplanned" in str(excinfo.value)

    reparsed_correct = ParsedCifDom021(
        category_names=("entry",),
        categories={"entry": RawCifCategory(name="entry", row_count=1, columns={"id": ("tbmp_real",)})},
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_real",
    )
    # The same, correct reparse passes - the new tag-closure check is
    # additive, never stricter than the single real "id" tag _entry ever
    # declares.
    _verify_output_reparse(
        category_decisions=(decision,), entry_id="tbmp_real", block_name="tbmp_real",
        output_categories=output_categories, reparsed=reparsed_correct,
    )

    reparsed_wrong_block = ParsedCifDom021(
        category_names=("entry",),
        categories={"entry": RawCifCategory(name="entry", row_count=1, columns={"id": ("tbmp_real",)})},
        parser_name="gemmi", parser_version="0.7.5", block_name="tbmp_corrupted",
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _verify_output_reparse(
            category_decisions=(decision,), entry_id="tbmp_real", block_name="tbmp_real",
            output_categories=output_categories, reparsed=reparsed_wrong_block,
        )
    assert excinfo.value.code == "INVALID_OUTPUT"
    assert excinfo.value.phase == "verify"
    assert "tbmp_corrupted" in str(excinfo.value)


def test_real_fixture_provenance_manifests_match_actual_file_hashes():  # T021-162
    import json
    for subdir, filenames in [
        ("5i55", ["5I55.cif", "5I55_trimmed.cif"]),
        ("1pfe", ["1PFE.cif", "1PFE_trimmed.cif"]),
        ("3dg1", ["3DG1.cif", "3DG1_trimmed.cif"]),
        ("nmr_2jof", ["2JOF.cif", "2JOF_trimmed.cif"]),
        ("em_7dwu", ["7DWU.cif", "7DWU_trimmed.cif"]),
        ("ncs_1a2p", ["1A2P.cif", "1A2P_trimmed.cif"]),
    ]:
        manifest = json.loads((_FIXTURES_ROOT / subdir / "PROVENANCE.json").read_text(encoding="utf-8"))
        for filename in filenames:
            real_bytes = (_FIXTURES_ROOT / subdir / filename).read_bytes()
            recorded = manifest["files"][filename]
            assert hashlib.sha256(real_bytes).hexdigest() == recorded["sha256"], (subdir, filename)
            assert len(real_bytes) == recorded["size_bytes"], (subdir, filename)


def test_real_fixture_originals_carry_removed_categories_outside_the_catalogue():  # governance addendum 2026-11-24 §3.5
    # Each trimmed fixture's documented `categories_removed` (PROVENANCE.json)
    # is verified directly against the real, untouched original deposition's
    # own bytes - never taken on the manifest's word alone: every removed
    # category must genuinely be present in the original, genuinely absent
    # from the trimmed derivative, genuinely fall outside the frozen
    # 94-category catalogue (the actual, real reason the brief requires
    # rejecting it), and every *other* category's row count must be
    # identical between original and trimmed - proving the edit removed
    # exactly the documented whole categories and touched nothing else.
    import json
    from molecular.receptor_materialization import _cat_def_for

    for subdir, original, trimmed in [
        ("5i55", "5I55.cif", "5I55_trimmed.cif"),
        ("1pfe", "1PFE.cif", "1PFE_trimmed.cif"),
        ("3dg1", "3DG1.cif", "3DG1_trimmed.cif"),
        ("nmr_2jof", "2JOF.cif", "2JOF_trimmed.cif"),
        ("em_7dwu", "7DWU.cif", "7DWU_trimmed.cif"),
        ("ncs_1a2p", "1A2P.cif", "1A2P_trimmed.cif"),
    ]:
        manifest = json.loads((_FIXTURES_ROOT / subdir / "PROVENANCE.json").read_text(encoding="utf-8"))
        removed = manifest["files"][trimmed]["categories_removed"]
        original_dom = parse_receptor_cif_dom021(_real_fixture_bytes(subdir, original))
        trimmed_dom = parse_receptor_cif_dom021(_real_fixture_bytes(subdir, trimmed))

        removed_canonical = {category.lstrip("_") for category in removed}
        for category in removed:
            canonical = category.lstrip("_")
            assert canonical in original_dom.category_names, (subdir, category, "missing from real original")
            assert canonical not in trimmed_dom.category_names, (subdir, category, "still present after trim")
            assert _cat_def_for(category) is None, (subdir, category, "unexpectedly inside the pinned catalogue")

        assert set(original_dom.category_names) - set(trimmed_dom.category_names) == removed_canonical, subdir
        assert set(trimmed_dom.category_names) <= set(original_dom.category_names), subdir
        # R-CP2-04 (architect completion receipt §4): a matching row count
        # alone does not establish unchanged *content* - compare every
        # unremoved category's actual raw tokens, column by column, row by
        # row, against the real original bytes; only a whole-category
        # removal is ever an authorized edit.
        for category in trimmed_dom.category_names:
            assert (
                trimmed_dom.categories[category].columns == original_dom.categories[category].columns
            ), (subdir, category, "an unremoved category's real token content diverged between original and trimmed")


def test_materialize_receptor_cif021_rejects_raw_over_16mib_before_gemmi_parses():  # Section 4: CP2's own 16 MiB ceiling
    oversized = b"data_x\n#\n" + b"#" * (MAX_CIF_RAW_ARTIFACT_SIZE_BYTES + 1)
    assert len(oversized) > MAX_CIF_RAW_ARTIFACT_SIZE_BYTES
    # MAJOR-7 (adversarial review 20261125): the public 021 boundary
    # raises the typed taxonomy, never the raw receptor_parsing.py
    # exception class directly.
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="OVERSIZED", raw_bytes=oversized, resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        )
    assert excinfo.value.code == "LIMIT_EXCEEDED"
    assert excinfo.value.phase == "raw"


def test_materialize_receptor_cif021_accepts_raw_at_exactly_16mib_size_gate():  # boundary: == limit passes the size gate itself
    # Padding comment lines keep this syntactically valid-enough CIF to
    # reach the real parser after the size gate - it is expected to fail
    # later (malformed structure), proving only that the *size* check
    # itself does not reject a file at exactly the limit.
    header = b"data_x\n"
    padding_len = MAX_CIF_RAW_ARTIFACT_SIZE_BYTES - len(header) - 1
    at_limit = header + b"#" * padding_len + b"\n"
    assert len(at_limit) == MAX_CIF_RAW_ARTIFACT_SIZE_BYTES
    with pytest.raises(Exception) as excinfo:
        _real_fixture_materialize(
            pdbid="ATLIMIT", raw_bytes=at_limit, resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        )
    assert not isinstance(excinfo.value, CifStructuralLimitExceededError)  # never the size gate itself at exactly the limit


def test_materialize_receptor_cif021_translates_raw_and_parse_failures_to_021_taxonomy():  # MAJOR-7, native proof
    # §16/brief §5: every failure from this public 021 boundary must be
    # the typed taxonomy (code/phase/cause) - never a raw
    # receptor_parsing.py exception class (CompressedRawContentError,
    # InvalidCifEncodingError, MultipleDataBlocksError,
    # ReceptorParseFailureError, MaterializationAdapterError) leaking
    # through untranslated.
    chains = (ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),)

    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(pdbid="GZ", raw_bytes=b"\x1f\x8b" + b"junk", resolved_model=1, resolved_chains=chains)
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "raw")

    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="BOM", raw_bytes=b"\xef\xbb\xbfdata_x\n", resolved_model=1, resolved_chains=chains,
        )
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "raw")
    assert isinstance(excinfo.value.__cause__, InvalidCifEncodingError)

    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="TWOBLOCKS", raw_bytes=b"data_a\n_x.y 1\ndata_b\n_x.y 2\n", resolved_model=1, resolved_chains=chains,
        )
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "parse")
    assert isinstance(excinfo.value.__cause__, MultipleDataBlocksError)

    with pytest.raises(MaterializationExecutionError) as excinfo:
        _real_fixture_materialize(
            pdbid="BADSYNTAX", raw_bytes=b"data_x\nloop_\n_x.a\n_x.b\n1\n", resolved_model=1, resolved_chains=chains,
        )
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "parse")
    assert isinstance(excinfo.value.__cause__, ReceptorParseFailureError)

    atom_references_missing_entity = _MINIMAL_CIF.replace(
        "ATOM 1 C CA . ALA A E1 1 A 1 ? 1 1.000 2.000 3.000 1.00 10.00",
        "ATOM 1 C CA . ALA A E_MISSING 1 A 1 ? 1 1.000 2.000 3.000 1.00 10.00",
        1,
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _materialize_mutated_minimal_cif(atom_references_missing_entity)
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")
    assert isinstance(excinfo.value.__cause__, MaterializationAdapterError)


def test_materialize_receptor_cif021_quoted_null_look_alike_symmetry_not_real_null():  # MAJOR-3, native Gemmi proof
    # conn1's real ptnr1_symmetry="1_555" (both-identity, preserved in
    # the baseline end-to-end test above, K>0 since chain A is
    # selected) is mutated to a *quoted* "'?'" - real Gemmi 0.7.5
    # decodes this to the literal, non-null string "?", never collapsed
    # back to a real null by the resolver (the previous bug would have
    # read this as "one-null"/a merely absent operator). At K>0 any
    # endpoint with insufficient proof refuses outright
    # (UNSUPPORTED_SYMMETRY) - a quoted "?" must trigger exactly that
    # refusal, never be silently tolerated as if ptnr1 were truly null.
    assert "conn1 disulf A ALA 1 CA 1_555 A ALA 1 N 1_555" in _MINIMAL_CIF
    mutated = _MINIMAL_CIF.replace(
        "conn1 disulf A ALA 1 CA 1_555 A ALA 1 N 1_555", "conn1 disulf A ALA 1 CA '?' A ALA 1 N 1_555", 1,
    )
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _materialize_mutated_minimal_cif(mutated)
    assert excinfo.value.code == "UNSUPPORTED_SYMMETRY"

    # The pure-domain K=0 test above already proves the non-refusal
    # (unsupported-discarded, not an exception) half of this same fix
    # when both endpoints are genuinely unretained.


def test_materialize_receptor_cif021_source_context_parser_mismatch_is_identity_mismatch():  # MAJOR-7, native proof
    # The installed/running engine is present and pin-correct; a
    # source_context.parser metadata disagreement is an identity
    # problem, never "no engine available" (ENGINE_UNAVAILABLE).
    source_context = _cp2_source_context().model_copy(
        update={"parser": ParserProvenance(name="gemmi", version="9.9.9")}
    )
    with pytest.raises(MaterializationConfigurationError) as excinfo:
        materialize_receptor_cif021(
            source_context=source_context, resolved_selection=_cp2_resolution(),
            unaddressed_components="preserve", raw_bytes=_MINIMAL_CIF.encode("utf-8"),
        )
    assert excinfo.value.code == "IDENTITY_MISMATCH"


def test_materialize_receptor_cif021_engine_absent_raises_clean_configuration_error():  # Section 3: C-04
    # A fresh subprocess with gemmi genuinely blocked from import (never a
    # module already successfully imported in this process) - proves the
    # module itself tolerates import failure and raises a clean
    # ENGINE_UNAVAILABLE, never a raw ImportError/AttributeError.
    script = (
        "import sys\n"
        "sys.modules['gemmi'] = None\n"
        "sys.path.insert(0, r'" + str(Path(__file__).resolve().parents[1] / "src") + "')\n"
        "import molecular.receptor_parsing as rp\n"
        "from molecular.receptor_materialization import MaterializationConfigurationError\n"
        "try:\n"
        "    rp.parse_receptor_cif_dom021(b'data_x')\n"
        "except MaterializationConfigurationError as e:\n"
        "    print('OK', e.code)\n"
        "except Exception as e:\n"
        "    print('WRONG', type(e).__name__, e)\n"
        "else:\n"
        "    print('NO_RAISE')\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=30)
    assert result.stdout.strip() == "OK ENGINE_UNAVAILABLE", (result.stdout, result.stderr)


def test_receptor_parsing_module_import_itself_never_touches_gemmi():  # Section 3 (addendum 2026-11-24 §3.3): genuine late import
    # Merely importing `molecular.receptor_parsing` must never attempt
    # `import gemmi` - only calling an actual entry point (020's
    # `parse_receptor_raw` or a 021 entry point) does. A fresh subprocess
    # (gemmi never already imported in this process) inspects the
    # module's own lazy-import bookkeeping before and after the first
    # real call, proving the ordering directly rather than merely that a
    # blocked import is tolerated.
    script = (
        "import sys\n"
        "sys.path.insert(0, r'" + str(Path(__file__).resolve().parents[1] / "src") + "')\n"
        "import molecular.receptor_parsing as rp\n"
        "assert rp._GEMMI_IMPORT_ATTEMPTED is False, 'module import itself must not trigger import gemmi'\n"
        "assert rp.gemmi is None, 'gemmi must stay unbound until an entry point actually needs it'\n"
        "try:\n"
        "    rp.parse_receptor_cif_dom021(b'data_x')\n"
        "except Exception:\n"
        "    pass\n"
        "assert rp._GEMMI_IMPORT_ATTEMPTED is True, 'entry point call must trigger the real import gemmi'\n"
        "assert rp.gemmi is not None\n"
        "print('OK')\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=30)
    assert result.stdout.strip() == "OK", (result.stdout, result.stderr)


def test_materialize_receptor_cif021_engine_version_mismatch_raises(monkeypatch):  # Section 3: C-04
    import molecular.receptor_parsing as rp
    monkeypatch.setattr(rp.gemmi, "__version__", "9.9.9")
    with pytest.raises(Exception) as excinfo:
        _real_fixture_materialize(
            pdbid="VERSIONMISMATCH", raw_bytes=_real_fixture_bytes("3dg1", "3DG1_trimmed.cif"), resolved_model=1,
            resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        )
    assert excinfo.value.code == "ENGINE_VERSION"


_INTERRUPTION_BOUNDARIES = (
    "gemmi.cif.read_string",
    "build_materialization_plan",
    "resolve_connection_decisions",
    "compute_category_decisions",
    "serialize_cif_document021",
    "reparse_and_extract_cif_dom021",
    "_verify_output_reparse",
)


def _patch_interruption_boundary(monkeypatch, boundary: str, raiser) -> None:
    import molecular.receptor_materialization as rm
    import molecular.receptor_parsing as rp
    rp._ensure_gemmi_imported()  # real gemmi must already be bound before patching its submodule
    if boundary == "gemmi.cif.read_string":
        monkeypatch.setattr(rp.gemmi.cif, "read_string", raiser)
    elif boundary in ("build_materialization_plan", "resolve_connection_decisions", "compute_category_decisions"):
        monkeypatch.setattr(rm, boundary, raiser)
    else:
        monkeypatch.setattr(rp, boundary, raiser)


@pytest.mark.parametrize("boundary", _INTERRUPTION_BOUNDARIES)
@pytest.mark.parametrize("exception_cls", [KeyboardInterrupt, SystemExit])
def test_materialize_receptor_cif021_preserves_interruption_instance_at_every_boundary(monkeypatch, boundary, exception_cls):  # MINOR-3 (adversarial review 20261125)
    # §20/brief §9: KeyboardInterrupt/SystemExit must propagate as the
    # exact same instance from every one of the 7 real boundaries this
    # pipeline calls into - monkeypatching only the owning namespace to
    # inject the failure, never to fabricate a success. The previous
    # proof of this (narrow except clauses, never a broad
    # except Exception/BaseException) was only ever demonstrated by the
    # independent reviewer's own scripts; this is the permanent,
    # repository-resident version, separately for each class and
    # boundary (14 combinations total).
    injected = exception_cls(7) if exception_cls is SystemExit else exception_cls()

    def raiser(*args, **kwargs):
        raise injected

    _patch_interruption_boundary(monkeypatch, boundary, raiser)
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    try:
        materialize_receptor_cif021(
            source_context=_cp2_source_context(), resolved_selection=_cp2_resolution(),
            unaddressed_components="preserve", raw_bytes=raw_bytes,
        )
    except BaseException as caught:  # noqa: B036 - deliberately asserting identity of KI/SystemExit itself
        assert caught is injected, (boundary, exception_cls, caught)
        if exception_cls is SystemExit:
            assert caught.code == 7
    else:
        pytest.fail(f"expected {exception_cls.__name__} to propagate from {boundary!r}")


# ==========================================================================
# Increment 021 CP2 - focal residual corrections (task
# 021-CHECKPOINT2-FOCAL-RESIDUAL-CORRECTIONS, 29/11/2026): permanent,
# repository-resident native proofs for FR-01..FR-06. Every case below
# runs the real public `materialize_receptor_cif021` with real Gemmi
# 0.7.5, real RAW bytes (literal minimal CIF or a real deposition,
# mutated only in memory) and the four real 020 document snapshots - no
# success mock, no patched production function.
# ==========================================================================


def _fr_sub(old: str, new: str, text: str = _MINIMAL_CIF) -> str:
    assert old in text, old
    return text.replace(old, new, 1)


def _fr_refusal(text: str):
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _materialize_mutated_minimal_cif(text)
    return excinfo.value


def _fr_output_cell(result, category: str, tag: str):
    """Raw (still-quoted) tokens of one output column, read back with an
    independent real Gemmi parse of the written bytes."""

    block = gemmi.cif.read_string(result.output_bytes.decode("utf-8")).sole_block()
    return list(block.get_mmcif_category(f"_{category}.", raw=True)[tag])


_FR_MET_ATOM = "ATOM 5 S SD . MET B E2 1 B 1 ? 1 9.000 9.000 9.000 1.00 12.00"
_FR_ATOM1_TAIL = "A 1 ? 1 1.000 2.000 3.000 1.00 10.00"


def _fr_with_water(row: str) -> str:
    text = _fr_sub("E2 polymer", "E2 polymer\nE4 water")
    text = _fr_sub("A E1\nB E2", "A E1\nB E2\nW E4", text)
    text = _fr_sub("MET 'L-peptide linking'", "MET 'L-peptide linking'\nHOH non-polymer", text)
    return _fr_sub(_FR_MET_ATOM, _FR_MET_ATOM + "\n" + row, text)


# --- FR-02 (MAJOR-7): indistinguishable occurrence, typed refusal ---------


def test_fr02_occurrence_without_label_or_auth_seq_is_typed_invalid_cif_plan():  # FR-02 / MAJOR-7
    from pydantic import ValidationError as PydanticValidationError

    text = _fr_with_water("HETATM 10 O O . HOH W E4 . W ? ? 1 5.000 5.000 5.000 1.00 20.00")
    error = _fr_refusal(text)
    assert error.code == "INVALID_CIF"
    assert error.phase == "plan"
    assert isinstance(error.__cause__, MaterializationAdapterError)
    assert error.__cause__.code == "INVALID_CIF"
    assert not isinstance(error, PydanticValidationError)
    assert "neither a label_seq_id nor an auth_seq_id" in str(error)


@pytest.mark.parametrize(
    "row,label",
    [
        ("HETATM 10 O O . HOH W E4 . W 52 ? 1 5.000 5.000 5.000 1.00 20.00", "auth-only"),
        ("HETATM 10 O O . HOH W E4 '.' W ? ? 1 5.000 5.000 5.000 1.00 20.00", "quoted-dot-label-seq"),
        ("HETATM 10 O O . HOH W E4 . W '?' ? 1 5.000 5.000 5.000 1.00 20.00", "quoted-q-auth-seq"),
    ],
)
def test_fr02_distinguishable_occurrences_still_accepted(row, label):  # FR-02 / MAJOR-7 controls
    # A real auth_seq_id alone distinguishes the occurrence; a *quoted*
    # '.'/'?' is a genuine token (never collapsed into a CIF null) and so
    # is not caught by the narrow guard either. Its literal survives.
    result = _materialize_mutated_minimal_cif(_fr_with_water(row))
    water = {d.atom_id: d for d in result.plan.atom_decisions}["10"]
    assert water.retained is True
    if label == "quoted-dot-label-seq":
        assert _fr_output_cell(result, "atom_site", "label_seq_id")[-1] == "'.'"
    if label == "quoted-q-auth-seq":
        assert _fr_output_cell(result, "atom_site", "auth_seq_id")[-1] == "'?'"


def test_fr02_label_seq_only_occurrence_accepted():  # FR-02 control: label_seq_id alone
    text = _fr_sub("ATOM 1 C CA . ALA A E1 1 A 1 ?", "ATOM 1 C CA . ALA A E1 1 A ? ?")
    result = _materialize_mutated_minimal_cif(text)
    assert {d.atom_id: d for d in result.plan.atom_decisions}["1"].retained is True


# --- FR-03 (MAJOR-2): raw numeric grammar, permanent public cases ---------


@pytest.mark.parametrize(
    "tail,case_id",
    [
        ("A 1 ? 1 1.000 2.000 3.000 '1.00' 10.00", "occupancy-single-quoted"),
        ('A 1 ? 1 1.000 2.000 3.000 "1.00" 10.00', "occupancy-double-quoted"),
        ("A 1 ? 1 1.000 2.000 3.000\n;1.00\n;\n10.00", "occupancy-multiline"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00 '10.00'", "b-single-quoted"),
        ('A 1 ? 1 1.000 2.000 3.000 1.00 "10.00"', "b-double-quoted"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00\n;10.00\n;", "b-multiline"),
        ("A 1 ? 1 1.000 2.000 3.000 '?' 10.00", "occupancy-quoted-null-lookalike"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00 '.'", "b-quoted-null-lookalike"),
        ("A 1 ? 1 1_000 2.000 3.000 1.00 10.00", "coordinate-underscore"),
        ("A 1 ? 1 1.2(4)e3 2.000 3.000 1.00 10.00", "coordinate-su-before-exponent"),
        ("A 1 ? 1 1.000 2.000 3.000 -0.50 10.00", "occupancy-negative"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00 1_0", "b-underscore"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00 nan", "b-nan"),
        ("A 1 ? 1 1.000 2.000 3.000 inf 10.00", "occupancy-inf"),
    ],
)
def test_fr03_atom_site_numeric_malformed_or_quoted_refused(tail, case_id):  # FR-03 / MAJOR-2
    error = _fr_refusal(_fr_sub(_FR_ATOM1_TAIL, tail))
    assert (error.code, error.phase) == ("INVALID_CIF", "plan"), case_id


@pytest.mark.parametrize(
    "tail,column,expected_token,case_id",
    [
        ("A 1 ? 1 1.000 2.000 3.000 ? .", "occupancy", "?", "real-null-occupancy-and-b"),
        ("A 1 ? 1 1.000 2.000 3.000 0.00 10.00", "occupancy", "0.00", "zero-occupancy"),
        ("A 1 ? 1 -1.000 +2.000 3.0e0 1.00 10.00", "cartn_y", "+2.000", "signed-and-exponent-coordinates"),
        ("A 1 ? 1 1.000(3) 2.000 3.000 1.00 10.00", "cartn_x", "1.000(3)", "standard-uncertainty"),
        ("A 1 ? 1 1.000 2.000 3.000 1.00 1.2E+1", "b_iso_or_equiv", "1.2E+1", "b-signed-exponent"),
    ],
)
def test_fr03_atom_site_numeric_valid_tokens_preserved(tail, column, expected_token, case_id):  # FR-03 / MAJOR-2
    result = _materialize_mutated_minimal_cif(_fr_sub(_FR_ATOM1_TAIL, tail))
    assert {d.atom_id: d for d in result.plan.atom_decisions}["1"].retained is True
    # Literal source token written unchanged - never re-formatted.
    assert _fr_output_cell(result, "atom_site", column)[0] == expected_token, case_id


def _fr_with_formal_charge(first_value: str) -> str:
    text = _fr_sub("_atom_site.B_iso_or_equiv\n", "_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n")
    lines = []
    seen_first = False
    for line in text.split("\n"):
        if line.startswith("ATOM "):
            line = f"{line} {first_value if not seen_first else '?'}"
            seen_first = True
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("token", ["?", ".", "0", "-1", "+1", "01", "-2"])
def test_fr03_formal_charge_valid_integer_or_real_null_preserved(token):  # FR-03 / MAJOR-2
    # Integer type [+-]?[0-9]+ or a real null: no chemical range or
    # charge calculation, and no canonical-spelling restriction (+1/01).
    result = _materialize_mutated_minimal_cif(_fr_with_formal_charge(token))
    assert {d.atom_id: d for d in result.plan.atom_decisions}["1"].retained is True
    assert _fr_output_cell(result, "atom_site", "pdbx_formal_charge")[0] == token


@pytest.mark.parametrize("token", ["'1'", '"1"', "1.5", "1.0", "abc", "1_0", "'?'", "١"])
def test_fr03_formal_charge_quoted_float_or_non_integer_refused(token):  # FR-03 / MAJOR-2
    text = _fr_with_formal_charge(token)
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _materialize_mutated_minimal_cif(text)
    # Non-ASCII digits are refused either by the frozen integer grammar
    # (plan) or earlier by Gemmi itself (parse) - always INVALID_CIF.
    assert excinfo.value.code == "INVALID_CIF"
    assert excinfo.value.phase in (("plan",) if token != "١" else ("plan", "parse"))


def _fr_1a2p_materialize(text: str):
    dispositions = (
        _remove_dispositions([("D", "ZN"), ("E", "ZN"), ("F", "ZN")], "metal-ion")
        + _remove_dispositions([("G", "HOH"), ("H", "HOH"), ("I", "HOH")], "water")
    )
    return _real_fixture_materialize(
        pdbid="1A2P", raw_bytes=text.encode("utf-8"), resolved_model=1,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        dispositions=dispositions,
    )


_FR_NCS_ROW1 = (
    "1 given ? 0.757790 0.647480 0.080780 0.646210 -0.761860 0.044460 0.090330 0.018510 -0.995740 "
    "-58.48021 51.57518 98.15767"
)


def _fr_1a2p_text() -> str:
    text = _real_fixture_bytes("ncs_1a2p", "1A2P_ncs_isolated.cif").decode("utf-8")
    assert _FR_NCS_ROW1 in text
    return text


def _fr_1a2p_first_anisotrop_row(text: str):
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("_atom_site_anisotrop.id"))
    header = []
    index = start
    while lines[index].startswith("_atom_site_anisotrop."):
        header.append(lines[index].strip().split(".", 1)[1])
        index += 1
    return header, lines[index]


@pytest.mark.parametrize(
    "replacement,case_id",
    [
        (_FR_NCS_ROW1.replace("0.757790", "'0.757790'"), "ncs-matrix-single-quoted"),
        (_FR_NCS_ROW1.replace("-58.48021", '"-58.48021"'), "ncs-vector-double-quoted"),
        (_FR_NCS_ROW1.replace("0.757790", "NaN"), "ncs-matrix-nan"),
        (_FR_NCS_ROW1.replace("98.15767", "inf"), "ncs-vector-inf"),
    ],
)
def test_fr03_real_1a2p_quoted_or_nonfinite_ncs_component_refused(replacement, case_id):  # FR-03 / MAJOR-2
    text = _fr_1a2p_text().replace(_FR_NCS_ROW1, replacement, 1)
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _fr_1a2p_materialize(text)
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan"), case_id


def test_fr03_real_1a2p_tensor_quoted_or_nonfinite_refused_and_valid_families_accepted():  # FR-03 / MAJOR-2
    text = _fr_1a2p_text()
    header, row = _fr_1a2p_first_anisotrop_row(text)
    tokens = row.split()
    u11 = header.index("U[1][1]")
    u23 = header.index("U[2][3]")

    # Control: the same real row re-spaced, unquoted - accepted, and the
    # whole real pipeline still reaches the NCS guard.
    accepted = _fr_1a2p_materialize(text.replace(row, " ".join(tokens), 1))
    by_cat = {d.category: d for d in accepted.plan.category_decisions}
    assert by_cat["_struct_ncs_oper"].action == "guard_then_omit"
    assert by_cat["_atom_site_anisotrop"].kept_row_ordinals[:1] == (0,)

    for column_index, bad in ((u11, f"'{tokens[u11]}'"), (u23, f'"{tokens[u23]}"'), (u11, "NaN")):
        mutated = list(tokens)
        mutated[column_index] = bad
        with pytest.raises(MaterializationExecutionError) as excinfo:
            _fr_1a2p_materialize(text.replace(row, " ".join(mutated), 1))
        assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan"), bad

    # The B family of the same frozen tensor rule: renaming the six real
    # U tags to B[i][j] (one consistent family) is accepted; a quoted B
    # component is refused exactly like a quoted U component.
    b_text = text
    for ij in ("[1][1]", "[2][2]", "[3][3]", "[1][2]", "[1][3]", "[2][3]"):
        b_text = b_text.replace(f"_atom_site_anisotrop.U{ij} ", f"_atom_site_anisotrop.B{ij} ", 1)
    b_accepted = _fr_1a2p_materialize(b_text)
    assert {d.category: d for d in b_accepted.plan.category_decisions}["_atom_site_anisotrop"].action == "filter"
    mutated = list(tokens)
    mutated[u11] = f"'{tokens[u11]}'"
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _fr_1a2p_materialize(b_text.replace(row, " ".join(mutated), 1))
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")


# --- FR-05 (MINOR-5 / O-2): special-position context on real 3DG1 ---------

_FR_3DG1_MODEL_LINE = "_pdbx_struct_special_symmetry.PDB_model_num   1 "
_FR_3DG1_SEQ_LINE = "_pdbx_struct_special_symmetry.label_seq_id    . "
_FR_3DG1_WATER8 = "HETATM 41 O O   . HOH B 2 . ? 3.536  1.874  3.265 1.00 37.16 ? 8 HOH A O   1 \n"
# In-memory second model rows (new atom id 42), copied from the real
# deposited water rows 40/41 with pdbx_PDB_model_num=2 - only to obtain a
# genuinely present, excluded model for the zero-overlap control.
_FR_3DG1_MODEL2_WATER7 = "HETATM 42 O O   . HOH B 2 . ? 16.644 2.271  8.365 0.50 33.57 ? 7 HOH A O   2 \n"
_FR_3DG1_MODEL2_WATER8 = "HETATM 42 O O   . HOH B 2 . ? 3.536  1.874  3.265 1.00 37.16 ? 8 HOH A O   2 \n"


def _fr_3dg1_text() -> str:
    text = _real_fixture_bytes("3dg1", "3DG1_trimmed.cif").decode("utf-8")
    for anchor in (_FR_3DG1_MODEL_LINE, _FR_3DG1_SEQ_LINE, _FR_3DG1_WATER8):
        assert anchor in text
    return text


def _fr_3dg1_counts(text: str, dispositions=()):
    result = _real_fixture_materialize(
        pdbid="3DG1", raw_bytes=text.encode("utf-8"), resolved_model=1,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
        dispositions=dispositions,
    )
    summary = result.plan.special_positions
    return result, (summary.source_annotation_count, summary.retained_annotation_count, summary.retained_unique_atom_count)


def _fr_3dg1_model(token: str, text: str = None) -> str:
    text = _fr_3dg1_text() if text is None else text
    return text.replace(_FR_3DG1_MODEL_LINE, f"_pdbx_struct_special_symmetry.PDB_model_num   {token} ", 1)


@pytest.mark.parametrize("token", ["1", "01", "+1", "?", "."])
def test_fr05_special_position_model_valid_spellings_and_null(token):  # FR-05 / MINOR-5
    result, counts = _fr_3dg1_counts(_fr_3dg1_model(token))
    assert counts == (1, 1, 1)
    assert "special-position-annotations-omitted" in result.plan.plan.warnings


@pytest.mark.parametrize("token", ["'1'", '"1"', "0", "-1", "1.0", "abc", "1_0"])
def test_fr05_special_position_model_quoted_or_non_positive_refused(token):  # FR-05 / MINOR-5
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _fr_3dg1_counts(_fr_3dg1_model(token))
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")


def test_fr05_special_position_model_absent_from_source_refused():  # FR-05 / O-2
    # Single-model 3DG1 annotated model 2: an informed model no
    # _atom_site row declares is an unresolvable context, never a
    # "known excluded model" silently giving 1/0/0.
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _fr_3dg1_counts(_fr_3dg1_model("2"))
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")
    assert "names a model that no _atom_site row declares" in str(excinfo.value)


def test_fr05_special_position_matching_context_in_present_excluded_model_is_zero_overlap():  # FR-05 / O-2
    text = _fr_3dg1_text().replace(_FR_3DG1_WATER8, _FR_3DG1_WATER8 + _FR_3DG1_MODEL2_WATER7, 1)
    # Annotation for model 2: the named residue (B/HOH auth 7) really
    # exists in model 2, which M (model 1) excludes -> resolved, 1/0/0.
    _, counts = _fr_3dg1_counts(_fr_3dg1_model("2", text))
    assert counts == (1, 0, 0)
    # Same multi-model RAW, annotation for model 1 -> still 1/1/1.
    _, counts = _fr_3dg1_counts(text)
    assert counts == (1, 1, 1)


def test_fr05_special_position_present_model_without_named_residue_refused():  # FR-05 / O-2
    # Model 2 exists (water auth 8 only) but the named residue (auth 7)
    # is not in it: a similar residue in model 1 never satisfies the
    # informed model field.
    text = _fr_3dg1_text().replace(_FR_3DG1_WATER8, _FR_3DG1_WATER8 + _FR_3DG1_MODEL2_WATER8, 1)
    with pytest.raises(MaterializationExecutionError) as excinfo:
        _fr_3dg1_counts(_fr_3dg1_model("2", text))
    assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")
    assert "of its declared model" in str(excinfo.value)


@pytest.mark.parametrize("altloc,expected", [("Z", None), ("'?'", None), ("?", (1, 1, 1)), (".", (1, 1, 1))])
def test_fr05_special_position_altloc_unknown_refused_null_accepted(altloc, expected):  # FR-05 / MINOR-5
    text = _fr_3dg1_text().replace(
        _FR_3DG1_SEQ_LINE, _FR_3DG1_SEQ_LINE + f"\n_pdbx_struct_special_symmetry.label_alt_id    {altloc} ", 1,
    )
    if expected is None:
        with pytest.raises(MaterializationExecutionError) as excinfo:
            _fr_3dg1_counts(text)
        assert (excinfo.value.code, excinfo.value.phase) == ("INVALID_CIF", "plan")
    else:
        _, counts = _fr_3dg1_counts(text)
        assert counts == expected


def test_fr05_special_position_removed_component_is_zero_overlap():  # FR-05: removed-component control preserved
    _, counts = _fr_3dg1_counts(
        _fr_3dg1_text(), dispositions=_remove_dispositions([("B", "HOH")], "water"),
    )
    assert counts == (1, 0, 0)


# --- FR-01 (MAJOR-5 / T021-072): retained branched atoms vs scheme/list ----

_FR_SCHEME_COLUMNS = (
    "asym_id", "entity_id", "mon_id", "num", "pdb_asym_id", "pdb_mon_id", "pdb_seq_num", "auth_seq_num", "pdb_ins_code",
)
_FR_BRANCH_LIST = "E3 1 NAG\nE3 2 BMA"
_FR_BRANCH_LINK = "1 E3 2 BMA C1 O1 1 NAG O4 HO4"
_FR_BRANCH_SCHEME = "C E3 NAG 1 C NAG 1 1 ?\nC E3 BMA 2 C BMA 2 2 ?"
_FR_BRANCH_ATOMS = (("NAG", "1", "NAG", "?"), ("BMA", "2", "BMA", "?"))


def _fr_branched_text(
    branch_list, branch_link, branch_scheme, atoms=_FR_BRANCH_ATOMS,
    scheme_columns=_FR_SCHEME_COLUMNS, with_auth_comp=True,
):
    """`_MINIMAL_CIF` plus one real-shaped branched entity E3 (chain C):
    `atoms` are (label_comp_id, auth_seq_id, auth_comp_id, ins_code)
    per HETATM row; `_atom_site.auth_comp_id` is a real source column
    (also given to every pre-existing ATOM row, equal to its label
    component) unless `with_auth_comp=False`."""

    text = _fr_sub("E2 polymer", "E2 polymer\nE3 branched")
    text = _fr_sub("A E1\nB E2", "A E1\nB E2\nC E3", text)
    text = _fr_sub(
        "MET 'L-peptide linking'",
        "MET 'L-peptide linking'\nNAG 'D-saccharide, beta linking'\nBMA 'D-saccharide, beta linking'\n"
        "MAN 'D-saccharide, alpha linking'",
        text,
    )
    if with_auth_comp:
        text = _fr_sub("_atom_site.B_iso_or_equiv\n", "_atom_site.B_iso_or_equiv\n_atom_site.auth_comp_id\n", text)
        text = "\n".join(
            f"{line} {line.split()[5]}" if line.startswith("ATOM ") else line for line in text.split("\n")
        )
    rows = []
    for index, (comp, auth_seq, auth_comp, ins) in enumerate(atoms):
        row = f"HETATM {20 + index} C C1 . {comp} C E3 . C {auth_seq} {ins} 1 {6 + index}.000 6.000 6.000 1.00 20.00"
        rows.append(f"{row} {auth_comp}" if with_auth_comp else row)
    anchor = _FR_MET_ATOM + (" MET" if with_auth_comp else "")
    text = _fr_sub(anchor, anchor + "\n" + "\n".join(rows), text)
    blocks = [
        "_pdbx_entity_branch.entity_id E3\n_pdbx_entity_branch.type oligosaccharide\n#",
        "loop_\n_pdbx_entity_branch_list.entity_id\n_pdbx_entity_branch_list.num\n_pdbx_entity_branch_list.comp_id\n"
        + branch_list + "\n#",
    ]
    if branch_link is not None:
        blocks.append(
            "loop_\n" + "\n".join(f"_pdbx_entity_branch_link.{column}" for column in (
                "link_id", "entity_id", "entity_branch_list_num_1", "comp_id_1", "atom_id_1", "leaving_atom_id_1",
                "entity_branch_list_num_2", "comp_id_2", "atom_id_2", "leaving_atom_id_2",
            )) + "\n" + branch_link + "\n#"
        )
    blocks.append(
        "loop_\n" + "\n".join(f"_pdbx_branch_scheme.{column}" for column in scheme_columns) + "\n" + branch_scheme + "\n#"
    )
    return text + "\n".join(blocks) + "\n"


def _fr_branched_accepts(text):
    result = _materialize_mutated_minimal_cif(text)
    decisions = {d.atom_id: d for d in result.plan.atom_decisions}
    assert decisions["20"].retained is True and decisions["21"].retained is True
    return result, {d.category: d for d in result.plan.category_decisions}


def test_fr01_native_valid_branch_kept_whole():  # FR-01 / T021-072-074 positive
    _, by_cat = _fr_branched_accepts(_fr_branched_text(_FR_BRANCH_LIST, _FR_BRANCH_LINK, _FR_BRANCH_SCHEME))
    assert by_cat["_pdbx_entity_branch_list"].kept_row_ordinals == (0, 1)
    assert by_cat["_pdbx_entity_branch_link"].kept_row_ordinals == (0,)
    assert by_cat["_pdbx_branch_scheme"].kept_row_ordinals == (0, 1)


def test_fr01_native_declared_unobserved_monomer_and_coordinate_free_leaving_atoms_accepted():  # FR-01
    text = _fr_branched_text(
        _FR_BRANCH_LIST + "\nE3 3 MAN", _FR_BRANCH_LINK + "\n2 E3 3 MAN C1 O1 2 BMA O3 HO3",
        _FR_BRANCH_SCHEME + "\nC E3 MAN 3 C MAN 3 3 ?",
    )
    _, by_cat = _fr_branched_accepts(text)
    assert by_cat["_pdbx_entity_branch_list"].kept_row_ordinals == (0, 1, 2)
    assert by_cat["_pdbx_entity_branch_link"].kept_row_ordinals == (0, 1)
    assert by_cat["_pdbx_branch_scheme"].kept_row_ordinals == (0, 1, 2)


def test_fr01_native_absent_branch_link_is_unavailability_not_invention():  # FR-01 / T021-073
    result, by_cat = _fr_branched_accepts(_fr_branched_text(_FR_BRANCH_LIST, None, _FR_BRANCH_SCHEME))
    assert "_pdbx_entity_branch_link" not in by_cat
    assert "_pdbx_entity_branch_link" not in result.output_bytes.decode("utf-8")


@pytest.mark.parametrize(
    "branch_list,branch_link,branch_scheme,atoms,case_id",
    [
        # Reviewer counterexample 1: list and scheme coherent with each
        # other (1=BMA, 2=NAG) but swapped against the real atoms.
        ("E3 1 BMA\nE3 2 NAG", "1 E3 2 NAG C1 O1 1 BMA O4 HO4", "C E3 BMA 1 C BMA 1 1 ?\nC E3 NAG 2 C NAG 2 2 ?",
         _FR_BRANCH_ATOMS, "list-and-scheme-swapped-vs-atoms"),
        # Reviewer counterexample 2: list/scheme correct, atom component
        # contradicts the scheme row its locator selects.
        (_FR_BRANCH_LIST, _FR_BRANCH_LINK, _FR_BRANCH_SCHEME,
         (("BMA", "1", "BMA", "?"), ("NAG", "2", "NAG", "?")), "atom-component-contradicts-scheme"),
        # pdb_mon_id (-> auth_comp_id) contradicts the atom's real auth_comp_id.
        (_FR_BRANCH_LIST, _FR_BRANCH_LINK, "C E3 NAG 1 C NDG 1 1 ?\nC E3 BMA 2 C BMA 2 2 ?",
         _FR_BRANCH_ATOMS, "pdb-mon-id-contradicts-auth-comp-id"),
    ],
)
def test_fr01_native_component_contradictions_refused(branch_list, branch_link, branch_scheme, atoms, case_id):  # FR-01
    error = _fr_refusal(_fr_branched_text(branch_list, branch_link, branch_scheme, atoms))
    assert (error.code, error.phase) == ("INVALID_CIF", "plan"), case_id
    assert "contradicts the component" in str(error), case_id


@pytest.mark.parametrize(
    "branch_scheme,atoms,case_id",
    [
        # author numbering differs from branch-list num (401/402 vs 1/2)
        ("C E3 NAG 1 C NAG 401 1 ?\nC E3 BMA 2 C BMA 402 2 ?",
         (("NAG", "401", "NAG", "?"), ("BMA", "402", "BMA", "?")), "auth-seq-differs-from-num"),
        # negative and alphanumeric author identifiers, literal match
        ("C E3 NAG 1 C NAG -3 1 ?\nC E3 BMA 2 C BMA 7B 2 ?",
         (("NAG", "-3", "NAG", "?"), ("BMA", "7B", "BMA", "?")), "auth-seq-negative-and-alphanumeric"),
        # legitimate distinct author/label component alias (pdb_mon_id NDG)
        ("C E3 NAG 1 C NDG 1 1 ?\nC E3 BMA 2 C BMA 2 2 ?",
         (("NAG", "1", "NDG", "?"), ("BMA", "2", "BMA", "?")), "auth-comp-alias-distinct-from-label"),
        # informed insertion code agreeing on both sides
        ("C E3 NAG 1 C NAG 1 1 A\nC E3 BMA 2 C BMA 2 2 ?",
         (("NAG", "1", "NAG", "A"), ("BMA", "2", "BMA", "?")), "insertion-code-agrees"),
        # pdb_asym_id real null: only checked when informed
        ("C E3 NAG 1 ? NAG 1 1 ?\nC E3 BMA 2 . BMA 2 2 ?", _FR_BRANCH_ATOMS, "pdb-asym-id-null"),
    ],
)
def test_fr01_native_locator_namespaces_positive(branch_scheme, atoms, case_id):  # FR-01
    _, by_cat = _fr_branched_accepts(_fr_branched_text(_FR_BRANCH_LIST, _FR_BRANCH_LINK, branch_scheme, atoms))
    assert by_cat["_pdbx_branch_scheme"].kept_row_ordinals == (0, 1), case_id


def test_fr01_native_label_component_never_inferred_as_author_component():  # FR-01
    # Without an _atom_site.auth_comp_id column, pdb_mon_id NDG is not
    # compared against label_comp_id NAG (no invented auth component).
    text = _fr_branched_text(
        _FR_BRANCH_LIST, _FR_BRANCH_LINK, "C E3 NAG 1 C NDG 1 1 ?\nC E3 BMA 2 C BMA 2 2 ?", with_auth_comp=False,
    )
    _fr_branched_accepts(text)


def test_fr01_native_microheterogeneity_resolved_by_full_component_key():  # FR-01
    # num 2 declared twice (BMA and MAN variants) sharing one locator:
    # each real atom selects its own (entity,num,mon_id) row - no first match.
    branch_list = "E3 1 NAG\nE3 2 BMA\nE3 2 MAN"
    branch_scheme = _FR_BRANCH_SCHEME + "\nC E3 MAN 2 C MAN 2 2 ?"
    for atoms in (_FR_BRANCH_ATOMS, (("NAG", "1", "NAG", "?"), ("MAN", "2", "MAN", "?"))):
        _, by_cat = _fr_branched_accepts(_fr_branched_text(branch_list, _FR_BRANCH_LINK, branch_scheme, atoms))
        assert by_cat["_pdbx_branch_scheme"].kept_row_ordinals == (0, 1, 2)


@pytest.mark.parametrize(
    "branch_list,branch_scheme,atoms,scheme_columns,message,case_id",
    [
        (_FR_BRANCH_LIST, "C E3 NAG 1\nC E3 BMA 2", _FR_BRANCH_ATOMS, _FR_SCHEME_COLUMNS[:4],
         "declares no pdb_seq_num", "scheme-without-pdb-seq-num-locator"),
        # auth_seq_num (-> pdbx_auth_seq_id) is never an alias of pdb_seq_num
        (_FR_BRANCH_LIST, "C E3 NAG 1 C NAG 501 1 ?\nC E3 BMA 2 C BMA 502 2 ?", _FR_BRANCH_ATOMS, _FR_SCHEME_COLUMNS,
         "matches no '_pdbx_branch_scheme' row", "auth-seq-num-not-aliased"),
        # no numeric normalization of author identifiers ("01" != "1")
        (_FR_BRANCH_LIST, "C E3 NAG 1 C NAG 01 1 ?\nC E3 BMA 2 C BMA 2 2 ?", _FR_BRANCH_ATOMS, _FR_SCHEME_COLUMNS,
         "matches no '_pdbx_branch_scheme' row", "author-id-not-numerically-normalized"),
        (_FR_BRANCH_LIST, "C E3 NAG 1 X NAG 1 1 ?\nC E3 BMA 2 C BMA 2 2 ?", _FR_BRANCH_ATOMS, _FR_SCHEME_COLUMNS,
         "matches no '_pdbx_branch_scheme' row", "pdb-asym-id-contradicts"),
        (_FR_BRANCH_LIST, "C E3 NAG 1 C NAG 1 1 A\nC E3 BMA 2 C BMA 2 2 ?", _FR_BRANCH_ATOMS, _FR_SCHEME_COLUMNS,
         "matches no '_pdbx_branch_scheme' row", "insertion-code-scheme-only"),
        (_FR_BRANCH_LIST, "C E3 NAG 1 C NAG 1 1\nC E3 BMA 2 C BMA 2 2",
         (("NAG", "1", "NAG", "A"), ("BMA", "2", "BMA", "?")), _FR_SCHEME_COLUMNS[:-1],
         "declares no pdb_ins_code", "insertion-code-without-scheme-column"),
        (_FR_BRANCH_LIST, _FR_BRANCH_SCHEME, _FR_BRANCH_ATOMS + (("MAN", "9", "MAN", "?"),), _FR_SCHEME_COLUMNS,
         "matches no '_pdbx_branch_scheme' row", "retained-atom-missing-from-scheme"),
        ("E3 1 NAG\nE3 2 BMA\nE3 3 BMA", _FR_BRANCH_SCHEME + "\nC E3 BMA 3 C BMA 2 3 ?", _FR_BRANCH_ATOMS,
         _FR_SCHEME_COLUMNS, "maps ambiguously", "ambiguous-same-component-two-nums"),
    ],
)
def test_fr01_native_missing_or_ambiguous_mapping_refused(
    branch_list, branch_scheme, atoms, scheme_columns, message, case_id,
):  # FR-01
    text = _fr_branched_text(branch_list, _FR_BRANCH_LINK, branch_scheme, atoms, scheme_columns=scheme_columns)
    error = _fr_refusal(text)
    assert (error.code, error.phase) == ("INVALID_CIF", "plan"), case_id
    assert message in str(error), case_id


def test_fr01_native_original_compound_checks_still_refuse_first():  # FR-01: MAJOR-5 closed checks preserved
    for branch_link, branch_scheme in (
        ("1 E3 9 BMA C1 O1 1 NAG O4 HO4", _FR_BRANCH_SCHEME),
        ("1 E3 2 MAN C1 O1 1 NAG O4 HO4", _FR_BRANCH_SCHEME),
        (_FR_BRANCH_LINK, "C E3 BMA 1 C BMA 1 1 ?\nC E3 NAG 2 C NAG 2 2 ?"),
    ):
        error = _fr_refusal(_fr_branched_text(_FR_BRANCH_LIST, branch_link, branch_scheme))
        assert (error.code, error.phase) == ("INVALID_CIF", "plan")
        assert "does not reference any _pdbx_entity_branch_list" in str(error)


# --- FR-06 (N-A): one source row, one canonical row identity --------------


def _fr_hand_h(payload) -> str:
    """Independent re-implementation of the frozen H (SCHEMAS, Section 13):
    SHA-256 of UTF-8 canonical JSON, sort_keys, compact, non-ASCII kept."""

    import json

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _fr_hand_struct_conn_row_keys(raw_bytes: bytes, source_context_key: str):
    """Hand-written row envelopes for every real `_struct_conn` row, read
    with an independent Gemmi pass (raw tokens, lowercase tags sorted,
    nulls kept as their literal markers), category '_struct_conn'."""

    table = gemmi.cif.read_string(raw_bytes.decode("utf-8")).sole_block().get_mmcif_category("_struct_conn.", raw=True)
    tags = sorted(table)
    row_count = len(table[tags[0]])
    return [
        _fr_hand_h({
            "kind": "receptor-materialization-source-row", "version": "1.0",
            "source_context_key": source_context_key, "category": "_struct_conn", "ordinal": ordinal,
            "tokens": [{"tag": tag.lower(), "token": table[tag][ordinal]} for tag in tags],
        })
        for ordinal in range(row_count)
    ]


def test_fr06_connection_and_category_audit_share_one_struct_conn_row_identity():  # FR-06 / N-A
    raw_bytes = _MINIMAL_CIF.encode("utf-8")
    result = _materialize_mutated_minimal_cif(_MINIMAL_CIF)
    source_context_key = result.plan.plan.source_context_key
    hand_row_keys = _fr_hand_struct_conn_row_keys(raw_bytes, source_context_key)
    assert len(hand_row_keys) == 2
    # ConnectionDecision.row_key == hand-written envelope (category '_struct_conn').
    assert [d.row_key for d in result.plan.connection_decisions] == hand_row_keys
    assert [d.ordinal for d in result.plan.connection_decisions] == [0, 1]
    # ...and == the row inputs of the _struct_conn CategoryDecision's
    # source_rows_key (same RAW, same source_context, ordinal and tokens).
    struct_conn_decision = {d.category: d for d in result.plan.category_decisions}["_struct_conn"]
    assert struct_conn_decision.source_rows_key == _fr_hand_h({
        "kind": "receptor-materialization-source-category", "version": "1.0",
        "source_context_key": source_context_key, "category": "_struct_conn", "rows": hand_row_keys,
    })
    # The legacy un-prefixed namespace is no longer produced anywhere.
    legacy = _fr_hand_h({
        "kind": "receptor-materialization-source-row", "version": "1.0",
        "source_context_key": source_context_key, "category": "struct_conn", "ordinal": 0,
        "tokens": [{"tag": t, "token": v} for t, v in sorted(
            (k.lower(), vals[0]) for k, vals in gemmi.cif.read_string(_MINIMAL_CIF).sole_block()
            .get_mmcif_category("_struct_conn.", raw=True).items()
        )],
    })
    assert legacy not in {d.row_key for d in result.plan.connection_decisions}


def test_fr06_row_identity_preserves_raw_null_markers_and_partner_order():  # FR-06 / N-A
    # Literal '.' vs '?' vs quoted '?' in a K=0 row's ptnr1_symmetry keep
    # distinct row identities (raw tokens hashed, never null-collapsed);
    # swapping the partners changes the tokens and so the identity -
    # partner order is never sorted away.
    base = _fr04_raw_text("T021-170")
    anchor = "conn3 covale B MET 1 SD ? B MET 1 CE 1_555"
    assert anchor in base
    keys = {}
    for label, row in (
        ("real-q", anchor), ("real-dot", "conn3 covale B MET 1 SD . B MET 1 CE 1_555"),
        ("quoted-q", "conn3 covale B MET 1 SD '?' B MET 1 CE 1_555"),
        ("partners-swapped", "conn3 covale B MET 1 CE 1_555 B MET 1 SD ?"),
    ):
        text = base.replace(anchor, row, 1)
        result = _materialize_mutated_minimal_cif(text)
        hand = _fr_hand_struct_conn_row_keys(text.encode("utf-8"), result.plan.plan.source_context_key)
        assert [d.row_key for d in result.plan.connection_decisions] == hand, label
        assert [d.ordinal for d in result.plan.connection_decisions] == [0, 1, 2], label
        keys[label] = hand[2]
    assert len(set(keys.values())) == 4


# --- FR-04 (MINOR-4 / A42-01): seven reachable IdentityBasis pairs, native -

_FR04_SCENARIOS = {
    # scenario: (ptnr1_symmetry, ptnr2_symmetry, real _symmetry_equiv table present)
    "T021-164": ("1_555", "1_555", False), "T021-166": ("1_555", "?", False),
    "T021-168": ("2_555", "2_555", True), "T021-169": ("2_555", "?", True),
    "T021-170": ("?", "1_555", False), "T021-171": ("?", "2_555", True), "T021-172": ("?", "?", False),
}
_FR04_EXPECTED_BASIS = {
    "T021-164": ("pdbx-1_555-convention", "pdbx-1_555-convention"),
    "T021-166": ("pdbx-1_555-convention", "not-applicable"),
    "T021-168": ("source-operator", "source-operator"),
    "T021-169": ("source-operator", "not-applicable"),
    "T021-170": ("not-applicable", "pdbx-1_555-convention"),
    "T021-171": ("not-applicable", "source-operator"),
    "T021-172": ("not-applicable", "not-applicable"),
}


def _fr04_raw_text(scenario: str) -> str:
    """Real RAW for one pair: `_MINIMAL_CIF` plus a second real chain-B
    atom and a K=0 covale row conn3 between the two chain-B atoms, with
    the pair's symmetry tokens; operator pairs add a real
    `_symmetry_equiv` table (1 x,y,z / 2 -x,-y,z)."""

    symmetry1, symmetry2, with_operators = _FR04_SCENARIOS[scenario]
    text = _fr_sub(_FR_MET_ATOM, _FR_MET_ATOM + "\nATOM 6 C CE . MET B E2 1 B 1 ? 1 9.500 9.000 9.000 1.00 12.00")
    conn2 = "conn2 metalc A CYS 2 SG 1_555 B MET 1 SD 1_555"
    text = _fr_sub(conn2, conn2 + f"\nconn3 covale B MET 1 SD {symmetry1} B MET 1 CE {symmetry2}", text)
    text = _fr_sub("loop_\n_struct_conn_type.id\ndisulf\nmetalc", "loop_\n_struct_conn_type.id\ncovale\ndisulf\nmetalc", text)
    if with_operators:
        text += "loop_\n_symmetry_equiv.id\n_symmetry_equiv.pos_as_xyz\n1 x,y,z\n2 -x,-y,z\n#\n"
    return text


def _fr04_seven_pair_probe(scenario: str) -> dict:
    """Runs the real public pipeline twice over the same RAW bytes and
    the same four real documents: once as parsed, once with every
    category dict and every column dict of the real DOM visited in
    reversed order (an effective in-memory visit permutation - real
    parsing, serialization and output verification still run). Called in
    fresh subprocesses under different PYTHONHASHSEED values."""

    import dataclasses
    import molecular.receptor_parsing as rp

    raw_bytes = _fr04_raw_text(scenario).encode("utf-8")
    original_parse = rp.parse_receptor_cif_dom021
    visit_orders = []

    def permuted_parse(data):
        dom = original_parse(data)
        categories = {}
        for name in reversed(list(dom.categories)):
            category = dom.categories[name]
            categories[name] = dataclasses.replace(
                category, columns={column: category.columns[column] for column in reversed(list(category.columns))},
            )
        visit_orders.append(list(categories))
        return dataclasses.replace(dom, categories=categories, category_names=tuple(reversed(dom.category_names)))

    runs = {}
    for permute in (False, True):
        rp.parse_receptor_cif_dom021 = permuted_parse if permute else original_parse
        try:
            if not permute:
                visit_orders.append(list(original_parse(raw_bytes).categories))
            result = _materialize_mutated_minimal_cif(raw_bytes.decode("utf-8"))
        finally:
            rp.parse_receptor_cif_dom021 = original_parse
        conn3 = [d for d in result.plan.connection_decisions if d.id == "conn3"][0]
        runs["permuted" if permute else "as-parsed"] = {
            "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "identity_basis": list(conn3.identity_basis),
            "conn3_row_key": conn3.row_key,
            "source_context_key": result.plan.plan.source_context_key,
            "connection_decisions_key": result.plan.plan.connection_decisions_key,
            "plan_key": result.plan.plan_key,
            "output_sha256": hashlib.sha256(result.output_bytes).hexdigest(),
            "plan_binding": result.plan.plan.model_dump(mode="json"),
            "connection_decisions": [d.model_dump(mode="json") for d in result.plan.connection_decisions],
            "first_category_visited": visit_orders[-1][0],
        }
    return runs


# Literal goldens, pinned after FR-06 (category '_struct_conn'). Derived
# once from the real pipeline and cross-checked by the independent hand H
# below (row_key from Gemmi raw tokens, connection_decisions_key and
# plan_key from the dumped decisions/binding); derivation recorded in the
# governance report. Different pairs legitimately differ; only seeds and
# visit orders of the *same* pair must share bytes and keys.
_FR04_GOLDENS = {
    "T021-164": {
        "raw_sha256": "5b21a07f4406cda8e000f46a6d2e6e06b87528702f1f4a37584a54d121191d4d",
        "conn3_row_key": "12f8e04bf3b93b615497ada593835d12241401ed6366d00739bb38dac4dfb304",
        "connection_decisions_key": "864c0377bcbc86d5e2babc52fc4605e01cce949c6941248b87a9049cee68ce27",
        "plan_key": "1701162301b53313bc360a9e66593dbd6cecb5467e9040a5040e306f5b24d928",
        "output_sha256": "4a03419721fc1b3c838a171ab8a99c544933b4c9838bb9140ff65281ce6d64cd",
    },
    "T021-166": {
        "raw_sha256": "07936056e068563aa406edb715d01fec88cf511ef620d47ac6dfbb37ca9497ac",
        "conn3_row_key": "2263a70b51be1994bee5282667eec3ddeb116aaded2401b0175f48634db4132d",
        "connection_decisions_key": "c08f5ed3d2b43a49566823d83107d44c1cec7727af857062d32f4f10494a75e0",
        "plan_key": "5106260c36a12a39203754c321ed8dd298e923663f5b8474f99164f8eb4f31e7",
        "output_sha256": "527b31c920eff4d37b0614e8dd835feaac700f83f21d5900aa9033a51013578d",
    },
    "T021-168": {
        "raw_sha256": "d4ea78bf097e666c04110377c3e74857fe4bd92dfc76bba92c567c4a333f0724",
        "conn3_row_key": "5e536462e6e37da20436caad533afa8a91c10a5e55038ee05fdccf0933a936a4",
        "connection_decisions_key": "11421a8cbbafc92a889900888ceb1ef74683021ee9aa8e40124fa44450762a24",
        "plan_key": "d77eb3b9062b6f50bb8d1f0d61ccfdcf3dbd425855a23b1449bc17d39ea3eea4",
        "output_sha256": "fcbdd4e370214c70f5e10a6b542cc0ee6185670b4c234773cdc545ddd6a2218f",
    },
    "T021-169": {
        "raw_sha256": "c16b5904cbe7516e89737acb5b4fc0c96f206e32af010add2983f9e8577409d1",
        "conn3_row_key": "5be9eb9ff8063b2ec479b58228b540b0c7331e093efa1b1622860db9d4582cc9",
        "connection_decisions_key": "82a61e460ffbbeded607551aa2203baba13a89a0b737b1486074e8a5498d3c6b",
        "plan_key": "0621ffdc2597334b5d81fbcba3139d12cfa207d3ab63c847e653843d5fee350d",
        "output_sha256": "d806939e10dd5efbf6961434b8a6971bc572b9a3d224d3313b4cd965f0c3f727",
    },
    "T021-170": {
        "raw_sha256": "fa67f61a99c1400828c345fac596c58f3bbb78ff3ba55e293a5decc77998006a",
        "conn3_row_key": "087e9e74e32346ee3b1af18cc44cb906313bc51c9728fa08e949d3de27184f45",
        "connection_decisions_key": "bc22d8839548cf61684521dcb8f90f703e65f8ad18e93eabbfec3d78238b508c",
        "plan_key": "47761d04fd3b7c9a0b4f15ccb32de31e3845ba0cb3d29b7b41dcf0252342fe63",
        "output_sha256": "b734265b115a93b5c9fd525f347737319da821f0b586d0edf19e983022db56ce",
    },
    "T021-171": {
        "raw_sha256": "e7e91c6250647db3aefda0b2d91223f219dc173b28552c9ebd8de9f275159954",
        "conn3_row_key": "204c43e3d36045498657333ddfecfd5f25592e39feac0c1feb4785f2c8cb1347",
        "connection_decisions_key": "c7548eafed45c8dd8199051d3e5353052115a876849bd6f66bb313f6cbb3fba3",
        "plan_key": "ebf010b57e66eb53af13ac196176a1cba9ac90b42abfb7ed1e75fbf998a25cae",
        "output_sha256": "426627a9f321558b26dadf8e206fdb2dd068f9e4b866f9ec110df44ad1aa9a29",
    },
    "T021-172": {
        "raw_sha256": "f83b22ea0a61ed4be4817fcf6398c2d1ec7c0ccf5d8ba0fa6191f87c9a9eea24",
        "conn3_row_key": "2e03894b30b0c5938f8c3d1d555706c604a8c6ef3cfbdd3b07586adff24f0ed4",
        "connection_decisions_key": "0fc39d51012a92c536b5d7f5724a260e21c322402caef5096b74f7d606b78b4a",
        "plan_key": "90f50c2568042a41a24cac1747715f216bcc69156c81db829ec285552c9dcfce",
        "output_sha256": "0e55a8a0445f0a7d13b571b7817c71b9a2c3b915ea767e5daa70d2eb5ed02c9b",
    },
}


@pytest.mark.parametrize("scenario", sorted(_FR04_SCENARIOS))
def test_fr04_seven_native_pairs_stable_across_seeds_and_visit_permutation(scenario):  # FR-04 / MINOR-4 / T021-164-172
    import json
    import os

    tests_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(os.path.dirname(tests_dir), "src")
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        f"sys.path.insert(0, {tests_dir!r})\n"
        "import test_receptor_parsing as t\n"
        f"print(json.dumps(t._fr04_seven_pair_probe({scenario!r})))\n"
    )
    observed = []
    for seed in ("0", "1", "12345"):
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=120,
            env=dict(os.environ, PYTHONHASHSEED=seed),
        )
        assert completed.returncode == 0, (seed, completed.stderr[-2000:])
        runs = json.loads(completed.stdout.strip().splitlines()[-1])
        # The visit order really changed between the two runs of one process.
        assert runs["as-parsed"]["first_category_visited"] != runs["permuted"]["first_category_visited"]
        observed.extend(runs.values())

    keys = ("raw_sha256", "identity_basis", "conn3_row_key", "source_context_key",
            "connection_decisions_key", "plan_key", "output_sha256")
    first = observed[0]
    for run in observed[1:]:
        assert {k: run[k] for k in keys} == {k: first[k] for k in keys}, scenario
    assert tuple(first["identity_basis"]) == _FR04_EXPECTED_BASIS[scenario]

    # Independent recomputation with the hand-written H.
    raw_bytes = _fr04_raw_text(scenario).encode("utf-8")
    assert first["raw_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    hand_rows = _fr_hand_struct_conn_row_keys(raw_bytes, first["source_context_key"])
    assert first["conn3_row_key"] == hand_rows[2]
    assert [d["row_key"] for d in first["connection_decisions"]] == hand_rows
    assert first["connection_decisions_key"] == _fr_hand_h({
        "kind": "receptor-materialization-connection-decisions", "version": "1.0",
        "source_context_key": first["source_context_key"], "decisions": first["connection_decisions"],
    })
    assert first["plan_binding"]["connection_decisions_key"] == first["connection_decisions_key"]
    assert first["plan_key"] == _fr_hand_h(first["plan_binding"])

    golden = _FR04_GOLDENS[scenario]
    assert first["conn3_row_key"] == golden["conn3_row_key"]
    assert first["connection_decisions_key"] == golden["connection_decisions_key"]
    assert first["plan_key"] == golden["plan_key"]
    assert first["output_sha256"] == golden["output_sha256"]


def test_fr04_seven_native_pairs_have_distinct_plan_keys():  # FR-04: pairs differ, pinned literals
    assert len(_FR04_GOLDENS) == 7
    assert len({g["plan_key"] for g in _FR04_GOLDENS.values()}) == 7
    assert len({g["raw_sha256"] for g in _FR04_GOLDENS.values()}) == 7
    for scenario, golden in _FR04_GOLDENS.items():
        assert golden["raw_sha256"] == hashlib.sha256(_fr04_raw_text(scenario).encode("utf-8")).hexdigest()


# ==========================================================================
# Increment 021 CP2 - adapter validation error correction (task
# 021-CHECKPOINT2-ADAPTER-VALIDATION-ERROR-CORRECTION, R-EMPTY / MAJOR-7,
# 29/11/2026): a real token the frozen NativeId type already refuses
# (SCHEMAS Section 1 - non-empty) is still refused, but now through the
# frozen INVALID_CIF/plan taxonomy instead of an untyped pydantic escape.
# Real public `materialize_receptor_cif021`, real Gemmi 0.7.5, literal
# minimal CIF mutated only in memory.
# ==========================================================================

_REMPTY_ATOM1 = "ATOM 1 C CA . ALA A E1 1 A 1 ? 1"
_REMPTY_MESSAGE = (
    "_atom_site row 0 has a token refused by the atom observation model (Section 6 / SCHEMAS Section 1)"
)


@pytest.mark.parametrize(
    "row,field",
    [
        ("ATOM 1 C CA . '' A E1 1 A 1 ? 1", "ccd"),  # original: label_comp_id single-quoted empty
        ('ATOM 1 C CA . "" A E1 1 A 1 ? 1', "ccd"),  # label_comp_id double-quoted empty
        ("ATOM 1 C CA . ALA '' E1 1 A 1 ? 1", "label_asym_id"),  # representative required NativeId
        ("ATOM 1 C CA . ALA A E1 1 '' 1 ? 1", "auth_asym_id"),  # representative optional NativeId
    ],
    ids=["label_comp_id-single", "label_comp_id-double", "label_asym_id-single", "auth_asym_id-single"],
)
def test_rempty_quoted_empty_native_id_is_typed_invalid_cif_plan(row, field):  # R-EMPTY / MAJOR-7
    from pydantic import ValidationError as PydanticValidationError

    error = _fr_refusal(_fr_sub(_REMPTY_ATOM1, row))
    assert type(error) is MaterializationExecutionError
    assert not isinstance(error, PydanticValidationError)
    assert error.code == "INVALID_CIF"
    assert error.phase == "plan"
    adapter_error = error.__cause__
    assert type(adapter_error) is MaterializationAdapterError
    assert adapter_error.code == "INVALID_CIF"
    validation_error = adapter_error.__cause__
    assert isinstance(validation_error, PydanticValidationError)
    assert [entry["loc"] for entry in validation_error.errors()] == [(field,)]
    # Fixed, bounded public message: never the pydantic dump or CIF values.
    assert str(error) == _REMPTY_MESSAGE
    assert str(adapter_error) == _REMPTY_MESSAGE


@pytest.mark.parametrize(
    "row",
    [
        _REMPTY_ATOM1,  # unchanged baseline
        "ATOM 1 C CA . 'ALA' A E1 1 A 1 ? 1",  # quoted non-empty label_comp_id
        'ATOM 1 C CA . ALA A E1 1 "A" 1 ? 1',  # quoted non-empty auth_asym_id
    ],
    ids=["baseline", "label_comp_id-quoted-nonempty", "auth_asym_id-quoted-nonempty"],
)
def test_rempty_nonempty_native_ids_still_accepted(row):  # R-EMPTY controls
    result = _materialize_mutated_minimal_cif(_fr_sub(_REMPTY_ATOM1, row))
    assert {d.atom_id: d for d in result.plan.atom_decisions}["1"].retained is True


@pytest.mark.parametrize("exception_cls", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_rempty_translation_is_validation_error_only(monkeypatch, exception_cls):  # R-EMPTY narrowness
    # Only pydantic.ValidationError at the AtomObservation constructor is
    # translated; interruptions and any other exception propagate as the
    # exact same instance (no broad except Exception/BaseException).
    import molecular.receptor_materialization as rm

    injected = exception_cls(7) if exception_cls is SystemExit else exception_cls()

    def raiser(*args, **kwargs):
        raise injected

    monkeypatch.setattr(rm, "AtomObservation", raiser)
    try:
        _materialize_mutated_minimal_cif(_MINIMAL_CIF)
    except BaseException as caught:  # noqa: B036 - deliberately asserting identity
        assert caught is injected
    else:
        pytest.fail(f"expected {exception_cls.__name__} to propagate")


# ==========================================================================
# Increment 021, Checkpoint 3: restricted additive audit bridge
# (`materialize_receptor_cif021_with_audit`, brief Section 2.1). Real Gemmi
# 0.7.5 only. Proves: the approved CP2 entry point keeps its signature,
# return shape, values, bytes and refusals; old and new share one pipeline
# with a single RAW parse; the ORIGINAL `_entry.id` token is distinguished
# from the generated `tbmp_<plan_key>`; nothing Gemmi crosses the boundary.
# ==========================================================================

import inspect as _inspect

import molecular.receptor_parsing as _receptor_parsing_module
from molecular.receptor_materialization import AtomObservation as _AtomObservation
from molecular.receptor_parsing import (
    MaterializationAdapterResult,
    MaterializationAuditBridgeResult,
    materialize_receptor_cif021_with_audit,
)


def _bridge_kwargs(text: str = None):
    raw_bytes = (_MINIMAL_CIF if text is None else text).encode("utf-8")
    source_context = _cp2_source_context().model_copy(update={
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "raw_size_bytes": len(raw_bytes),
    })
    return dict(
        source_context=source_context, resolved_selection=_cp2_resolution(),
        unaddressed_components="preserve", raw_bytes=raw_bytes,
    )


def test_cp3_bridge_approved_entry_point_signature_and_shape_unchanged():
    signature = _inspect.signature(materialize_receptor_cif021)
    assert list(signature.parameters) == ["source_context", "resolved_selection", "unaddressed_components", "raw_bytes"]
    assert all(p.kind is _inspect.Parameter.KEYWORD_ONLY for p in signature.parameters.values())
    assert MaterializationAdapterResult._fields == ("plan", "output_bytes", "reparsed")
    assert MaterializationAuditBridgeResult._fields == ("adapter_result", "source_entry_id", "atom_observations")


def test_cp3_bridge_equivalent_to_approved_cp2_result_minimal():
    old = materialize_receptor_cif021(**_bridge_kwargs())
    new = materialize_receptor_cif021_with_audit(**_bridge_kwargs())
    assert isinstance(old, MaterializationAdapterResult)
    assert new.adapter_result.plan == old.plan
    assert new.adapter_result.plan.plan_key == old.plan.plan_key
    assert new.adapter_result.output_bytes == old.output_bytes
    assert new.adapter_result.reparsed == old.reparsed


def test_cp3_bridge_equivalent_to_approved_cp2_result_real_3dg1(monkeypatch):
    captured = {}
    original = _receptor_parsing_module.materialize_receptor_cif021

    def spy(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setitem(globals(), "materialize_receptor_cif021", spy)
    raw_bytes = _real_fixture_bytes("3dg1", "3DG1_trimmed.cif")
    old = _real_fixture_materialize(
        pdbid="3DG1", raw_bytes=raw_bytes, resolved_model=1,
        resolved_chains=(ResolvedChainSelection(label_asym_id="A", label_entity_id="1", model_number=1),),
    )
    new = materialize_receptor_cif021_with_audit(**captured)
    assert new.adapter_result == old
    assert new.source_entry_id == "3DG1"
    assert len(new.atom_observations) == len(old.plan.atom_decisions) == 41


def test_cp3_bridge_parses_raw_once_like_the_approved_path(monkeypatch):
    calls = []
    original = _receptor_parsing_module.parse_receptor_cif_dom021

    def counting(data):
        calls.append(data)
        return original(data)

    monkeypatch.setattr(_receptor_parsing_module, "parse_receptor_cif_dom021", counting)
    kwargs = _bridge_kwargs()
    materialize_receptor_cif021(**kwargs)
    old_calls = list(calls)
    calls.clear()
    result = materialize_receptor_cif021_with_audit(**kwargs)
    assert [c == kwargs["raw_bytes"] for c in old_calls] == [True, False]
    assert [c == kwargs["raw_bytes"] for c in calls] == [True, False]  # RAW once, then only the output reparse
    assert calls[1] == result.adapter_result.output_bytes


def test_cp3_bridge_original_entry_token_distinct_from_generated_entry():
    result = materialize_receptor_cif021_with_audit(**_bridge_kwargs())
    plan_key = result.adapter_result.plan.plan_key
    assert result.source_entry_id == "5XYZ"
    generated = result.adapter_result.reparsed.categories["entry"].get(0, "id")
    assert generated == f"tbmp_{plan_key}" != result.source_entry_id


@pytest.mark.parametrize(
    "replacement,expected",
    [("_entry.id 5XYZ", "5XYZ"), ("_entry.id '5XYZ'", "'5XYZ'"), ("", None)],
    ids=["bare", "quoted-kept-as-raw-token", "absent-category"],
)
def test_cp3_bridge_entry_token_raw_form(replacement, expected):
    text = _MINIMAL_CIF.replace("_entry.id 5XYZ", replacement, 1)
    result = materialize_receptor_cif021_with_audit(**_bridge_kwargs(text))
    assert result.source_entry_id == expected
    assert result.adapter_result == materialize_receptor_cif021(**_bridge_kwargs(text))


@pytest.mark.parametrize("null_token", ["?", "."])
def test_cp3_bridge_null_entry_id_refused_identically_never_reaches_audit(null_token):
    # The approved CP2 catalogue refuses a present `_entry` with a null key;
    # the bridge never turns that into source_entry_id=None.
    text = _MINIMAL_CIF.replace("_entry.id 5XYZ", f"_entry.id {null_token}", 1)
    with pytest.raises(MaterializationExecutionError) as old:
        materialize_receptor_cif021(**_bridge_kwargs(text))
    with pytest.raises(MaterializationExecutionError) as new:
        materialize_receptor_cif021_with_audit(**_bridge_kwargs(text))
    assert (new.value.code, new.value.phase, str(new.value)) == (old.value.code, old.value.phase, str(old.value))


def test_cp3_bridge_observations_are_pure_dtos_aligned_with_decisions():
    result = materialize_receptor_cif021_with_audit(**_bridge_kwargs())
    decisions = result.adapter_result.plan.atom_decisions
    assert all(type(atom) is _AtomObservation for atom in result.atom_observations)
    assert [(a.ordinal, a.atom_id) for a in result.atom_observations] == [(d.ordinal, d.atom_id) for d in decisions]
    assert isinstance(result.atom_observations, tuple)
    for value in (result.source_entry_id, *result.atom_observations):
        assert "gemmi" not in type(value).__module__


@pytest.mark.parametrize(
    "mutation",
    [
        ("1 1.000 2.000 3.000 1.00 10.00", "1 '1.000' 2.000 3.000 1.00 10.00"),
        ("data_5XYZ", "data_5XYZ\nsave_frame\n_x.y 1\nsave_"),
        ("conn2 metalc A CYS 2 SG 1_555 B MET 1 SD 1_555", "conn2 metalc A CYS 2 SG 2_555 B MET 1 SD 1_555"),
    ],
    ids=["quoted-coordinate", "save-frame", "symmetry"],
)
def test_cp3_bridge_refusals_identical_to_approved_path(mutation):
    text = _MINIMAL_CIF.replace(mutation[0], mutation[1], 1)
    assert text != _MINIMAL_CIF
    with pytest.raises(MaterializationExecutionError) as old:
        materialize_receptor_cif021(**_bridge_kwargs(text))
    with pytest.raises(MaterializationExecutionError) as new:
        materialize_receptor_cif021_with_audit(**_bridge_kwargs(text))
    assert (type(new.value), new.value.code, new.value.phase, str(new.value)) == (
        type(old.value), old.value.code, old.value.phase, str(old.value),
    )


def test_cp3_bridge_checksum_refusal_identical_to_approved_path():
    kwargs = _bridge_kwargs()
    kwargs["raw_bytes"] = kwargs["raw_bytes"].replace(b"Doe", b"Roe")
    with pytest.raises(MaterializationConfigurationError) as old:
        materialize_receptor_cif021(**kwargs)
    with pytest.raises(MaterializationConfigurationError) as new:
        materialize_receptor_cif021_with_audit(**kwargs)
    assert (new.value.code, new.value.phase, str(new.value)) == (old.value.code, old.value.phase, str(old.value))
