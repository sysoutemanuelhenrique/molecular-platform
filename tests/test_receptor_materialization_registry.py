"""Increment 021 Checkpoint 3 - records, strict serialization, structured
errors and audit/manifest builders (`receptor_materialization_registry`).

Real records are produced by the real service over a real experiment
(020 flow + CP2 Gemmi kernel); the host profile follows the same rule as
the service tests (real on Windows, logic harness elsewhere).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import molecular.receptor_materialization as rm
import molecular.receptor_materialization_registry as reg
import molecular.receptor_materialization_service as svc
import molecular.receptor_materialization_storage as storage
from molecular.receptor_selection import ChainSelector
from molecular.receptor_service import declare_receptor_selection, resolve_receptor_selection
from molecular.registry import register_protein

TWO_CHAIN = Path(__file__).parent / "fixtures" / "receptor_materialization" / "cp3_io" / "two_chain_metalc.cif"


@pytest.fixture
def published(tmp_path, monkeypatch):
    if os.name != "nt":
        monkeypatch.setattr(storage, "detect_host_profile", lambda project_dir: storage.POSIX_LOGIC_HARNESS)
    root = tmp_path / "exp"
    root.mkdir()
    register_protein(root, input_id="prot1", name="P", method="uploaded", raw_file=TWO_CHAIN)
    declare_receptor_selection(
        root, selection_id="sel1", protein_input_id="prot1", selected_model=None, selected_assembly=None,
        selected_chains=(ChainSelector(label_asym_id="A"),), water_disposition=None, metal_disposition=None,
        component_dispositions=(), declared_by="tester", label=None, rationale=None,
    )
    resolve_receptor_selection(root, selection_id="sel1")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    policy = svc.declare_receptor_materialization(
        root, selection_id="sel1", unaddressed_components="preserve", acknowledge_plan_key=preview.plan_key,
        acknowledge_exclusions_key=preview.plan.exclusions_key, acknowledge_outside_key=None,
        declared_by="Dr. Ñandú",
    )
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    bundle = root / "scientific" / "receptor_materializations" / run.manifest.artifact_id
    return {
        "root": root, "preview": preview, "policy": policy.policy, "manifest": run.manifest,
        "policy_bytes": (root / policy.relative_path).read_bytes(),
        "manifest_bytes": (bundle / "manifest.yaml").read_bytes(),
        "audit_bytes": (bundle / "audit.json").read_bytes(),
    }


# --------------------------------------------------------------------------
# canonical bytes
# --------------------------------------------------------------------------


def test_canonical_bytes_round_trip_lf_and_unicode(published):
    assert reg.parse_policy(published["policy_bytes"]) == published["policy"]
    assert reg.parse_manifest(published["manifest_bytes"]) == published["manifest"]
    audit = reg.parse_audit(published["audit_bytes"])
    for data in (published["policy_bytes"], published["manifest_bytes"], published["audit_bytes"]):
        assert data.endswith(b"\n") and b"\r" not in data
    assert "Dr. Ñandú".encode("utf-8") in published["policy_bytes"]  # Unicode preserved, not escaped
    assert published["audit_bytes"] == reg.serialize_audit(audit)
    assert published["audit_bytes"].count(b"\n") == 1  # compact JSON plus one final LF
    assert reg.serialize_policy(published["policy"]) == published["policy_bytes"]


def test_audit_has_no_operational_or_free_text_fields(published):
    audit = json.loads(published["audit_bytes"])
    assert set(audit) == set(reg.AuditRecord.model_fields)
    text = published["audit_bytes"].decode()
    assert "created_at" not in text and str(published["root"]) not in text
    assert audit["source_symmetry_only"] is True and audit["source_entry_id"] == "5XYZ"


def test_manifest_fields_closed_and_bound(published):
    manifest = yaml.safe_load(published["manifest_bytes"])
    assert set(manifest) == set(reg.ManifestRecord.model_fields)
    assert manifest["artifact_id"] == manifest["request_key"]
    assert "running" not in published["manifest_bytes"].decode() and "succeeded" not in published["manifest_bytes"].decode()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.replace(b"declared_by:", b"declared_by: x\ndeclared_by:", 1),  # duplicate key
        lambda d: d + b"\n",  # non-canonical trailing bytes
        lambda d: b"# comment\n" + d,  # non-canonical comment
        lambda d: d.replace(b"outside_occurrence_count: 0", b"outside_occurrence_count: '0'"),  # str for int
        lambda d: d.replace(b"outside_occurrence_count: 0", b"outside_occurrence_count: 0.0"),  # float
        lambda d: d.replace(b"outside_occurrence_count: 0", b"outside_occurrence_count: false"),  # bool for int
        lambda d: d + b"extra_field: 1\n",  # closed schema
        lambda d: d.replace(b"kind: receptor-materialization-policy", b"kind: !!python/name:os.system ''"),  # tag
        lambda d: b"anchor: &a 1\n" + d.replace(b"outside_occurrence_count: 0", b"outside_occurrence_count: *a"),
        lambda d: d[:-30],  # truncated
        lambda d: d.replace(b"declared_by", b"declared_by", 1) + b"\xff",  # invalid UTF-8
    ],
    ids=["duplicate", "trailing", "comment", "str-int", "float", "bool-int", "extra", "tag", "alias", "truncated", "utf8"],
)
def test_policy_parser_rejects_any_noncanonical_or_coerced_form(published, mutate):
    with pytest.raises(reg.RecordFormatError):
        reg.parse_policy(mutate(published["policy_bytes"]))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.replace(b'{"acknowledge_exclusions_key"', b'{"kind":"x","acknowledge_exclusions_key"', 1),
        lambda d: d.replace(b'"source_symmetry_only":true', b'"source_symmetry_only":1'),
        lambda d: d.replace(b'"retained_atom_count":4', b'"retained_atom_count":4.0'),
        lambda d: d.replace(b'"retained_atom_count":4', b'"retained_atom_count":NaN'),
        lambda d: d[:-1],
        lambda d: d.replace(b",", b", ", 1),
        lambda d: d.replace(b'"5XYZ"', b'"tbmp_x"'),
    ],
    ids=["duplicate", "bool-as-int", "float", "nan", "no-final-lf", "spaced", "entry-tampered-summary-ok"],
)
def test_audit_parser_rejects_noncanonical_or_coerced_json(published, mutate):
    data = mutate(published["audit_bytes"])
    if data == published["audit_bytes"]:
        pytest.fail("mutation did not apply")
    if b'"tbmp_x"' in data:
        # a valid but different token parses - integrity is then the
        # manifest's payload hash, checked by the reader (service tests)
        assert reg.parse_audit(data).source_entry_id == "tbmp_x"
        return
    with pytest.raises(reg.RecordFormatError):
        reg.parse_audit(data)


# --------------------------------------------------------------------------
# strict DTOs
# --------------------------------------------------------------------------


def _summary(**overrides):
    values = dict(
        source_atom_count=5, selected_model_atom_count=5, retained_atom_count=4, removed_atom_count=1,
        retained_asym_count=1, excluded_polymer_asym_count=1, outside_occurrence_count=0, source_connection_count=2,
        preserved_connection_count=1, omitted_connection_count=1, omitted_metalc_count=1, omitted_hydrog_count=0,
        omitted_category_count=1, omitted_tag_count=0,
    )
    values.update(overrides)
    return reg.Summary(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"retained_atom_count": True}, {"retained_atom_count": "4"}, {"retained_atom_count": 4.0},
        {"removed_atom_count": 2}, {"preserved_connection_count": 2}, {"retained_atom_count": -1},
        {"omitted_hydrog_count": 1},
    ],
)
def test_summary_strict_and_consistent(overrides):
    with pytest.raises(ValidationError):
        _summary(**overrides)


def test_manifest_identity_rules(published):
    data = published["manifest"].model_dump(mode="json")
    for field, value in (
        ("artifact_id", "0" * 64), ("request_key", "0" * 64), ("application_version", "9.9.9"),
        ("source_context_key", "0" * 64), ("created_at", "2026-02-30T00:00:00.000000Z"),
        ("created_at", "2026-12-08T10:00:00"), ("runtime_python", ""), ("warnings", ["z", "a"]),
    ):
        broken = dict(data, **{field: value})
        with pytest.raises(ValidationError):
            reg.ManifestRecord.model_validate_json(json.dumps(broken), strict=True)
    structure = dict(data["structure"], filename="../receptor.cif")
    with pytest.raises(ValidationError):
        reg.ManifestRecord.model_validate_json(json.dumps(dict(data, structure=structure)), strict=True)


def test_audit_record_coherence_rules(published):
    data = json.loads(published["audit_bytes"])
    for broken in (
        dict(data, acknowledge_plan_key="0" * 64),
        dict(data, acknowledge_exclusions_key=None),
        dict(data, source_symmetry_only=False),
        dict(data, atoms=list(reversed(data["atoms"]))),
        dict(data, source_entry_id=""),
    ):
        with pytest.raises(ValidationError):
            reg.AuditRecord.model_validate_json(json.dumps(broken), strict=True)


def test_verify_artifact_coherence_detects_summary_and_vector_disagreement(published):
    manifest = published["manifest"]
    audit = reg.parse_audit(published["audit_bytes"])
    reg.verify_artifact_coherence(manifest, audit)
    tampered_summary = audit.summary.model_copy(update={"omitted_tag_count": 9})
    with pytest.raises(reg.RecordFormatError):
        reg.verify_artifact_coherence(manifest, audit.model_copy(update={"summary": tampered_summary}))
    with pytest.raises(reg.RecordFormatError):
        reg.verify_artifact_coherence(
            manifest.model_copy(update={"summary": tampered_summary}),
            audit.model_copy(update={"summary": tampered_summary}),
        )
    with pytest.raises(reg.RecordFormatError):
        reg.verify_artifact_coherence(manifest, audit.model_copy(update={"occurrences": audit.occurrences[:-1]}))


def test_occurrence_audit_covers_every_atom_with_uniform_decisions(published):
    audit = reg.parse_audit(published["audit_bytes"])
    assert sum(occ.atom_count for occ in audit.occurrences) == len(audit.atoms)
    assert {occ.occurrence_key for occ in audit.occurrences} == {atom.occurrence_key for atom in audit.atoms}
    for occ in audit.occurrences:
        decisions = {(a.retained, a.reason) for a in audit.atoms if a.occurrence_key == occ.occurrence_key}
        assert decisions == {(occ.retained, occ.decision_source)}
        assert occ.occurrence_key == rm.compute_occurrence_key(occ.identity)


def test_occurrence_builder_refuses_misaligned_or_nonuniform_inputs():
    atom = rm.AtomObservation(
        ordinal=0, atom_id="1", model=1, label_asym_id="A", entity_id="E1", entity_type="polymer", ccd="ALA",
        label_seq_id="1",
    )
    key = rm.compute_occurrence_key(
        rm.OccurrenceIdentity(model=1, label_asym_id="A", entity_id="E1", ccd="ALA", label_seq_id="1")
    )
    decision = rm.AtomDecision(ordinal=0, atom_id="1", occurrence_key=key, retained=True, reason="selected-asym")
    other = rm.AtomDecision(ordinal=1, atom_id="2", occurrence_key=key, retained=False, reason="chain-complement")
    atom2 = atom.model_copy(update={"ordinal": 1, "atom_id": "2"})
    with pytest.raises(reg.AuditBuildError):
        reg.build_occurrence_audits(atom_decisions=(decision,), atom_observations=(atom2,))
    with pytest.raises(reg.AuditBuildError):
        reg.build_occurrence_audits(atom_decisions=(decision, other), atom_observations=(atom, atom2))
    with pytest.raises(reg.AuditBuildError):
        reg.build_occurrence_audits(atom_decisions=(decision,), atom_observations=())


# --------------------------------------------------------------------------
# structured errors (Section 16 / SCHEMAS Section 9)
# --------------------------------------------------------------------------


def test_error_details_closed_and_relative_only():
    with pytest.raises(ValueError):
        reg.MaterializationStorageError("NOT_A_CODE", "x", phase="reserve")
    with pytest.raises(ValidationError):
        reg.MaterializationErrorDetails(code="IO_ERROR", phase="reserve", unconfirmed_removals=("/abs/path",))
    with pytest.raises(ValidationError):
        reg.MaterializationErrorDetails(
            code="IO_ERROR", phase="reserve", unconfirmed_removals=("scientific/receptor_materialization_work/../x",),
        )
    with pytest.raises(ValidationError):
        reg.MaterializationErrorDetails(code="IO_ERROR", phase="elsewhere")
    with pytest.raises(ValidationError):
        reg.MaterializationErrorDetails(code="IO_ERROR", phase="reserve", committed="true")
    details = reg.MaterializationErrorDetails(
        code="IO_ERROR", phase="cleanup", unconfirmed_removals=("scientific/receptor_materialization_locks/policy-x.lock",),
    )
    assert details.secondary_activity_error is False


def test_post_commit_error_committed_states():
    with pytest.raises(ValueError):
        reg.MaterializationPostCommitError("LOG_AFTER_COMMIT", "x", phase="activity", committed=False)
    with pytest.raises(ValueError):
        reg.MaterializationPostCommitError("PUBLICATION_UNCERTAIN", "x", phase="publish", committed=True)
    error = reg.MaterializationPostCommitError("PUBLICATION_UNCERTAIN", "x", phase="publish", committed=None)
    assert error.details.committed is None


def test_attach_error_details_preserves_instance_class_code_phase_and_cause():
    cause = OSError("native")
    error = rm.MaterializationExecutionError("LIMIT_EXCEEDED", "fixed", phase="raw")
    error.__cause__ = cause
    returned = reg.attach_error_details(
        error, selection_id="sel1", committed=False,
        unconfirmed_removals=("scientific/receptor_materialization_work/abc",),
    )
    assert returned is error and type(error) is rm.MaterializationExecutionError
    assert (error.code, error.phase, error.__cause__) == ("LIMIT_EXCEEDED", "raw", cause)
    reg.attach_error_details(error, secondary_activity_error=True)
    assert error.details.secondary_activity_error is True
    assert error.details.unconfirmed_removals == ("scientific/receptor_materialization_work/abc",)
    assert error.details.selection_id == "sel1"


def test_policy_matches_plan_reports_first_difference(published):
    policy = published["policy"]
    preview = published["preview"]
    plan = rm.MaterializationPlan(
        plan=preview.plan, plan_key=preview.plan_key, atom_decisions=(), category_decisions=(),
    )
    assert reg.verify_policy_matches_plan(policy, plan) is None
    assert reg.verify_policy_matches_plan(policy.model_copy(update={"outside_key": "0" * 64}), plan) == "outside_key"


def test_registry_module_is_pure():
    source = Path(reg.__file__).read_text(encoding="utf-8")
    for forbidden in ("import gemmi", "import rdkit", "open(", "os.replace", "pickle"):
        assert forbidden not in source
