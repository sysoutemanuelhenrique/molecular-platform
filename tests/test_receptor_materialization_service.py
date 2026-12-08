"""Increment 021 Checkpoint 3 - Application Service tests.

Every test drives the real production service over a real experiment
directory: the ProteinInput, inspection, selection and resolution records
are created by the real 020 flow (`register_protein`, `inspect_receptor`
via `declare_receptor_selection`, `resolve_receptor_selection`), the RAW is
a real file under `inputs/proteins/<id>/`, and the scientific kernel is
the approved CP2 Gemmi 0.7.5 adapter (through the additive audit bridge).
Failures are injected only at the boundary under test, in the namespace
that production code actually calls.

Host profile: on Windows these tests run against the REAL detected
profile (no patch) and are part of the Windows 11/NTFS gate evidence. On
any other OS the production detection refuses (T021-098), so the
`host_profile` fixture injects `storage.POSIX_LOGIC_HARNESS` - a profile
production never returns, marked `qualification=False`. A pass on Linux
therefore proves protocol logic and fail-closed behavior only, never the
Windows gate.

Scenario ids (T021-091..120, T021-163) are in each test name/comment.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import molecular.receptor_materialization as rm
import molecular.receptor_materialization_registry as reg
import molecular.receptor_materialization_service as svc
import molecular.receptor_materialization_storage as storage
import molecular.receptor_parsing as receptor_parsing
from molecular.receptor_materialization_registry import (
    MaterializationPostCommitError,
    MaterializationStorageError,
)
from molecular.receptor_registry import load_receptor_selection as legacy_load_selection
from molecular.receptor_registry import load_resolved_receptor_selection as legacy_load_resolution
from molecular.receptor_selection import ChainSelector
from molecular.receptor_service import declare_receptor_selection, resolve_receptor_selection
from molecular.registry import register_protein

FIXTURES = Path(__file__).parent / "fixtures" / "receptor_materialization"
TWO_CHAIN = FIXTURES / "cp3_io" / "two_chain_metalc.cif"
THREE_DG1 = FIXTURES / "3dg1" / "3DG1_trimmed.cif"
TWO_CHAIN_SHA = "4cb631de30d66330e2498756b07909622bb1c646963a2b5f456dbf3c2fcf2ca6"
THREE_DG1_SHA = "49926dfc5f524634bcc8e5c7b23aba352ce0ac32431f3621b02e022b267ebf58"

IS_WINDOWS = os.name == "nt"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


@pytest.fixture
def host_profile(monkeypatch):
    if not IS_WINDOWS:
        monkeypatch.setattr(storage, "detect_host_profile", lambda project_dir: storage.POSIX_LOGIC_HARNESS)
        return storage.POSIX_LOGIC_HARNESS
    return storage.detect_host_profile(Path.cwd())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_experiment(root: Path, *, raw=TWO_CHAIN, chains=("A",), protein_id="prot1", selection_id="sel1") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    expected = {TWO_CHAIN: TWO_CHAIN_SHA, THREE_DG1: THREE_DG1_SHA}[raw]
    assert _sha(raw) == expected
    register_protein(root, input_id=protein_id, name="P", method="uploaded", raw_file=raw)
    declare_receptor_selection(
        root, selection_id=selection_id, protein_input_id=protein_id, selected_model=None, selected_assembly=None,
        selected_chains=tuple(ChainSelector(label_asym_id=a) for a in chains), water_disposition=None,
        metal_disposition=None, component_dispositions=(), declared_by="tester", label=None, rationale=None,
    )
    resolve_receptor_selection(root, selection_id=selection_id)
    return root


def acks(preview) -> dict:
    return dict(
        acknowledge_plan_key=preview.plan_key,
        acknowledge_exclusions_key=preview.plan.exclusions_key if preview.plan.exclusions else None,
        acknowledge_outside_key=preview.plan.outside_key if preview.plan.outside else None,
    )


def declare(root: Path, *, declared_by="Dr. A", selection_id="sel1", mode="preserve"):
    preview = svc.preview_receptor_materialization(root, selection_id=selection_id, unaddressed_components=mode)
    return svc.declare_receptor_materialization(
        root, selection_id=selection_id, unaddressed_components=mode, declared_by=declared_by, **acks(preview),
    )


def tree(root: Path, *, skip=("logs",)) -> dict:
    """relative path -> sha256 (files) / 'dir' / 'link' for the whole experiment."""

    result = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.split("/")[0] in skip:
            continue
        if path.is_symlink():
            result[rel] = "link"
        elif path.is_dir():
            result[rel] = "dir"
        else:
            result[rel] = _sha(path)
    return result


def entries(root: Path, *parts: str) -> list:
    directory = root.joinpath(*parts)
    return sorted(os.listdir(directory)) if directory.exists() else []


def assert_no_private_residue(root: Path) -> None:
    assert entries(root, "scientific", "receptor_materialization_work") == []
    assert entries(root, "scientific", "receptor_materialization_locks") == []


def selection_file(root, selection_id="sel1") -> Path:
    return root / "scientific" / "receptor_selections" / f"{selection_id}.yaml"


def resolution_file(root, selection_id="sel1") -> Path:
    return root / "scientific" / "receptor_selections" / "resolved" / f"{selection_id}.yaml"


def symlinks_available(tmp_path: Path) -> bool:
    probe = tmp_path / "symlink-probe"
    try:
        os.symlink(tmp_path, probe, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    os.unlink(probe)
    return True


# --------------------------------------------------------------------------
# end-to-end baseline and T021-095 (four records at real paths)
# --------------------------------------------------------------------------


def test_t021_095_four_real_records_captured_from_fixed_roots_and_cross_checked(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    sources = preview.plan.sources
    inspection_id = sources.inspection_id
    expected_paths = {
        "protein": root / "inputs" / "proteins" / "prot1.yaml",
        "inspection": root / "scientific" / "receptor_inspections" / f"{inspection_id}.yaml",
        "selection": selection_file(root),
        "resolution": resolution_file(root),
    }
    for snapshot in sources.records:
        data = expected_paths[snapshot.kind].read_bytes()
        assert snapshot.sha256 == hashlib.sha256(data).hexdigest()
        assert snapshot.size_bytes == len(data)
    assert sources.raw_sha256 == TWO_CHAIN_SHA
    assert preview.commit_state == "not-published"
    assert len(preview.plan.exclusions) == 1 and preview.plan.exclusions[0].label_asym_id == "B"
    assert preview.counts.omitted_metalc_count == 1
    # preview publishes nothing
    assert entries(root, "scientific", "receptor_materialization_policies") == []
    assert entries(root, "scientific", "receptor_materializations") == []


def test_t021_095_internal_reference_mismatch_is_identity_error(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    shutil.copyfile(selection_file(root), selection_file(root, "sel2"))
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel2", unaddressed_components="preserve")
    assert info.value.code == "IDENTITY_MISMATCH" and info.value.phase == "metadata"


def test_full_flow_declare_run_reuse_and_show(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    assert policy.reused is False and policy.commit_state == "published"
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert run.reused is False
    manifest = run.manifest
    bundle = root / "scientific" / "receptor_materializations" / manifest.artifact_id
    assert sorted(os.listdir(bundle)) == ["audit.json", "manifest.yaml", "receptor.cif"]
    assert manifest.structure.sha256 == _sha(bundle / "receptor.cif")
    assert manifest.application_version
    audit = json.loads((bundle / "audit.json").read_bytes())
    # original entry token (not the generated tbmp_<plan_key>)
    assert audit["source_entry_id"] == "5XYZ"
    assert f"tbmp_{manifest.plan_key}".encode() in (bundle / "receptor.cif").read_bytes()
    assert audit["acknowledge_exclusions_key"] == policy.policy.exclusions_key
    assert len(audit["atoms"]) == manifest.summary.source_atom_count == 5
    again = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert again.reused is True and again.manifest == manifest
    shown = svc.load_receptor_materialization_artifact(root, manifest.artifact_id)
    assert shown.manifest == manifest and shown.reused is False
    shown_policy = svc.load_receptor_materialization_policy(root, policy.policy.policy_id)
    assert shown_policy.policy == policy.policy
    assert_no_private_residue(root)
    log = (root / "logs" / "activity.log").read_text(encoding="utf-8").splitlines()
    commands = [line.split(" command=")[1].split(" ")[0] for line in log if "receptor-materialization" in line]
    assert commands == [
        "receptor-materialization-plan", "receptor-materialization-declare",
        "receptor-materialization-run", "receptor-materialization-run", "receptor-materialization-show",
        "receptor-materialization-show-policy",
    ]


def test_declare_never_fills_missing_acknowledgements(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    with pytest.raises(rm.MaterializationInputError) as info:
        svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", acknowledge_plan_key=preview.plan_key,
            acknowledge_exclusions_key=None, acknowledge_outside_key=None, declared_by="Dr. A",
        )
    assert info.value.code == "MISSING_ACK"
    with pytest.raises(rm.MaterializationInputError) as info:
        svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", acknowledge_plan_key=preview.plan_key,
            acknowledge_exclusions_key="null", acknowledge_outside_key=None, declared_by="Dr. A",
        )
    assert info.value.code == "INVALID_ID"
    for bad_actor in ("", "   ", "a\x00b", "x" * 201, b"bytes"):
        with pytest.raises(rm.MaterializationInputError):
            svc.declare_receptor_materialization(
                root, selection_id="sel1", unaddressed_components="preserve", declared_by=bad_actor, **acks(preview),
            )
    assert entries(root, "scientific", "receptor_materialization_policies") == []


# --------------------------------------------------------------------------
# T021-091 single capture, T021-092 BOM/UTF-8, T021-093 newlines, T021-094 ids
# --------------------------------------------------------------------------


def test_t021_091_each_source_opened_once_and_hash_is_of_the_bytes_parsed(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    opened = []
    real_open = storage._open_for_capture

    def counting(path, profile):
        opened.append(Path(path).relative_to(root).as_posix())
        return real_open(path, profile)

    decoded = []
    real_decode = svc._decode_record

    def spying(data, model_cls, *, label):
        decoded.append((label, hashlib.sha256(data).hexdigest()))
        return real_decode(data, model_cls, label=label)

    monkeypatch.setattr(storage, "_open_for_capture", counting)
    monkeypatch.setattr(svc, "_decode_record", spying)
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert sorted(opened) == sorted(set(opened)) and len(opened) == 5
    by_kind = {s.kind: s.sha256 for s in preview.plan.sources.records}
    label_kind = {"selection": "selection", "resolution": "resolution", "inspection": "inspection", "protein input": "protein"}
    for label, digest in decoded:
        assert by_kind[label_kind[label]] == digest


def test_t021_091_file_changed_between_injected_opens_is_refused(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    target = selection_file(root)
    real_open = storage._open_for_capture

    def mutate_after_open(path, profile):
        fd = real_open(path, profile)
        if Path(path) == target and not IS_WINDOWS:
            # a writer replaces the file after our single open (new inode)
            replacement = target.with_name("tmp-replacement")
            replacement.write_bytes(target.read_bytes() + b"# changed\n")
            os.replace(replacement, target)
        return fd

    monkeypatch.setattr(storage, "_open_for_capture", mutate_after_open)
    if IS_WINDOWS:
        pytest.skip("on Windows the share mode itself blocks the replacement; covered by the sharing test")
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH" and info.value.phase == "metadata"


@pytest.mark.skipif(not IS_WINDOWS, reason="Windows share-mode semantics; requires the real Windows 11/NTFS gate")
def test_t021_091_windows_capture_handle_denies_cooperative_write_and_rename(tmp_path, host_profile):  # pragma: no cover
    root = build_experiment(tmp_path / "exp")
    target = selection_file(root)
    fd = storage._open_for_capture(target, storage.WINDOWS_PROFILE)
    try:
        with pytest.raises(PermissionError):
            open(target, "ab").close()
        with pytest.raises(PermissionError):
            os.rename(target, target.with_name("moved.yaml"))
    finally:
        os.close(fd)


def test_t021_092_bom_follows_existing_loader_and_invalid_utf8_refused(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    path = selection_file(root)
    original = path.read_bytes()
    path.write_bytes(b"\xef\xbb\xbf" + original)
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    snapshot = {s.kind: s for s in preview.plan.sources.records}["selection"]
    assert snapshot.sha256 == hashlib.sha256(b"\xef\xbb\xbf" + original).hexdigest()
    legacy = legacy_load_selection(root, "sel1")  # the existing 020 loader on the same bytes
    assert legacy.selection_id == "sel1"
    model = svc._decode_record(path.read_bytes(), type(legacy), label="selection")
    assert model == legacy
    path.write_bytes(original + b"\xff\xfe")
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "INVALID_RECORD" and isinstance(info.value.__cause__, UnicodeDecodeError)


@pytest.mark.parametrize("newline", [b"\r\n", b"\r"], ids=["crlf", "cr"])
def test_t021_093_newlines_same_model_distinct_original_hashes(tmp_path, host_profile, newline):
    root = build_experiment(tmp_path / "exp")
    path = resolution_file(root)
    lf = path.read_bytes()
    lf_preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    lf_model = legacy_load_resolution(root, "sel1")
    path.write_bytes(lf.replace(b"\n", newline))
    other = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert legacy_load_resolution(root, "sel1") == lf_model
    assert svc._decode_record(path.read_bytes(), type(lf_model), label="resolution") == lf_model
    lf_snap = {s.kind: s for s in lf_preview.plan.sources.records}["resolution"]
    new_snap = {s.kind: s for s in other.plan.sources.records}["resolution"]
    assert lf_snap.sha256 == hashlib.sha256(lf).hexdigest()
    assert new_snap.sha256 == hashlib.sha256(path.read_bytes()).hexdigest() != lf_snap.sha256
    assert other.plan.source_context_key != lf_preview.plan.source_context_key


def test_t021_094_internal_id_must_equal_request_exactly(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    # an alias spelled differently by case (what NTFS would resolve to the
    # same file) carries internal id "sel1": the request "SEL1" is refused.
    alias = selection_file(root, "SEL1")
    if not alias.exists():
        shutil.copyfile(selection_file(root), alias)
        shutil.copyfile(resolution_file(root), resolution_file(root, "SEL1"))
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="SEL1", unaddressed_components="preserve")
    assert info.value.code == "IDENTITY_MISMATCH"


def test_ids_are_validated_before_host_and_windows_reserved_names_refused(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(storage, "detect_host_profile", lambda project_dir: calls.append(1))
    for bad in ("../x", "", "a/b", "CON", "nul", "com1", 5):
        with pytest.raises(rm.MaterializationInputError) as info:
            svc.preview_receptor_materialization(tmp_path, selection_id=bad, unaddressed_components="preserve")
        assert info.value.code == "INVALID_ID" and info.value.phase == "preflight"
    with pytest.raises(rm.MaterializationInputError) as info:
        svc.preview_receptor_materialization(tmp_path, selection_id="ok", unaddressed_components="maybe")
    assert info.value.code == "UNSUPPORTED_REQUEST"
    with pytest.raises(rm.MaterializationInputError):
        svc.materialize_receptor_selection(tmp_path, policy_id="A" * 64)
    assert calls == []


# --------------------------------------------------------------------------
# T021-096 changed record, T021-103 reuse context
# --------------------------------------------------------------------------


def test_t021_096_reformatted_record_after_declaration_refused_policy_kept(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    policy_path = root / policy.relative_path
    policy_bytes = policy_path.read_bytes()
    path = selection_file(root)
    path.write_bytes(path.read_bytes() + b"# semantically equivalent reformat\n")
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "SOURCE_CHANGED"
    assert policy_path.read_bytes() == policy_bytes
    assert entries(root, "scientific", "receptor_materializations") == []
    assert_no_private_residue(root)


def test_t021_103_changed_context_refused_before_reuse(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    before = tree(root / "scientific" / "receptor_materializations")
    path = resolution_file(root)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    loads = []
    real = svc._read_artifact_bundle
    monkeypatch.setattr(svc, "_read_artifact_bundle", lambda *a, **k: loads.append(1) or real(*a, **k))
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "SOURCE_CHANGED" and loads == []
    assert tree(root / "scientific" / "receptor_materializations") == before
    assert run.manifest.artifact_id in before


def test_t021_103_acknowledgement_of_previous_set_refused(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    stale = acks(preview)
    path = selection_file(root)
    path.write_bytes(path.read_bytes() + b"# edited\n")
    with pytest.raises(rm.MaterializationInputError) as info:
        svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", declared_by="Dr. A", **stale,
        )
    assert info.value.code == "ACK_MISMATCH"
    assert entries(root, "scientific", "receptor_materialization_policies") == []


# --------------------------------------------------------------------------
# T021-097 RAW containment, T021-118 ancestor race
# --------------------------------------------------------------------------


def _rewrite_raw_path(root: Path, new_path: str) -> None:
    protein = root / "inputs" / "proteins" / "prot1.yaml"
    data = yaml.safe_load(protein.read_text(encoding="utf-8"))
    data["acquisition"]["raw_artifact"]["path"] = new_path
    protein.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize(
    "raw_path",
    [
        "/etc/passwd", "C:/x/raw.cif", "//server/share/raw.cif", "inputs/proteins/prot1/../prot1/two_chain_metalc.cif",
        "inputs/proteins/other/two_chain_metalc.cif", "inputs\\proteins\\prot1\\two_chain_metalc.cif",
        "inputs/proteins/prot1/two_chain_metalc.cif:stream", "inputs/proteins/prot1/CON.cif", "inputs/proteins/prot1",
    ],
)
def test_t021_097_raw_path_lexical_refusals_without_open(tmp_path, host_profile, monkeypatch, raw_path):
    root = build_experiment(tmp_path / "exp")
    _rewrite_raw_path(root, raw_path)
    opened = []
    real = storage._open_for_capture
    monkeypatch.setattr(storage, "_open_for_capture", lambda p, prof: opened.append(Path(p).name) or real(p, prof))
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH" and info.value.phase == "raw"
    assert all(name.endswith(".yaml") for name in opened)


def test_t021_097_compressed_extension_refused_before_reading(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    _rewrite_raw_path(root, "inputs/proteins/prot1/two_chain_metalc.cif.gz")
    with pytest.raises(rm.MaterializationExecutionError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "INVALID_CIF" and info.value.phase == "raw"


def test_t021_097_link_raw_and_link_ancestor_refused(tmp_path, host_profile):
    if not symlinks_available(tmp_path):
        pytest.skip("symbolic links not creatable with the current privileges; reparse case not executed")
    root = build_experiment(tmp_path / "exp")
    raw = root / "inputs" / "proteins" / "prot1" / "two_chain_metalc.cif"
    elsewhere = tmp_path / "elsewhere.cif"
    shutil.copyfile(raw, elsewhere)
    raw.unlink()
    os.symlink(elsewhere, raw)
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH" and info.value.phase == "raw"
    # ancestor directory replaced by a link to a directory with the same bytes
    raw.unlink()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    shutil.copyfile(elsewhere, outside / "two_chain_metalc.cif")
    shutil.rmtree(root / "inputs" / "proteins" / "prot1")
    os.symlink(outside, root / "inputs" / "proteins" / "prot1", target_is_directory=True)
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH"


@pytest.mark.skipif(not IS_WINDOWS, reason="NTFS junction (reparse point); requires the real Windows 11/NTFS gate")
def test_t021_097_windows_junction_ancestor_refused(tmp_path, host_profile):  # pragma: no cover
    import _winapi

    root = build_experiment(tmp_path / "exp")
    prot_dir = root / "inputs" / "proteins" / "prot1"
    outside = tmp_path / "outside_dir"
    shutil.copytree(prot_dir, outside)
    shutil.rmtree(prot_dir)
    _winapi.CreateJunction(str(outside), str(prot_dir))
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH"


def test_t021_097_substituted_raw_content_refused_by_checksum(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    raw = root / "inputs" / "proteins" / "prot1" / "two_chain_metalc.cif"
    raw.write_bytes(raw.read_bytes().replace(b"Doe, J.", b"Roe, J."))
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "CHECKSUM_MISMATCH" and info.value.phase == "raw"


def test_t021_118_ancestor_swapped_during_raw_capture_refused(tmp_path, host_profile, monkeypatch):
    if IS_WINDOWS:
        pytest.skip("the swap itself is blocked by the open handles on Windows")
    root = build_experiment(tmp_path / "exp")
    prot_dir = root / "inputs" / "proteins" / "prot1"
    real = storage._open_for_capture

    def swap_then_open(path, profile):
        if Path(path).suffix == ".cif":
            os.rename(prot_dir, prot_dir.with_name("prot1-old"))
            shutil.copytree(prot_dir.with_name("prot1-old"), prot_dir)
        return real(path, profile)

    monkeypatch.setattr(storage, "_open_for_capture", swap_then_open)
    with pytest.raises(MaterializationStorageError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "UNSAFE_PATH" and info.value.phase == "raw"


def test_t021_118_work_ancestor_swapped_during_publication_refused(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    work_root = root / "scientific" / "receptor_materialization_work"
    calls = []
    real = storage._fsync

    def swap_on_last_file(fd):
        real(fd)
        calls.append(fd)
        if len(calls) == 4:  # reservation + three work files
            os.rename(work_root, work_root.with_name("work-moved"))
            os.mkdir(work_root)

    monkeypatch.setattr(storage, "_fsync", swap_on_last_file)
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "UNSAFE_PATH" and info.value.details.committed is False
    assert entries(root, "scientific", "receptor_materializations") == []
    moved = work_root.with_name("work-moved")
    assert len(os.listdir(moved)) == 1  # never chased, never deleted
    assert any(item.startswith("scientific/receptor_materialization_work/") for item in info.value.details.unconfirmed_removals)
    assert entries(root, "scientific", "receptor_materialization_locks") == []


# --------------------------------------------------------------------------
# T021-098 platform
# --------------------------------------------------------------------------


@pytest.mark.skipif(IS_WINDOWS, reason="real non-Windows detection")
@pytest.mark.parametrize("operation", ["preview", "declare", "run", "show", "show-policy"])
def test_t021_098_real_linux_host_fails_closed_before_any_resource(tmp_path, operation):
    root = build_experiment(tmp_path / "exp")
    before = tree(root)
    calls = {
        "preview": lambda: svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve"),
        "declare": lambda: svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", acknowledge_plan_key="a" * 64,
            acknowledge_exclusions_key=None, acknowledge_outside_key=None, declared_by="Dr. A",
        ),
        "run": lambda: svc.materialize_receptor_selection(root, policy_id="a" * 64),
        "show": lambda: svc.load_receptor_materialization_artifact(root, "a" * 64),
        "show-policy": lambda: svc.load_receptor_materialization_policy(root, "a" * 64),
    }
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        calls[operation]()
    assert info.value.code == "UNSUPPORTED_PLATFORM" and info.value.phase == "preflight"
    assert tree(root) == before


def test_engine_checked_late_before_any_work(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    real_find = svc.importlib.util.find_spec
    monkeypatch.setattr(svc.importlib.util, "find_spec", lambda name, *a: None if name == "gemmi" else real_find(name, *a))
    before = tree(root)
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "ENGINE_UNAVAILABLE" and info.value.phase == "preflight"
    assert tree(root) == before


def test_application_version_required_for_run(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    monkeypatch.setattr(svc, "_APPLICATION_DISTRIBUTION", "molecular-platform-not-installed")
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "UNSUPPORTED_PLATFORM"
    assert entries(root, "scientific", "receptor_materializations") == []


# --------------------------------------------------------------------------
# T021-099 policy publication
# --------------------------------------------------------------------------


def test_t021_099_failure_before_policy_rename_publishes_nothing(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")

    def failing(src, dst, profile):
        raise OSError(5, "injected rename failure")

    monkeypatch.setattr(storage, "_rename_noreplace", failing)
    with pytest.raises(MaterializationStorageError) as info:
        declare(root)
    assert info.value.code == "IO_ERROR" and info.value.phase == "publish"
    assert info.value.details.committed is False
    assert entries(root, "scientific", "receptor_materialization_policies") == []
    assert_no_private_residue(root)


def test_t021_099_failure_after_policy_rename_keeps_policy_and_reuse_preserves_timestamp(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    real = svc.activity.record_activity

    def fail_success_line(project_dir, command, outcome, *, details=None):
        if command == "receptor-materialization-declare" and outcome == "success":
            raise OSError(28, "injected log failure")
        return real(project_dir, command=command, outcome=outcome, details=details)

    monkeypatch.setattr(svc.activity, "record_activity", fail_success_line)
    with pytest.raises(MaterializationPostCommitError) as info:
        svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", declared_by="Dr. A", **acks(preview),
        )
    assert info.value.code == "LOG_AFTER_COMMIT" and info.value.details.committed is True
    policy_id = info.value.details.policy_id
    policy_path = root / "scientific" / "receptor_materialization_policies" / policy_id / "policy.yaml"
    published = policy_path.read_bytes()
    stat_before = policy_path.stat()
    monkeypatch.setattr(svc.activity, "record_activity", real)
    time.sleep(0.01)
    again = svc.declare_receptor_materialization(
        root, selection_id="sel1", unaddressed_components="preserve", declared_by="Dr. A", **acks(preview),
    )
    assert again.reused is True
    assert reg.serialize_policy(again.policy) == published == policy_path.read_bytes()
    assert policy_path.stat().st_mtime_ns == stat_before.st_mtime_ns
    assert_no_private_residue(root)


# --------------------------------------------------------------------------
# T021-104 corrupt result, T021-105 existing target, T021-119 show, T021-120 fixed files
# --------------------------------------------------------------------------


def _published(root: Path):
    policy = declare(root)
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    bundle = root / "scientific" / "receptor_materializations" / run.manifest.artifact_id
    return policy, run, bundle


def _flip_last_byte(path: Path):
    data = bytearray(path.read_bytes())
    data[-2] = data[-2] ^ 0x01
    path.write_bytes(bytes(data))


def _corruptions():
    def payload_byte(bundle):
        _flip_last_byte(bundle / "receptor.cif")

    def payload_truncated(bundle):
        path = bundle / "receptor.cif"
        path.write_bytes(path.read_bytes()[:-10])

    def audit_edit(bundle):
        path = bundle / "audit.json"
        path.write_bytes(path.read_bytes().replace(b'"source_symmetry_only":true', b'"source_symmetry_only":false'))

    def manifest_noncanonical(bundle):
        path = bundle / "manifest.yaml"
        path.write_bytes(path.read_bytes() + b"\n")

    def manifest_extra_path(bundle):
        path = bundle / "manifest.yaml"
        data = yaml.safe_load(path.read_bytes())
        data["path"] = "C:/elsewhere/receptor.cif"
        path.write_bytes(reg.canonical_yaml_bytes(data))

    def extra_file(bundle):
        (bundle / "extra.txt").write_bytes(b"x")

    def missing_file(bundle):
        (bundle / "audit.json").unlink()

    return {
        "payload-byte": payload_byte, "payload-size": payload_truncated, "audit-edit": audit_edit,
        "manifest-noncanonical": manifest_noncanonical, "manifest-extra-path": manifest_extra_path,
        "extra-file": extra_file, "missing-file": missing_file,
    }


@pytest.mark.parametrize("corruption", sorted(_corruptions()))
def test_t021_104_t021_120_corrupt_bundle_refused_never_rebuilt(tmp_path, host_profile, corruption):
    root = build_experiment(tmp_path / "exp")
    policy, run, bundle = _published(root)
    _corruptions()[corruption](bundle)
    before = tree(root / "scientific" / "receptor_materializations")
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"
    with pytest.raises(MaterializationStorageError) as info:
        svc.load_receptor_materialization_artifact(root, run.manifest.artifact_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"
    assert tree(root / "scientific" / "receptor_materializations") == before
    assert_no_private_residue(root)


def test_t021_104_link_in_bundle_refused(tmp_path, host_profile):
    if not symlinks_available(tmp_path):
        pytest.skip("symbolic links not creatable with the current privileges; reparse case not executed")
    root = build_experiment(tmp_path / "exp")
    policy, run, bundle = _published(root)
    copy = tmp_path / "copy.cif"
    shutil.copyfile(bundle / "receptor.cif", copy)
    (bundle / "receptor.cif").unlink()
    os.symlink(copy, bundle / "receptor.cif")
    with pytest.raises(MaterializationStorageError) as info:
        svc.load_receptor_materialization_artifact(root, run.manifest.artifact_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"


def test_t021_120_policy_bundle_extra_file_refused(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    (root / policy.relative_path).with_name("notes.txt").write_bytes(b"x")
    with pytest.raises(MaterializationStorageError) as info:
        svc.load_receptor_materialization_policy(root, policy.policy.policy_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"


def test_t021_120_output_names_fixed_regardless_of_raw_name(tmp_path, host_profile):
    renamed = tmp_path / "evil name manifest.yaml.cif"
    shutil.copyfile(TWO_CHAIN, renamed)
    root = tmp_path / "exp"
    root.mkdir()
    register_protein(root, input_id="prot1", name="P", method="uploaded", raw_file=renamed)
    declare_receptor_selection(
        root, selection_id="sel1", protein_input_id="prot1", selected_model=None, selected_assembly=None,
        selected_chains=(ChainSelector(label_asym_id="A"),), water_disposition=None, metal_disposition=None,
        component_dispositions=(), declared_by="tester", label=None, rationale=None,
    )
    resolve_receptor_selection(root, selection_id="sel1")
    policy = declare(root)
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    bundle = root / "scientific" / "receptor_materializations" / run.manifest.artifact_id
    assert sorted(os.listdir(bundle)) == ["audit.json", "manifest.yaml", "receptor.cif"]
    assert run.structure_relative_path.endswith("/receptor.cif")


def test_t021_105_preexisting_nonequivalent_target_preserved(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy, run, bundle = _published(root)
    moved = tmp_path / "moved-bundle"
    os.rename(bundle, moved)
    bundle.mkdir()
    (bundle / "receptor.cif").write_bytes(b"foreign bytes\n")
    before = tree(bundle)
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"
    assert tree(bundle) == before
    assert_no_private_residue(root)


def test_t021_105_t021_107_target_appearing_at_commit_preserved_and_cleanup_failure_reported(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    real_rename = storage._rename_noreplace

    def foreign_writer_wins(src, dst, profile):
        os.mkdir(dst)
        (Path(dst) / "receptor.cif").write_bytes(b"foreign\n")
        return real_rename(src, dst, profile)

    def failing_rmdir(path):
        raise OSError(16, "injected busy directory")

    monkeypatch.setattr(storage, "_rename_noreplace", foreign_writer_wins)
    monkeypatch.setattr(storage, "_rmdir", failing_rmdir)
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    error = info.value
    assert error.code == "ARTIFACT_INTEGRITY"  # primary preserved
    assert error.details.committed is False
    removals = error.details.unconfirmed_removals
    assert len(removals) == 1 and removals[0].startswith("scientific/receptor_materialization_work/")
    foreign = root / "scientific" / "receptor_materializations" / error.details.artifact_id
    assert (foreign / "receptor.cif").read_bytes() == b"foreign\n"
    assert entries(root, "scientific", "receptor_materialization_locks") == []
    assert os.listdir(root / removals[0]) == []  # own files removed; directory left and reported


def test_t021_119_show_without_external_sources_and_without_raw_reads(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy, run, bundle = _published(root)
    shutil.rmtree(root / "inputs")
    shutil.rmtree(root / "scientific" / "receptor_selections")
    shutil.rmtree(root / "scientific" / "receptor_inspections")
    opened = []
    real = storage._open_for_capture
    monkeypatch.setattr(storage, "_open_for_capture", lambda p, prof: opened.append(Path(p)) or real(p, prof))
    shown = svc.load_receptor_materialization_artifact(root, run.manifest.artifact_id)
    assert shown.manifest == run.manifest
    assert shown.commit_state == "published"
    assert not hasattr(shown, "sources_available")
    assert {p.parent.name for p in opened} == {run.manifest.artifact_id}
    assert svc.load_receptor_materialization_policy(root, policy.policy.policy_id).policy == policy.policy
    # run, by contrast, must recapture the (now absent) sources and refuses
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "INVALID_RECORD"


# --------------------------------------------------------------------------
# T021-106 cleanup ownership, T021-108/163 orphan reservations, T021-109 uncertain
# --------------------------------------------------------------------------


def test_t021_106_failure_removes_only_own_resources(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    foreign_work = root / "scientific" / "receptor_materialization_work" / ("f" * 32)
    foreign_work.mkdir(parents=True)
    (foreign_work / "receptor.cif").write_bytes(b"other attempt\n")
    locks = root / "scientific" / "receptor_materialization_locks"
    locks.mkdir(exist_ok=True)
    (locks / f"artifact-{'e' * 64}.lock").write_bytes(b"other owner\n")
    before = tree(root)

    def failing(src, dst, profile):
        raise OSError(5, "injected")

    monkeypatch.setattr(storage, "_rename_noreplace", failing)
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "IO_ERROR" and info.value.details.unconfirmed_removals == ()
    after = tree(root)
    # the only difference is the idempotent shared root (never compensated)
    assert {k: v for k, v in after.items() if k != "scientific/receptor_materializations"} == before
    assert after.get("scientific/receptor_materializations") == "dir"
    assert entries(root, "scientific", "receptor_materializations") == []


def test_t021_108_t021_163_orphan_reservation_is_busy_never_removed(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy, run, bundle = _published(root)
    artifact_id = run.manifest.artifact_id
    moved = tmp_path / "moved"
    os.rename(bundle, moved)  # no result
    lock = root / "scientific" / "receptor_materialization_locks" / f"artifact-{artifact_id}.lock"
    lock.write_bytes(b'{"owner":"unknown"}\n')
    os.utime(lock, (0, 0))  # ancient: age is never proof of abandonment
    for _ in range(2):
        with pytest.raises(MaterializationStorageError) as info:
            svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
        assert info.value.code == "RESERVATION_BUSY" and info.value.phase == "reserve"
    assert lock.read_bytes() == b'{"owner":"unknown"}\n' and lock.stat().st_mtime == 0
    assert entries(root, "scientific", "receptor_materializations") == []
    # an integral final result is reused even with the orphan reservation present
    os.rename(moved, bundle)
    reused = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert reused.reused is True and lock.exists()


def test_t021_163_no_automatic_removal_api_exists():
    names = {name.lower() for name in dir(storage) + dir(svc)}
    for forbidden in ("force", "unlock", "steal", "expire", "break_lock", "cleanup_orphan", "rmtree"):
        assert not any(forbidden in name for name in names)
    doc = storage.__doc__
    assert "manual" in doc and "never removed automatically" in doc


def test_t021_109_uncertain_publication_reported_never_deleted(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    stash = tmp_path / "stash"

    def vanishing(src, dst, profile):
        os.rename(src, stash)
        raise OSError(5, "injected: state unknown")

    monkeypatch.setattr(storage, "_rename_noreplace", vanishing)
    with pytest.raises(MaterializationPostCommitError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    error = info.value
    assert error.code == "PUBLICATION_UNCERTAIN" and error.details.committed is None
    assert len(error.details.unconfirmed_removals) == 2
    assert sorted(os.listdir(stash)) == ["audit.json", "manifest.yaml", "receptor.cif"]
    # reservation kept: other writers stay BUSY until a manual diagnosis
    assert len(entries(root, "scientific", "receptor_materialization_locks")) == 1


def test_t021_109_rename_error_after_real_commit_reconciled_by_identity(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    real = storage._rename_noreplace

    def committed_then_error(src, dst, profile):
        real(src, dst, profile)
        raise OSError(5, "injected after the rename")

    monkeypatch.setattr(storage, "_rename_noreplace", committed_then_error)
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert run.reused is False
    assert svc.load_receptor_materialization_artifact(root, run.manifest.artifact_id).manifest == run.manifest
    assert_no_private_residue(root)


# --------------------------------------------------------------------------
# T021-110/111 activity
# --------------------------------------------------------------------------


def test_t021_110_activity_failure_after_commit_keeps_artifact(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)

    def failing(project_dir, command, outcome, *, details=None):
        raise OSError(28, "injected log failure")

    monkeypatch.setattr(svc.activity, "record_activity", failing)
    with pytest.raises(MaterializationPostCommitError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "LOG_AFTER_COMMIT" and info.value.details.committed is True
    assert isinstance(info.value.__cause__, OSError)
    artifact_id = info.value.details.artifact_id
    monkeypatch.undo()
    if not IS_WINDOWS:
        monkeypatch.setattr(storage, "detect_host_profile", lambda project_dir: storage.POSIX_LOGIC_HARNESS)
    shown = svc.load_receptor_materialization_artifact(root, artifact_id)
    assert shown.manifest.artifact_id == artifact_id
    assert_no_private_residue(root)


def test_t021_111_activity_failure_with_primary_error_keeps_primary(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    preview = svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")

    def failing(project_dir, command, outcome, *, details=None):
        raise OSError(28, "injected log failure")

    monkeypatch.setattr(svc.activity, "record_activity", failing)
    wrong = dict(acks(preview), acknowledge_plan_key="0" * 64)
    with pytest.raises(rm.MaterializationInputError) as info:
        svc.declare_receptor_materialization(
            root, selection_id="sel1", unaddressed_components="preserve", declared_by="Dr. A", **wrong,
        )
    assert info.value.code == "ACK_MISMATCH"
    assert info.value.details.secondary_activity_error is True
    assert info.value.details.committed is False


def test_error_messages_and_activity_never_carry_paths_or_cif_text(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    raw = root / "inputs" / "proteins" / "prot1" / "two_chain_metalc.cif"
    raw.write_bytes(raw.read_bytes() + b"# SECRET-CIF-TEXT\n")
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert str(root) not in str(info.value) and "SECRET" not in str(info.value)
    log = (root / "logs" / "activity.log").read_text(encoding="utf-8")
    assert str(root) not in log and "SECRET" not in log
    assert "code=CHECKSUM_MISMATCH phase=raw" in log


# --------------------------------------------------------------------------
# T021-112/113 interrupts in ten phases
# --------------------------------------------------------------------------

PHASES = ("preflight", "metadata", "raw", "parse", "plan", "serialize", "verify", "reserve", "publish", "presentation")


def _install_interrupt(phase, monkeypatch, exc, root):
    def raising(*args, **kwargs):
        raise exc

    if phase == "preflight":
        monkeypatch.setattr(storage, "detect_host_profile", raising)
    elif phase in ("metadata", "raw"):
        real = storage._open_for_capture

        def opener(path, profile):
            path = Path(path)
            if phase == "metadata" and path.suffix == ".yaml":
                raise exc
            if phase == "raw" and path.suffix == ".cif" and "inputs" in path.parts:
                raise exc
            return real(path, profile)

        monkeypatch.setattr(storage, "_open_for_capture", opener)
    elif phase == "parse":
        monkeypatch.setattr(receptor_parsing, "parse_receptor_cif_dom021", raising)
    elif phase == "plan":
        monkeypatch.setattr(rm, "build_materialization_plan", raising)
    elif phase == "serialize":
        monkeypatch.setattr(reg, "serialize_audit", raising)
    elif phase == "verify":
        monkeypatch.setattr(reg, "parse_audit", raising)
    elif phase == "reserve":
        monkeypatch.setattr(storage, "_fsync", raising)
    elif phase == "publish":
        monkeypatch.setattr(storage, "_rename_noreplace", raising)
    elif phase == "presentation":
        real_read = svc._read_artifact_bundle

        def reader(store, artifact_id, read_phase):
            if read_phase == "presentation":
                raise exc
            return real_read(store, artifact_id, read_phase)

        monkeypatch.setattr(svc, "_read_artifact_bundle", reader)


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("kind", ["keyboard-interrupt", "system-exit"])
def test_t021_112_t021_113_interrupt_same_instance_and_private_unwind(tmp_path, host_profile, monkeypatch, phase, kind):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    exc = KeyboardInterrupt() if kind == "keyboard-interrupt" else SystemExit(7)
    _install_interrupt(phase, monkeypatch, exc, root)
    log_before = (root / "logs" / "activity.log").read_text(encoding="utf-8")
    with pytest.raises(type(exc)) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value is exc
    if kind == "system-exit":
        assert info.value.code == 7
    assert_no_private_residue(root)
    published = entries(root, "scientific", "receptor_materializations")
    if phase == "presentation":
        assert len(published) == 1  # after commit: never compensated
    else:
        assert published == []
    # no scientific error line replaced the interruption
    log_after = (root / "logs" / "activity.log").read_text(encoding="utf-8")
    assert log_after == log_before


# --------------------------------------------------------------------------
# T021-117 limits, T021-116 casefold roots
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "limit,phase",
    [("MAX_AUDIT_BYTES", "serialize"), ("MAX_STRUCTURE_BYTES", "serialize"), ("MAX_MANIFEST_BYTES", "serialize"),
     ("MAX_RAW_BYTES", "raw"), ("MAX_RECORD020_BYTES", "metadata")],
)
def test_t021_117_limits_refuse_before_publication(tmp_path, host_profile, monkeypatch, limit, phase):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    monkeypatch.setattr(reg, limit, 64)
    with pytest.raises(rm.MaterializationExecutionError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "LIMIT_EXCEEDED" and info.value.phase == phase
    assert entries(root, "scientific", "receptor_materializations") == []
    assert_no_private_residue(root)


def test_t021_117_preview_limit_refuses_without_truncation(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    monkeypatch.setattr(reg, "MAX_PREVIEW_BYTES", 64)
    with pytest.raises(rm.MaterializationExecutionError) as info:
        svc.preview_receptor_materialization(root, selection_id="sel1", unaddressed_components="preserve")
    assert info.value.code == "LIMIT_EXCEEDED" and info.value.phase == "serialize"


def test_t021_116_case_variant_root_alias_refused(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy = declare(root)
    alias = root / "scientific" / "Receptor_Materializations"
    if not (root / "scientific" / "receptor_materializations").exists():
        alias.mkdir()
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    assert info.value.code == "UNSAFE_PATH"
    assert os.listdir(alias) == []
    assert_no_private_residue(root)


# --------------------------------------------------------------------------
# T021-100/101/102/114 real processes
# --------------------------------------------------------------------------

_CHILD = r'''
import json, os, sys, time
from pathlib import Path
import molecular.receptor_materialization_storage as storage
import molecular.receptor_materialization_service as svc
if os.name != "nt":
    storage.detect_host_profile = lambda project_dir: storage.POSIX_LOGIC_HARNESS
project, policy_id, mode, signal_dir = sys.argv[1:5]
signal = Path(signal_dir)
real_rename = storage._rename_noreplace

def wait_for(name, timeout=120):
    deadline = time.monotonic() + timeout
    while not (signal / name).exists():
        if time.monotonic() > deadline:
            raise SystemExit(90)
        time.sleep(0.02)

if mode == "pause-before-commit":
    def hooked(src, dst, profile):
        (signal / "ready").write_text(str(os.getpid()))
        wait_for("go")
        return real_rename(src, dst, profile)
    storage._rename_noreplace = hooked
elif mode == "crash-before-commit":
    def hooked(src, dst, profile):
        (signal / "ready").write_text(str(os.getpid()))
        os._exit(17)
    storage._rename_noreplace = hooked
try:
    out = svc.materialize_receptor_selection(Path(project), policy_id=policy_id)
    print(json.dumps({"status": "ok", "reused": out.reused, "artifact_id": out.manifest.artifact_id, "pid": os.getpid()}))
except (svc.MaterializationStorageError, svc.MaterializationPostCommitError) as error:
    print(json.dumps({"status": "error", "code": error.code, "pid": os.getpid()}))
'''


def _child(tmp_path: Path, root: Path, policy_id: str, mode: str, name: str) -> subprocess.Popen:
    script = tmp_path / "child_run.py"
    if not script.exists():
        script.write_text(_CHILD, encoding="utf-8")
    signal = tmp_path / f"signal-{name}"
    signal.mkdir(exist_ok=True)
    return subprocess.Popen(
        [sys.executable, str(script), str(root), policy_id, mode, str(signal)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmp_path),
    )


def _wait_file(path: Path, process: subprocess.Popen, timeout=120):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if process.poll() is not None:
            raise AssertionError(f"child exited early: {process.communicate()}")
        if time.monotonic() > deadline:
            raise AssertionError("timeout waiting for the child")
        time.sleep(0.02)


def _result(process: subprocess.Popen) -> dict:
    out, err = process.communicate(timeout=180)
    assert process.returncode == 0, err
    return json.loads(out.strip().splitlines()[-1])


def test_t021_101_two_real_processes_same_key_one_publishes_other_busy(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy_id = declare(root).policy.policy_id
    first = _child(tmp_path, root, policy_id, "pause-before-commit", "a")
    _wait_file(tmp_path / "signal-a" / "ready", first)
    second = _child(tmp_path, root, policy_id, "none", "b")
    second_result = _result(second)
    assert second_result == {"status": "error", "code": "RESERVATION_BUSY", "pid": second_result["pid"]}
    (tmp_path / "signal-a" / "go").write_text("go")
    first_result = _result(first)
    assert first_result["status"] == "ok" and first_result["reused"] is False
    assert first_result["pid"] != second_result["pid"]
    bundle = root / "scientific" / "receptor_materializations" / first_result["artifact_id"]
    published = tree(bundle)
    third = _child(tmp_path, root, policy_id, "none", "c")
    assert _result(third)["reused"] is True
    assert tree(bundle) == published  # never overwritten
    assert entries(root, "scientific", "receptor_materializations") == [first_result["artifact_id"]]
    assert_no_private_residue(root)


def test_t021_102_two_real_processes_different_keys_independent_work(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy_a = declare(root, declared_by="Dr. A").policy.policy_id
    policy_b = declare(root, declared_by="Dr. B").policy.policy_id
    assert policy_a != policy_b
    first = _child(tmp_path, root, policy_a, "pause-before-commit", "a")
    second = _child(tmp_path, root, policy_b, "pause-before-commit", "b")
    _wait_file(tmp_path / "signal-a" / "ready", first)
    _wait_file(tmp_path / "signal-b" / "ready", second)
    work = entries(root, "scientific", "receptor_materialization_work")
    locks = entries(root, "scientific", "receptor_materialization_locks")
    assert len(work) == 2 and len(locks) == 2
    (tmp_path / "signal-b" / "go").write_text("go")
    result_b = _result(second)
    assert entries(root, "scientific", "receptor_materialization_work") == [w for w in work if w in os.listdir(root / "scientific" / "receptor_materialization_work")]
    assert len(entries(root, "scientific", "receptor_materialization_work")) == 1  # A's work untouched by B
    (tmp_path / "signal-a" / "go").write_text("go")
    result_a = _result(first)
    assert result_a["status"] == result_b["status"] == "ok"
    assert result_a["artifact_id"] != result_b["artifact_id"]
    for artifact_id in (result_a["artifact_id"], result_b["artifact_id"]):
        svc.load_receptor_materialization_artifact(root, artifact_id)
    assert_no_private_residue(root)


def test_t021_100_reader_during_publication_sees_only_final_bundle(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy_id = declare(root).policy.policy_id
    writer = _child(tmp_path, root, policy_id, "pause-before-commit", "a")
    _wait_file(tmp_path / "signal-a" / "ready", writer)
    lock = entries(root, "scientific", "receptor_materialization_locks")[0]
    artifact_id = lock[len("artifact-"):-len(".lock")]
    work = entries(root, "scientific", "receptor_materialization_work")
    assert len(work) == 1
    assert entries(root, "scientific", "receptor_materialization_work", work[0]) == [
        "audit.json", "manifest.yaml", "receptor.cif",
    ]
    with pytest.raises(MaterializationStorageError) as info:
        svc.load_receptor_materialization_artifact(root, artifact_id)
    assert info.value.code == "ARTIFACT_INTEGRITY"  # work is never a result
    (tmp_path / "signal-a" / "go").write_text("go")
    assert _result(writer)["artifact_id"] == artifact_id
    assert svc.load_receptor_materialization_artifact(root, artifact_id).manifest.artifact_id == artifact_id


def test_t021_114_process_killed_before_commit_leaves_diagnosable_orphans(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp")
    policy_id = declare(root).policy.policy_id
    crashed = _child(tmp_path, root, policy_id, "crash-before-commit", "a")
    crashed.communicate(timeout=180)
    assert crashed.returncode == 17
    assert entries(root, "scientific", "receptor_materializations") == []
    locks = entries(root, "scientific", "receptor_materialization_locks")
    work = entries(root, "scientific", "receptor_materialization_work")
    assert len(locks) == 1 and len(work) == 1
    lock_payload = json.loads((root / "scientific" / "receptor_materialization_locks" / locks[0]).read_bytes())
    assert set(lock_payload) == {"attempt", "key", "kind", "nonce", "reservation_kind", "version"}
    assert lock_payload["reservation_kind"] == "artifact"
    with pytest.raises(MaterializationStorageError) as info:
        svc.materialize_receptor_selection(root, policy_id=policy_id)
    assert info.value.code == "RESERVATION_BUSY"
    assert entries(root, "scientific", "receptor_materialization_locks") == locks
    assert entries(root, "scientific", "receptor_materialization_work") == work
    with pytest.raises(MaterializationStorageError) as info:
        svc.load_receptor_materialization_artifact(root, lock_payload["key"])
    assert info.value.code == "ARTIFACT_INTEGRITY"


def test_concurrent_same_key_declaration_never_overwrites_policy(tmp_path, host_profile, monkeypatch):
    root = build_experiment(tmp_path / "exp")
    first = declare(root)
    path = root / first.relative_path
    original = path.read_bytes()
    second = declare(root)
    assert second.reused and path.read_bytes() == original
    assert second.policy.declared_at == first.policy.declared_at


def test_real_3dg1_deposition_end_to_end_with_outside_acknowledgement(tmp_path, host_profile):
    root = build_experiment(tmp_path / "exp", raw=THREE_DG1)
    policy = declare(root)
    assert policy.policy.outside_occurrence_count == 2 and policy.policy.acknowledge_outside_key is not None
    run = svc.materialize_receptor_selection(root, policy_id=policy.policy.policy_id)
    audit = json.loads((root / run.audit_relative_path).read_bytes())
    assert audit["source_entry_id"] == "3DG1"
    assert audit["special_positions"]["source_annotation_count"] == 1
    assert run.manifest.summary.retained_atom_count == 41


def test_new_modules_import_without_gemmi_or_rdkit():
    code = (
        "import sys\n"
        "sys.modules['gemmi'] = None\n"
        "sys.modules['rdkit'] = None\n"
        "import molecular.receptor_materialization_storage\n"
        "import molecular.receptor_materialization_registry\n"
        "import molecular.receptor_materialization_service\n"
        "assert sys.modules['gemmi'] is None and sys.modules['rdkit'] is None\n"
        "print('imports-ok')\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "imports-ok"


def test_engine_absent_is_configuration_error_without_import(tmp_path):
    code = (
        "import sys, os\n"
        "sys.modules['gemmi'] = None\n"
        "import importlib.util\n"
        "real = importlib.util.find_spec\n"
        "importlib.util.find_spec = lambda name, *a: None if name == 'gemmi' else real(name, *a)\n"
        "import molecular.receptor_materialization_storage as storage\n"
        "import molecular.receptor_materialization_service as svc\n"
        "storage.detect_host_profile = lambda p: storage.POSIX_LOGIC_HARNESS\n"
        "try:\n"
        "    svc.preview_receptor_materialization(sys.argv[1], selection_id='sel1', unaddressed_components='preserve')\n"
        "except svc.rm.MaterializationConfigurationError as error:\n"
        "    print(error.code, error.phase)\n"
    )
    (tmp_path / "exp").mkdir()
    completed = subprocess.run([sys.executable, "-c", code, str(tmp_path / "exp")], capture_output=True, text=True, timeout=120)
    assert completed.stdout.strip() == "ENGINE_UNAVAILABLE preflight", completed.stderr
    assert os.listdir(tmp_path / "exp") == ["logs"]
