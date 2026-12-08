"""Application Service for receptor materialization (Increment 021,
Checkpoint 3 - frozen specification Sections 5, 8, 12-17).

Public functions (Section 17; `project_dir` is an already-resolved
experiment directory):

* `preview_receptor_materialization(project_dir, *, selection_id, unaddressed_components)`
* `declare_receptor_materialization(project_dir, *, selection_id, unaddressed_components,
  acknowledge_plan_key, acknowledge_exclusions_key, acknowledge_outside_key, declared_by)`
* `materialize_receptor_selection(project_dir, *, policy_id)`
* `load_receptor_materialization_policy(project_dir, policy_id)`
* `load_receptor_materialization_artifact(project_dir, artifact_id)`

Validation order (Section 16): ids -> host/engine -> capture/links ->
RAW/DOM/limits -> selection -> acknowledgements -> publication. Each
operation captures each of its four 020 records and the RAW once, runs the
single approved CP2 kernel once (through the additive audit bridge), never
calls an inspect/resolve flow, never retries automatically, and records
exactly one activity line. Imports of this module never import Gemmi or
RDKit; the engine is checked late (`importlib` metadata), before any work
directory exists.

Failures surface as the five Section 16 classes with a typed `details`
(`MaterializationErrorDetails`); KeyboardInterrupt/SystemExit always
propagate as the same instance, after only this attempt's own private
resources are unwound. No CLI is implemented here (Checkpoint 4).
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import yaml
from pydantic import ValidationError

from molecular import activity
from molecular import receptor_materialization as rm
from molecular import receptor_materialization_registry as reg
from molecular import receptor_materialization_storage as storage
from molecular import receptor_parsing
from molecular.inputs import ProteinInput, validate_input_id
from molecular.receptor_inspection import ReceptorInspectionReport
from molecular.receptor_materialization_registry import (
    ArtifactOutcome,
    MaterializationPostCommitError,
    MaterializationStorageError,
    PolicyOutcome,
    PreviewOutcome,
)
from molecular.receptor_resolution import ResolvedReceptorSelection
from molecular.receptor_selection import ReceptorSelectionPolicy

_APPLICATION_DISTRIBUTION = "molecular-platform"

_MATERIALIZATION_ERRORS = reg.MATERIALIZATION_ERRORS


# --------------------------------------------------------------------------
# Activity (Section 15): one line per service operation
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ReceptorMaterializationActivityDetails:
    """Fixed, validated fields only - ids already validated by this
    service (or the literal `none`), counts, a closed code and phase. No
    path, CIF text or native message ever reaches the activity log."""

    selection_id: str
    policy_id: str
    artifact_id: str
    reused: bool
    code: str
    phase: str
    committed: str
    retained_atom_count: int
    removed_atom_count: int


class _Operation:
    def __init__(self, project_dir: Path, command: str) -> None:
        self.project_dir = Path(project_dir)
        self.command = command
        self.selection_id: Optional[str] = None
        self.protein_input_id: Optional[str] = None
        self.policy_id: Optional[str] = None
        self.artifact_id: Optional[str] = None
        self.reused = False
        self.retained = 0
        self.removed = 0

    def _details(self, *, code: str, phase: str, committed: Optional[bool]) -> ReceptorMaterializationActivityDetails:
        return ReceptorMaterializationActivityDetails(
            selection_id=self.selection_id or "none", policy_id=self.policy_id or "none",
            artifact_id=self.artifact_id or "none", reused=self.reused, code=code, phase=phase,
            committed="none" if committed is None else str(committed).lower(),
            retained_atom_count=self.retained, removed_atom_count=self.removed,
        )

    def record(self, outcome: str, *, code: str, phase: str, committed: Optional[bool]) -> None:
        activity.record_activity(
            self.project_dir, command=self.command, outcome=outcome,
            details=self._details(code=code, phase=phase, committed=committed),
        )

    def fail(self, error: Exception, *, committed: Optional[bool] = False, removals: Tuple[str, ...] = ()) -> Exception:
        reg.attach_error_details(
            error, protein_input_id=self.protein_input_id, selection_id=self.selection_id,
            policy_id=self.policy_id, artifact_id=self.artifact_id, committed=committed,
            unconfirmed_removals=removals,
        )
        try:
            self.record("error", code=error.code, phase=error.phase, committed=error.details.committed)
        except Exception:
            reg.attach_error_details(error, secondary_activity_error=True)
        return error


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _require_input_id(value, *, field_name: str) -> str:
    try:
        validated = validate_input_id(value)
    except ValueError as error:
        raise rm.MaterializationInputError("INVALID_ID", f"{field_name} is not a valid id", phase="preflight") from error
    if not storage.is_windows_eligible_component(f"{validated}.yaml"):
        raise rm.MaterializationInputError(
            "INVALID_ID", f"{field_name} is not eligible as a Windows file name", phase="preflight",
        )
    return validated


def _require_hex(value, *, field_name: str, nullable: bool) -> Optional[str]:
    if value is None and nullable:
        return None
    if value is None:
        raise rm.MaterializationInputError("MISSING_ACK", f"{field_name} is required", phase="preflight")
    try:
        return rm.validate_hex64(value)
    except ValueError as error:
        raise rm.MaterializationInputError(
            "INVALID_ID", f"{field_name} must be a lowercase 64-hex digest", phase="preflight",
        ) from error


def _require_unaddressed(value) -> str:
    if not isinstance(value, str) or value not in ("preserve", "require-disposition"):
        raise rm.MaterializationInputError(
            "UNSUPPORTED_REQUEST", "unaddressed_components must be preserve|require-disposition", phase="preflight",
        )
    return value


def _require_declared_by(value) -> str:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 200
        or not value.strip()
        or any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)
    ):
        raise rm.MaterializationInputError(
            "INVALID_ID", "declared_by must be 1-200 visible characters without control characters", phase="preflight",
        )
    return value


def _require_engine() -> None:
    """Late engine check without importing Gemmi (Section 3)."""

    if importlib.util.find_spec("gemmi") is None:
        raise rm.MaterializationConfigurationError("ENGINE_UNAVAILABLE", "Gemmi is not installed", phase="preflight")
    try:
        version = importlib.metadata.version("gemmi")
    except importlib.metadata.PackageNotFoundError as error:
        raise rm.MaterializationConfigurationError(
            "ENGINE_UNAVAILABLE", "Gemmi distribution metadata is missing", phase="preflight",
        ) from error
    if version != rm.ENGINE_VERSION:
        raise rm.MaterializationConfigurationError(
            "ENGINE_VERSION", "installed Gemmi is not the pinned engine version", phase="preflight",
        )


def _application_version() -> str:
    """Observed `molecular-platform` distribution version (Section 12);
    never an invented build SHA. Absence is a host configuration error."""

    try:
        version = importlib.metadata.version(_APPLICATION_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as error:
        raise rm.MaterializationConfigurationError(
            "UNSUPPORTED_PLATFORM", "the molecular-platform distribution is not installed", phase="preflight",
        ) from error
    try:
        return reg._validate_runtime_text(version)
    except ValueError as error:
        raise rm.MaterializationConfigurationError(
            "UNSUPPORTED_PLATFORM", "the installed distribution version is not usable", phase="preflight",
        ) from error


def _runtime_python() -> str:
    return reg._validate_runtime_text(f"{platform.python_implementation()} {platform.python_version()}")


def _preflight(project_dir: Path) -> storage.ExperimentStorage:
    profile = storage.detect_host_profile(project_dir)
    _require_engine()
    return storage.ExperimentStorage(project_dir, profile)


# --------------------------------------------------------------------------
# Section 5: source capture
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _CapturedSources:
    protein_input: ProteinInput
    inspection: ReceptorInspectionReport
    selection: ReceptorSelectionPolicy
    resolution: ResolvedReceptorSelection
    source_context: rm.SourceContext
    raw_bytes: bytes


_COMPRESSED_SUFFIXES = (".gz", ".bz2", ".xz", ".zip")


def _decode_record(data: bytes, model_cls, *, label: str):
    """NOTE-F1: hash is of the captured bytes; decode strict UTF-8 (a BOM
    stays a BOM character, exactly as `read_text(encoding="utf-8")`), apply
    universal newlines to the text only, then `yaml.safe_load` and the
    existing 020 model."""

    try:
        text = data.decode("utf-8", errors="strict")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        value = yaml.safe_load(text)
        return model_cls.model_validate(value)
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError, TypeError, ValueError) as error:
        raise rm.MaterializationConfigurationError(
            "INVALID_RECORD", f"the {label} record is not valid", phase="metadata",
        ) from error


def _capture_record(store: storage.ExperimentStorage, parts: Tuple[str, ...], *, label: str):
    try:
        return store.capture_file(parts, max_bytes=reg.MAX_RECORD020_BYTES, phase="metadata")
    except storage.SourceMissingError as error:
        raise rm.MaterializationConfigurationError(
            "INVALID_RECORD", f"the {label} record does not exist", phase="metadata",
        ) from error
    except storage.SourceTooLargeError as error:
        raise rm.MaterializationExecutionError(
            "LIMIT_EXCEEDED", f"the {label} record exceeds 16 MiB", phase="metadata",
        ) from error


def _validate_raw_relative_path(raw_path: str, protein_input_id: str) -> Tuple[str, ...]:
    """Lexical containment of acquisition.raw_artifact.path under
    `inputs/proteins/<ProteinInput.id>/` (Section 5). Real containment is
    proven by the storage chain walk (no link/reparse at any level)."""

    def unsafe(message: str) -> MaterializationStorageError:
        return MaterializationStorageError("UNSAFE_PATH", message, phase="raw")

    if not isinstance(raw_path, str) or not raw_path:
        raise unsafe("the RAW path is empty")
    if "\\" in raw_path or raw_path.startswith("/") or raw_path.startswith("//") or ":" in raw_path:
        raise unsafe("the RAW path is absolute, drive-qualified or not in canonical form")
    parts = tuple(raw_path.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise unsafe("the RAW path has an empty, '.' or '..' component")
    prefix = ("inputs", "proteins", protein_input_id)
    if len(parts) <= len(prefix) or parts[: len(prefix)] != prefix:
        raise unsafe("the RAW path is not contained in its ProteinInput directory")
    for part in parts:
        if not storage.is_windows_eligible_component(part):
            raise unsafe("a RAW path component is not Windows-eligible")
    if parts[-1].lower().endswith(_COMPRESSED_SUFFIXES):
        raise rm.MaterializationExecutionError(
            "INVALID_CIF", "compressed RAW extensions are never accepted", phase="raw",
        )
    return parts


def _snapshot(kind: str, record_id: str, captured: storage.CapturedFile, schema_version) -> rm.RecordSnapshot:
    try:
        return rm.RecordSnapshot(
            kind=kind, id=record_id, sha256=captured.sha256, size_bytes=captured.size_bytes,
            schema_version=schema_version,
        )
    except ValidationError as error:
        raise rm.MaterializationConfigurationError(
            "INVALID_RECORD", f"the {kind} record has an unsupported schema identity", phase="metadata",
        ) from error


def _capture_sources(store: storage.ExperimentStorage, selection_id: str, op: _Operation) -> _CapturedSources:
    selection_file = _capture_record(
        store, ("scientific", "receptor_selections", f"{selection_id}.yaml"), label="selection",
    )
    selection = _decode_record(selection_file.data, ReceptorSelectionPolicy, label="selection")
    if selection.selection_id != selection_id:
        raise rm.MaterializationConfigurationError(
            "IDENTITY_MISMATCH", "the selection record's internal id differs from the request", phase="metadata",
        )
    resolution_file = _capture_record(
        store, ("scientific", "receptor_selections", "resolved", f"{selection_id}.yaml"), label="resolution",
    )
    resolution = _decode_record(resolution_file.data, ResolvedReceptorSelection, label="resolution")
    if resolution.resolved_selection_id != selection_id or resolution.policy_selection_id != selection_id:
        raise rm.MaterializationConfigurationError(
            "IDENTITY_MISMATCH", "the resolution record's internal ids differ from the request", phase="metadata",
        )
    inspection_id = selection.inspection_id
    inspection_file = _capture_record(
        store, ("scientific", "receptor_inspections", f"{inspection_id}.yaml"), label="inspection",
    )
    inspection = _decode_record(inspection_file.data, ReceptorInspectionReport, label="inspection")
    if inspection.inspection_id != inspection_id:
        raise rm.MaterializationConfigurationError(
            "IDENTITY_MISMATCH", "the inspection record's internal id differs from its reference", phase="metadata",
        )
    protein_input_id = selection.protein_input_id
    if not storage.is_windows_eligible_component(f"{protein_input_id}.yaml"):
        raise MaterializationStorageError(
            "UNSAFE_PATH", "the referenced ProteinInput id is not Windows-eligible", phase="metadata",
        )
    op.protein_input_id = protein_input_id
    protein_file = _capture_record(store, ("inputs", "proteins", f"{protein_input_id}.yaml"), label="protein input")
    protein_input = _decode_record(protein_file.data, ProteinInput, label="protein input")
    if protein_input.id != protein_input_id:
        raise rm.MaterializationConfigurationError(
            "IDENTITY_MISMATCH", "the ProteinInput record's internal id differs from its reference", phase="metadata",
        )

    records = (
        _snapshot("protein", protein_input.id, protein_file, None),
        _snapshot("inspection", inspection.inspection_id, inspection_file, inspection.inspection_schema_version),
        _snapshot("selection", selection.selection_id, selection_file, selection.schema_version),
        _snapshot("resolution", resolution.resolved_selection_id, resolution_file, resolution.schema_version),
    )
    # Links first (Section 16 order): the pure CP1 cross-check over the four
    # captured snapshots, before the RAW is touched.
    rm.build_source_context(
        protein_input=protein_input, inspection_report=inspection, policy=selection,
        resolved_selection=resolution, raw_size_bytes=0, records=records,
    )

    raw_parts = _validate_raw_relative_path(protein_input.acquisition.raw_artifact.path, protein_input.id)
    try:
        raw = store.capture_file(raw_parts, max_bytes=reg.MAX_RAW_BYTES, phase="raw")
    except storage.SourceMissingError as error:
        raise MaterializationStorageError("IO_ERROR", "the RAW artifact does not exist", phase="raw") from error
    except storage.SourceTooLargeError as error:
        raise rm.MaterializationExecutionError("LIMIT_EXCEEDED", "the RAW artifact exceeds 16 MiB", phase="raw") from error
    if raw.sha256 != protein_input.acquisition.raw_artifact.checksum:
        raise rm.MaterializationConfigurationError(
            "CHECKSUM_MISMATCH", "the captured RAW bytes do not match the recorded checksum", phase="raw",
        )
    source_context = rm.build_source_context(
        protein_input=protein_input, inspection_report=inspection, policy=selection,
        resolved_selection=resolution, raw_size_bytes=raw.size_bytes, records=records,
    )
    return _CapturedSources(
        protein_input=protein_input, inspection=inspection, selection=selection, resolution=resolution,
        source_context=source_context, raw_bytes=raw.data,
    )


def _run_kernel(sources: _CapturedSources, unaddressed_components: str):
    """The single orchestration of the approved CP2 kernel, through the
    additive audit bridge (one parse of the captured RAW bytes)."""

    return receptor_parsing.materialize_receptor_cif021_with_audit(
        source_context=sources.source_context, resolved_selection=sources.resolution,
        unaddressed_components=unaddressed_components, raw_bytes=sources.raw_bytes,
    )


def _plan_counts(bridge) -> reg.Summary:
    try:
        return reg.build_preview_counts(bridge.adapter_result.plan, bridge.atom_observations)
    except (reg.AuditBuildError, ValidationError) as error:
        raise rm.MaterializationExecutionError(
            "INVALID_OUTPUT", "the plan and its source observations disagree", phase="plan",
        ) from error


# --------------------------------------------------------------------------
# Readers (Section 18)
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _LoadedPolicy:
    record: rm.PolicyRecord
    file_sha256: str


@dataclasses.dataclass(frozen=True)
class _LoadedArtifact:
    manifest: reg.ManifestRecord
    audit: reg.AuditRecord


def _integrity(message: str, phase: str) -> MaterializationStorageError:
    return MaterializationStorageError("ARTIFACT_INTEGRITY", message, phase=phase, committed=False)


def _read_policy_bundle(store: storage.ExperimentStorage, policy_id: str, phase: str) -> _LoadedPolicy:
    files = store.read_bundle(
        reg.policy_relative_dir(policy_id), {reg.POLICY_FILENAME: reg.MAX_POLICY_BYTES}, phase,
    )
    captured = files[reg.POLICY_FILENAME]
    try:
        record = reg.parse_policy(captured.data)
    except reg.RecordFormatError as error:
        raise _integrity("policy.yaml is not a valid, canonical policy record", phase) from error
    if record.policy_id != policy_id:
        raise _integrity("policy.yaml does not belong to its directory id", phase)
    return _LoadedPolicy(record=record, file_sha256=captured.sha256)


def _read_artifact_bundle(store: storage.ExperimentStorage, artifact_id: str, phase: str) -> _LoadedArtifact:
    files = store.read_bundle(
        reg.artifact_relative_dir(artifact_id),
        {
            reg.MANIFEST_FILENAME: reg.MAX_MANIFEST_BYTES,
            reg.STRUCTURE_FILENAME: reg.MAX_STRUCTURE_BYTES,
            reg.AUDIT_FILENAME: reg.MAX_AUDIT_BYTES,
        },
        phase,
    )
    try:
        manifest = reg.parse_manifest(files[reg.MANIFEST_FILENAME].data)
        audit = reg.parse_audit(files[reg.AUDIT_FILENAME].data)
    except reg.RecordFormatError as error:
        raise _integrity("a bundle record is not valid and canonical", phase) from error
    if manifest.artifact_id != artifact_id:
        raise _integrity("manifest.yaml does not belong to its directory id", phase)
    for name, descriptor in ((reg.STRUCTURE_FILENAME, manifest.structure), (reg.AUDIT_FILENAME, manifest.audit)):
        captured = files[name]
        if captured.sha256 != descriptor.sha256 or captured.size_bytes != descriptor.size_bytes:
            raise _integrity("a payload hash/size disagrees with the manifest", phase)
    try:
        reg.verify_artifact_coherence(manifest, audit)
    except reg.RecordFormatError as error:
        raise _integrity("the audit is not coherent with the manifest", phase) from error
    return _LoadedArtifact(manifest=manifest, audit=audit)


def _policy_outcome(policy: rm.PolicyRecord, reused: bool) -> PolicyOutcome:
    return PolicyOutcome(
        policy=policy, reused=reused, commit_state="published",
        relative_path=reg.join_relative(reg.policy_relative_dir(policy.policy_id) + (reg.POLICY_FILENAME,)),
    )


def _artifact_outcome(manifest: reg.ManifestRecord, reused: bool) -> ArtifactOutcome:
    base = reg.artifact_relative_dir(manifest.artifact_id)
    return ArtifactOutcome(
        manifest=manifest, reused=reused, commit_state="published",
        structure_relative_path=reg.join_relative(base + (reg.STRUCTURE_FILENAME,)),
        audit_relative_path=reg.join_relative(base + (reg.AUDIT_FILENAME,)),
    )


# --------------------------------------------------------------------------
# Private resources of one attempt, and the create-once protocol
# --------------------------------------------------------------------------


class _Attempt:
    """This attempt's own reservation and work directory. `unwind` removes
    only what identity still proves is ours."""

    def __init__(self, store: storage.ExperimentStorage) -> None:
        self.store = store
        self.reservation: Optional[storage.Reservation] = None
        self.work: Optional[storage.WorkDirectory] = None
        self.attempt_id = None

    def unwind(self) -> List[str]:
        removals: List[str] = []
        if self.work is not None:
            removals.extend(self.store.remove_owned_work(self.work))
            self.work = None
        if self.reservation is not None:
            removals.extend(self.store.release_reservation(self.reservation))
            self.reservation = None
        return removals


def _create_once(
    *,
    store: storage.ExperimentStorage,
    attempt: _Attempt,
    kind: str,
    key: str,
    final_parts: Tuple[str, ...],
    load_existing,
    files: Tuple[Tuple[str, bytes], ...],
) -> Tuple[bool, object]:
    """Section 14. Returns (committed_by_this_attempt, existing_or_None).
    Reuse is decided only by `load_existing` (integrity + equivalence,
    raising otherwise). A foreign reservation without an integral result
    is RESERVATION_BUSY - never waited on, expired or removed."""

    if store.bundle_exists(final_parts, "reserve"):
        return False, load_existing()
    import uuid as _uuid

    nonce = _uuid.uuid4().hex
    try:
        attempt.reservation = store.acquire_reservation(kind, key, attempt=nonce, nonce=nonce, phase="reserve")
    except storage.ReservationBusyError as error:
        if store.bundle_exists(final_parts, "reserve"):
            return False, load_existing()
        raise MaterializationStorageError(
            "RESERVATION_BUSY", "another attempt holds this key's reservation", phase="reserve",
        ) from error
    if store.bundle_exists(final_parts, "reserve"):
        return False, load_existing()
    attempt.work = store.create_work_directory("publish")
    for filename, data in files:
        store.write_work_file(attempt.work, filename, data, "publish")
    state = store.publish_work_directory(attempt.work, final_parts, "publish")
    if state == "published":
        attempt.work = None  # the work directory IS the final directory now; never removed
        return True, None
    if state == "destination-exists":
        return False, load_existing()
    if state == "not-published":
        raise MaterializationStorageError("IO_ERROR", "the bundle rename failed before commit", phase="publish")
    # Indeterminate: nothing is removed by assumption. The work directory
    # and this attempt's reservation are kept (the reservation keeps other
    # writers BUSY until a manual diagnosis, Section 14) and reported.
    residues = tuple(
        reg.join_relative(parts)
        for parts in (attempt.work.relative_parts, attempt.reservation.relative_parts)
    )
    attempt.work = None
    attempt.reservation = None
    raise MaterializationPostCommitError(
        "PUBLICATION_UNCERTAIN", "the publication state could not be determined", phase="publish", committed=None,
        unconfirmed_removals=residues,
    )


def _finish_post_commit(op: _Operation, attempt: _Attempt, present) -> object:
    """After this attempt's commit: release own reservation, present from
    the published bundle, log once. Never compensates the result."""

    pending: Optional[MaterializationPostCommitError] = None
    removals = attempt.unwind()
    if removals:
        pending = MaterializationPostCommitError(
            "CLEANUP_AFTER_COMMIT", "own reservation could not be confirmed removed", phase="cleanup",
            committed=True, unconfirmed_removals=tuple(removals),
        )
    outcome = None
    try:
        outcome = present()
    except _MATERIALIZATION_ERRORS as error:
        if pending is None:
            pending = MaterializationPostCommitError(
                "PRESENTATION_AFTER_COMMIT", "the result was published but could not be presented",
                phase="presentation", committed=True,
            )
            pending.__cause__ = error
    if pending is not None:
        raise op.fail(pending, committed=True)
    try:
        op.record("success", code="none", phase="activity", committed=True)
    except Exception as error:
        post = MaterializationPostCommitError(
            "LOG_AFTER_COMMIT", "the result was published but the activity log failed", phase="activity",
            committed=True,
        )
        reg.attach_error_details(
            post, protein_input_id=op.protein_input_id, selection_id=op.selection_id, policy_id=op.policy_id,
            artifact_id=op.artifact_id, committed=True,
        )
        raise post from error
    return outcome


def _record_success_without_commit(op: _Operation) -> None:
    try:
        op.record("success", code="none", phase="activity", committed=False)
    except Exception as error:
        failure = MaterializationStorageError(
            "IO_ERROR", "the activity log failed", phase="activity", committed=False,
        )
        reg.attach_error_details(
            failure, protein_input_id=op.protein_input_id, selection_id=op.selection_id, policy_id=op.policy_id,
            artifact_id=op.artifact_id, committed=False,
        )
        raise failure from error


def _guarded(op: _Operation, attempt: Optional[_Attempt], body):
    """Run `body()`; on a Section 16 error unwind own resources, attach
    typed details and log once; on KeyboardInterrupt/SystemExit unwind
    privately and re-raise the same instance; never convert anything."""

    try:
        return body()
    except _MATERIALIZATION_ERRORS as error:
        removals: Tuple[str, ...] = ()
        if attempt is not None:
            removals = tuple(attempt.unwind())
        committed = False
        if isinstance(error, MaterializationPostCommitError):
            committed = error.committed
        raise op.fail(error, committed=committed, removals=removals)
    except BaseException:
        if attempt is not None:
            try:
                attempt.unwind()
            except Exception:
                pass
        raise


def _cleanup_without_commit(attempt: _Attempt) -> None:
    """No primary error and no commit by this attempt: a failed removal of
    own resources is IO_ERROR/cleanup, never a confirmed cleanup."""

    removals = attempt.unwind()
    if removals:
        error = MaterializationStorageError(
            "IO_ERROR", "own private resources could not be confirmed removed", phase="cleanup", committed=False,
        )
        reg.attach_error_details(error, committed=False, unconfirmed_removals=removals)
        raise error


# --------------------------------------------------------------------------
# Section 17: public operations
# --------------------------------------------------------------------------


def preview_receptor_materialization(
    project_dir: Path, *, selection_id: str, unaddressed_components: str,
) -> PreviewOutcome:
    """Section 8 plan: captures sources, computes X/O, hashes and counts
    (complete, never truncated). Publishes nothing; no consent is created."""

    op = _Operation(project_dir, "receptor-materialization-plan")

    def body() -> PreviewOutcome:
        op.selection_id = _require_input_id(selection_id, field_name="selection_id")
        mode = _require_unaddressed(unaddressed_components)
        store = _preflight(project_dir)
        sources = _capture_sources(store, op.selection_id, op)
        bridge = _run_kernel(sources, mode)
        plan = bridge.adapter_result.plan
        counts = _plan_counts(bridge)
        outcome = PreviewOutcome(plan=plan.plan, plan_key=plan.plan_key, counts=counts, commit_state="not-published")
        if len(reg.serialize_preview(outcome)) > reg.MAX_PREVIEW_BYTES:
            raise rm.MaterializationExecutionError(
                "LIMIT_EXCEEDED", "the serialized preview exceeds 32 MiB", phase="serialize",
            )
        op.retained, op.removed = counts.retained_atom_count, counts.removed_atom_count
        return outcome

    outcome = _guarded(op, None, body)
    _record_success_without_commit(op)
    return outcome


def declare_receptor_materialization(
    project_dir: Path,
    *,
    selection_id: str,
    unaddressed_components: str,
    acknowledge_plan_key: str,
    acknowledge_exclusions_key: Optional[str],
    acknowledge_outside_key: Optional[str],
    declared_by: str,
) -> PolicyOutcome:
    """Section 8/13: recompute the plan, validate the scientist's explicit
    acknowledgements (never filled from computed hashes) and persist the
    policy create-once. A repeated equivalent declaration returns the
    existing record with its original timestamp and bytes."""

    op = _Operation(project_dir, "receptor-materialization-declare")
    store_holder: List[storage.ExperimentStorage] = []
    attempt_holder: List[_Attempt] = []

    def prepare():
        op.selection_id = _require_input_id(selection_id, field_name="selection_id")
        mode = _require_unaddressed(unaddressed_components)
        plan_ack = _require_hex(acknowledge_plan_key, field_name="acknowledge_plan_key", nullable=False)
        exclusions_ack = _require_hex(acknowledge_exclusions_key, field_name="acknowledge_exclusions_key", nullable=True)
        outside_ack = _require_hex(acknowledge_outside_key, field_name="acknowledge_outside_key", nullable=True)
        actor = _require_declared_by(declared_by)
        store = _preflight(project_dir)
        store_holder.append(store)
        sources = _capture_sources(store, op.selection_id, op)
        bridge = _run_kernel(sources, mode)
        plan = bridge.adapter_result.plan
        counts = _plan_counts(bridge)
        op.retained, op.removed = counts.retained_atom_count, counts.removed_atom_count
        candidate = rm.build_policy_record(
            materialization_plan=plan, acknowledge_plan_key=plan_ack, acknowledge_exclusions_key=exclusions_ack,
            acknowledge_outside_key=outside_ack, declared_by=actor, declared_at=_now_utc(),
        )
        op.policy_id = candidate.policy_id
        return plan, candidate

    plan, candidate = _guarded(op, None, prepare)
    store = store_holder[0]
    attempt = _Attempt(store)
    attempt_holder.append(attempt)

    def load_existing() -> rm.PolicyRecord:
        existing = _read_policy_bundle(store, candidate.policy_id, "reserve").record
        return rm.build_policy_record(
            materialization_plan=plan, acknowledge_plan_key=candidate.acknowledge_plan_key,
            acknowledge_exclusions_key=candidate.acknowledge_exclusions_key,
            acknowledge_outside_key=candidate.acknowledge_outside_key, declared_by=candidate.declared_by,
            declared_at=candidate.declared_at, existing=existing,
        )

    def publish():
        data = reg.serialize_policy(candidate)
        if len(data) > reg.MAX_POLICY_BYTES:
            raise rm.MaterializationExecutionError("LIMIT_EXCEEDED", "policy.yaml exceeds 1 MiB", phase="serialize")
        try:
            if reg.parse_policy(data) != candidate:
                raise reg.RecordFormatError("policy round trip differs")
        except reg.RecordFormatError as error:
            raise rm.MaterializationExecutionError(
                "INVALID_OUTPUT", "policy.yaml does not round-trip", phase="verify",
            ) from error
        return _create_once(
            store=store, attempt=attempt, kind="policy", key=candidate.policy_id,
            final_parts=reg.policy_relative_dir(candidate.policy_id), load_existing=load_existing,
            files=((reg.POLICY_FILENAME, data),),
        )

    committed, existing = _guarded(op, attempt, publish)
    if not committed:
        op.reused = True
        _guarded(op, attempt, lambda: _cleanup_without_commit(attempt))
        _record_success_without_commit(op)
        return _policy_outcome(existing, reused=True)

    def present() -> PolicyOutcome:
        loaded = _read_policy_bundle(store, candidate.policy_id, "presentation")
        if loaded.record != candidate:
            raise _integrity("the published policy differs from the declared record", "presentation")
        return _policy_outcome(loaded.record, reused=False)

    return _finish_post_commit(op, attempt, present)


def materialize_receptor_selection(project_dir: Path, *, policy_id: str) -> ArtifactOutcome:
    """Section 13/14 run: recapture sources, recompute the plan, compare it
    integrally with the declared policy BEFORE any reuse or write, then
    reuse an integral equivalent bundle or publish a new one create-once.
    Corruption never triggers rebuild/overwrite."""

    op = _Operation(project_dir, "receptor-materialization-run")
    holder = {}

    def prepare():
        op.policy_id = _require_hex(policy_id, field_name="policy_id", nullable=False)
        store = _preflight(project_dir)
        application_version = _application_version()
        loaded_policy = _read_policy_bundle(store, op.policy_id, "metadata")
        policy = loaded_policy.record
        op.selection_id = policy.sources.selection_id
        op.protein_input_id = policy.sources.protein_input_id
        sources = _capture_sources(store, policy.sources.selection_id, op)
        bridge = _run_kernel(sources, policy.unaddressed_components)
        plan = bridge.adapter_result.plan
        differing = reg.verify_policy_matches_plan(policy, plan)
        if differing is not None:
            raise rm.MaterializationConfigurationError(
                "SOURCE_CHANGED", f"the recomputed plan differs from the declared policy ({differing})", phase="plan",
            )
        rm.build_policy_record(
            materialization_plan=plan, acknowledge_plan_key=policy.acknowledge_plan_key,
            acknowledge_exclusions_key=policy.acknowledge_exclusions_key,
            acknowledge_outside_key=policy.acknowledge_outside_key, declared_by=policy.declared_by,
            declared_at=policy.declared_at, existing=policy,
        )
        artifact_id = rm.compute_request_key(
            policy_id=policy.policy_id, policy_file_sha256=loaded_policy.file_sha256,
            source_context_key=policy.source_context_key, plan_key=policy.plan_key,
            profile=policy.profile_version, algorithm=policy.algorithm_version,
            catalogue_sha256=policy.catalogue_sha256, engine=policy.engine,
            application_version=application_version,
        )
        op.artifact_id = artifact_id
        counts = _plan_counts(bridge)
        op.retained, op.removed = counts.retained_atom_count, counts.removed_atom_count

        # serialize (Section 12/13): audit, then manifest bound to its bytes
        try:
            audit = reg.build_audit_record(
                materialization_plan=plan, atom_observations=bridge.atom_observations,
                source_entry_id=bridge.source_entry_id, policy=policy,
            )
        except (reg.AuditBuildError, ValidationError) as error:
            raise rm.MaterializationExecutionError(
                "INVALID_OUTPUT", "the audit record could not be built from the plan", phase="serialize",
            ) from error
        audit_bytes = reg.serialize_audit(audit)
        structure_bytes = bridge.adapter_result.output_bytes
        if len(structure_bytes) > reg.MAX_STRUCTURE_BYTES or len(audit_bytes) > reg.MAX_AUDIT_BYTES:
            raise rm.MaterializationExecutionError(
                "LIMIT_EXCEEDED", "receptor.cif or audit.json exceeds 32 MiB", phase="serialize",
            )
        manifest = reg.build_manifest_record(
            artifact_id=artifact_id, policy=policy, policy_file_sha256=loaded_policy.file_sha256,
            application_version=application_version, runtime_python=_runtime_python(),
            structure_bytes=structure_bytes, audit_bytes=audit_bytes, audit=audit, created_at=_now_utc(),
        )
        manifest_bytes = reg.serialize_manifest(manifest)
        if len(manifest_bytes) > reg.MAX_MANIFEST_BYTES:
            raise rm.MaterializationExecutionError("LIMIT_EXCEEDED", "manifest.yaml exceeds 1 MiB", phase="serialize")

        # verify (Section 18): records round-trip byte-exactly and cohere
        try:
            if reg.parse_audit(audit_bytes) != audit or reg.parse_manifest(manifest_bytes) != manifest:
                raise reg.RecordFormatError("record round trip differs")
            reg.verify_artifact_coherence(manifest, audit)
        except reg.RecordFormatError as error:
            raise rm.MaterializationExecutionError(
                "INVALID_OUTPUT", "the bundle records do not verify", phase="verify",
            ) from error
        holder.update(store=store, files=(
            (reg.MANIFEST_FILENAME, manifest_bytes),
            (reg.STRUCTURE_FILENAME, structure_bytes),
            (reg.AUDIT_FILENAME, audit_bytes),
        ))
        return artifact_id

    artifact_id = _guarded(op, None, prepare)
    store = holder["store"]
    attempt = _Attempt(store)

    def load_existing() -> reg.ManifestRecord:
        return _read_artifact_bundle(store, artifact_id, "reserve").manifest

    def publish():
        return _create_once(
            store=store, attempt=attempt, kind="artifact", key=artifact_id,
            final_parts=reg.artifact_relative_dir(artifact_id), load_existing=load_existing, files=holder["files"],
        )

    committed, existing = _guarded(op, attempt, publish)
    if not committed:
        op.reused = True
        _guarded(op, attempt, lambda: _cleanup_without_commit(attempt))
        _record_success_without_commit(op)
        return _artifact_outcome(existing, reused=True)

    def present() -> ArtifactOutcome:
        loaded = _read_artifact_bundle(store, artifact_id, "presentation")
        return _artifact_outcome(loaded.manifest, reused=False)

    return _finish_post_commit(op, attempt, present)


def load_receptor_materialization_policy(project_dir: Path, policy_id: str) -> PolicyOutcome:
    """show-policy: validated reader; never reruns RAW, never claims the
    external sources are currently available."""

    op = _Operation(project_dir, "receptor-materialization-show-policy")

    def body() -> PolicyOutcome:
        op.policy_id = _require_hex(policy_id, field_name="policy_id", nullable=False)
        store = storage.ExperimentStorage(project_dir, storage.detect_host_profile(project_dir))
        loaded = _read_policy_bundle(store, op.policy_id, "metadata")
        op.selection_id = loaded.record.sources.selection_id
        return _policy_outcome(loaded.record, reused=False)

    outcome = _guarded(op, None, body)
    _record_success_without_commit(op)
    return outcome


def load_receptor_materialization_artifact(project_dir: Path, artifact_id: str) -> ArtifactOutcome:
    """show: validates the bundle (fixed names, no links, closed schemas,
    ids, hashes/sizes, audit coherence) without rereading RAW."""

    op = _Operation(project_dir, "receptor-materialization-show")

    def body() -> ArtifactOutcome:
        op.artifact_id = _require_hex(artifact_id, field_name="artifact_id", nullable=False)
        store = storage.ExperimentStorage(project_dir, storage.detect_host_profile(project_dir))
        loaded = _read_artifact_bundle(store, op.artifact_id, "metadata")
        op.selection_id = loaded.manifest.sources.selection_id
        op.policy_id = loaded.manifest.policy_id
        op.retained = loaded.manifest.summary.retained_atom_count
        op.removed = loaded.manifest.summary.removed_atom_count
        return _artifact_outcome(loaded.manifest, reused=False)

    outcome = _guarded(op, None, body)
    _record_success_without_commit(op)
    return outcome
