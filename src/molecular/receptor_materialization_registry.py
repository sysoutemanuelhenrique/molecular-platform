"""Records, outcomes, structured errors and fixed serialization for receptor
materialization (Increment 021, Checkpoint 3 - frozen specification
`increments/021/15-final-specification/INCREMENT_021_FINAL_SPECIFICATION.md`
Sections 12-16/18 and SCHEMAS_021.md Sections 5-9, governance freeze
b0e60f6528f6fcb828aa6dd5577824e08c7c9fac).

This module is pure: no filesystem access, no `gemmi`/`rdkit` import, no
activity logging. It owns:

* the CP3 records that CP1 deliberately left out (`Summary`,
  `PayloadDescriptor`, `ManifestRecord`, `OccurrenceAudit`, `AuditRecord`,
  `PreviewOutcome`, `PolicyOutcome`, `ArtifactOutcome`,
  `MaterializationErrorDetails`) - all frozen, `extra="forbid"`,
  `strict=True`, exactly like the CP1 records they compose;
* the two new error classes of Section 16 (`MaterializationStorageError`,
  `MaterializationPostCommitError`) and `attach_error_details`, which adds
  typed details to the existing CP1/CP2 error instances without changing
  their class, code, phase or cause;
* the fixed serializers/parsers of `policy.yaml`, `manifest.yaml` and
  `audit.json` (Section 13 / SCHEMAS Section 1). Parsers reject duplicate
  keys, floats, YAML tags/aliases and any non-canonical byte form: the
  bytes on disk must equal the canonical re-serialization of the validated
  record, so integrity is of the bytes really written;
* the pure builders of `Summary`, `OccurrenceAudit`, `AuditRecord` and
  `ManifestRecord` from an already-computed CP2 plan, and the audit/
  manifest coherence verification used by the readers.

Arrays are converted to tuples only at the JSON/YAML boundary, by
validating in pydantic's strict JSON mode (which admits a JSON array only
where the schema declares a tuple, and never coerces a string to an int,
an int to a bool, or bytes to a str).
"""

from __future__ import annotations

import json
import re
from typing import Iterable, List, Literal, Optional, Sequence, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from molecular import receptor_materialization as rm
from molecular.inputs import validate_input_id


# --------------------------------------------------------------------------
# Section 16: structured errors
# --------------------------------------------------------------------------

ErrorPhase = Literal[
    "preflight", "metadata", "raw", "parse", "plan", "acknowledgement", "serialize", "verify",
    "reserve", "publish", "activity", "presentation", "cleanup",
]

_ALL_ERROR_CODES = frozenset(
    set(rm.MaterializationInputError._CODES)
    | set(rm.MaterializationConfigurationError._CODES)
    | set(rm.MaterializationExecutionError._CODES)
    | {"IO_ERROR", "UNSAFE_PATH", "RESERVATION_BUSY", "ID_CONFLICT", "ARTIFACT_INTEGRITY"}
    | {"LOG_AFTER_COMMIT", "PRESENTATION_AFTER_COMMIT", "CLEANUP_AFTER_COMMIT", "PUBLICATION_UNCERTAIN"}
)

# Controlled relative paths only ever name resources under the five new
# Increment 021 roots - never RAW, a 020 record, or an absolute path.
_CONTROLLED_RELATIVE_PATTERN = re.compile(
    r"^scientific/receptor_materialization(?:s|_policies|_work|_locks)(?:/[A-Za-z0-9._-]+)+$"
)


def validate_controlled_relative_path(value: str) -> str:
    if not isinstance(value, str) or not _CONTROLLED_RELATIVE_PATTERN.fullmatch(value):
        raise ValueError("expected a controlled relative path under a receptor materialization root")
    if any(part in (".", "..") for part in value.split("/")):
        raise ValueError("controlled relative paths never contain '.' or '..'")
    return value


class MaterializationErrorDetails(BaseModel):
    """MaterializationErrorDetails (SCHEMAS Section 9). Never persisted as
    an execution attempt; carries no free native text."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    code: str
    phase: ErrorPhase
    protein_input_id: Optional[str] = None
    selection_id: Optional[str] = None
    policy_id: Optional[str] = None
    artifact_id: Optional[str] = None
    committed: Optional[bool] = None
    unconfirmed_removals: Tuple[str, ...] = ()
    secondary_activity_error: bool = False
    source_row_ordinal: Optional[int] = Field(default=None, ge=0)

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        if value not in _ALL_ERROR_CODES:
            raise ValueError(f"unknown materialization error code {value!r}")
        return value

    @field_validator("protein_input_id", "selection_id")
    @classmethod
    def _validate_ids(cls, value: Optional[str]) -> Optional[str]:
        return value if value is None else validate_input_id(value)

    @field_validator("policy_id", "artifact_id")
    @classmethod
    def _validate_hex(cls, value: Optional[str]) -> Optional[str]:
        return value if value is None else rm.validate_hex64(value)

    @field_validator("unconfirmed_removals")
    @classmethod
    def _validate_removals(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        for item in value:
            validate_controlled_relative_path(item)
        return value


class MaterializationStorageError(RuntimeError):
    """Section 16 storage error (IO_ERROR, UNSAFE_PATH, RESERVATION_BUSY,
    ID_CONFLICT, ARTIFACT_INTEGRITY). The message is a fixed template; the
    native cause, when any, is only `__cause__` (in memory)."""

    _CODES = frozenset({"IO_ERROR", "UNSAFE_PATH", "RESERVATION_BUSY", "ID_CONFLICT", "ARTIFACT_INTEGRITY"})

    def __init__(self, code: str, message: str, *, phase: str, committed: Optional[bool] = False,
                 policy_id: Optional[str] = None, artifact_id: Optional[str] = None) -> None:
        if code not in self._CODES:
            raise ValueError(f"unknown MaterializationStorageError code {code!r}")
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.details = MaterializationErrorDetails(
            code=code, phase=phase, committed=committed, policy_id=policy_id, artifact_id=artifact_id,
        )


class MaterializationPostCommitError(RuntimeError):
    """Section 15/16: failure after the commit point (LOG_AFTER_COMMIT,
    PRESENTATION_AFTER_COMMIT, CLEANUP_AFTER_COMMIT) or an indeterminate
    publication (PUBLICATION_UNCERTAIN, committed=None). The published
    result is never compensated."""

    _CODES = frozenset({"LOG_AFTER_COMMIT", "PRESENTATION_AFTER_COMMIT", "CLEANUP_AFTER_COMMIT", "PUBLICATION_UNCERTAIN"})

    def __init__(self, code: str, message: str, *, phase: str, committed: Optional[bool],
                 policy_id: Optional[str] = None, artifact_id: Optional[str] = None,
                 unconfirmed_removals: Tuple[str, ...] = ()) -> None:
        if code not in self._CODES:
            raise ValueError(f"unknown MaterializationPostCommitError code {code!r}")
        if code == "PUBLICATION_UNCERTAIN" and committed is not None:
            raise ValueError("PUBLICATION_UNCERTAIN always carries committed=None")
        if code != "PUBLICATION_UNCERTAIN" and committed is not True:
            raise ValueError(f"{code} always carries committed=True")
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.committed = committed
        self.details = MaterializationErrorDetails(
            code=code, phase=phase, committed=committed, policy_id=policy_id, artifact_id=artifact_id,
            unconfirmed_removals=tuple(unconfirmed_removals),
        )


MATERIALIZATION_ERRORS = (
    rm.MaterializationInputError,
    rm.MaterializationConfigurationError,
    rm.MaterializationExecutionError,
    MaterializationStorageError,
    MaterializationPostCommitError,
)


def attach_error_details(
    error: Exception,
    *,
    protein_input_id: Optional[str] = None,
    selection_id: Optional[str] = None,
    policy_id: Optional[str] = None,
    artifact_id: Optional[str] = None,
    committed: Optional[bool] = False,
    unconfirmed_removals: Iterable[str] = (),
    secondary_activity_error: Optional[bool] = None,
) -> Exception:
    """Attach (or refresh) `error.details` on one of the five Section 16
    classes, preserving the instance, its class, `code`, `phase` and
    `__cause__`. Existing details fields set by the raiser win over the
    defaults passed here; removals accumulate."""

    previous: Optional[MaterializationErrorDetails] = getattr(error, "details", None)
    removals = tuple(previous.unconfirmed_removals) if previous is not None else ()
    for item in unconfirmed_removals:
        if item not in removals:
            removals = removals + (item,)

    def pick(name: str, value):
        if previous is not None and getattr(previous, name) is not None:
            return getattr(previous, name)
        return value

    committed_value = previous.committed if previous is not None else committed
    secondary = bool(previous.secondary_activity_error) if previous is not None else False
    if secondary_activity_error is not None:
        secondary = secondary or secondary_activity_error
    error.details = MaterializationErrorDetails(
        code=error.code,
        phase=error.phase,
        protein_input_id=pick("protein_input_id", protein_input_id),
        selection_id=pick("selection_id", selection_id),
        policy_id=pick("policy_id", policy_id),
        artifact_id=pick("artifact_id", artifact_id),
        committed=committed_value,
        unconfirmed_removals=removals,
        secondary_activity_error=secondary,
        source_row_ordinal=previous.source_row_ordinal if previous is not None else None,
    )
    return error


# --------------------------------------------------------------------------
# SCHEMAS Sections 5-9: records and outcomes
# --------------------------------------------------------------------------

_STRICT = ConfigDict(frozen=True, extra="forbid", strict=True)


class Summary(BaseModel):
    """Summary (SCHEMAS Section 7). Never counts added hydrogens or
    corrected valence."""

    model_config = _STRICT

    source_atom_count: int = Field(ge=0)
    selected_model_atom_count: int = Field(ge=0)
    retained_atom_count: int = Field(ge=0)
    removed_atom_count: int = Field(ge=0)
    retained_asym_count: int = Field(ge=0)
    excluded_polymer_asym_count: int = Field(ge=0)
    outside_occurrence_count: int = Field(ge=0)
    source_connection_count: int = Field(ge=0)
    preserved_connection_count: int = Field(ge=0)
    omitted_connection_count: int = Field(ge=0)
    omitted_metalc_count: int = Field(ge=0)
    omitted_hydrog_count: int = Field(ge=0)
    omitted_category_count: int = Field(ge=0)
    omitted_tag_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_sums(self) -> "Summary":
        if self.source_atom_count != self.retained_atom_count + self.removed_atom_count:
            raise ValueError("source_atom_count must equal retained_atom_count + removed_atom_count")
        if self.source_connection_count != self.preserved_connection_count + self.omitted_connection_count:
            raise ValueError("source_connection_count must equal preserved + omitted connection counts")
        if self.retained_atom_count > self.selected_model_atom_count:
            raise ValueError("retained atoms are always a subset of the selected model's atoms")
        if self.omitted_metalc_count + self.omitted_hydrog_count > self.omitted_connection_count:
            raise ValueError("metalc/hydrog omissions are a subset of omitted connections")
        return self


class PayloadDescriptor(BaseModel):
    model_config = _STRICT

    filename: Literal["receptor.cif", "audit.json"]
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=0)

    @field_validator("sha256")
    @classmethod
    def _validate_sha(cls, value: str) -> str:
        return rm.validate_hex64(value)


def _validate_runtime_text(value: str) -> str:
    if not value or len(value) > 128:
        raise ValueError("application_version/runtime_python must be 1-128 characters")
    if any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value):
        raise ValueError("application_version/runtime_python must not contain control characters")
    return value


class ManifestRecord(BaseModel):
    """ManifestRecord (SCHEMAS Section 7): no URL, arbitrary path,
    checksum of itself or running/succeeded state."""

    model_config = _STRICT

    kind: Literal["receptor-materialization-artifact"]
    schema_version: Literal["1.0"]
    profile_version: Literal["1.0"]
    algorithm_version: Literal["1.0"]
    catalogue_sha256: Literal[rm.CATALOGUE_SHA256]
    engine: rm.Engine
    application_version: str
    runtime_python: str
    artifact_id: str = Field(min_length=64, max_length=64)
    request_key: str = Field(min_length=64, max_length=64)
    policy_id: str = Field(min_length=64, max_length=64)
    policy_file_sha256: str = Field(min_length=64, max_length=64)
    sources: rm.SourceContext
    source_context_key: str = Field(min_length=64, max_length=64)
    plan_key: str = Field(min_length=64, max_length=64)
    structure: PayloadDescriptor
    audit: PayloadDescriptor
    summary: Summary
    warnings: Tuple[rm.WarningCode, ...]
    created_at: str

    @field_validator("application_version", "runtime_python")
    @classmethod
    def _validate_runtime(cls, value: str) -> str:
        return _validate_runtime_text(value)

    @field_validator("artifact_id", "request_key", "policy_id", "policy_file_sha256", "source_context_key", "plan_key")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        return rm.validate_hex64(value)

    @field_validator("created_at")
    @classmethod
    def _validate_time(cls, value: str) -> str:
        return rm.validate_time_utc(value)

    @field_validator("warnings")
    @classmethod
    def _validate_warnings(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        if tuple(sorted(set(value))) != tuple(value):
            raise ValueError("warnings must be sorted and unique")
        return value

    @model_validator(mode="after")
    def _validate_identity(self) -> "ManifestRecord":
        if self.artifact_id != self.request_key:
            raise ValueError("artifact_id must equal request_key")
        if self.structure.filename != "receptor.cif" or self.audit.filename != "audit.json":
            raise ValueError("payload filenames are the fixed receptor.cif/audit.json")
        if rm.compute_source_context_key(self.sources) != self.source_context_key:
            raise ValueError("source_context_key does not match H(sources)")
        expected = rm.compute_request_key(
            policy_id=self.policy_id, policy_file_sha256=self.policy_file_sha256,
            source_context_key=self.source_context_key, plan_key=self.plan_key,
            profile=self.profile_version, algorithm=self.algorithm_version,
            catalogue_sha256=self.catalogue_sha256, engine=self.engine,
            application_version=self.application_version,
        )
        if expected != self.request_key:
            raise ValueError("request_key does not match H() of its own request payload")
        return self


class OccurrenceAudit(BaseModel):
    model_config = _STRICT

    identity: rm.OccurrenceIdentity
    occurrence_key: str = Field(min_length=64, max_length=64)
    retained: bool
    decision_source: rm.AtomReason
    atom_ids_key: str = Field(min_length=64, max_length=64)
    atom_count: int = Field(ge=1)

    @field_validator("occurrence_key", "atom_ids_key")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        return rm.validate_hex64(value)

    @model_validator(mode="after")
    def _validate_key(self) -> "OccurrenceAudit":
        if rm.compute_occurrence_key(self.identity) != self.occurrence_key:
            raise ValueError("occurrence_key does not match H(identity)")
        return self


class AuditRecord(BaseModel):
    """AuditRecord (SCHEMAS Section 8): no operational UUID, execution
    date or free native error text."""

    model_config = _STRICT

    kind: Literal["receptor-materialization-audit"]
    schema_version: Literal["1.0"]
    profile_version: Literal["1.0"]
    catalogue_sha256: Literal[rm.CATALOGUE_SHA256]
    plan_key: str = Field(min_length=64, max_length=64)
    source_context_key: str = Field(min_length=64, max_length=64)
    source_entry_id: Optional[str]
    source_symmetry_only: bool
    special_positions: rm.SpecialPositionSummary
    atoms: Tuple[rm.AtomDecision, ...]
    occurrences: Tuple[OccurrenceAudit, ...]
    connections: Tuple[rm.ConnectionDecision, ...]
    categories: Tuple[rm.CategoryDecision, ...]
    unavailable_categories: Tuple[str, ...]
    exclusions: Tuple[rm.XEntry, ...]
    outside: Tuple[rm.OutsideEntry, ...]
    acknowledge_plan_key: str = Field(min_length=64, max_length=64)
    acknowledge_exclusions_key: Optional[str]
    acknowledge_outside_key: Optional[str]
    summary: Summary
    warnings: Tuple[rm.WarningCode, ...]

    @field_validator("plan_key", "source_context_key", "acknowledge_plan_key")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        return rm.validate_hex64(value)

    @field_validator("acknowledge_exclusions_key", "acknowledge_outside_key")
    @classmethod
    def _validate_optional_hex(cls, value: Optional[str]) -> Optional[str]:
        return value if value is None else rm.validate_hex64(value)

    @field_validator("source_entry_id")
    @classmethod
    def _validate_token(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        if not value or len(value.encode("utf-8")) > 1024 * 1024:
            raise ValueError("source_entry_id must be a non-empty CIF token within the cell limit")
        return value

    @model_validator(mode="after")
    def _validate_coherence(self) -> "AuditRecord":
        if self.acknowledge_plan_key != self.plan_key:
            raise ValueError("acknowledge_plan_key must equal plan_key")
        if self.source_symmetry_only is not True:
            raise ValueError("source_symmetry_only is always true in this profile")
        ordinals = [atom.ordinal for atom in self.atoms]
        if ordinals != list(range(len(ordinals))):
            raise ValueError("atoms must cover every source ordinal exactly once, in order")
        if (len(self.exclusions) > 0) != (self.acknowledge_exclusions_key is not None):
            raise ValueError("acknowledge_exclusions_key is present exactly when X is non-empty")
        if (len(self.outside) > 0) != (self.acknowledge_outside_key is not None):
            raise ValueError("acknowledge_outside_key is present exactly when O is non-empty")
        return self


CommitState = Literal["published"]


class PreviewOutcome(BaseModel):
    model_config = _STRICT

    plan: rm.PlanBinding
    plan_key: str = Field(min_length=64, max_length=64)
    counts: Summary
    commit_state: Literal["not-published"]

    @model_validator(mode="after")
    def _validate_plan_key(self) -> "PreviewOutcome":
        if rm.compute_plan_key(self.plan) != self.plan_key:
            raise ValueError("plan_key does not match H(plan)")
        return self


class PolicyOutcome(BaseModel):
    model_config = _STRICT

    policy: rm.PolicyRecord
    reused: bool
    commit_state: CommitState
    relative_path: str

    @field_validator("relative_path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return validate_controlled_relative_path(value)


class ArtifactOutcome(BaseModel):
    model_config = _STRICT

    manifest: ManifestRecord
    reused: bool
    commit_state: CommitState
    structure_relative_path: str
    audit_relative_path: str

    @field_validator("structure_relative_path", "audit_relative_path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return validate_controlled_relative_path(value)


# --------------------------------------------------------------------------
# Section 14: fixed layout (relative, controlled names only)
# --------------------------------------------------------------------------

POLICIES_ROOT = ("scientific", "receptor_materialization_policies")
ARTIFACTS_ROOT = ("scientific", "receptor_materializations")
WORK_ROOT = ("scientific", "receptor_materialization_work")
LOCKS_ROOT = ("scientific", "receptor_materialization_locks")

POLICY_FILENAME = "policy.yaml"
MANIFEST_FILENAME = "manifest.yaml"
STRUCTURE_FILENAME = "receptor.cif"
AUDIT_FILENAME = "audit.json"
POLICY_BUNDLE_FILES = frozenset({POLICY_FILENAME})
ARTIFACT_BUNDLE_FILES = frozenset({MANIFEST_FILENAME, STRUCTURE_FILENAME, AUDIT_FILENAME})

MIB = 1024 * 1024
MAX_POLICY_BYTES = MIB
MAX_MANIFEST_BYTES = MIB
MAX_STRUCTURE_BYTES = 32 * MIB
MAX_AUDIT_BYTES = 32 * MIB
MAX_PREVIEW_BYTES = 32 * MIB
MAX_RECORD020_BYTES = 16 * MIB
MAX_RAW_BYTES = 16 * MIB
MAX_RESERVATION_BYTES = 4 * 1024


def policy_relative_dir(policy_id: str) -> Tuple[str, ...]:
    return POLICIES_ROOT + (rm.validate_hex64(policy_id),)


def artifact_relative_dir(artifact_id: str) -> Tuple[str, ...]:
    return ARTIFACTS_ROOT + (rm.validate_hex64(artifact_id),)


def lock_name(kind: Literal["policy", "artifact"], key: str) -> str:
    if kind not in ("policy", "artifact"):
        raise ValueError("reservation kind is policy|artifact")
    return f"{kind}-{rm.validate_hex64(key)}.lock"


def join_relative(parts: Sequence[str]) -> str:
    return "/".join(parts)


# --------------------------------------------------------------------------
# Section 13 / SCHEMAS Section 1: canonical serialization and strict parsing
# --------------------------------------------------------------------------


class RecordFormatError(ValueError):
    """A persisted record's bytes are not the canonical, schema-valid form
    (translated to ARTIFACT_INTEGRITY by the caller)."""


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RecordFormatError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_float(_text):
    raise RecordFormatError("JSON floats are never accepted")


def _reject_constant(_text):
    raise RecordFormatError("JSON NaN/Infinity are never accepted")


def canonical_json_bytes(payload: dict) -> bytes:
    """New JSON files: UTF-8, sorted keys, compact, no float, one final LF
    (SCHEMAS Section 1)."""

    return (rm.canonicalize_materialization_payload(payload) + "\n").encode("utf-8")


def _strict_json_load(data: bytes):
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RecordFormatError("record is not valid UTF-8") from error
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicate_keys, parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as error:
        raise RecordFormatError("record is not valid JSON") from error


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """safe_load plus refusal of duplicate keys and of aliases/anchors."""


def _construct_unique_mapping(loader, node, deep=False):
    keys = set()
    for key_node, _value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in keys:
            raise RecordFormatError("duplicate YAML mapping key")
        keys.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _no_alias_compose(loader):
    original = loader.compose_node

    def compose_node(parent, index):
        if loader.check_event(yaml.events.AliasEvent):
            raise RecordFormatError("YAML aliases are never accepted in new records")
        return original(parent, index)

    loader.compose_node = compose_node


def _strict_yaml_load(data: bytes):
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RecordFormatError("record is not valid UTF-8") from error
    loader = _UniqueKeySafeLoader(text)
    _no_alias_compose(loader)
    try:
        return loader.get_single_data()
    except yaml.YAMLError as error:
        raise RecordFormatError("record is not valid YAML") from error
    finally:
        loader.dispose()


def canonical_yaml_bytes(payload: dict) -> bytes:
    """New YAML files: safe_dump of validated primitives, sort_keys=True,
    Unicode preserved; bytes written as-is (no newline translation)."""

    return yaml.safe_dump(payload, sort_keys=True, allow_unicode=True, default_flow_style=False).encode("utf-8")


def _json_mode_validate(model_cls, python_value):
    """Validate in strict JSON mode: arrays become tuples only where the
    schema declares a tuple; no element coercion. The value is first
    rendered through the canonical JSON writer, which itself refuses any
    float leaf and any non-JSON type (e.g. a YAML timestamp/date or
    bytes)."""

    try:
        text = rm.canonicalize_materialization_payload(python_value)
    except (TypeError, ValueError) as error:
        raise RecordFormatError("record holds a value outside the JSON primitive set") from error
    try:
        return model_cls.model_validate_json(text, strict=True)
    except ValidationError as error:
        raise RecordFormatError("record does not satisfy its closed schema") from error


def serialize_policy(record: rm.PolicyRecord) -> bytes:
    return canonical_yaml_bytes(record.model_dump(mode="json"))


def serialize_manifest(record: ManifestRecord) -> bytes:
    return canonical_yaml_bytes(record.model_dump(mode="json"))


def serialize_audit(record: AuditRecord) -> bytes:
    return canonical_json_bytes(record.model_dump(mode="json"))


def parse_policy(data: bytes) -> rm.PolicyRecord:
    value = _strict_yaml_load(data)
    if not isinstance(value, dict):
        raise RecordFormatError("policy.yaml must hold one mapping")
    record = _json_mode_validate(rm.PolicyRecord, value)
    if serialize_policy(record) != data:
        raise RecordFormatError("policy.yaml bytes are not the canonical serialization of its record")
    return record


def parse_manifest(data: bytes) -> ManifestRecord:
    value = _strict_yaml_load(data)
    if not isinstance(value, dict):
        raise RecordFormatError("manifest.yaml must hold one mapping")
    record = _json_mode_validate(ManifestRecord, value)
    if serialize_manifest(record) != data:
        raise RecordFormatError("manifest.yaml bytes are not the canonical serialization of its record")
    return record


def parse_audit(data: bytes) -> AuditRecord:
    value = _strict_json_load(data)
    if not isinstance(value, dict):
        raise RecordFormatError("audit.json must hold one object")
    record = _json_mode_validate(AuditRecord, value)
    if serialize_audit(record) != data:
        raise RecordFormatError("audit.json bytes are not the canonical serialization of its record")
    return record


def serialize_preview(outcome: PreviewOutcome) -> bytes:
    return canonical_json_bytes(outcome.model_dump(mode="json"))


# --------------------------------------------------------------------------
# Section 7/12/18: pure builders and coherence checks
# --------------------------------------------------------------------------


def _omitted_reason_count(connections: Sequence[rm.ConnectionDecision], reason: str) -> int:
    return sum(1 for decision in connections if decision.action == "omit" and decision.reason == reason)


def compute_summary(
    *,
    model: int,
    atoms: Sequence[rm.AtomDecision],
    occurrences: Sequence[OccurrenceAudit],
    connections: Sequence[rm.ConnectionDecision],
    categories: Sequence[rm.CategoryDecision],
    exclusions: Sequence[rm.XEntry],
    outside: Sequence[rm.OutsideEntry],
) -> Summary:
    """Summary derived only from audited vectors, so the reader can
    recompute it from `audit.json` alone. `omitted_metalc_count`/
    `omitted_hydrog_count` count the Section 10 whole-partner omissions
    (reason `whole-partner-removed-metalc`/`-hydrog`), i.e. coordinations/
    hydrogen bonds lost while one partner is retained."""

    retained = sum(1 for atom in atoms if atom.retained)
    selected_model = sum(1 for atom in atoms if atom.reason != "model-filter")
    retained_asyms = {occ.identity.label_asym_id for occ in occurrences if occ.retained}
    preserved = sum(1 for decision in connections if decision.action == "preserve")
    omitted = sum(1 for decision in connections if decision.action == "omit")
    omitted_categories = sum(1 for decision in categories if decision.action in ("omit", "guard_then_omit"))
    omitted_tags = sum(len(decision.omitted_tags) for decision in categories)
    return Summary(
        source_atom_count=len(atoms),
        selected_model_atom_count=selected_model,
        retained_atom_count=retained,
        removed_atom_count=len(atoms) - retained,
        retained_asym_count=len(retained_asyms),
        excluded_polymer_asym_count=len(exclusions),
        outside_occurrence_count=len(outside),
        source_connection_count=len(connections),
        preserved_connection_count=preserved,
        omitted_connection_count=omitted,
        omitted_metalc_count=_omitted_reason_count(connections, "whole-partner-removed-metalc"),
        omitted_hydrog_count=_omitted_reason_count(connections, "whole-partner-removed-hydrog"),
        omitted_category_count=omitted_categories,
        omitted_tag_count=omitted_tags,
    )


class AuditBuildError(ValueError):
    """The approved plan and the bridge observations disagree (translated
    to INVALID_OUTPUT by the service; never expected for real input)."""


def build_occurrence_audits(
    *,
    atom_decisions: Sequence[rm.AtomDecision],
    atom_observations: Sequence[rm.AtomObservation],
) -> Tuple[OccurrenceAudit, ...]:
    """One OccurrenceAudit per source occurrence in every model, ordered by
    first source ordinal. Groups by the planner's own `occurrence_key`
    (never a new grouping rule) and requires a uniform decision per
    occurrence (Section 6: variants are kept/removed together)."""

    if len(atom_decisions) != len(atom_observations):
        raise AuditBuildError("atom decisions and observations differ in length")
    groups: dict = {}
    order: List[str] = []
    for decision, atom in zip(atom_decisions, atom_observations):
        if decision.ordinal != atom.ordinal or decision.atom_id != atom.atom_id:
            raise AuditBuildError("atom decisions and observations are not aligned by source ordinal")
        identity = rm.OccurrenceIdentity(
            model=atom.model, label_asym_id=atom.label_asym_id, entity_id=atom.entity_id, ccd=atom.ccd,
            label_seq_id=atom.label_seq_id, auth_asym_id=atom.auth_asym_id, auth_seq_id=atom.auth_seq_id,
            insertion_token=atom.insertion_token,
        )
        key = decision.occurrence_key
        if key not in groups:
            groups[key] = {"identity": identity, "decision": decision, "atoms": []}
            order.append(key)
        group = groups[key]
        if (group["decision"].retained, group["decision"].reason) != (decision.retained, decision.reason):
            raise AuditBuildError("an occurrence carries a non-uniform atom decision")
        group["atoms"].append(atom)
    audits = []
    for key in order:
        group = groups[key]
        audits.append(
            OccurrenceAudit(
                identity=group["identity"], occurrence_key=key, retained=group["decision"].retained,
                decision_source=group["decision"].reason, atom_ids_key=rm.compute_atom_ids_key(group["atoms"]),
                atom_count=len(group["atoms"]),
            )
        )
    return tuple(audits)


def build_audit_record(
    *,
    materialization_plan: rm.MaterializationPlan,
    atom_observations: Sequence[rm.AtomObservation],
    source_entry_id: Optional[str],
    policy: rm.PolicyRecord,
) -> AuditRecord:
    plan = materialization_plan.plan
    occurrences = build_occurrence_audits(
        atom_decisions=materialization_plan.atom_decisions, atom_observations=atom_observations,
    )
    summary = compute_summary(
        model=plan.sources.model, atoms=materialization_plan.atom_decisions, occurrences=occurrences,
        connections=materialization_plan.connection_decisions, categories=materialization_plan.category_decisions,
        exclusions=plan.exclusions, outside=plan.outside,
    )
    return AuditRecord(
        kind="receptor-materialization-audit", schema_version="1.0", profile_version="1.0",
        catalogue_sha256=plan.catalogue_sha256, plan_key=materialization_plan.plan_key,
        source_context_key=plan.source_context_key, source_entry_id=source_entry_id, source_symmetry_only=True,
        special_positions=materialization_plan.special_positions, atoms=materialization_plan.atom_decisions,
        occurrences=occurrences, connections=materialization_plan.connection_decisions,
        categories=materialization_plan.category_decisions, unavailable_categories=plan.unavailable_categories,
        exclusions=plan.exclusions, outside=plan.outside, acknowledge_plan_key=policy.acknowledge_plan_key,
        acknowledge_exclusions_key=policy.acknowledge_exclusions_key,
        acknowledge_outside_key=policy.acknowledge_outside_key, summary=summary, warnings=plan.warnings,
    )


def build_preview_counts(materialization_plan: rm.MaterializationPlan, atom_observations) -> Summary:
    plan = materialization_plan.plan
    occurrences = build_occurrence_audits(
        atom_decisions=materialization_plan.atom_decisions, atom_observations=atom_observations,
    )
    return compute_summary(
        model=plan.sources.model, atoms=materialization_plan.atom_decisions, occurrences=occurrences,
        connections=materialization_plan.connection_decisions, categories=materialization_plan.category_decisions,
        exclusions=plan.exclusions, outside=plan.outside,
    )


def build_manifest_record(
    *,
    artifact_id: str,
    policy: rm.PolicyRecord,
    policy_file_sha256: str,
    application_version: str,
    runtime_python: str,
    structure_bytes: bytes,
    audit_bytes: bytes,
    audit: AuditRecord,
    created_at: str,
) -> ManifestRecord:
    import hashlib

    return ManifestRecord(
        kind="receptor-materialization-artifact", schema_version="1.0", profile_version="1.0",
        algorithm_version="1.0", catalogue_sha256=policy.catalogue_sha256, engine=policy.engine,
        application_version=application_version, runtime_python=runtime_python, artifact_id=artifact_id,
        request_key=artifact_id, policy_id=policy.policy_id, policy_file_sha256=policy_file_sha256,
        sources=policy.sources, source_context_key=policy.source_context_key, plan_key=policy.plan_key,
        structure=PayloadDescriptor(
            filename="receptor.cif", sha256=hashlib.sha256(structure_bytes).hexdigest(),
            size_bytes=len(structure_bytes),
        ),
        audit=PayloadDescriptor(
            filename="audit.json", sha256=hashlib.sha256(audit_bytes).hexdigest(), size_bytes=len(audit_bytes),
        ),
        summary=audit.summary, warnings=audit.warnings, created_at=created_at,
    )


def verify_artifact_coherence(manifest: ManifestRecord, audit: AuditRecord) -> None:
    """Section 18: audit summaries/identity agree with the manifest, and
    the audit summary is recomputable from the audited vectors alone."""

    if audit.plan_key != manifest.plan_key or audit.source_context_key != manifest.source_context_key:
        raise RecordFormatError("audit plan/source identity disagrees with the manifest")
    if audit.catalogue_sha256 != manifest.catalogue_sha256:
        raise RecordFormatError("audit catalogue disagrees with the manifest")
    if audit.summary != manifest.summary or audit.warnings != manifest.warnings:
        raise RecordFormatError("audit summary/warnings disagree with the manifest")
    recomputed = compute_summary(
        model=manifest.sources.model, atoms=audit.atoms, occurrences=audit.occurrences,
        connections=audit.connections, categories=audit.categories, exclusions=audit.exclusions,
        outside=audit.outside,
    )
    if recomputed != audit.summary:
        raise RecordFormatError("audit summary is not reproducible from its own vectors")
    occurrence_atoms = sum(occ.atom_count for occ in audit.occurrences)
    if occurrence_atoms != len(audit.atoms):
        raise RecordFormatError("audit occurrences do not cover every source atom")


def verify_policy_matches_plan(policy: rm.PolicyRecord, materialization_plan: rm.MaterializationPlan) -> Optional[str]:
    """Return the first differing field name between a persisted policy and
    a freshly recomputed plan (Section 13: compare integrally before reuse
    or publication), or None when they agree."""

    plan = materialization_plan.plan
    checks = (
        ("sources", policy.sources == plan.sources),
        ("source_context_key", policy.source_context_key == plan.source_context_key),
        ("plan_key", policy.plan_key == materialization_plan.plan_key),
        ("unaddressed_components", policy.unaddressed_components == plan.unaddressed_components),
        ("exclusions_key", policy.exclusions_key == plan.exclusions_key),
        ("outside_key", policy.outside_key == plan.outside_key),
        ("excluded_polymer_asym_count", policy.excluded_polymer_asym_count == len(plan.exclusions)),
        ("outside_occurrence_count", policy.outside_occurrence_count == len(plan.outside)),
        ("catalogue_sha256", policy.catalogue_sha256 == plan.catalogue_sha256),
        ("engine", policy.engine == plan.engine),
    )
    for name, ok in checks:
        if not ok:
            return name
    return None
