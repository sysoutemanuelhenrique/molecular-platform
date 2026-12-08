"""Increment 021 Checkpoint 3 - storage profile and primitives.

Host profile: on Windows these run with the real `WINDOWS_PROFILE` and
real NTFS semantics (part of the Windows 11/NTFS gate); elsewhere they run
with `POSIX_LOGIC_HARNESS`, which production detection never returns and
which proves protocol logic only (brief Section 7). Tests that depend on a
platform-specific primitive say so in their skip reason.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

import molecular.receptor_materialization as rm
import molecular.receptor_materialization_registry as reg
import molecular.receptor_materialization_storage as storage
from molecular.receptor_materialization_registry import MaterializationStorageError

IS_WINDOWS = os.name == "nt"
PROFILE = storage.WINDOWS_PROFILE if IS_WINDOWS else storage.POSIX_LOGIC_HARNESS


def store(root: Path) -> storage.ExperimentStorage:
    root.mkdir(parents=True, exist_ok=True)
    return storage.ExperimentStorage(root, PROFILE)


def symlinks_available(tmp_path: Path) -> bool:
    probe = tmp_path / "probe-link"
    try:
        os.symlink(tmp_path, probe, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    os.unlink(probe)
    return True


# --------------------------------------------------------------------------
# T021-098 platform profile
# --------------------------------------------------------------------------


@pytest.mark.skipif(IS_WINDOWS, reason="real non-Windows detection")
def test_t021_098_real_linux_detection_fails_closed(tmp_path):
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        storage.detect_host_profile(tmp_path)
    assert info.value.code == "UNSUPPORTED_PLATFORM" and info.value.phase == "preflight"


@pytest.mark.parametrize(
    "facts,volume,reason",
    [
        (("posix", None, "x86_64"), ("NTFS", 3), "linux"),
        (("nt", (10, 19045), "AMD64"), ("NTFS", 3), "windows10"),
        (("nt", (6, 9600), "AMD64"), ("NTFS", 3), "windows8"),
        (("nt", (10, 22631), "ARM64"), ("NTFS", 3), "arm64"),
        (("nt", (10, 22631), "AMD64"), ("FAT32", 3), "fat"),
        (("nt", (10, 22631), "AMD64"), ("exFAT", 2), "removable"),
        (("nt", (10, 22631), "AMD64"), ("ReFS", 3), "refs"),
        (("nt", (10, 22631), "AMD64"), ("NTFS", 4), "network"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_t021_098_profile_matrix_logic(monkeypatch, tmp_path, facts, volume, reason):
    """Logic of the closed profile rule over injected host facts. This is
    NOT the Windows qualification (no real Windows API is exercised)."""

    monkeypatch.setattr(storage, "_host_facts", lambda: facts)
    monkeypatch.setattr(storage, "_windows_volume_info", lambda path: volume)
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        storage.detect_host_profile(tmp_path)
    assert info.value.code == "UNSUPPORTED_PLATFORM"


def test_t021_098_profile_rule_accepts_only_windows11_x64_local_ntfs_logic(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "_host_facts", lambda: ("nt", (10, 22631), "AMD64"))
    monkeypatch.setattr(storage, "_windows_volume_info", lambda path: ("NTFS", 3))
    assert storage.detect_host_profile(tmp_path) is storage.WINDOWS_PROFILE


def test_t021_098_volume_probe_failure_fails_closed(monkeypatch, tmp_path):
    def failing(path):
        raise OSError(errno.EIO, "probe failed")

    monkeypatch.setattr(storage, "_host_facts", lambda: ("nt", (10, 22631), "AMD64"))
    monkeypatch.setattr(storage, "_windows_volume_info", failing)
    with pytest.raises(rm.MaterializationConfigurationError) as info:
        storage.detect_host_profile(tmp_path)
    assert info.value.code == "UNSUPPORTED_PLATFORM"


@pytest.mark.skipif(not IS_WINDOWS, reason="real Windows 11 x64 local NTFS detection (gate)")
def test_t021_098_real_windows11_ntfs_detected(tmp_path):  # pragma: no cover
    assert storage.detect_host_profile(tmp_path) is storage.WINDOWS_PROFILE


def test_harness_is_never_a_qualification_profile():
    assert storage.POSIX_LOGIC_HARNESS.qualification is False
    assert storage.WINDOWS_PROFILE.qualification is True


@pytest.mark.parametrize(
    "name,eligible",
    [
        ("sel1.yaml", True), ("CON.yaml", False), ("con", False), ("nul.txt", False), ("COM1", False),
        ("lpt9.cif", False), ("COM¹", False), ("CONIN$", False), ("a.", False), ("a ", False),
        ("a:b", False), ("a|b", False), ("a\x01", False), ("", False), ("..", False), ("x" * 256, False),
        ("console.yaml", True), ("receptor.cif", True),
    ],
)
def test_windows_component_eligibility(name, eligible):
    assert storage.is_windows_eligible_component(name) is eligible


# --------------------------------------------------------------------------
# capture (T021-091, T021-097, T021-117, T021-118)
# --------------------------------------------------------------------------


def test_capture_reads_once_bounded_and_hashes_bytes(tmp_path, monkeypatch):
    s = store(tmp_path / "exp")
    (tmp_path / "exp" / "d").mkdir()
    (tmp_path / "exp" / "d" / "f.yaml").write_bytes(b"a: 1\r\n")
    opened = []
    real = storage._open_for_capture
    monkeypatch.setattr(storage, "_open_for_capture", lambda p, prof: opened.append(p) or real(p, prof))
    captured = s.capture_file(("d", "f.yaml"), max_bytes=6, phase="metadata")
    assert captured.data == b"a: 1\r\n" and captured.size_bytes == 6 and len(opened) == 1
    import hashlib

    assert captured.sha256 == hashlib.sha256(b"a: 1\r\n").hexdigest()
    with pytest.raises(storage.SourceTooLargeError):
        s.capture_file(("d", "f.yaml"), max_bytes=5, phase="metadata")
    with pytest.raises(storage.SourceMissingError):
        s.capture_file(("d", "absent.yaml"), max_bytes=5, phase="metadata")


def test_t021_117_growth_during_read_beyond_ceiling_refused(tmp_path, monkeypatch):
    if IS_WINDOWS:
        pytest.skip("the capture handle denies writers on Windows")
    s = store(tmp_path / "exp")
    target = tmp_path / "exp" / "f.cif"
    target.write_bytes(b"x" * 10)
    real = storage._open_for_capture

    def grow(path, profile):
        fd = real(path, profile)
        with open(target, "ab") as handle:
            handle.write(b"y" * 100)
        return fd

    monkeypatch.setattr(storage, "_open_for_capture", grow)
    with pytest.raises(storage.SourceTooLargeError):
        s.capture_file(("f.cif",), max_bytes=50, phase="raw")


def test_t021_097_final_link_and_ancestor_link_refused(tmp_path):
    if not symlinks_available(tmp_path):
        pytest.skip("symbolic links not creatable with the current privileges")
    s = store(tmp_path / "exp")
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "f.cif").write_bytes(b"data")
    os.symlink(real_dir / "f.cif", tmp_path / "exp" / "link.cif")
    os.symlink(real_dir, tmp_path / "exp" / "linkdir", target_is_directory=True)
    for parts in (("link.cif",), ("linkdir", "f.cif")):
        with pytest.raises(MaterializationStorageError) as info:
            s.capture_file(parts, max_bytes=100, phase="raw")
        assert info.value.code == "UNSAFE_PATH"


def test_t021_097_directory_or_device_is_not_a_regular_source(tmp_path):
    s = store(tmp_path / "exp")
    (tmp_path / "exp" / "dir.cif").mkdir()
    with pytest.raises(MaterializationStorageError) as info:
        s.capture_file(("dir.cif",), max_bytes=100, phase="raw")
    assert info.value.code == "UNSAFE_PATH"


def test_t021_118_file_replaced_during_capture_refused(tmp_path, monkeypatch):
    if IS_WINDOWS:
        pytest.skip("the capture handle denies replacement on Windows")
    s = store(tmp_path / "exp")
    target = tmp_path / "exp" / "f.yaml"
    target.write_bytes(b"a: 1\n")
    real = storage._open_for_capture

    def replace_after_open(path, profile):
        fd = real(path, profile)
        other = target.with_name("other")
        other.write_bytes(b"a: 1\n")
        os.replace(other, target)
        return fd

    monkeypatch.setattr(storage, "_open_for_capture", replace_after_open)
    with pytest.raises(MaterializationStorageError) as info:
        s.capture_file(("f.yaml",), max_bytes=100, phase="metadata")
    assert info.value.code == "UNSAFE_PATH"


def test_t021_118_experiment_root_must_be_real_directory(tmp_path):
    if not symlinks_available(tmp_path):
        pytest.skip("symbolic links not creatable with the current privileges")
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "exp", target_is_directory=True)
    with pytest.raises(MaterializationStorageError) as info:
        storage.ExperimentStorage(tmp_path / "exp", PROFILE)
    assert info.value.code == "UNSAFE_PATH"


# --------------------------------------------------------------------------
# T021-116 casefold aliases
# --------------------------------------------------------------------------


@pytest.mark.skipif(IS_WINDOWS, reason="creating two case-variant names needs a case-sensitive directory")
def test_t021_116_case_variant_alias_of_shared_root_refused(tmp_path):
    s = store(tmp_path / "exp")
    (tmp_path / "exp" / "Scientific").mkdir()
    with pytest.raises(MaterializationStorageError) as info:
        s.ensure_shared_dirs(("scientific", "receptor_materialization_locks"), "reserve")
    assert info.value.code == "UNSAFE_PATH"
    assert not (tmp_path / "exp" / "scientific").exists()


def test_t021_116_case_variant_reservation_alias_refused(tmp_path):
    s = store(tmp_path / "exp")
    key = "a" * 64
    locks = tmp_path / "exp" / "scientific" / "receptor_materialization_locks"
    locks.mkdir(parents=True)
    (locks / f"ARTIFACT-{key}.lock").write_bytes(b"foreign")
    with pytest.raises((MaterializationStorageError, storage.ReservationBusyError)) as info:
        s.acquire_reservation("artifact", key, attempt="n", nonce="n", phase="reserve")
    if isinstance(info.value, MaterializationStorageError):
        assert info.value.code == "UNSAFE_PATH"
    assert (locks / f"ARTIFACT-{key}.lock").read_bytes() == b"foreign"


@pytest.mark.skipif(not IS_WINDOWS, reason="NTFS case-insensitive lookup (gate)")
def test_t021_116_windows_casefold_lookup_refused(tmp_path):  # pragma: no cover
    s = store(tmp_path / "exp")
    (tmp_path / "exp" / "Scientific").mkdir()
    with pytest.raises(MaterializationStorageError) as info:
        s.ensure_shared_dirs(("scientific",), "reserve")
    assert info.value.code == "UNSAFE_PATH"


# --------------------------------------------------------------------------
# reservations (T021-101 primitive, T021-108, T021-163)
# --------------------------------------------------------------------------


def test_reservation_exclusive_bounded_and_released_only_when_own(tmp_path):
    s = store(tmp_path / "exp")
    key = "b" * 64
    reservation = s.acquire_reservation("artifact", key, attempt="att", nonce="non", phase="reserve")
    path = tmp_path / "exp" / "scientific" / "receptor_materialization_locks" / f"artifact-{key}.lock"
    assert path.read_bytes() == reservation.payload and len(reservation.payload) <= 4096
    with pytest.raises(storage.ReservationBusyError):
        s.acquire_reservation("artifact", key, attempt="other", nonce="other", phase="reserve")
    assert s.release_reservation(reservation) == []
    assert not path.exists()


def test_t021_108_foreign_reservation_never_released(tmp_path):
    s = store(tmp_path / "exp")
    key = "c" * 64
    reservation = s.acquire_reservation("policy", key, attempt="att", nonce="non", phase="reserve")
    path = tmp_path / "exp" / "scientific" / "receptor_materialization_locks" / f"policy-{key}.lock"
    os.unlink(path)
    path.write_bytes(b"another owner recreated this name\n")
    assert s.release_reservation(reservation) == [f"scientific/receptor_materialization_locks/policy-{key}.lock"]
    assert path.read_bytes() == b"another owner recreated this name\n"


def test_t021_108_reservation_with_altered_bytes_never_released(tmp_path):
    s = store(tmp_path / "exp")
    key = "d" * 64
    reservation = s.acquire_reservation("policy", key, attempt="att", nonce="non", phase="reserve")
    path = tmp_path / "exp" / "scientific" / "receptor_materialization_locks" / f"policy-{key}.lock"
    with open(path, "r+b") as handle:
        handle.write(b"X")
    assert s.release_reservation(reservation) != []
    assert path.exists()


def test_reservation_interrupted_while_writing_removes_only_itself(tmp_path, monkeypatch):
    s = store(tmp_path / "exp")
    interrupt = KeyboardInterrupt()

    def failing_fsync(fd):
        raise interrupt

    monkeypatch.setattr(storage, "_fsync", failing_fsync)
    with pytest.raises(KeyboardInterrupt) as info:
        s.acquire_reservation("policy", "e" * 64, attempt="a", nonce="n", phase="reserve")
    assert info.value is interrupt
    assert os.listdir(tmp_path / "exp" / "scientific" / "receptor_materialization_locks") == []


# --------------------------------------------------------------------------
# work directory, publication, unwind (T021-099/105/106/107/109/115/120)
# --------------------------------------------------------------------------


def _prepared(tmp_path):
    s = store(tmp_path / "exp")
    work = s.create_work_directory("publish")
    for name in ("manifest.yaml", "receptor.cif", "audit.json"):
        s.write_work_file(work, name, f"{name}\n".encode(), "publish")
    return s, work


def test_t021_120_only_fixed_names_are_written(tmp_path):
    s = store(tmp_path / "exp")
    work = s.create_work_directory("publish")
    for bad in ("../x", "other.txt", "MANIFEST.yaml", "receptor.cif/x"):
        with pytest.raises(MaterializationStorageError) as info:
            s.write_work_file(work, bad, b"x", "publish")
        assert info.value.code == "UNSAFE_PATH"
    assert s.remove_owned_work(work) == []


def test_publication_rename_onto_absent_target(tmp_path):
    s, work = _prepared(tmp_path)
    final = reg.artifact_relative_dir("1" * 64)
    assert s.publish_work_directory(work, final, "publish") == "published"
    bundle = tmp_path / "exp" / Path(*final)
    assert sorted(os.listdir(bundle)) == ["audit.json", "manifest.yaml", "receptor.cif"]
    assert os.listdir(tmp_path / "exp" / "scientific" / "receptor_materialization_work") == []


@pytest.mark.parametrize("target_state", ["empty-dir", "populated-dir"])
def test_t021_105_t021_115_existing_target_never_replaced(tmp_path, target_state):
    s, work = _prepared(tmp_path)
    final = reg.artifact_relative_dir("2" * 64)
    target = tmp_path / "exp" / Path(*final)
    target.mkdir(parents=True)
    if target_state == "populated-dir":
        (target / "receptor.cif").write_bytes(b"winner\n")
    before = sorted(os.listdir(target))
    assert s.publish_work_directory(work, final, "publish") == "destination-exists"
    assert sorted(os.listdir(target)) == before
    assert s.remove_owned_work(work) == []


@pytest.mark.parametrize("target_state", ["empty-dir", "populated-dir"])
def test_t021_115_no_replace_rename_primitive_refuses_existing_directory(tmp_path, target_state):
    """Direct proof of the primitive that defines the commit point. On
    Windows: real MoveFileExW-without-replace semantics (gate). On the
    harness: renameat2(RENAME_NOREPLACE) - and, for contrast, plain POSIX
    os.rename WOULD replace an empty directory, which is why it is never
    used."""

    source = tmp_path / "src"
    source.mkdir()
    (source / "a").write_bytes(b"new")
    target = tmp_path / "dst"
    target.mkdir()
    if target_state == "populated-dir":
        (target / "b").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        storage._rename_noreplace(source, target, PROFILE)
    assert (source / "a").read_bytes() == b"new"
    if target_state == "populated-dir":
        assert (target / "b").read_bytes() == b"old"
    else:
        assert os.listdir(target) == []
        if not IS_WINDOWS:
            os.rename(source, target)  # POSIX contrast: silent replacement
            assert (target / "a").read_bytes() == b"new"


def test_t021_109_rename_outcomes_reconciled_by_identity(tmp_path, monkeypatch):
    s, work = _prepared(tmp_path)
    final = reg.artifact_relative_dir("3" * 64)

    def no_effect(src, dst, profile):
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(storage, "_rename_noreplace", no_effect)
    assert s.publish_work_directory(work, final, "publish") == "not-published"

    elsewhere = tmp_path / "elsewhere"

    def moved_away(src, dst, profile):
        os.rename(src, elsewhere)
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(storage, "_rename_noreplace", moved_away)
    assert s.publish_work_directory(work, final, "publish") == "uncertain"
    assert sorted(os.listdir(elsewhere)) == ["audit.json", "manifest.yaml", "receptor.cif"]


def test_t021_106_unwind_removes_only_identity_proven_own_files(tmp_path):
    s, work = _prepared(tmp_path)
    work_dir = tmp_path / "exp" / Path(*work.relative_parts)
    (work_dir / "planted-by-someone-else").write_bytes(b"foreign")
    os.unlink(work_dir / "audit.json")
    (work_dir / "audit.json").write_bytes(b"replaced by someone else")
    unconfirmed = s.remove_owned_work(work)
    rel = "/".join(work.relative_parts)
    assert f"{rel}/audit.json" in unconfirmed and rel in unconfirmed
    assert sorted(os.listdir(work_dir)) == ["audit.json", "planted-by-someone-else"]
    assert (work_dir / "audit.json").read_bytes() == b"replaced by someone else"


def test_t021_107_unwind_failure_reported_as_relative_unconfirmed_removals(tmp_path, monkeypatch):
    s, work = _prepared(tmp_path)

    def failing_unlink(path):
        raise OSError(errno.EBUSY, "injected")

    monkeypatch.setattr(storage, "_unlink", failing_unlink)
    unconfirmed = s.remove_owned_work(work)
    assert len(unconfirmed) == 4
    for item in unconfirmed:
        reg.validate_controlled_relative_path(item)
        assert not os.path.isabs(item)


def test_t021_106_moved_work_directory_never_chased(tmp_path):
    s, work = _prepared(tmp_path)
    work_dir = tmp_path / "exp" / Path(*work.relative_parts)
    os.rename(work_dir, tmp_path / "moved")
    assert s.remove_owned_work(work) == ["/".join(work.relative_parts)]
    assert sorted(os.listdir(tmp_path / "moved")) == ["audit.json", "manifest.yaml", "receptor.cif"]


def test_work_directory_name_collision_is_id_conflict(tmp_path, monkeypatch):
    s = store(tmp_path / "exp")
    fixed = storage.uuid.UUID("12345678123456781234567812345678")
    monkeypatch.setattr(storage.uuid, "uuid4", lambda: fixed)
    s.create_work_directory("publish")
    with pytest.raises(MaterializationStorageError) as info:
        s.create_work_directory("publish")
    assert info.value.code == "ID_CONFLICT"


def test_t021_100_bundle_reader_ignores_work_and_requires_exact_file_set(tmp_path):
    s, work = _prepared(tmp_path)
    final = reg.artifact_relative_dir("4" * 64)
    limits = {"manifest.yaml": 100, "receptor.cif": 100, "audit.json": 100}
    with pytest.raises(MaterializationStorageError) as info:
        s.read_bundle(final, limits, "metadata")
    assert info.value.code == "ARTIFACT_INTEGRITY"
    assert s.publish_work_directory(work, final, "publish") == "published"
    files = s.read_bundle(final, limits, "metadata")
    assert files["receptor.cif"].data == b"receptor.cif\n"
    with pytest.raises(MaterializationStorageError) as info:
        s.read_bundle(final, {"manifest.yaml": 100, "receptor.cif": 100}, "metadata")
    assert info.value.code == "ARTIFACT_INTEGRITY"
    with pytest.raises(MaterializationStorageError) as info:
        s.read_bundle(final, {"manifest.yaml": 100, "receptor.cif": 5, "audit.json": 100}, "metadata")
    assert info.value.code == "ARTIFACT_INTEGRITY"


def test_shared_directories_idempotent_and_never_removed_by_unwind(tmp_path):
    s, work = _prepared(tmp_path)
    s.ensure_shared_dirs(reg.LOCKS_ROOT, "reserve")
    s.ensure_shared_dirs(reg.LOCKS_ROOT, "reserve")
    assert s.remove_owned_work(work) == []
    for root in (reg.WORK_ROOT, reg.LOCKS_ROOT):
        assert (tmp_path / "exp" / Path(*root)).is_dir()
