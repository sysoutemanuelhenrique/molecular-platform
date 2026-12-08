"""Storage profile and primitives for receptor materialization (Increment
021, Checkpoint 3 - frozen specification Sections 4, 5, 14 and 15).

Production profile (Section 4): Windows 11 x64, NTFS, local fixed disk,
cooperating writers, experiment directories under the owner's control.
`detect_host_profile` is the only production source of a `HostProfile`; it
fails closed with `MaterializationConfigurationError(UNSUPPORTED_PLATFORM)`
anywhere else - before any resource is created.

`POSIX_LOGIC_HARNESS` exists only so that the protocol logic (bounded
capture, exclusive reservations, no-replace rename, ownership-checked
unwind) can be exercised by tests on Linux. Production detection never
returns it, it is marked `qualification=False`, and nothing in this module
claims POSIX/cloud support: a test that injects it proves logic and
fail-closed behavior only, never the Windows/NTFS gate (brief Section 7).

Guarantees implemented here (and their limits):

* every path is built from the experiment root plus fixed names or
  validated ids; each directory component is `lstat`-ed (never followed),
  must be a real directory (no symlink/junction/reparse point), must
  appear in its parent listing with exactly that spelling (no casefold
  alias, T021-116) and is re-verified by identity before use;
* a file is captured by ONE no-follow open per call (Windows: `CreateFileW`
  with `FILE_FLAG_OPEN_REPARSE_POINT` and share mode `FILE_SHARE_READ`,
  so cooperating writers cannot write, rename or delete it while the
  handle is open), bounded by a byte ceiling, with identity/size/mtime
  stable before and after and the ancestor chain re-verified;
* reservations are created with real exclusive creation (`xb`), hold at
  most 4 KiB of kind/key/nonce/attempt data, are never waited on, expired,
  stolen or force-removed, and are released only after their identity and
  bytes are proven to be this attempt's own;
* publication is a rename of a fully written private work directory onto
  an ABSENT final directory with no-replace semantics (Windows `os.rename`
  = `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`; the harness uses
  Linux `renameat2(RENAME_NOREPLACE)`), never `os.replace`; an error from
  the rename is reconciled by identity, and an indeterminate state is
  reported as such, never "fixed" by deleting anything;
* unwind removes only files/directories whose identity still proves they
  were created by this attempt, and reports what it could not confirm.

No durability against power loss is promised; a crash can leave an orphan
work directory or reservation, which is diagnosed manually (Section 14,
T021-163) and never removed automatically.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import platform
import stat
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from molecular import receptor_materialization as rm
from molecular import receptor_materialization_registry as reg
from molecular.receptor_materialization_registry import MaterializationStorageError


# --------------------------------------------------------------------------
# Host profile (Section 4)
# --------------------------------------------------------------------------

HOST_KIND_WINDOWS = "windows11-x64-ntfs-local"
HOST_KIND_POSIX_HARNESS = "posix-logic-harness"


@dataclass(frozen=True)
class HostProfile:
    kind: Literal["windows11-x64-ntfs-local", "posix-logic-harness"]
    qualification: bool


WINDOWS_PROFILE = HostProfile(kind=HOST_KIND_WINDOWS, qualification=True)
POSIX_LOGIC_HARNESS = HostProfile(kind=HOST_KIND_POSIX_HARNESS, qualification=False)

_WINDOWS11_MIN_BUILD = 22000
_DRIVE_FIXED = 3


def _unsupported(message: str) -> rm.MaterializationConfigurationError:
    return rm.MaterializationConfigurationError("UNSUPPORTED_PLATFORM", message, phase="preflight")


def _host_facts() -> Tuple[str, Optional[Tuple[int, int]], str]:
    """(os.name, (major, build) on Windows else None, machine)."""

    version = None
    if os.name == "nt":  # pragma: no cover - exercised only on the Windows gate
        info = sys.getwindowsversion()
        version = (info.major, info.build)
    return os.name, version, platform.machine()


def _windows_volume_info(path: Path) -> Tuple[str, int]:  # pragma: no cover - Windows only
    """(filesystem name, drive type) of the volume holding `path`, via
    `GetVolumePathNameW`/`GetVolumeInformationW`/`GetDriveTypeW` - the
    volume mount point, so a volume mounted on a folder is classified by
    its own filesystem, not the parent drive letter's."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetVolumePathNameW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    kernel32.GetVolumePathNameW.restype = wintypes.BOOL
    kernel32.GetVolumeInformationW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD,
    )
    kernel32.GetVolumeInformationW.restype = wintypes.BOOL
    kernel32.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
    kernel32.GetDriveTypeW.restype = wintypes.UINT

    mount = ctypes.create_unicode_buffer(1024)
    if not kernel32.GetVolumePathNameW(os.path.abspath(str(path)), mount, 1024):
        raise ctypes.WinError(ctypes.get_last_error())
    fs_name = ctypes.create_unicode_buffer(261)
    if not kernel32.GetVolumeInformationW(mount.value, None, 0, None, None, None, fs_name, 261):
        raise ctypes.WinError(ctypes.get_last_error())
    return fs_name.value, int(kernel32.GetDriveTypeW(mount.value))


def detect_host_profile(project_dir: Path) -> HostProfile:
    """Section 4: detect the production profile before creating anything.
    Anything other than Windows 11 x64 on a local fixed NTFS volume is
    `UNSUPPORTED_PLATFORM` (Linux, network share, FAT, ReFS, ...)."""

    os_name, version, machine = _host_facts()
    if os_name != "nt" or version is None:
        raise _unsupported("receptor materialization storage is qualified only for Windows 11 x64 NTFS")
    major, build = version
    if major != 10 or build < _WINDOWS11_MIN_BUILD:
        raise _unsupported("receptor materialization storage requires Windows 11 (build 22000 or later)")
    if machine.upper() not in ("AMD64", "X86_64"):
        raise _unsupported("receptor materialization storage requires an x64 host")
    try:
        filesystem, drive_type = _windows_volume_info(Path(project_dir))
    except OSError as error:
        raise _unsupported("the experiment volume could not be classified; failing closed") from error
    if filesystem != "NTFS":
        raise _unsupported("the experiment volume is not NTFS")
    if drive_type != _DRIVE_FIXED:
        raise _unsupported("the experiment volume is not a local fixed disk")
    return WINDOWS_PROFILE


# --------------------------------------------------------------------------
# Windows component eligibility (Section 5: lexical id validity is not
# Windows path eligibility)
# --------------------------------------------------------------------------

_RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
    | {f"COM{suffix}" for suffix in "0123456789¹²³"}
    | {f"LPT{suffix}" for suffix in "0123456789¹²³"}
)
_FORBIDDEN_COMPONENT_CHARS = frozenset('<>:"/\\|?*')


def is_windows_eligible_component(name: str) -> bool:
    if not isinstance(name, str) or not name or len(name) > 255:
        return False
    if name in (".", ".."):
        return False
    if any(ord(ch) < 0x20 or ch in _FORBIDDEN_COMPONENT_CHARS for ch in name):
        return False
    if name[-1] in (" ", "."):
        return False
    stem = name.split(".", 1)[0].rstrip(" ")
    return stem.upper() not in _RESERVED_DEVICE_NAMES


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FileIdentity:
    dev: int
    ino: int
    kind: Literal["dir", "file", "other"]
    reparse: bool
    size: int
    mtime_ns: int

    def same_object(self, other: "FileIdentity") -> bool:
        return (self.dev, self.ino, self.kind) == (other.dev, other.ino, other.kind)


def _identity_from_stat(result: os.stat_result, profile: HostProfile, *, from_lstat: bool) -> FileIdentity:
    if profile.kind == HOST_KIND_WINDOWS:
        attributes = getattr(result, "st_file_attributes", None)
        if attributes is None:
            raise MaterializationStorageError(
                "UNSAFE_PATH", "file attributes unavailable; reparse detection cannot be proven", phase="preflight",
            )
        reparse = bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    else:
        reparse = from_lstat and stat.S_ISLNK(result.st_mode)
    if stat.S_ISDIR(result.st_mode):
        kind = "dir"
    elif stat.S_ISREG(result.st_mode):
        kind = "file"
    else:
        kind = "other"
    return FileIdentity(
        dev=result.st_dev, ino=result.st_ino, kind=kind, reparse=reparse, size=result.st_size,
        mtime_ns=result.st_mtime_ns,
    )


def _lstat_identity(path: Path, profile: HostProfile) -> FileIdentity:
    return _identity_from_stat(os.lstat(path), profile, from_lstat=True)


# --------------------------------------------------------------------------
# Patchable OS boundaries (tests inject failures only here)
# --------------------------------------------------------------------------


def _open_for_capture(path: Path, profile: HostProfile) -> int:
    """One no-follow, read-only open. Windows: deny write/delete sharing
    while open. Harness: `O_NOFOLLOW`."""

    if profile.kind == HOST_KIND_WINDOWS:  # pragma: no cover - Windows only
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
            wintypes.DWORD, wintypes.HANDLE,
        )
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        generic_read, file_share_read, open_existing = 0x80000000, 0x00000001, 3
        flags = 0x00200000 | 0x08000000  # FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN
        handle = kernel32.CreateFileW(str(path), generic_read, file_share_read, None, open_existing, flags, None)
        if handle in (None, wintypes.HANDLE(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except BaseException:
            kernel32.CloseHandle(handle)
            raise
    return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))


_RENAME_NOREPLACE = 1
_AT_FDCWD = -100


def _rename_noreplace(source: Path, destination: Path, profile: HostProfile) -> None:
    """Rename a directory onto an ABSENT destination; never replaces."""

    if profile.kind == HOST_KIND_WINDOWS:  # pragma: no cover - Windows only
        os.rename(source, destination)  # MoveFileExW without MOVEFILE_REPLACE_EXISTING
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, "renameat2 is unavailable; the harness has no no-replace rename")
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    result = renameat2(_AT_FDCWD, os.fsencode(source), _AT_FDCWD, os.fsencode(destination), _RENAME_NOREPLACE)
    if result != 0:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(code, os.strerror(code))
        raise OSError(code, os.strerror(code))


def _fsync(fd: int) -> None:
    os.fsync(fd)


def _unlink(path: Path) -> None:
    os.unlink(path)


def _rmdir(path: Path) -> None:
    os.rmdir(path)


def _mkdir(path: Path) -> None:
    os.mkdir(path)


# --------------------------------------------------------------------------
# Capture results and internal signals (mapped to the taxonomy by the
# service, never shown with native text)
# --------------------------------------------------------------------------


class SourceMissingError(FileNotFoundError):
    """A source path does not exist (the service maps it per phase)."""


class SourceTooLargeError(ValueError):
    """A captured file exceeds its ceiling (the service maps it)."""


class ReservationBusyError(RuntimeError):
    """The key's reservation already exists (never waited on)."""


@dataclass(frozen=True)
class CapturedFile:
    relative_path: str
    data: bytes
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class OwnedFile:
    """Proof that a work file is this attempt's own: its identity after
    the write completed (dev/ino/size/mtime) and the SHA-256 of the bytes
    written. A recycled inode number alone never passes."""

    identity: FileIdentity
    sha256: Optional[str]  # None only while the write is still in progress


@dataclass
class WorkDirectory:
    name: str
    relative_parts: Tuple[str, ...]
    identity: FileIdentity
    nonce: str
    files: Dict[str, OwnedFile] = field(default_factory=dict)


@dataclass(frozen=True)
class Reservation:
    kind: str
    key: str
    relative_parts: Tuple[str, ...]
    payload: bytes
    identity: FileIdentity


PublishState = Literal["published", "destination-exists", "not-published", "uncertain"]


def _relative(parts: Sequence[str]) -> str:
    return "/".join(parts)


# --------------------------------------------------------------------------
# Experiment storage
# --------------------------------------------------------------------------


class ExperimentStorage:
    """All filesystem access of one service operation, anchored at the
    resolved experiment directory and the host profile detected for it."""

    def __init__(self, project_dir: Path, profile: HostProfile) -> None:
        self._profile = profile
        self._root = Path(os.path.abspath(os.fspath(project_dir)))
        try:
            identity = _lstat_identity(self._root, profile)
        except FileNotFoundError as error:
            raise MaterializationStorageError("IO_ERROR", "experiment directory not found", phase="preflight") from error
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "experiment directory not inspectable", phase="preflight") from error
        if identity.reparse or identity.kind != "dir":
            raise MaterializationStorageError(
                "UNSAFE_PATH", "experiment directory is not a real directory", phase="preflight",
            )
        self._root_identity = identity

    @property
    def profile(self) -> HostProfile:
        return self._profile

    def _path(self, parts: Sequence[str]) -> Path:
        return self._root.joinpath(*parts)

    # -- components ---------------------------------------------------------

    def _exact_entry(self, parent: Path, name: str, phase: str) -> bool:
        """True if `name` is listed in `parent` with exactly this spelling;
        False if absent. A casefold-equal entry with another spelling is a
        parallel namespace and is refused (T021-116)."""

        try:
            names = os.listdir(parent)
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "directory listing failed", phase=phase) from error
        if name in names:
            return True
        folded = name.casefold()
        if any(other.casefold() == folded for other in names):
            raise MaterializationStorageError(
                "UNSAFE_PATH", "a case-variant alias of a controlled name exists", phase=phase,
            )
        return False

    def _component_identity(self, parent: Path, name: str, phase: str, *, expect: str) -> FileIdentity:
        if not self._exact_entry(parent, name, phase):
            raise SourceMissingError(name)
        try:
            identity = _lstat_identity(parent / name, self._profile)
        except FileNotFoundError as error:
            raise SourceMissingError(name) from error
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "path component not inspectable", phase=phase) from error
        if identity.reparse:
            raise MaterializationStorageError(
                "UNSAFE_PATH", "a link/junction/reparse point is never followed", phase=phase,
            )
        if identity.kind != expect:
            raise MaterializationStorageError("UNSAFE_PATH", f"path component is not a regular {expect}", phase=phase)
        return identity

    def _validate_dir_chain(self, parts: Sequence[str], phase: str) -> List[Tuple[Path, FileIdentity]]:
        chain = [(self._root, self._root_identity)]
        current = self._root
        for name in parts:
            identity = self._component_identity(current, name, phase, expect="dir")
            current = current / name
            chain.append((current, identity))
        return chain

    def _require_chain(self, parts: Sequence[str], phase: str) -> List[Tuple[Path, FileIdentity]]:
        """A chain this attempt already validated or created must still
        exist; disappearance means an ancestor was swapped (T021-118)."""

        try:
            return self._validate_dir_chain(parts, phase)
        except SourceMissingError as error:
            raise MaterializationStorageError(
                "UNSAFE_PATH", "an ancestor directory changed during the operation", phase=phase,
            ) from error

    def _reverify_chain(self, chain: Sequence[Tuple[Path, FileIdentity]], phase: str) -> None:
        for path, identity in chain:
            try:
                fresh = _lstat_identity(path, self._profile)
            except OSError as error:
                raise MaterializationStorageError(
                    "UNSAFE_PATH", "an ancestor directory changed during the operation", phase=phase,
                ) from error
            if fresh.reparse or not fresh.same_object(identity):
                raise MaterializationStorageError(
                    "UNSAFE_PATH", "an ancestor directory changed during the operation", phase=phase,
                )

    def ensure_shared_dirs(self, parts: Sequence[str], phase: str) -> List[Tuple[Path, FileIdentity]]:
        """Idempotently create shared directories (never compensated)."""

        chain = [(self._root, self._root_identity)]
        current = self._root
        for name in parts:
            try:
                identity = self._component_identity(current, name, phase, expect="dir")
            except SourceMissingError:
                try:
                    _mkdir(current / name)
                except FileExistsError:
                    pass
                except OSError as error:
                    raise MaterializationStorageError("IO_ERROR", "shared directory not creatable", phase=phase) from error
                try:
                    identity = self._component_identity(current, name, phase, expect="dir")
                except SourceMissingError as error:
                    raise MaterializationStorageError("IO_ERROR", "shared directory vanished", phase=phase) from error
            current = current / name
            chain.append((current, identity))
        return chain

    # -- capture --------------------------------------------------------------

    def capture_file(self, parts: Sequence[str], *, max_bytes: int, phase: str) -> CapturedFile:
        """Capture one file's bytes by one bounded, no-follow open, with
        stable identity before/after and a re-verified ancestor chain."""

        for name in parts:
            if not is_windows_eligible_component(name):
                raise MaterializationStorageError("UNSAFE_PATH", "a path component is not Windows-eligible", phase=phase)
        chain = self._validate_dir_chain(parts[:-1], phase)
        parent = chain[-1][0]
        before = self._component_identity(parent, parts[-1], phase, expect="file")
        if before.size > max_bytes:
            raise SourceTooLargeError(_relative(parts))
        self._reverify_chain(chain, phase)
        path = parent / parts[-1]
        try:
            fd = _open_for_capture(path, self._profile)
        except FileNotFoundError as error:
            raise SourceMissingError(_relative(parts)) from error
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise MaterializationStorageError("UNSAFE_PATH", "a link is never followed", phase=phase) from error
            raise MaterializationStorageError("IO_ERROR", "source file could not be opened", phase=phase) from error
        with os.fdopen(fd, "rb") as handle:
            opened = _identity_from_stat(os.fstat(handle.fileno()), self._profile, from_lstat=False)
            if opened.reparse or opened.kind != "file" or not opened.same_object(before):
                raise MaterializationStorageError(
                    "UNSAFE_PATH", "the opened file is not the validated file", phase=phase,
                )
            self._reverify_chain(chain, phase)
            chunks = []
            total = 0
            while True:
                chunk = handle.read(min(65536, max_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise SourceTooLargeError(_relative(parts))
            data = b"".join(chunks)
        try:
            after = _lstat_identity(path, self._profile)
        except OSError as error:
            raise MaterializationStorageError("UNSAFE_PATH", "the source file changed during capture", phase=phase) from error
        if (
            after.reparse
            or not after.same_object(before)
            or after.size != before.size
            or after.mtime_ns != before.mtime_ns
            or len(data) != before.size
        ):
            raise MaterializationStorageError("UNSAFE_PATH", "the source file changed during capture", phase=phase)
        self._reverify_chain(chain, phase)
        return CapturedFile(
            relative_path=_relative(parts), data=data, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
        )

    # -- bundles ---------------------------------------------------------------

    def bundle_exists(self, parts: Sequence[str], phase: str) -> bool:
        chain = self._validate_dir_chain_tolerant(parts[:-1], phase)
        if chain is None:
            return False
        parent = chain[-1][0]
        if not self._exact_entry(parent, parts[-1], phase):
            return False
        return True

    def _validate_dir_chain_tolerant(self, parts: Sequence[str], phase: str):
        try:
            return self._validate_dir_chain(parts, phase)
        except SourceMissingError:
            return None

    def read_bundle(self, parts: Sequence[str], limits: Mapping[str, int], phase: str) -> Dict[str, CapturedFile]:
        """Read a final bundle: fixed closed file list, no links, bounded
        reads. Any deviation is ARTIFACT_INTEGRITY (never rebuilt)."""

        def integrity(message: str) -> MaterializationStorageError:
            return MaterializationStorageError("ARTIFACT_INTEGRITY", message, phase=phase, committed=False)

        try:
            chain = self._validate_dir_chain(parts, phase)
        except SourceMissingError as error:
            raise integrity("the requested bundle does not exist") from error
        except MaterializationStorageError as error:
            if error.code == "UNSAFE_PATH":
                raise integrity("the bundle directory is not a real directory") from error
            raise
        directory = chain[-1][0]
        try:
            names = set(os.listdir(directory))
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "bundle listing failed", phase=phase) from error
        if names != set(limits):
            raise integrity("the bundle does not hold exactly its fixed file list")
        captured = {}
        for name, ceiling in limits.items():
            try:
                captured[name] = self.capture_file(tuple(parts) + (name,), max_bytes=ceiling, phase=phase)
            except SourceTooLargeError as error:
                raise integrity("a bundle file exceeds its ceiling") from error
            except SourceMissingError as error:
                raise integrity("a bundle file vanished") from error
            except MaterializationStorageError as error:
                if error.code == "UNSAFE_PATH":
                    raise integrity("a bundle file is not a regular, unlinked file") from error
                raise
        self._reverify_chain(chain, phase)
        return captured

    # -- work directory -------------------------------------------------------

    def create_work_directory(self, phase: str) -> WorkDirectory:
        chain = self.ensure_shared_dirs(reg.WORK_ROOT, phase)
        name = uuid.uuid4().hex
        path = chain[-1][0] / name
        try:
            _mkdir(path)
        except FileExistsError as error:
            raise MaterializationStorageError("ID_CONFLICT", "work directory name collision", phase=phase) from error
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "work directory not creatable", phase=phase) from error
        try:
            identity = _lstat_identity(path, self._profile)
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "work directory not inspectable", phase=phase) from error
        if identity.reparse or identity.kind != "dir":
            raise MaterializationStorageError("UNSAFE_PATH", "work directory is not a real directory", phase=phase)
        return WorkDirectory(name=name, relative_parts=reg.WORK_ROOT + (name,), identity=identity, nonce=uuid.uuid4().hex)

    def write_work_file(self, work: WorkDirectory, filename: str, data: bytes, phase: str) -> None:
        if filename not in reg.ARTIFACT_BUNDLE_FILES | reg.POLICY_BUNDLE_FILES:
            raise MaterializationStorageError("UNSAFE_PATH", "only fixed bundle file names are written", phase=phase)
        chain = self._require_chain(work.relative_parts, phase)
        if not chain[-1][1].same_object(work.identity):
            raise MaterializationStorageError("UNSAFE_PATH", "work directory identity changed", phase=phase)
        path = chain[-1][0] / filename
        try:
            handle = open(path, "xb")
        except FileExistsError as error:
            raise MaterializationStorageError("ID_CONFLICT", "work file already exists", phase=phase) from error
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "work file not creatable", phase=phase) from error
        digest = hashlib.sha256(data).hexdigest()
        try:
            with handle:
                # registered immediately: the exclusive create proves it is ours
                work.files[filename] = OwnedFile(
                    identity=_identity_from_stat(os.fstat(handle.fileno()), self._profile, from_lstat=False),
                    sha256=None,
                )
                handle.write(data)
                handle.flush()
                _fsync(handle.fileno())
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "work file not writable", phase=phase) from error
        try:
            settled = _lstat_identity(path, self._profile)
        except OSError as error:
            raise MaterializationStorageError(
                "UNSAFE_PATH", "the work directory changed while it was being written", phase=phase,
            ) from error
        if settled.reparse or not settled.same_object(work.files[filename].identity):
            raise MaterializationStorageError(
                "UNSAFE_PATH", "the work file changed while it was being written", phase=phase,
            )
        work.files[filename] = OwnedFile(identity=settled, sha256=digest)
        try:
            written = self.capture_file(tuple(work.relative_parts) + (filename,), max_bytes=len(data), phase=phase)
        except (SourceMissingError, SourceTooLargeError) as error:
            raise MaterializationStorageError(
                "UNSAFE_PATH", "the work file changed after it was written", phase=phase,
            ) from error
        if written.data != data:
            raise MaterializationStorageError("IO_ERROR", "work file bytes differ from the prepared payload", phase=phase)

    def remove_owned_work(self, work: WorkDirectory) -> List[str]:
        """Remove only this attempt's own work files and directory, each
        proven by identity. Returns controlled relative paths that could
        not be confirmed removed."""

        unconfirmed: List[str] = []
        directory = self._path(work.relative_parts)
        try:
            current = _lstat_identity(directory, self._profile)
        except OSError:
            # Absent or not inspectable where this attempt created it: it was
            # moved or replaced by someone else - never chased, never claimed.
            return [_relative(work.relative_parts)]
        if current.reparse or not current.same_object(work.identity):
            return [_relative(work.relative_parts)]
        for filename, owned in list(work.files.items()):
            path = directory / filename
            relative = _relative(tuple(work.relative_parts) + (filename,))
            try:
                fresh = _lstat_identity(path, self._profile)
            except FileNotFoundError:
                work.files.pop(filename, None)
                continue
            except OSError:
                unconfirmed.append(relative)
                continue
            if fresh.reparse or not fresh.same_object(owned.identity) or fresh.kind != "file":
                unconfirmed.append(relative)
                continue
            if owned.sha256 is not None:
                if (fresh.size, fresh.mtime_ns) != (owned.identity.size, owned.identity.mtime_ns):
                    unconfirmed.append(relative)
                    continue
            try:
                current = self.capture_file(
                    tuple(work.relative_parts) + (filename,), max_bytes=max(fresh.size, 0), phase="cleanup",
                )
            except Exception:
                unconfirmed.append(relative)
                continue
            if owned.sha256 is not None and current.sha256 != owned.sha256:
                unconfirmed.append(relative)
                continue
            try:
                _unlink(path)
                work.files.pop(filename, None)
            except OSError:
                unconfirmed.append(relative)
        try:
            _rmdir(directory)
        except OSError:
            unconfirmed.append(_relative(work.relative_parts))
        return unconfirmed

    # -- reservations -----------------------------------------------------------

    def acquire_reservation(self, kind: str, key: str, *, attempt: str, nonce: str, phase: str) -> Reservation:
        chain = self.ensure_shared_dirs(reg.LOCKS_ROOT, phase)
        name = reg.lock_name(kind, key)
        directory = chain[-1][0]
        self._exact_entry(directory, name, phase)  # refuses a case-variant alias
        payload = reg.canonical_json_bytes(
            {
                "kind": "receptor-materialization-reservation", "version": "1.0", "reservation_kind": kind,
                "key": key, "nonce": nonce, "attempt": attempt,
            }
        )
        if len(payload) > reg.MAX_RESERVATION_BYTES:
            raise MaterializationStorageError("IO_ERROR", "reservation payload exceeds 4 KiB", phase=phase)
        path = directory / name
        try:
            handle = open(path, "xb")
        except FileExistsError as error:
            raise ReservationBusyError(name) from error
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "reservation not creatable", phase=phase) from error
        identity = None
        try:
            with handle:
                identity = _identity_from_stat(os.fstat(handle.fileno()), self._profile, from_lstat=False)
                handle.write(payload)
                handle.flush()
                _fsync(handle.fileno())
        except BaseException:
            # The exclusive create above proves this file is ours; remove
            # it only if its identity still proves it, then re-raise.
            if identity is not None:
                with contextlib.suppress(OSError):
                    if _lstat_identity(path, self._profile).same_object(identity):
                        _unlink(path)
            raise
        return Reservation(kind=kind, key=key, relative_parts=reg.LOCKS_ROOT + (name,), payload=payload, identity=identity)

    def release_reservation(self, reservation: Reservation) -> List[str]:
        path = self._path(reservation.relative_parts)
        relative = _relative(reservation.relative_parts)
        try:
            current = _lstat_identity(path, self._profile)
        except FileNotFoundError:
            return [relative]
        except OSError:
            return [relative]
        if current.reparse or not current.same_object(reservation.identity):
            return [relative]
        try:
            captured = self.capture_file(reservation.relative_parts, max_bytes=reg.MAX_RESERVATION_BYTES, phase="cleanup")
        except Exception:
            return [relative]
        if captured.data != reservation.payload:
            return [relative]
        try:
            _unlink(path)
        except OSError:
            return [relative]
        return []

    # -- publication -----------------------------------------------------------

    def publish_work_directory(self, work: WorkDirectory, final_parts: Sequence[str], phase: str) -> PublishState:
        """Commit point (Section 14): rename the private work directory onto
        the absent final directory, never replacing. Returns
        `published`, `destination-exists` (work left in place for unwind),
        or `uncertain`; raises IO_ERROR when provably not published."""

        target_chain = self.ensure_shared_dirs(final_parts[:-1], phase)
        target_parent = target_chain[-1][0]
        final_name = final_parts[-1]
        exists = self._exact_entry(target_parent, final_name, phase)
        if exists:
            return "destination-exists"
        work_chain = self._require_chain(work.relative_parts, phase)
        if not work_chain[-1][1].same_object(work.identity):
            raise MaterializationStorageError("UNSAFE_PATH", "work directory identity changed", phase=phase)
        try:
            names = set(os.listdir(work_chain[-1][0]))
        except OSError as error:
            raise MaterializationStorageError("IO_ERROR", "work directory listing failed", phase=phase) from error
        if names != set(work.files):
            raise MaterializationStorageError("UNSAFE_PATH", "work directory holds unexpected entries", phase=phase)
        self._reverify_chain(work_chain, phase)
        self._reverify_chain(target_chain, phase)
        source = work_chain[-1][0]
        destination = target_parent / final_name
        try:
            _rename_noreplace(source, destination, self._profile)
        except OSError:
            return self._reconcile_publication(source, destination, work)
        try:
            landed = _lstat_identity(destination, self._profile)
        except OSError:
            return "uncertain"
        if landed.reparse or not landed.same_object(work.identity):
            return "uncertain"
        return "published"

    def _reconcile_publication(self, source: Path, destination: Path, work: WorkDirectory) -> PublishState:
        def probe(path: Path) -> Optional[FileIdentity]:
            try:
                return _lstat_identity(path, self._profile)
            except FileNotFoundError:
                return None

        try:
            source_identity = probe(source)
            destination_identity = probe(destination)
        except OSError:
            return "uncertain"
        source_is_work = source_identity is not None and source_identity.same_object(work.identity)
        destination_is_work = destination_identity is not None and destination_identity.same_object(work.identity)
        if source_is_work and destination_identity is None:
            return "not-published"
        if source_is_work and destination_identity is not None:
            return "destination-exists"
        if source_identity is None and destination_is_work:
            return "published"
        return "uncertain"
