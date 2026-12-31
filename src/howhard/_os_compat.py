"""Stdlib OS-compatibility seam for locking, process trees, paths, and console I/O (#241, #242, #243)."""

import ctypes
import errno
import ntpath
import os
from pathlib import Path, PureWindowsPath
import re
import signal
import stat
import subprocess
import sys
import threading
import time

from .validation import HowHardError

# Single sentinel byte at 2 GiB - 1: fits in signed and unsigned 32-bit offsets
# (OffsetHigh = 0), stays below FAT32's 4 GiB limit, never extends file size on
# LockFileEx, and keeps JSON ticket metadata at bytes [0, len) readable even
# under Windows mandatory byte-range locking.
WIN32_LOCK_OFFSET = 0x7FFF_FFFF
WIN32_LOCK_LENGTH = 1

LOCKFILE_FAIL_IMMEDIATELY = 0x0000_0001
LOCKFILE_EXCLUSIVE_LOCK = 0x0000_0002

ERROR_ACCESS_DENIED = 5
ERROR_INVALID_HANDLE = 6
ERROR_SHARING_VIOLATION = 32
ERROR_LOCK_VIOLATION = 33
ERROR_NOT_LOCKED = 158

INVALID_HANDLES = (None, 0, -1, 0xFFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF)
TICKET_UNLINK_DELAYS = (0.001, 0.002, 0.005, 0.010, 0.020)
FILE_RETRY_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.23, 0.23, 0.23)


class _Overlapped(ctypes.Structure):
    """Win32 OVERLAPPED ABI layout using pointer-sized ULONG_PTR and HANDLE."""

    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


def configure_win32_kernel32(kernel32):
    """Declare 64-bit-safe ctypes signatures on LockFileEx and UnlockFileEx."""
    overlapped_ptr = ctypes.POINTER(_Overlapped)
    kernel32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        overlapped_ptr,
    ]
    kernel32.LockFileEx.restype = ctypes.c_int
    kernel32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        overlapped_ptr,
    ]
    kernel32.UnlockFileEx.restype = ctypes.c_int
    return kernel32


def _win_error(code, action):
    if hasattr(ctypes, "WinError"):
        return ctypes.WinError(code)
    err = OSError(errno.EIO, f"{action}: Win32 error {code}")
    err.winerror = code
    return err


class _PosixLocker:
    """Whole-file advisory locking via POSIX fcntl.flock."""

    def __init__(self, *, fcntl_module=None):
        if fcntl_module is None:
            import fcntl

            fcntl_module = fcntl
        self._fcntl = fcntl_module

    def lock(self, handle, *, exclusive=True, blocking=False):
        flags = self._fcntl.LOCK_EX if exclusive else self._fcntl.LOCK_SH
        if not blocking:
            flags |= self._fcntl.LOCK_NB
        self._fcntl.flock(handle, flags)

    def unlock(self, handle):
        self._fcntl.flock(handle, self._fcntl.LOCK_UN)

    def close_before_unlink(self):
        return False


class _Win32Locker:
    """Sentinel byte-range locking via Win32 LockFileEx and UnlockFileEx."""

    def __init__(
        self,
        *,
        kernel32=None,
        get_osfhandle=None,
        get_last_error=None,
        set_last_error=None,
        offset=WIN32_LOCK_OFFSET,
        length=WIN32_LOCK_LENGTH,
    ):
        if not (0 <= offset <= 0xFFFF_FFFF_FFFF_FFFF and 1 <= length <= 0xFFFF_FFFF_FFFF_FFFF):
            raise ValueError("win32 lock range must be a positive 64-bit byte range")
        if offset + length - 1 > 0xFFFF_FFFF_FFFF_FFFF:
            raise ValueError("win32 lock range overflows 64-bit file offset")
        if kernel32 is None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32 = configure_win32_kernel32(kernel32)
        if get_osfhandle is None:
            import msvcrt

            get_osfhandle = msvcrt.get_osfhandle
        if get_last_error is None:
            get_last_error = ctypes.get_last_error
        if set_last_error is None:
            set_last_error = ctypes.set_last_error
        self._get_osfhandle = get_osfhandle
        self._get_last_error = get_last_error
        self._set_last_error = set_last_error
        self._offset = offset
        self._low_len = length & 0xFFFF_FFFF
        self._high_len = (length >> 32) & 0xFFFF_FFFF

    def _overlapped(self):
        return _Overlapped(
            Offset=self._offset & 0xFFFF_FFFF,
            OffsetHigh=(self._offset >> 32) & 0xFFFF_FFFF,
            hEvent=None,
        )

    def _os_handle(self, handle):
        fd = handle.fileno() if hasattr(handle, "fileno") else handle
        os_handle = self._get_osfhandle(fd)
        if os_handle in INVALID_HANDLES:
            raise OSError(errno.EBADF, "invalid OS file handle")
        return ctypes.c_void_p(os_handle)

    def lock(self, handle, *, exclusive=True, blocking=False):
        os_handle = self._os_handle(handle)
        flags = 0
        if exclusive:
            flags |= LOCKFILE_EXCLUSIVE_LOCK
        if not blocking:
            flags |= LOCKFILE_FAIL_IMMEDIATELY
        overlapped = self._overlapped()
        self._set_last_error(0)
        ok = self._kernel32.LockFileEx(
            os_handle,
            flags,
            0,
            self._low_len,
            self._high_len,
            ctypes.byref(overlapped),
        )
        if ok:
            return
        code = self._get_last_error()
        if not blocking and code == ERROR_LOCK_VIOLATION:
            err = BlockingIOError(errno.EAGAIN, "file lock is held")
            err.winerror = code
            raise err
        raise _win_error(code, "LockFileEx")

    def unlock(self, handle):
        os_handle = self._os_handle(handle)
        overlapped = self._overlapped()
        self._set_last_error(0)
        ok = self._kernel32.UnlockFileEx(
            os_handle,
            0,
            self._low_len,
            self._high_len,
            ctypes.byref(overlapped),
        )
        if ok:
            return
        raise _win_error(self._get_last_error(), "UnlockFileEx")

    def close_before_unlink(self):
        return True


def make_locker(platform=None, **kwargs):
    target = sys.platform if platform is None else platform
    if target == "win32":
        return _Win32Locker(**kwargs)
    return _PosixLocker(**kwargs)


_locker_init = threading.Lock()
_default_locker = None


def get_locker():
    global _default_locker
    if _default_locker is None:
        with _locker_init:
            if _default_locker is None:
                _default_locker = make_locker()
    return _default_locker


def retry_file_operation(action, *, is_win32=None, sleep=None, retry_delays=FILE_RETRY_DELAYS):
    """Retry Windows access and sharing refusals, preserving the first refusal on exhaustion."""
    if not is_win32_platform(is_win32):
        return action()
    pause = time.sleep if sleep is None else sleep
    first_error = None
    for delay in (*retry_delays, None):
        try:
            return action()
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION):
                raise
            if first_error is None:
                first_error = exc
            if delay is None:
                raise first_error
            pause(delay)


def unlink_if_unlocked(path, *, is_win32=None, sleep=None, retry_delays=TICKET_UNLINK_DELAYS):
    """Defer a pinned, unlocked queue ticket to a later reaper."""
    path = Path(path)
    try:
        retry_file_operation(lambda: path.unlink(missing_ok=True), is_win32=is_win32,
                             sleep=sleep, retry_delays=retry_delays)
    except PermissionError as exc:
        if is_win32_platform(is_win32) and getattr(exc, "winerror", None) in (ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION):
            return False
        raise
    return True


# --- Path normalization, environment expansion, and console output (#243) ---

_WIN32_VAR_RE = re.compile(r"%([^%\r\n]+)%")


def is_win32_platform(is_win32=None):
    return (os.name == "nt" or sys.platform == "win32") if is_win32 is None else bool(is_win32)


def strip_win32_extended_prefix(text, *, is_win32=None):
    value = str(os.fspath(text))
    if not is_win32_platform(is_win32):
        return value
    upper_prefix = value[:8].upper()
    if upper_prefix == "\\\\?\\UNC\\":
        return "\\\\" + value[8:]
    if upper_prefix == "//?/UNC/":
        return "//" + value[8:]
    if value.startswith("\\\\?\\") or value.startswith("//?/"):
        return value[4:]
    return value


def normalize_win32_drive(text, *, is_win32=None):
    value = str(text)
    if is_win32_platform(is_win32) and len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        return value[0].upper() + value[1:]
    return value


def expand_win32_vars(text, environ=None, *, reject_empty=False):
    env = os.environ if environ is None else environ
    lookup = {str(k).upper(): str(v) for k, v in env.items()}

    def _replace(match):
        raw_name = match.group(1)
        key = raw_name.upper()
        if key not in lookup:
            return match.group(0)
        val = lookup[key]
        if not val.strip():
            if reject_empty:
                raise HowHardError(f"path: environment variable %{raw_name}% is empty")
            return match.group(0)
        return val

    return _WIN32_VAR_RE.sub(_replace, str(text))


def _is_simulated_win32_abs(raw_text):
    return (
        len(raw_text) >= 3
        and raw_text[1] == ":"
        and raw_text[0].isalpha()
        and raw_text[2] in ("/", "\\")
    ) or raw_text.startswith("\\\\") or raw_text.startswith("//")


def expand_path(value, *, is_win32=None, environ=None, expand_user=True, expand_vars=True):
    win32 = is_win32_platform(is_win32)
    if not win32:
        return Path(value).expanduser() if expand_user else Path(value)
    env = os.environ if environ is None else environ
    raw = os.fspath(value)
    if expand_vars:
        raw = expand_win32_vars(raw, environ=env, reject_empty=True)
    raw = strip_win32_extended_prefix(raw, is_win32=True)
    if expand_user and (raw == "~" or raw.startswith("~/") or raw.startswith("~\\")):
        lookup = {str(k).upper(): str(v) for k, v in env.items()}
        home = (lookup.get("USERPROFILE") or "").strip() or (lookup.get("HOME") or "").strip()
        if not home and (lookup.get("HOMEDRIVE") or "").strip() and (lookup.get("HOMEPATH") or "").strip():
            home = lookup["HOMEDRIVE"] + lookup["HOMEPATH"]
        if not home:
            home = os.fspath(Path.home())
        raw = strip_win32_extended_prefix(home, is_win32=True).rstrip("\\/") + raw[1:]
    raw = normalize_win32_drive(raw, is_win32=True)
    if os.name != "nt":
        raw = raw.replace("\\", "/")
    return Path(raw)


def join_config_path(base, value, *, is_win32=None, environ=None, state_root=None):
    win32 = is_win32_platform(is_win32)
    relative = expand_path(value, is_win32=win32, environ=environ) if win32 else Path(value)
    if relative.parts[:1] == (".howhard",) and state_root is not None:
        return state_root.joinpath(*relative.parts[1:])
    if win32 and (relative.is_absolute() or PureWindowsPath(os.fspath(relative)).is_absolute()):
        return relative
    return Path(base) / relative


def resolve_path(value, *, is_win32=None, environ=None, expand_user=False, expand_vars=False):
    win32 = is_win32_platform(is_win32)
    if not win32:
        path = Path(value).expanduser() if expand_user else Path(value)
        return path.resolve()
    expanded = expand_path(value, is_win32=True, environ=environ, expand_user=expand_user, expand_vars=expand_vars)
    expanded_str = os.fspath(expanded)
    if os.name != "nt" and _is_simulated_win32_abs(expanded_str):
        cleaned = normalize_win32_drive(ntpath.normpath(expanded_str), is_win32=True).replace("\\", "/")
        return Path(cleaned)
    resolved = expanded.resolve()
    cleaned = normalize_win32_drive(
        strip_win32_extended_prefix(os.fspath(resolved), is_win32=True),
        is_win32=True,
    )
    if os.name != "nt":
        cleaned = cleaned.replace("\\", "/")
    return Path(cleaned)


def is_same_or_subpath(child, parent, *, is_win32=None):
    win32 = is_win32_platform(is_win32)
    if not win32:
        return Path(child).is_relative_to(Path(parent))
    c_str = normalize_win32_drive(strip_win32_extended_prefix(os.fspath(child), is_win32=True), is_win32=True)
    p_str = normalize_win32_drive(strip_win32_extended_prefix(os.fspath(parent), is_win32=True), is_win32=True)
    c_win, p_win = PureWindowsPath(c_str), PureWindowsPath(p_str)
    if not c_win.is_relative_to(p_win):
        return False
    depth = len(c_win.relative_to(p_win).parts)
    c_anc = Path(c_str if os.name == "nt" else c_str.replace("\\", "/"))
    for _ in range(depth):
        c_anc = c_anc.parent
    p_fs = Path(p_str if os.name == "nt" else p_str.replace("\\", "/"))
    if os.fspath(c_anc) != os.fspath(p_fs):
        try:
            return os.path.samefile(c_anc, p_fs)
        except OSError:
            return True
    return True


def same_path_text(first, second, *, is_win32=None):
    win32 = is_win32_platform(is_win32)
    if not win32:
        return str(first) == str(second)
    a = normalize_win32_drive(strip_win32_extended_prefix(os.fspath(first), is_win32=True), is_win32=True)
    b = normalize_win32_drive(strip_win32_extended_prefix(os.fspath(second), is_win32=True), is_win32=True)
    if a == b:
        return True
    if PureWindowsPath(a) != PureWindowsPath(b):
        return False
    a_fs = a if os.name == "nt" else a.replace("\\", "/")
    b_fs = b if os.name == "nt" else b.replace("\\", "/")
    try:
        return os.path.samefile(a_fs, b_fs)
    except OSError:
        return True


FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)


def is_link_or_junction(path, *, is_win32=None, lstat=None):
    path = Path(path)
    if lstat is None:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
    if not is_win32_platform(is_win32):
        return False
    stat_fn = os.lstat if lstat is None else lstat
    try:
        st = stat_fn(path)
    except OSError:
        return False
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    if reparse_tag in (IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & FILE_ATTRIBUTE_REPARSE_POINT:
        return reparse_tag == 0
    return False


def is_ignored_part(part, ignored_names, *, is_win32=None):
    if is_win32_platform(is_win32):
        lowered = part.casefold()
        return (
            lowered in {name.casefold() for name in ignored_names}
            or lowered.startswith(".venv")
            or lowered.endswith(".egg-info")
        )
    return part in ignored_names or part.startswith(".venv") or part.endswith(".egg-info")


def sqlite_ro_uri(path, *, is_win32=None):
    win32 = is_win32_platform(is_win32)
    if not win32 and not isinstance(path, PureWindowsPath):
        return Path(path).as_uri() + "?mode=ro"
    cleaned = normalize_win32_drive(strip_win32_extended_prefix(os.fspath(path), is_win32=True), is_win32=True)
    is_win_shape = (
        os.name == "nt"
        or isinstance(path, PureWindowsPath)
        or (len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha())
        or cleaned.startswith("\\\\")
        or cleaned.startswith("//")
    )
    target = PureWindowsPath(cleaned) if is_win_shape else Path(cleaned)
    uri = target.as_uri()
    if uri.startswith("file://") and not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://") :]
    return uri + "?mode=ro"


def emit_line(text, stream=None):
    target = sys.stdout if stream is None else stream
    line = f"{text}\n"
    try:
        target.write(line)
    except UnicodeEncodeError:
        enc = getattr(target, "encoding", None) or "utf-8"
        safe = line.encode(enc, errors="backslashreplace").decode(enc, errors="replace")
        target.write(safe)
    flush = getattr(target, "flush", None)
    if callable(flush):
        flush()


# --- Process-tree teardown (#242) ---

CREATE_SUSPENDED = 0x0000_0004
CREATE_NEW_PROCESS_GROUP = 0x0000_0200
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x0000_2000
TH32CS_SNAPTHREAD = 0x0000_0004
THREAD_SUSPEND_RESUME = 0x0002
PIPE_DRAIN_TIMEOUT_SECONDS = 5.0


class _JobObjectBasicLimitInformation(ctypes.Structure):
    """Win32 JOBOBJECT_BASIC_LIMIT_INFORMATION ABI layout."""

    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    """Win32 IO_COUNTERS ABI layout."""

    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    """Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION ABI layout."""

    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _ThreadEntry32(ctypes.Structure):
    """Win32 THREADENTRY32 ABI layout."""

    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ThreadID", ctypes.c_uint32),
        ("th32OwnerProcessID", ctypes.c_uint32),
        ("tpBasePri", ctypes.c_int32),
        ("tpDeltaPri", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
    ]


def configure_win32_process_kernel32(kernel32):
    """Declare 64-bit-safe ctypes signatures for Win32 Job Object and thread APIs."""
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.TerminateJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    thread_entry_ptr = ctypes.POINTER(_ThreadEntry32)
    kernel32.Thread32First.argtypes = [ctypes.c_void_p, thread_entry_ptr]
    kernel32.Thread32First.restype = ctypes.c_int
    kernel32.Thread32Next.argtypes = [ctypes.c_void_p, thread_entry_ptr]
    kernel32.Thread32Next.restype = ctypes.c_int
    kernel32.OpenThread.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.OpenThread.restype = ctypes.c_void_p
    kernel32.ResumeThread.argtypes = [ctypes.c_void_p]
    kernel32.ResumeThread.restype = ctypes.c_uint32
    return kernel32


def _close_stdin(process):
    stdin = getattr(process, "stdin", None)
    if stdin is not None:
        try:
            stdin.close()
        except OSError:
            pass


def _close_all_streams(process):
    for name in ("stdin", "stdout", "stderr"):
        stream = getattr(process, name, None)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _drain_process(process, drain_timeout):
    """Drain subprocess pipes with a bounded timeout so leaked descriptors cannot hang EOF."""
    try:
        process.communicate(timeout=drain_timeout)
    except (subprocess.TimeoutExpired, UnicodeError):
        for name in ("stdout", "stderr"):
            stream = getattr(process, name, None)
            # On Windows, Popen._communicate spawns daemon _readerthread(s) that hold
            # BufferedReader's C mutex until EOF; calling stream.close() while the
            # reader thread is alive would block until EOF. Daemon threads close fh at EOF.
            thread = getattr(process, f"{name}_thread", None)
            if stream is not None and not (thread is not None and thread.is_alive()):
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
    finally:
        _close_stdin(process)


class _PosixProcessTree:
    """POSIX process-group isolation via start_new_session and os.killpg."""

    def __init__(self, *, popen=None):
        self._popen = subprocess.Popen if popen is None else popen

    def spawn(self, argv, **popen_kwargs):
        kwargs = {**popen_kwargs, "start_new_session": True}
        return self._popen(argv, **kwargs)

    def terminate(self, process, *, graceful_timeout=None, drain_timeout=PIPE_DRAIN_TIMEOUT_SECONDS):
        if graceful_timeout is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=graceful_timeout)
                _close_stdin(process)
                return
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _drain_process(process, drain_timeout)

    def close(self):
        return None


class _Win32ProcessTree:
    """Win32 Job Object process-tree isolation with suspended creation-time assignment."""

    def __init__(
        self,
        *,
        kernel32=None,
        get_last_error=None,
        set_last_error=None,
        popen=None,
    ):
        if kernel32 is None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32 = configure_win32_process_kernel32(kernel32)
        self._get_last_error = ctypes.get_last_error if get_last_error is None else get_last_error
        self._set_last_error = ctypes.set_last_error if set_last_error is None else set_last_error
        self._popen = subprocess.Popen if popen is None else popen
        self._job = None

    def _create_job(self):
        self._set_last_error(0)
        raw_job = self._kernel32.CreateJobObjectW(None, None)
        if raw_job in INVALID_HANDLES:
            raise _win_error(self._get_last_error(), "CreateJobObjectW")
        job = ctypes.c_void_p(raw_job)
        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        self._set_last_error(0)
        ok = self._kernel32.SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            code = self._get_last_error()
            self._kernel32.CloseHandle(job)
            raise _win_error(code, "SetInformationJobObject")
        return job

    def _resume_process(self, pid, *, process=None):
        self._set_last_error(0)
        raw_snap = self._kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
        if raw_snap in INVALID_HANDLES:
            raise _win_error(self._get_last_error(), "CreateToolhelp32Snapshot")
        snap = ctypes.c_void_p(raw_snap)
        resumed = 0
        try:
            entry = _ThreadEntry32()
            entry.dwSize = ctypes.sizeof(_ThreadEntry32)
            self._set_last_error(0)
            has_entry = self._kernel32.Thread32First(snap, ctypes.byref(entry))
            if not has_entry:
                code = self._get_last_error()
                if code:
                    raise _win_error(code, "Thread32First")
            while has_entry:
                if entry.th32OwnerProcessID == pid:
                    self._set_last_error(0)
                    raw_thread = self._kernel32.OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID)
                    if raw_thread in INVALID_HANDLES:
                        raise _win_error(self._get_last_error(), "OpenThread")
                    thread = ctypes.c_void_p(raw_thread)
                    try:
                        self._set_last_error(0)
                        prev = self._kernel32.ResumeThread(thread)
                        if prev == 0xFFFF_FFFF:
                            raise _win_error(self._get_last_error(), "ResumeThread")
                        resumed += 1
                    finally:
                        self._kernel32.CloseHandle(thread)
                entry = _ThreadEntry32()
                entry.dwSize = ctypes.sizeof(_ThreadEntry32)
                self._set_last_error(0)
                has_entry = self._kernel32.Thread32Next(snap, ctypes.byref(entry))
            if resumed == 0 and (process is None or process.poll() is None):
                raise OSError(errno.ESRCH, f"no threads resumed for suspended process {pid}")
        finally:
            self._kernel32.CloseHandle(snap)

    def spawn(self, argv, **popen_kwargs):
        self._job = self._create_job()
        flags = popen_kwargs.get("creationflags", 0) | CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP
        kwargs = {**popen_kwargs, "creationflags": flags}
        try:
            process = self._popen(argv, **kwargs)
        except BaseException:
            self.close()
            raise
        try:
            self._set_last_error(0)
            ok = self._kernel32.AssignProcessToJobObject(
                self._job,
                ctypes.c_void_p(int(process._handle)),
            )
            if not ok:
                code = self._get_last_error()
                if code == ERROR_ACCESS_DENIED:
                    # Legacy pre-Win8 or restricted nested-job sandbox: release the
                    # empty job handle and fall back to direct child termination.
                    self.close()
                    self._resume_process(process.pid, process=process)
                    return process
                raise _win_error(code, "AssignProcessToJobObject")
            self._resume_process(process.pid, process=process)
            return process
        except BaseException:
            if self._job is not None:
                self._kernel32.TerminateJobObject(self._job, 1)
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
            _close_all_streams(process)
            self.close()
            raise

    def terminate(self, process, *, graceful_timeout=None, drain_timeout=PIPE_DRAIN_TIMEOUT_SECONDS):
        if self._job is not None:
            ok = self._kernel32.TerminateJobObject(self._job, 1)
            if not ok:
                try:
                    process.kill()
                except OSError:
                    pass
        else:
            try:
                process.kill()
            except OSError:
                pass
        _drain_process(process, drain_timeout)

    def close(self):
        if self._job is not None:
            self._kernel32.CloseHandle(self._job)
            self._job = None


def make_process_tree_runner(platform=None, **kwargs):
    target = sys.platform if platform is None else platform
    if target == "win32":
        return _Win32ProcessTree(**kwargs)
    return _PosixProcessTree(**kwargs)


def run_process_tree(
    argv,
    *,
    input=None,
    timeout=None,
    graceful_timeout=None,
    drain_timeout=PIPE_DRAIN_TIMEOUT_SECONDS,
    platform=None,
    kernel32=None,
    get_last_error=None,
    set_last_error=None,
    popen=None,
    **popen_kwargs,
):
    """Run a subprocess in an isolated process group / Win32 Job Object and stop its tree on error."""
    kwargs = {}
    if popen is not None:
        kwargs["popen"] = popen
    if (sys.platform if platform is None else platform) == "win32":
        if kernel32 is not None:
            kwargs["kernel32"] = kernel32
        if get_last_error is not None:
            kwargs["get_last_error"] = get_last_error
        if set_last_error is not None:
            kwargs["set_last_error"] = set_last_error
    runner = make_process_tree_runner(platform=platform, **kwargs)
    try:
        process = runner.spawn(argv, **popen_kwargs)
        try:
            stdout, stderr = process.communicate(input=input, timeout=timeout)
        except BaseException:
            runner.terminate(process, graceful_timeout=graceful_timeout, drain_timeout=drain_timeout)
            raise
        return process, stdout, stderr
    finally:
        runner.close()
