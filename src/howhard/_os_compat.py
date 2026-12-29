"""Stdlib OS-compatibility seam for file locking (#241)."""

import ctypes
import errno
from pathlib import Path
import sys
import threading
import time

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
UNLINK_RETRY_DELAYS = (0.001, 0.002, 0.005, 0.010, 0.020)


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


def is_sharing_violation(exc):
    return isinstance(exc, PermissionError) and getattr(exc, "winerror", None) == ERROR_SHARING_VIOLATION


def unlink_if_unlocked(path, *, is_win32=None, sleep=None, retry_delays=UNLINK_RETRY_DELAYS):
    """Unlink a queue ticket path, tolerating open-handle sharing violations on Windows.

    Only ERROR_SHARING_VIOLATION (32) is retried or deferred. ERROR_ACCESS_DENIED (5)
    is re-raised immediately because Win32 os.unlink collapses permanent ACL denial
    and transient delete-pending states into the same error code.
    """
    win32 = (sys.platform == "win32") if is_win32 is None else is_win32
    path = Path(path)
    if not win32:
        path.unlink(missing_ok=True)
        return True
    wait_fn = time.sleep if sleep is None else sleep
    for delay in (*retry_delays, None):
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError as exc:
            if not is_sharing_violation(exc):
                raise
            if delay is None:
                return False
            wait_fn(delay)
    return False
