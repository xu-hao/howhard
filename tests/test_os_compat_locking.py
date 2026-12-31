"""Cross-platform locking tests for the stdlib OS-compatibility seam (#241)."""

from contextlib import contextmanager, ExitStack, nullcontext
import ctypes
import errno
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from howhard import WriteCancelled, WriteDependencyError, WriteTimeout
from howhard import writes


def _lock_holder(lock_path, shared, connection):
    wait = writes.Wait(lock_path.parent, writes.WritePolicy(timeout=5), "lock holder")
    with writes.file_lock(lock_path, wait, shared=shared):
        connection.send("locked")
        connection.recv()
    connection.send("released")


def _admit_worker(root, label, options, connection):
    cancel = options.get("cancel")
    raise_interrupt = options.get("raise_interrupt", False)
    triggered = False

    def cancel_fn():
        nonlocal triggered
        if cancel is not None and cancel.is_set():
            if raise_interrupt and not triggered:
                triggered = True
                raise KeyboardInterrupt("simulated interrupt")
            return True
        return False

    policy = writes.WritePolicy(
        timeout=options.get("timeout", 5),
        cancel=cancel_fn if cancel is not None else None,
    )
    connection.send("ready")
    connection.recv()
    try:
        with writes.admit(root, policy, operation=label) as wait:
            if options.get("hold"):
                connection.send({"state": "admitted", "ticket": wait.ticket})
                connection.recv()
            else:
                events = options.get("events")
                if events is not None:
                    events.put(label)
                if options.get("hold_briefly"):
                    time.sleep(options["hold_briefly"])
        connection.send({"result": "ok", "ticket": wait.ticket})
    except BaseException as exc:
        connection.send({"error": type(exc).__name__, "message": str(exc)})


@contextmanager
def _spawn(target, *args):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=target, args=(*args, child))
    process.start()
    child.close()
    try:
        yield process, parent
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join(10)
        parent.close()


def _recv(connection, timeout=10):
    assert connection.poll(timeout), "owned child did not respond in time"
    return connection.recv()


def _wait_for_entries(root, count, timeout=10):
    deadline = time.monotonic() + timeout
    entries = []
    while time.monotonic() < deadline:
        entries = writes.status(root)["entries"]
        if len(entries) == count:
            return entries
        time.sleep(0.01)
    pytest.fail(f"expected {count} queue entries; got {entries}")


def test_import_without_fcntl_under_simulated_win32():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    # 1. Whole package import graph never imports fcntl on any platform.
    code_pkg = (
        "import sys; "
        "sys.modules['fcntl'] = None; "
        "import howhard._os_compat, howhard.writes, howhard; "
        "assert sys.modules['fcntl'] is None"
    )
    # 2. Whole package selects the Win32 backend cleanly when sys.platform == 'win32'
    #    (preload stdlib modules that import _winapi on real Windows).
    code_win32 = (
        "import ctypes, importlib.resources, pathlib, shutil, subprocess, sys, tempfile; "
        "sys.platform = 'win32'; "
        "sys.modules['fcntl'] = None; "
        "from types import SimpleNamespace; "
        "import howhard._os_compat as compat, howhard.writes, howhard; "
        "fake = SimpleNamespace(LockFileEx=lambda *a: 1, UnlockFileEx=lambda *a: 1); "
        "locker = compat.make_locker(kernel32=fake, get_osfhandle=lambda fd: 42, "
        "get_last_error=lambda: 0, set_last_error=lambda c: None); "
        "assert isinstance(locker, compat._Win32Locker); "
        "assert sys.modules['fcntl'] is None"
    )
    for code in (code_pkg, code_win32):
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_win32_overlapped_layout_and_kernel32_signatures():
    from howhard import _os_compat

    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    overlapped = _os_compat._Overlapped
    assert ctypes.sizeof(overlapped) == 3 * ptr_size + 8
    assert overlapped.Internal.offset == 0
    assert overlapped.InternalHigh.offset == ptr_size
    assert overlapped.Offset.offset == 2 * ptr_size
    assert overlapped.OffsetHigh.offset == 2 * ptr_size + 4
    assert overlapped.hEvent.offset == 2 * ptr_size + 8
    assert _os_compat.WIN32_LOCK_OFFSET == 0x7FFF_FFFF
    assert _os_compat.WIN32_LOCK_LENGTH == 1

    calls = []

    def lock_fn(handle, flags, reserved, low, high, ov_ptr):
        ov = ov_ptr._obj
        calls.append(("lock", handle, flags, reserved, low, high, ov.Offset, ov.OffsetHigh, ov.hEvent))
        return 1

    def unlock_fn(handle, reserved, low, high, ov_ptr):
        ov = ov_ptr._obj
        calls.append(("unlock", handle, reserved, low, high, ov.Offset, ov.OffsetHigh, ov.hEvent))
        return 1

    fake = SimpleNamespace(LockFileEx=lock_fn, UnlockFileEx=unlock_fn)
    high_handle = 0x0000_0123_4567_89AB if ptr_size == 8 else 0x89AB_CDEF
    locker = _os_compat._Win32Locker(
        kernel32=fake,
        get_osfhandle=lambda fd: high_handle,
        get_last_error=lambda: 0,
        set_last_error=lambda code: None,
    )
    expected_argtypes_lock = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(overlapped),
    ]
    expected_argtypes_unlock = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(overlapped),
    ]
    assert fake.LockFileEx.argtypes == expected_argtypes_lock
    assert fake.LockFileEx.restype is ctypes.c_int
    assert fake.UnlockFileEx.argtypes == expected_argtypes_unlock
    assert fake.UnlockFileEx.restype is ctypes.c_int

    fake_handle = SimpleNamespace(fileno=lambda: 7)
    locker.lock(fake_handle, exclusive=True, blocking=False)
    locker.unlock(fake_handle)
    assert calls[0][0] == "lock"
    assert calls[0][1].value == high_handle
    assert calls[0][2] == (_os_compat.LOCKFILE_EXCLUSIVE_LOCK | _os_compat.LOCKFILE_FAIL_IMMEDIATELY)
    assert calls[0][3:] == (0, 1, 0, 0x7FFF_FFFF, 0, None)
    assert calls[1][0] == "unlock"
    assert calls[1][1].value == high_handle
    assert calls[1][2:] == (0, 1, 0, 0x7FFF_FFFF, 0, None)


@pytest.mark.parametrize(
    "exclusive,blocking,expected_flags",
    [
        (False, False, 0x1),
        (True, False, 0x3),
        (False, True, 0x0),
        (True, True, 0x2),
    ],
)
def test_win32_locker_flag_combinations(exclusive, blocking, expected_flags):
    from howhard import _os_compat

    seen = []

    def lock_fn(handle, flags, reserved, low, high, ov_ptr):
        seen.append(("lock", flags, reserved))
        return 1

    fake = SimpleNamespace(LockFileEx=lock_fn, UnlockFileEx=lambda *a: 1)
    locker = _os_compat._Win32Locker(
        kernel32=fake,
        get_osfhandle=lambda fd: 42,
        get_last_error=lambda: seen.append(("get",)) or 0,
        set_last_error=lambda code: seen.append(("set", code)),
    )
    locker.lock(SimpleNamespace(fileno=lambda: 3), exclusive=exclusive, blocking=blocking)
    assert seen == [("set", 0), ("lock", expected_flags, 0)]


@pytest.mark.parametrize(
    "code,blocking,expect_blocking_error",
    [
        (33, False, True),   # ERROR_LOCK_VIOLATION (non-blocking) -> contention
        (33, True, False),   # ERROR_LOCK_VIOLATION (blocking) -> unexpected OS error
        (32, False, False),  # ERROR_SHARING_VIOLATION -> dependency error, not lock contention
        (5, False, False),   # ERROR_ACCESS_DENIED -> dependency error
        (6, False, False),   # ERROR_INVALID_HANDLE -> dependency error
    ],
)
def test_win32_locker_error_classification(code, blocking, expect_blocking_error):
    from howhard import _os_compat

    last = {"code": 999}
    fake = SimpleNamespace(
        LockFileEx=lambda *a: (last.__setitem__("code", code) or 0),
        UnlockFileEx=lambda *a: (last.__setitem__("code", code) or 0),
    )
    locker = _os_compat._Win32Locker(
        kernel32=fake,
        get_osfhandle=lambda fd: 42,
        get_last_error=lambda: last["code"],
        set_last_error=lambda value: last.__setitem__("code", value),
    )
    handle = SimpleNamespace(fileno=lambda: 3)
    if expect_blocking_error:
        with pytest.raises(BlockingIOError):
            locker.lock(handle, exclusive=True, blocking=blocking)
    else:
        with pytest.raises(OSError) as excinfo:
            locker.lock(handle, exclusive=True, blocking=blocking)
        assert not isinstance(excinfo.value, BlockingIOError)
        assert excinfo.value.winerror == code

    with pytest.raises(OSError) as unlock_exc:
        locker.unlock(handle)
    assert unlock_exc.value.winerror == code


@pytest.mark.parametrize("bad_handle", [None, 0, -1, 0xFFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF])
def test_win32_locker_rejects_invalid_handles(bad_handle):
    from howhard import _os_compat

    called = False

    def fail(*args):
        nonlocal called
        called = True
        return 1

    fake = SimpleNamespace(LockFileEx=fail, UnlockFileEx=fail)
    locker = _os_compat._Win32Locker(
        kernel32=fake,
        get_osfhandle=lambda fd: bad_handle,
        get_last_error=lambda: 0,
        set_last_error=lambda code: None,
    )
    with pytest.raises(OSError) as excinfo:
        locker.lock(SimpleNamespace(fileno=lambda: 3))
    assert excinfo.value.errno == errno.EBADF
    assert not called


def test_win32_locker_rejects_invalid_ranges():
    from howhard import _os_compat

    fake = SimpleNamespace(LockFileEx=lambda *a: 1, UnlockFileEx=lambda *a: 1)
    with pytest.raises(ValueError):
        _os_compat._Win32Locker(
            kernel32=fake,
            get_osfhandle=lambda fd: 42,
            get_last_error=lambda: 0,
            set_last_error=lambda code: None,
            length=0,
        )
    with pytest.raises(ValueError):
        _os_compat._Win32Locker(
            kernel32=fake,
            get_osfhandle=lambda fd: 42,
            get_last_error=lambda: 0,
            set_last_error=lambda code: None,
            offset=0xFFFF_FFFF_FFFF_FFFF,
            length=2,
        )


def test_win32_injected_writes_mandatory_locks_and_open_handle_cleanup(tmp_path, monkeypatch, capsys):
    """Exercise writes.py against an emulated Win32 mandatory byte-range lock table on Linux."""
    from howhard import _os_compat

    guard = threading.Lock()
    fd_paths = {}
    fd_handles = {}
    next_handle = 100
    # path -> list of (owner_handle, start, end, exclusive)
    locks = {}
    open_handles = {}  # path -> set(owner_handle)
    injected_lock_error = {"code": None}
    injected_unlock_error = {"code": None}
    last_error = threading.local()
    unlink_attempts = []
    real_open = Path.open
    real_read_bytes = Path.read_bytes
    real_unlink = Path.unlink

    class TrackedFile:
        def __init__(self, inner, path, handle_id):
            self._inner = inner
            self._path = Path(path).resolve()
            self._handle_id = handle_id
            self._closed = False

        def fileno(self):
            return self._handle_id

        def write(self, data):
            return self._inner.write(data)

        def flush(self):
            return self._inner.flush()

        def close(self):
            if self._closed:
                return
            self._closed = True
            with guard:
                open_handles.get(self._path, set()).discard(self._handle_id)
                fd_paths.pop(self._handle_id, None)
                fd_handles.pop(self._handle_id, None)
                # Windows releases kernel locks automatically on handle close.
                if self._path in locks:
                    locks[self._path] = [entry for entry in locks[self._path] if entry[0] != self._handle_id]
            self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def tracked_open(self, mode="r", *args, **kwargs):
        nonlocal next_handle
        inner = real_open(self, mode, *args, **kwargs)
        resolved = self.resolve()
        with guard:
            next_handle += 1
            hid = next_handle
            fd_paths[hid] = resolved
            fd_handles[hid] = hid
            open_handles.setdefault(resolved, set()).add(hid)
        return TrackedFile(inner, resolved, hid)

    def mandatory_read_bytes(self):
        resolved = self.resolve()
        data = real_read_bytes(self)
        with guard:
            for _, start, end, _ in locks.get(resolved, []):
                if start < len(data) and 0 < end:
                    err = PermissionError(errno.EACCES, "mandatory byte-range lock violation")
                    err.winerror = _os_compat.ERROR_LOCK_VIOLATION
                    raise err
        return data

    sharing_once = set()

    def windows_unlink(self, missing_ok=False):
        resolved = self.resolve()
        with guard:
            active = bool(open_handles.get(resolved))
        unlink_attempts.append((resolved.name, active))
        if active:
            err = PermissionError(errno.EACCES, "file is open in another handle")
            err.winerror = _os_compat.ERROR_SHARING_VIOLATION
            raise err
        if resolved.name in sharing_once:
            sharing_once.remove(resolved.name)
            err = PermissionError(errno.EACCES, "transient sharing violation")
            err.winerror = _os_compat.ERROR_SHARING_VIOLATION
            raise err
        return real_unlink(self, missing_ok=missing_ok)

    def lock_fn(handle, flags, reserved, low, high, ov_ptr):
        assert reserved == 0
        hid = handle.value
        ov = ov_ptr._obj
        assert ov.hEvent is None
        start = (ov.OffsetHigh << 32) | ov.Offset
        length = (high << 32) | low
        end = start + length
        exclusive = bool(flags & _os_compat.LOCKFILE_EXCLUSIVE_LOCK)
        fail_immediately = bool(flags & _os_compat.LOCKFILE_FAIL_IMMEDIATELY)
        assert fail_immediately
        if injected_lock_error["code"] is not None:
            last_error.code = injected_lock_error["code"]
            return 0
        with guard:
            path = fd_paths[hid]
            entries = locks.setdefault(path, [])
            for owner, s, e, ex in entries:
                if owner != hid and max(start, s) < min(end, e) and (exclusive or ex):
                    last_error.code = _os_compat.ERROR_LOCK_VIOLATION
                    return 0
            entries.append((hid, start, end, exclusive))
        return 1

    def unlock_fn(handle, reserved, low, high, ov_ptr):
        assert reserved == 0
        hid = handle.value
        ov = ov_ptr._obj
        start = (ov.OffsetHigh << 32) | ov.Offset
        length = (high << 32) | low
        end = start + length
        if injected_unlock_error["code"] is not None:
            last_error.code = injected_unlock_error["code"]
            return 0
        with guard:
            path = fd_paths[hid]
            entries = locks.get(path, [])
            kept = [item for item in entries if not (item[0] == hid and item[1] == start and item[2] == end)]
            if len(kept) == len(entries):
                last_error.code = _os_compat.ERROR_NOT_LOCKED
                return 0
            locks[path] = kept
        return 1

    fake_kernel32 = SimpleNamespace(LockFileEx=lock_fn, UnlockFileEx=unlock_fn)
    locker = _os_compat._Win32Locker(
        kernel32=fake_kernel32,
        get_osfhandle=lambda fd: fd_handles.get(fd, -1),
        get_last_error=lambda: getattr(last_error, "code", 0),
        set_last_error=lambda value: setattr(last_error, "code", value),
    )

    monkeypatch.setattr(_os_compat, "_default_locker", locker)
    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(Path, "read_bytes", mandatory_read_bytes)
    monkeypatch.setattr(Path, "unlink", windows_unlink)

    store = tmp_path / "store"
    # 1. Shared locks coexist; exclusive is blocked; mandatory lock keeps metadata readable.
    lock_file = store / "shared.lock"
    wait = writes.Wait(store, writes.WritePolicy(timeout=0.1), "shared-test")
    with writes.file_lock(lock_file, wait, shared=True):
        with writes.file_lock(lock_file, wait, shared=True):
            with pytest.raises(WriteTimeout):
                with writes.file_lock(lock_file, writes.Wait(store, writes.WritePolicy(timeout=0.05), "ex")):
                    pass

    # 2. Live ticket metadata is readable under mandatory lock; close runs before unlink; reentrancy works.
    with writes.admit(store, operation="holder") as outer:
        with writes.admit(store, operation="nested") as inner:
            assert inner is outer
        entries = writes.status(store)["entries"]
        assert len(entries) == 1
        assert entries[0]["operation"] == "holder"
        assert entries[0]["ticket"] == outer.ticket
        ticket_name = f"{outer.ticket}.json"
        # Simulate one transient sharing violation on unlink; retry must clean it up.
        sharing_once.add(ticket_name)
    assert (ticket_name, False) in unlink_attempts
    assert not any(name == ticket_name and active for name, active in unlink_attempts)
    assert list((store / "write-queue").glob("*.json")) == []

    # 3. Persistent open external handle leaves unlocked ticket safely; next writer proceeds and later reaps.
    pinned_path = None
    extra_open = None
    try:
        with writes.admit(store, operation="pinned") as turn:
            pinned_path = store / "write-queue" / f"{turn.ticket}.json"
            extra_open = pinned_path.open("rb")
        # Ticket lock was released even though extra_open prevented unlink.
        assert pinned_path.exists()
        assert writes.status(store)["entries"] == []
        with writes.admit(store, operation="after-pinned"):
            assert pinned_path.exists()
        extra_open.close()
        extra_open = None
        with writes.admit(store, operation="reaper"):
            assert not pinned_path.exists()
    finally:
        if extra_open is not None:
            extra_open.close()

    # 4. Dependency errors fail immediately (no retry loop), unlike ERROR_LOCK_VIOLATION.
    injected_lock_error["code"] = _os_compat.ERROR_ACCESS_DENIED
    with pytest.raises(WriteDependencyError, match=r"(WinError 5|Win32 error 5)"):
        with writes.admit(store, writes.WritePolicy(timeout=5), operation="denied"):
            pass
    injected_lock_error["code"] = None
    assert writes.status(store)["entries"] == []

    # 5. A registration failure aborts admission. A teardown failure preserves the body outcome.
    injected_unlock_error["code"] = _os_compat.ERROR_INVALID_HANDLE
    with writes.admit(store, operation="bad-guard-unlock"):
        pass
    injected_unlock_error["code"] = None
    capsys.readouterr()
    with writes.admit(store, operation="bad-ticket-unlock"):
        injected_unlock_error["code"] = _os_compat.ERROR_INVALID_HANDLE
    notice, = capsys.readouterr().err.splitlines()
    assert "may wait" in notice
    injected_unlock_error["code"] = None
    with pytest.raises(RuntimeError, match="body boom"):
        with writes.admit(store, operation="masked-check"):
            injected_unlock_error["code"] = _os_compat.ERROR_INVALID_HANDLE
            raise RuntimeError("body boom")
    injected_unlock_error["code"] = None
    assert list((store / "write-queue").glob("*.json")) == []

    # 6. Non-sharing PermissionError during unlink is NOT swallowed.
    def write_protect_unlink(self, missing_ok=False):
        err = PermissionError(errno.EACCES, "write protected")
        err.winerror = 19
        raise err

    monkeypatch.setattr(Path, "unlink", write_protect_unlink)
    with pytest.raises(PermissionError):
        _os_compat.unlink_if_unlocked(store / "dummy.json", is_win32=True, sleep=lambda _: None)


@pytest.mark.parametrize("transient_code", [5, 32])
def test_unlink_if_unlocked_tolerates_sharing_violation_on_win32(tmp_path, monkeypatch, transient_code):
    from howhard import _os_compat

    sleeps = []
    calls = []
    ticket = tmp_path / "ticket.json"
    ticket.write_text("{}", encoding="utf-8")

    def flaky_unlink(self, missing_ok=False):
        calls.append(len(calls))
        if len(calls) < 3:
            err = PermissionError(errno.EACCES, "busy")
            err.winerror = transient_code
            raise err
        self.rename(tmp_path / "removed.json")

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    assert _os_compat.unlink_if_unlocked(ticket, is_win32=True, sleep=sleeps.append) is True
    assert len(calls) == 3
    assert len(sleeps) == 2

    def always_busy(self, missing_ok=False):
        err = PermissionError(errno.EACCES, "busy")
        err.winerror = _os_compat.ERROR_SHARING_VIOLATION
        raise err

    monkeypatch.setattr(Path, "unlink", always_busy)
    # On POSIX, sharing PermissionError must NOT be swallowed.
    with pytest.raises(PermissionError):
        _os_compat.unlink_if_unlocked(ticket, is_win32=False, sleep=sleeps.append)
    # On Windows, after bounded retries it returns False without raising.
    win_sleeps = []
    assert _os_compat.unlink_if_unlocked(ticket, is_win32=True, sleep=win_sleeps.append) is False
    assert win_sleeps == [0.001, 0.002, 0.005, 0.010, 0.020]

    # The same denial on an unlocked ticket defers cleanup to a later writer.
    acl_calls = []
    acl_sleeps = []

    def acl_denied(self, missing_ok=False):
        acl_calls.append(1)
        err = PermissionError(errno.EACCES, "access denied")
        err.winerror = _os_compat.ERROR_ACCESS_DENIED
        raise err

    monkeypatch.setattr(Path, "unlink", acl_denied)
    assert not _os_compat.unlink_if_unlocked(ticket, is_win32=True, sleep=acl_sleeps.append)
    assert len(acl_calls) == len(win_sleeps) + 1
    assert acl_sleeps == win_sleeps


def test_reentrancy_extended_path_and_case_sensitive_directories(tmp_path, monkeypatch):
    # 1. Extended-path prefix (\\?\C:\Store vs C:\Store) must reenter the same turn.
    store = tmp_path / "Store"
    store.mkdir()
    if sys.platform == "win32":
        raw = str(store.resolve())
        extended = raw if raw.startswith("\\\\?\\") else f"\\\\?\\{raw}"
        with writes.admit(store, writes.WritePolicy(timeout=0.3), operation="outer") as outer:
            assert writes.current(extended) is outer
            with writes.admit(extended, writes.WritePolicy(timeout=0.3), operation="inner") as inner:
                assert inner is outer
    else:
        plain = r"C:\Store"
        extended = r"\\?\C:\Store"
        unc_plain = r"\\server\share\Store"
        unc_ext = r"\\?\UNC\server\share\Store"
        unc_mixed = r"\\?\Unc\server\share\Store"
        real_stat = os.stat
        fake_map = {
            plain: SimpleNamespace(st_dev=0, st_ino=0),
            extended: SimpleNamespace(st_dev=0, st_ino=0),
            unc_plain: SimpleNamespace(st_dev=0, st_ino=0),
            unc_ext: SimpleNamespace(st_dev=0, st_ino=0),
            unc_mixed: SimpleNamespace(st_dev=0, st_ino=0),
        }
        with monkeypatch.context() as m:
            # Simulate CPython Windows realpath preserving \\?\ prefix and zero st_ino fallback.
            m.setattr(sys, "platform", "win32")
            m.setattr(os.path, "realpath", lambda p, **kw: str(p))
            m.setattr(os, "stat", lambda p, *a, **kw: fake_map[str(p)] if str(p) in fake_map else real_stat(p, *a, **kw))
            assert writes._store_key(plain) == writes._store_key(extended)
            assert writes._store_key(unc_plain) == writes._store_key(unc_ext)
            assert writes._store_key(unc_plain) == writes._store_key(unc_mixed)
            # Non-zero (st_dev, st_ino) also identifies the same directory across prefixes.
            fake_map[plain] = SimpleNamespace(st_dev=99, st_ino=12345)
            fake_map[extended] = SimpleNamespace(st_dev=99, st_ino=12345)
            assert writes._store_key(plain) == writes._store_key(extended)

    # 2. Case-sensitive distinct directories (DirA vs dira) must NOT collapse into one key.
    dir_a = tmp_path / "DirA"
    dir_b = tmp_path / "dira"
    dir_a.mkdir()
    if not dir_b.exists():
        dir_b.mkdir()
    if not os.path.samefile(dir_a, dir_b):
        with writes.admit(dir_a, operation="a") as turn_a:
            assert writes.current(dir_b) is None
            with writes.admit(dir_b, operation="b") as turn_b:
                assert turn_b is not turn_a
                assert turn_b.ticket != turn_a.ticket
    with monkeypatch.context() as m:
        # Simulate Windows case-sensitive dirs where normcase folds both strings but file IDs differ.
        m.setattr(sys, "platform", "win32")
        m.setattr(os.path, "normcase", lambda s: s.lower())
        m.setattr(os.path, "realpath", lambda p: str(p))
        real_stat = os.stat
        case_map = {
            str(dir_a): SimpleNamespace(st_dev=7, st_ino=1001),
            str(dir_b): SimpleNamespace(st_dev=7, st_ino=1002),
        }
        m.setattr(os, "stat", lambda p, *a, **kw: case_map[str(p)] if str(p) in case_map else real_stat(p, *a, **kw))
        assert writes._store_key(dir_a) != writes._store_key(dir_b)
        # Zero st_ino fallback must also keep distinct case strings separate.
        case_map[str(dir_a)] = SimpleNamespace(st_dev=0, st_ino=0)
        case_map[str(dir_b)] = SimpleNamespace(st_dev=0, st_ino=0)
        assert writes._store_key(dir_a) != writes._store_key(dir_b)


def test_pinned_ticket_reaping_respects_timeout_and_cancellation(tmp_path, monkeypatch):
    from howhard import _os_compat

    store = tmp_path / "store"
    queue_dir = store / "write-queue"
    queue_dir.mkdir(parents=True)
    for i in range(1, 4):
        (queue_dir / f"{i:020d}-{'a' * 24}.json").write_text("{}", encoding="utf-8")

    # Emulate Windows locker with permanently pinned dead tickets.
    class FakeWinLocker:
        def lock(self, handle, *, exclusive=True, blocking=False):
            return None

        def unlock(self, handle):
            return None

        def close_before_unlink(self):
            return True

    pinned_names = {f"{i:020d}-{'a' * 24}.json" for i in range(1, 4)}
    sleep_calls = []
    reap_attempts = []
    cancelled = {"flag": False}
    real_unlink = Path.unlink

    def always_sharing_violation(self, missing_ok=False):
        if self.parent == queue_dir and self.name in pinned_names:
            reap_attempts.append(self.name)
            cancelled["flag"] = True
            err = PermissionError(errno.EACCES, "pinned")
            err.winerror = _os_compat.ERROR_SHARING_VIOLATION
            raise err
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(_os_compat, "_default_locker", FakeWinLocker())
    monkeypatch.setattr(Path, "unlink", always_sharing_violation)
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # 1. Cancellation triggered during pinned-ticket reap raises immediately with zero sleep.
    with pytest.raises(WriteCancelled):
        with writes.admit(
            store,
            writes.WritePolicy(timeout=5.0, cancel=lambda: cancelled["flag"]),
            operation="cancelled",
        ):
            pytest.fail("must not admit after cancellation during pinned-ticket reap")
    assert reap_attempts == [f"{1:020d}-{'a' * 24}.json"]
    assert sleep_calls == []

    # 2. Deadline expiring during pinned-ticket reap (fake clock) raises WriteTimeout with zero sleep.
    clock = {"now": 100.0}
    reap_attempts.clear()
    cancelled["flag"] = False

    def expire_on_reap(self, missing_ok=False):
        if self.parent == queue_dir and self.name in pinned_names:
            reap_attempts.append(self.name)
            clock["now"] += 0.015
            err = PermissionError(errno.EACCES, "pinned")
            err.winerror = _os_compat.ERROR_SHARING_VIOLATION
            raise err
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", expire_on_reap)
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    with pytest.raises(WriteTimeout):
        with writes.admit(store, writes.WritePolicy(timeout=0.01), operation="expired"):
            pytest.fail("must not admit after deadline expiry during pinned-ticket reap")
    assert reap_attempts == [f"{1:020d}-{'a' * 24}.json"]
    assert sleep_calls == []


def test_store_key_handles_os_stat_permission_error(tmp_path, monkeypatch):
    denied = tmp_path / "restricted" / "store"
    real_stat = os.stat
    real_mkdir = os.mkdir

    def deny_stat(p, *a, **kw):
        if str(p) == str(denied):
            raise PermissionError(errno.EACCES, "stat denied")
        return real_stat(p, *a, **kw)

    def deny_mkdir(p, *a, **kw):
        if str(p) == str(denied) or str(p).startswith(str(denied) + os.sep):
            raise PermissionError(errno.EACCES, "mkdir denied")
        return real_mkdir(p, *a, **kw)

    monkeypatch.setattr(os, "stat", deny_stat)
    monkeypatch.setattr(os, "mkdir", deny_mkdir)
    assert writes.current(denied) is None
    with pytest.raises(WriteDependencyError):
        with writes.admit(denied, operation="denied-stat"):
            pytest.fail("must not admit when stat fails")


@pytest.mark.parametrize(
    "close_before_unlink,fault",
    [
        (True, "close"),
        (True, "unlink"),
        pytest.param(
            False,
            "close",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="POSIX unlink-before-close order cannot unlink an open Windows handle",
            ),
        ),
        (False, "unlink"),
    ],
)
def test_cleanup_errors_preserve_body_outcome(tmp_path, monkeypatch, capsys, close_before_unlink, fault):
    from howhard import _os_compat

    class FakeLocker:
        def lock(self, handle, *, exclusive=True, blocking=False):
            return None

        def unlock(self, handle):
            return None

        def close_before_unlink(self):
            return close_before_unlink

    real_open = Path.open
    real_unlink = Path.unlink
    arm = {"on": False}

    class FaultyClose:
        def __init__(self, inner, is_ticket):
            self._inner = inner
            self._is_ticket = is_ticket

        def close(self):
            try:
                self._inner.close()
            finally:
                if arm["on"] and fault == "close" and self._is_ticket:
                    raise OSError(errno.EIO, "close boom")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def patched_open(self, mode="r", *args, **kwargs):
        inner = real_open(self, mode, *args, **kwargs)
        return FaultyClose(inner, is_ticket=self.parent.name == "write-queue")

    def patched_unlink(self, missing_ok=False):
        if arm["on"] and fault == "unlink" and self.parent.name == "write-queue":
            err = PermissionError(errno.EACCES, "unlink boom")
            err.winerror = 19
            raise err
        return real_unlink(self, missing_ok=missing_ok)

    store = tmp_path / f"store-{close_before_unlink}-{fault}"
    monkeypatch.setattr(_os_compat, "_default_locker", FakeLocker())
    monkeypatch.setattr(Path, "open", patched_open)
    monkeypatch.setattr(Path, "unlink", patched_unlink)

    # Active exception must NOT be replaced by cleanup failure.
    arm["on"] = False
    with pytest.raises(RuntimeError, match="body boom"):
        with writes.admit(store, operation="preserve"):
            arm["on"] = True
            raise RuntimeError("body boom")

    capsys.readouterr()
    arm["on"] = False
    with nullcontext() if close_before_unlink else pytest.raises(WriteDependencyError, match=f"{fault} boom"):
        with writes.admit(store, operation="wrap-clean"):
            arm["on"] = True
    if close_before_unlink:
        notice, = capsys.readouterr().err.splitlines()
        assert f"{fault} boom" in notice
        assert "may wait" in notice


def test_multiprocess_shared_and_exclusive_file_locks(tmp_path):
    lock_path = tmp_path / "data.lock"
    with _spawn(_lock_holder, lock_path, True) as (p1, c1), _spawn(_lock_holder, lock_path, True) as (p2, c2):
        assert _recv(c1) == "locked"
        assert _recv(c2) == "locked"
        wait = writes.Wait(tmp_path, writes.WritePolicy(timeout=0.15), "ex-blocked")
        with pytest.raises(WriteTimeout):
            with writes.file_lock(lock_path, wait, shared=False):
                pass
        c1.send("release")
        c2.send("release")
        assert _recv(c1) == "released"
        assert _recv(c2) == "released"
        p1.join(10)
        p2.join(10)
        assert p1.exitcode == 0 and p2.exitcode == 0

    with _spawn(_lock_holder, lock_path, False) as (p3, c3):
        assert _recv(c3) == "locked"
        with pytest.raises(WriteTimeout):
            with writes.file_lock(lock_path, writes.Wait(tmp_path, writes.WritePolicy(timeout=0.15), "sh-blocked"), shared=True):
                pass
        c3.send("release")
        assert _recv(c3) == "released"
        p3.join(10)
        assert p3.exitcode == 0


def test_multiprocess_ticket_metadata_readable_and_open_handle_cleanup(tmp_path):
    store = tmp_path / "store"
    with _spawn(_admit_worker, store, "live-op", {"hold": True}) as (proc, conn):
        assert _recv(conn) == "ready"
        conn.send("go")
        msg = _recv(conn)
        assert msg["state"] == "admitted"
        entries = writes.status(store)["entries"]
        assert len(entries) == 1
        assert entries[0]["ticket"] == msg["ticket"]
        assert entries[0]["operation"] == "live-op"
        assert entries[0]["pid"] == proc.pid
        ticket_path = store / "write-queue" / f"{msg['ticket']}.json"
        # Byte-range sentinel lock must leave metadata readable and file size small.
        raw = ticket_path.read_bytes()
        assert json.loads(raw)["ticket"] == msg["ticket"]
        assert ticket_path.stat().st_size < 4096

        # Keep an open read handle while the holder finishes on Windows.
        with ticket_path.open("rb"):
            conn.send("release")
            result = _recv(conn)
            assert result == {"result": "ok", "ticket": msg["ticket"]}
            proc.join(10)
            assert proc.exitcode == 0
            assert writes.status(store)["entries"] == []

    # Queue remains immediately usable and reaps any leftover unlocked ticket file.
    with writes.admit(store, operation="next"):
        pass
    assert writes.status(store)["entries"] == []
    assert list((store / "write-queue").glob("*.json")) == []


def test_multiprocess_fifo_ordering(tmp_path):
    store = tmp_path / "store"
    events = mp.get_context("spawn").Queue()
    with ExitStack() as stack:
        peers = [
            stack.enter_context(_spawn(_admit_worker, store, f"w{i}", {"events": events, "hold_briefly": 0.02}))
            for i in range(3)
        ]
        for _, conn in peers:
            assert _recv(conn) == "ready"
        with writes.admit(store, operation="blocker"):
            for i, (proc, conn) in enumerate(peers):
                conn.send("go")
                entries = _wait_for_entries(store, i + 2)
                assert [e["position"] for e in entries] == list(range(1, i + 3))
                assert entries[-1]["pid"] == proc.pid
        for proc, conn in peers:
            assert _recv(conn)["result"] == "ok"
            proc.join(10)
            assert proc.exitcode == 0
    order = [events.get(timeout=5) for _ in range(3)]
    assert order == ["w0", "w1", "w2"]
    assert writes.status(store)["entries"] == []


@pytest.mark.parametrize("mode", ["timeout", "cancel", "interrupt", "crash"])
def test_multiprocess_waiter_cleanup_and_crash_release(tmp_path, mode):
    store = tmp_path / "store"
    cancel = mp.get_context("spawn").Event()
    options = {
        "timeout": 0.2 if mode == "timeout" else 5,
        "cancel": cancel,
        "raise_interrupt": mode == "interrupt",
    }
    with _spawn(_admit_worker, store, f"wait-{mode}", options) as (proc, conn):
        assert _recv(conn) == "ready"
        with writes.admit(store, operation="holder"):
            conn.send("go")
            _wait_for_entries(store, 2)
            if mode in ("cancel", "interrupt"):
                cancel.set()
            elif mode == "crash":
                proc.kill()
                proc.join(10)
            if mode != "crash":
                reply = _recv(conn)
                assert reply["error"] == {
                    "timeout": "WriteTimeout",
                    "cancel": "WriteCancelled",
                    "interrupt": "KeyboardInterrupt",
                }[mode]
    with writes.admit(store, operation="after"):
        assert writes.status(store)["entries"][0]["operation"] == "after"
    assert writes.status(store)["entries"] == []


def test_multiprocess_admitted_crash_releases_lock_immediately(tmp_path):
    store = tmp_path / "store"
    with _spawn(_admit_worker, store, "crash-holder", {"hold": True}) as (holder, hconn):
        assert _recv(hconn) == "ready"
        with _spawn(_admit_worker, store, "successor", {}) as (succ, sconn):
            assert _recv(sconn) == "ready"
            hconn.send("go")
            assert _recv(hconn)["state"] == "admitted"
            sconn.send("go")
            _wait_for_entries(store, 2)
            holder.kill()
            holder.join(10)
            assert _recv(sconn)["result"] == "ok"
            succ.join(10)
            assert succ.exitcode == 0
    assert writes.status(store)["entries"] == []
    assert list((store / "write-queue").glob("*.json")) == []


def test_reentrant_admit_and_external_guard_timeout(tmp_path):
    store = tmp_path / "store"
    with writes.admit(store, operation="outer") as outer:
        with writes.admit(store, operation="inner") as inner:
            assert inner is outer
        entries = writes.status(store)["entries"]
        assert len(entries) == 1 and entries[0]["operation"] == "outer"

    guard_lock = store / "write-queue.lock"
    with _spawn(_lock_holder, guard_lock, False) as (proc, conn):
        assert _recv(conn) == "locked"
        started = time.monotonic()
        with pytest.raises(WriteTimeout):
            with writes.admit(store, writes.WritePolicy(timeout=0.15), operation="blocked-guard"):
                pass
        assert time.monotonic() - started < 2
        conn.send("release")
        assert _recv(conn) == "released"
        proc.join(10)
        assert proc.exitcode == 0
    assert writes.status(store)["entries"] == []


def test_win32_cleanup_serializes_ticket_teardown_under_queue_lock(tmp_path, monkeypatch):
    from howhard import _os_compat

    store = tmp_path / "store"
    events = []
    guard_held = {"count": 0}
    real_open = Path.open
    real_unlink = Path.unlink

    class RecordingWinLocker:
        def __init__(self, *, block_cleanup_guard=False):
            self.block_cleanup_guard = block_cleanup_guard
            self.in_cleanup = False

        def lock(self, handle, *, exclusive=True, blocking=False):
            name = Path(handle.name).name
            if name == "write-queue.lock":
                if self.in_cleanup and self.block_cleanup_guard:
                    raise BlockingIOError(errno.EAGAIN, "guard held externally")
                guard_held["count"] += 1
                events.append(("lock", "queue-guard"))
            else:
                events.append(("lock", "ticket"))

        def unlock(self, handle):
            name = Path(handle.name).name
            if name == "write-queue.lock":
                guard_held["count"] -= 1
                events.append(("unlock", "queue-guard"))
            else:
                events.append(("unlock", "ticket", guard_held["count"]))

        def close_before_unlink(self):
            return True

    class TrackingHandle:
        def __init__(self, inner, is_ticket):
            self._inner = inner
            self._is_ticket = is_ticket

        def close(self):
            if self._is_ticket and not self._inner.closed:
                events.append(("close", "ticket", guard_held["count"]))
            return self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def patched_open(self, mode="r", *args, **kwargs):
        inner = real_open(self, mode, *args, **kwargs)
        return TrackingHandle(inner, is_ticket=self.parent.name == "write-queue")

    def patched_unlink(self, missing_ok=False):
        if self.parent.name == "write-queue":
            events.append(("unlink", "ticket", guard_held["count"]))
        return real_unlink(self, missing_ok=missing_ok)

    locker = RecordingWinLocker()
    monkeypatch.setattr(_os_compat, "_default_locker", locker)
    monkeypatch.setattr(Path, "open", patched_open)
    monkeypatch.setattr(Path, "unlink", patched_unlink)

    with writes.admit(store, operation="serialized-cleanup"):
        events.clear()
        locker.in_cleanup = True

    assert events == [
        ("lock", "queue-guard"),
        ("unlock", "ticket", 1),
        ("close", "ticket", 1),
        ("unlink", "ticket", 1),
        ("unlock", "queue-guard"),
    ]
    assert list((store / "write-queue").glob("*.json")) == []

    # If write-queue.lock stays externally contended during cleanup, bounded fallback
    # still unlocks, closes, and unlinks the ticket without hanging or leaking.
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    contended_locker = RecordingWinLocker(block_cleanup_guard=True)
    monkeypatch.setattr(_os_compat, "_default_locker", contended_locker)
    with writes.admit(store, operation="fallback-cleanup"):
        events.clear()
        contended_locker.in_cleanup = True
    assert ("unlock", "ticket", 0) in events
    assert ("close", "ticket", 0) in events
    assert ("unlink", "ticket", 0) in events
    assert sleeps, "expected bounded backoff attempts before falling back"
    assert list((store / "write-queue").glob("*.json")) == []


def test_win32_cleanup_teardown_survives_interrupt_during_contended_guard(tmp_path, monkeypatch):
    from howhard import _os_compat

    real_open = Path.open
    real_unlink = Path.unlink

    for active_exc in (False, True):
        store = tmp_path / f"store-interrupt-{active_exc}"
        events = []
        guard_handles = []

        class ContendedWinLocker:
            def __init__(self):
                self.in_cleanup = False

            def lock(self, handle, *, exclusive=True, blocking=False):
                if Path(handle.name).name == "write-queue.lock" and self.in_cleanup:
                    raise BlockingIOError(errno.EAGAIN, "guard contended")
                return None

            def unlock(self, handle):
                if Path(handle.name).parent.name == "write-queue":
                    events.append(("unlock", "ticket"))
                return None

            def close_before_unlink(self):
                return True

        class TrackingHandle:
            def __init__(self, inner, role):
                self._inner = inner
                self._role = role

            def close(self):
                if not self._inner.closed:
                    events.append(("close", self._role))
                return self._inner.close()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def patched_open(self, mode="r", *args, **kwargs):
            inner = real_open(self, mode, *args, **kwargs)
            role = "ticket" if self.parent.name == "write-queue" else "guard"
            wrapped = TrackingHandle(inner, role)
            if role == "guard":
                guard_handles.append(inner)
            return wrapped

        def patched_unlink(self, missing_ok=False):
            if self.parent.name == "write-queue":
                events.append(("unlink", "ticket"))
            return real_unlink(self, missing_ok=missing_ok)

        def interrupt_sleep(_seconds):
            raise KeyboardInterrupt("ctrl-c during contended guard wait")

        locker = ContendedWinLocker()
        with monkeypatch.context() as m:
            m.setattr(_os_compat, "_default_locker", locker)
            m.setattr(Path, "open", patched_open)
            m.setattr(Path, "unlink", patched_unlink)
            m.setattr(time, "sleep", interrupt_sleep)
            if active_exc:
                with pytest.raises(RuntimeError, match="primary body boom"):
                    with writes.admit(store, operation="interrupt-with-active-error"):
                        events.clear()
                        locker.in_cleanup = True
                        raise RuntimeError("primary body boom")
            else:
                with pytest.raises(KeyboardInterrupt, match="ctrl-c during contended guard wait"):
                    with writes.admit(store, operation="interrupt-clean-exit"):
                        events.clear()
                        locker.in_cleanup = True

        assert ("unlock", "ticket") in events
        assert ("close", "ticket") in events
        assert ("unlink", "ticket") in events
        assert events.index(("unlock", "ticket")) < events.index(("close", "ticket")) < events.index(("unlink", "ticket"))
        assert all(h.closed for h in guard_handles), "write-queue.lock handle leaked on interrupt"
        assert list((store / "write-queue").glob("*.json")) == []


def test_win32_probe_and_status_tolerate_transient_delete_pending_and_reject_acl(tmp_path, monkeypatch):
    from howhard import _os_compat

    class FakeWinLocker:
        def __init__(self, *, report_live=False):
            self.report_live = report_live

        def lock(self, handle, *, exclusive=True, blocking=False):
            if self.report_live and Path(handle.name).parent.name == "write-queue":
                raise BlockingIOError(errno.EAGAIN, "live ticket")
            return None

        def unlock(self, handle):
            return None

        def close_before_unlink(self):
            return True

    store = tmp_path / "store"
    queue_dir = store / "write-queue"
    queue_dir.mkdir(parents=True)
    real_open = Path.open
    real_read_bytes = Path.read_bytes

    # 1. Transient STATUS_DELETE_PENDING (PermissionError with winerror=None or 5) on an
    # older ticket during admit() clears to FileNotFoundError and lets admission succeed.
    for winerror in (None, _os_compat.ERROR_ACCESS_DENIED):
        vanishing = queue_dir / f"{1:020d}-{'a' * 24}.json"
        vanishing.write_text("{}", encoding="utf-8")
        attempts = {"count": 0}
        sleeps = []

        def transient_open(self, mode="r", *args, **kwargs):
            if self == vanishing and mode == "r+b":
                attempts["count"] += 1
                if attempts["count"] <= 2:
                    err = PermissionError(errno.EACCES, "Permission denied", str(self))
                    if winerror is not None:
                        err.winerror = winerror
                    raise err
                vanishing.unlink(missing_ok=True)
                raise FileNotFoundError(errno.ENOENT, "vanished", str(self))
            return real_open(self, mode, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(_os_compat, "_default_locker", FakeWinLocker())
            m.setattr(Path, "open", transient_open)
            m.setattr(time, "sleep", sleeps.append)
            with writes.admit(store, operation="after-delete-pending"):
                pass
        assert attempts["count"] == 3
        assert len(sleeps) == 2

    # 2. Transient STATUS_DELETE_PENDING during writes.status() read_bytes() skips vanished ticket.
    vanishing_status = queue_dir / f"{1:020d}-{'b' * 24}.json"
    vanishing_status.write_text("{}", encoding="utf-8")
    read_attempts = {"count": 0}
    status_sleeps = []

    def transient_read_bytes(self):
        if self == vanishing_status:
            read_attempts["count"] += 1
            if read_attempts["count"] == 1:
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            vanishing_status.unlink(missing_ok=True)
            raise FileNotFoundError(errno.ENOENT, "vanished", str(self))
        return real_read_bytes(self)

    with monkeypatch.context() as m:
        m.setattr(_os_compat, "_default_locker", FakeWinLocker(report_live=True))
        m.setattr(Path, "read_bytes", transient_read_bytes)
        m.setattr(time, "sleep", status_sleeps.append)
        assert writes.status(store)["entries"] == []
    assert read_attempts["count"] == 2
    assert len(status_sleeps) == 1

    # 3. Permanent ACL denial still raises WriteDependencyError in both admit() and status().
    acl_ticket = queue_dir / f"{1:020d}-{'c' * 24}.json"
    acl_ticket.write_text("{}", encoding="utf-8")

    def permanent_open_acl(self, mode="r", *args, **kwargs):
        if self == acl_ticket and mode == "r+b":
            err = PermissionError(errno.EACCES, "permanent acl", str(self))
            err.winerror = _os_compat.ERROR_ACCESS_DENIED
            raise err
        return real_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_os_compat, "_default_locker", FakeWinLocker())
        m.setattr(Path, "open", permanent_open_acl)
        m.setattr(time, "sleep", lambda _: None)
        with pytest.raises(WriteDependencyError, match="permanent acl"):
            with writes.admit(store, operation="acl-admit"):
                pass
        with pytest.raises(WriteDependencyError, match="permanent acl"):
            writes.status(store)

    # 4. Cancellation during transient PermissionError stops immediately without burning sleeps.
    cancelled = {"flag": False}
    cancel_sleeps = []

    def cancel_on_first_open(self, mode="r", *args, **kwargs):
        if self == acl_ticket and mode == "r+b":
            cancelled["flag"] = True
            raise PermissionError(errno.EACCES, "transient", str(self))
        return real_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(_os_compat, "_default_locker", FakeWinLocker())
        m.setattr(Path, "open", cancel_on_first_open)
        m.setattr(time, "sleep", cancel_sleeps.append)
        with pytest.raises(WriteCancelled):
            with writes.admit(
                store,
                writes.WritePolicy(timeout=5.0, cancel=lambda: cancelled["flag"]),
                operation="cancel-probe",
            ):
                pass
    assert cancel_sleeps == []
    acl_ticket.unlink(missing_ok=True)


def test_multiprocess_rapid_fifo_handoff_with_concurrent_status(tmp_path):
    store = tmp_path / "store"
    stop_poller = threading.Event()
    status_errors = []

    def poll_status():
        while not stop_poller.is_set():
            try:
                writes.status(store)
            except BaseException as exc:
                status_errors.append(exc)
                return
            time.sleep(0.002)

    poller = threading.Thread(target=poll_status, daemon=True)
    poller.start()
    try:
        for round_idx in range(3):
            events = mp.get_context("spawn").Queue()
            with ExitStack() as stack:
                peers = [
                    stack.enter_context(_spawn(_admit_worker, store, f"r{round_idx}-w{i}", {"events": events}))
                    for i in range(4)
                ]
                for _, conn in peers:
                    assert _recv(conn) == "ready"
                with writes.admit(store, operation=f"blocker-{round_idx}"):
                    for i, (proc, conn) in enumerate(peers):
                        conn.send("go")
                        entries = _wait_for_entries(store, i + 2)
                        assert entries[-1]["pid"] == proc.pid
                for proc, conn in peers:
                    assert _recv(conn)["result"] == "ok"
                    proc.join(10)
                    assert proc.exitcode == 0
            order = [events.get(timeout=5) for _ in range(4)]
            assert order == [f"r{round_idx}-w{i}" for i in range(4)]
    finally:
        stop_poller.set()
        poller.join(5)
    assert status_errors == []
    assert writes.status(store)["entries"] == []
    assert list((store / "write-queue").glob("*.json")) == []


@pytest.mark.parametrize("code", [5, 32])
def test_atomic_write_retries_transient_replace(tmp_path, monkeypatch, code):
    from howhard import files

    path = tmp_path / "state.json"
    path.write_bytes(b"old")
    real_replace = os.replace
    attempts = []

    def replace(source, target):
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError("temporarily pinned")
            error.winerror = code
            raise error
        return real_replace(source, target)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "replace", replace)
    files.atomic_write(path, b"committed")
    assert path.read_bytes() == b"committed"
    assert len(attempts) == 2


@pytest.mark.skipif(os.name != "nt", reason="native Windows delete sharing")
def test_open_windows_handles_during_publication_and_queue_cleanup(tmp_path):
    from threading import Timer
    from howhard.files import atomic_write

    path = tmp_path / "published"
    path.write_bytes(b"old")
    with path.open("rb") as reader:
        release = Timer(0.15, reader.close)
        release.start()
        try:
            atomic_write(path, b"new")
        finally:
            release.join()
    assert path.read_bytes() == b"new"
    with path.open("rb"), pytest.raises(PermissionError) as refused:
        atomic_write(path, b"refused")
    assert refused.value.winerror in (5, 32)
    assert path.read_bytes() == b"new"

    with ExitStack() as handles:
        with writes.admit(tmp_path, operation="commit with reader"):
            ticket, = (tmp_path / "write-queue").glob("*.json")
            handles.enter_context(ticket.open("rb"))
        assert ticket.exists()
    with writes.admit(tmp_path, operation="reap dead ticket"):
        assert not ticket.exists()


def test_failed_publication_preserves_error_when_temp_cleanup_is_refused(tmp_path, monkeypatch):
    from howhard.files import atomic_write

    path = tmp_path / "published"
    path.write_bytes(b"old")
    original = PermissionError("destination refused replacement")
    original.winerror = 5
    cleanup_calls = []

    def refuse_replace(source, target):
        raise original

    def refuse_cleanup(name):
        cleanup_calls.append(Path(name))
        error = PermissionError("temporary file pinned")
        error.winerror = 32
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(time, "sleep", lambda _: None)
        patch.setattr(os, "replace", refuse_replace)
        patch.setattr(os, "unlink", refuse_cleanup)
        with pytest.raises(PermissionError) as refused:
            atomic_write(path, b"new")
    assert refused.value is original
    assert len(cleanup_calls) == 1
    assert path.read_bytes() == b"old"
    cleanup_calls[0].unlink()


def test_status_preserves_first_ticket_refusal(tmp_path, monkeypatch):
    from howhard import _os_compat

    queue = tmp_path / "write-queue"
    queue.mkdir()
    (queue / "ticket.json").write_text("{}")
    errors = []

    def refuse_open(*args, **kwargs):
        error = PermissionError("reader refused")
        error.winerror = 32 if errors else 5
        errors.append(error)
        raise error

    monkeypatch.setattr(_os_compat, "_default_locker", SimpleNamespace(close_before_unlink=lambda: True))
    monkeypatch.setattr(Path, "open", refuse_open)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(WriteDependencyError) as refused:
        writes.status(tmp_path)
    assert len(errors) > 1
    assert refused.value.__cause__ is errors[0]


def test_interrupt_during_ticket_unlock_reaches_caller_after_removal(tmp_path, monkeypatch):
    from howhard import _os_compat

    def unlock(handle):
        if Path(handle.name).parent.name == "write-queue":
            raise KeyboardInterrupt("ticket unlock")

    locker = SimpleNamespace(lock=lambda *args, **kwargs: None, unlock=unlock, close_before_unlink=lambda: True)
    monkeypatch.setattr(_os_compat, "_default_locker", locker)
    with pytest.raises(KeyboardInterrupt, match="ticket unlock"):
        with writes.admit(tmp_path) as turn:
            ticket = tmp_path / "write-queue" / f"{turn.ticket}.json"
            assert ticket.is_file()
    assert not ticket.exists()


def test_observe_survives_windows_journal_unlock_after_append(project, monkeypatch):
    from howhard import Engine, _os_compat

    config = project()
    writer = Engine(config)
    peer = Engine(config)
    journal = config.journal_path
    locker = _os_compat.make_locker()
    unlock = locker.unlock
    refused = []

    def fail_once_after_append(handle):
        if not refused and Path(handle.name) == journal.with_suffix(".lock") and journal.exists() and journal.stat().st_size:
            refused.append(handle)
            raise OSError("journal unlock after append")
        unlock(handle)

    monkeypatch.setattr(locker, "unlock", fail_once_after_append)
    monkeypatch.setattr(locker, "close_before_unlink", lambda: True)
    monkeypatch.setattr(_os_compat, "_default_locker", locker)
    first = writer.observe("X", "claude-opus-5-5", "high", "clean", id="first")
    assert len(refused) == 1 and refused[0].closed
    second = peer.observe("X", "claude-opus-5-5", "high", "clean", id="second")
    assert [json.loads(line) for line in journal.read_bytes().splitlines()] == [first, second]
