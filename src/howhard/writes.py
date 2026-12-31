"""Store-local FIFO admission. Kernel locks, never PIDs or leases, own tickets."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time

from . import _os_compat
from .validation import HowHardError


class WriteError(HowHardError):
    code = "write_dependency_failed"

    def __init__(self, store, operation, detail, ticket=None):
        self.store, self.operation, self.ticket = str(store), operation, ticket
        super().__init__(f"{self.code}: {operation} at {store}: {detail}")

    def as_dict(self):
        return dict(code=self.code, message=str(self), store=self.store,
                    operation=self.operation, ticket=self.ticket)


class WriteTimeout(WriteError):
    code = "write_timeout"


class WriteCancelled(WriteError):
    code = "write_cancelled"


class WriteDependencyError(WriteError):
    """A lock/filesystem/SQLite dependency failed; no automatic retry."""


@dataclass(frozen=True)
class WritePolicy:
    timeout: float = 30.0
    cancel: object = None

    def __post_init__(self):
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise HowHardError("write_timeout: expected finite positive seconds")
        if self.cancel is not None and not callable(self.cancel):
            raise HowHardError("write_cancel: expected a callable returning a cancellation flag")


class Wait:
    def __init__(self, root, policy, operation):
        self.root, self.policy, self.operation = Path(root), policy, operation
        self.deadline = time.monotonic() + policy.timeout
        self.ticket = None
        self.storage_locks = set()

    def check(self):
        if self.policy.cancel is not None and self.policy.cancel():
            raise WriteCancelled(self.root, self.operation, "cancelled before mutation", self.ticket)
        if time.monotonic() >= self.deadline:
            raise WriteTimeout(self.root, self.operation,
                               f"admission exceeded {self.policy.timeout:g}s; inspect howhard writes", self.ticket)

    def pause(self):
        self.check()
        time.sleep(min(.025, max(0, self.deadline - time.monotonic())))


_held = ContextVar("howhard_write_turns", default={})


def _strip_win32_extended_prefix(text):
    return _os_compat.strip_win32_extended_prefix(text)


def _fallback_path_key(path):
    try:
        resolved = os.path.realpath(path)
    except OSError:
        try:
            resolved = os.path.abspath(path)
        except OSError:
            resolved = os.fspath(path)
    return _strip_win32_extended_prefix(resolved)


def _store_key(root):
    path = Path(root)
    try:
        st = os.stat(path)
    except OSError:
        return (os.getpid(), "path", _fallback_path_key(path))
    if st.st_dev and st.st_ino:
        return (os.getpid(), "id", st.st_dev, st.st_ino)
    return (os.getpid(), "path", _fallback_path_key(path))


def current(root):
    return _held.get().get(_store_key(root))


@contextmanager
def file_lock(path, wait, *, shared=False):
    locker = _os_compat.get_locker()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        while True:
            wait.check()
            try:
                locker.lock(handle, exclusive=not shared, blocking=False)
                break
            except BlockingIOError:
                wait.pause()
        try:
            yield
        except BaseException:
            try:
                locker.unlock(handle)
            except OSError:
                pass
            raise
        else:
            locker.unlock(handle)


_WIN32_DELETE_PENDING_RETRY_DELAYS = (0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100)


def _is_win32_transient_access_error(exc):
    return isinstance(exc, PermissionError) and getattr(exc, "winerror", None) in (
        None,
        _os_compat.ERROR_ACCESS_DENIED,
        _os_compat.ERROR_SHARING_VIOLATION,
    )


def _retry_win32_ticket_io(action, locker, *, wait=None):
    """Run ticket open/read, tolerating Windows transient delete-pending/sharing races."""
    if not locker.close_before_unlink():
        return action()
    first_error = None
    for delay in (*_WIN32_DELETE_PENDING_RETRY_DELAYS, None):
        try:
            return action()
        except PermissionError as exc:
            if not _is_win32_transient_access_error(exc):
                raise
            if first_error is None:
                first_error = exc
            if delay is None:
                raise first_error
            if wait is not None:
                wait.check()
                delay = min(delay, max(0, wait.deadline - time.monotonic()))
            time.sleep(delay)
            if wait is not None:
                wait.check()
    raise AssertionError("unreachable")


@contextmanager
def _cleanup_queue_lock(path, locker, *, timeout=1.0, max_attempts=80):
    """Serialize Windows ticket teardown against waiting peers without hanging or skipping teardown."""
    handle = None
    locked = False
    interrupted = None
    try:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+b")
            deadline = time.monotonic() + timeout
            for attempt in range(max_attempts):
                try:
                    locker.lock(handle, exclusive=True, blocking=False)
                    locked = True
                    break
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or attempt + 1 >= max_attempts:
                        break
                    time.sleep(min(0.001 * (1 << min(attempt, 4)), 0.025, remaining))
        except OSError:
            pass
        except BaseException as exc:
            interrupted = exc
        if not locked and handle is not None:
            try:
                handle.close()
            except OSError:
                pass
            handle = None
        yield locked, interrupted
    finally:
        if locked and handle is not None:
            try:
                locker.unlock(handle)
            except OSError:
                pass
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass


def _live(path, locker=None, *, wait=None):
    """A closed ticket is abandoned even if its PID was reused. Never unlink a live one."""
    locker = _os_compat.get_locker() if locker is None else locker
    try:
        with _retry_win32_ticket_io(lambda: path.open("r+b"), locker, wait=wait) as handle:
            try:
                locker.lock(handle, exclusive=True, blocking=False)
            except BlockingIOError:
                return True
            locker.unlock(handle)
    except FileNotFoundError:
        pass
    return False


def status(root):
    """Nonblocking, observational snapshot; does not create a store or reap tickets."""
    target = Path(root)
    entries = []
    try:
        target = _os_compat.resolve_path(target)
        locker = _os_compat.get_locker()
        for path in sorted((target / "write-queue").glob("*.json")):
            if not _live(path, locker):
                continue
            try:
                value = json.loads(_retry_win32_ticket_io(path.read_bytes, locker))
            except FileNotFoundError:
                continue
            except ValueError:
                continue  # Registration is still writing its metadata.
            entries.append({**value, "position": len(entries) + 1,
                            "state": "head" if not entries else "waiting",
                            "waiting_seconds": max(0, time.time() - value["enqueued_at"])})
    except OSError as exc:
        raise WriteDependencyError(target, "write status", str(exc)) from exc
    return {"store": str(target), "ordering": "fifo-after-registration", "entries": entries}


@contextmanager
def admit(root, policy=None, *, operation="write"):
    active_policy = policy or WritePolicy()
    target = Path(root)
    try:
        root = _os_compat.resolve_path(target)
        target = root
        previous = current(root)
        locker = _os_compat.get_locker()
    except OSError as exc:
        raise WriteDependencyError(target, operation, str(exc)) from exc
    if previous is not None:
        yield previous
        return
    wait = Wait(root, active_policy, operation)
    directory = root / "write-queue"
    ticket, handle, token = None, None, None
    ticket_locked = False
    failed = False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with file_lock(root / "write-queue.lock", wait):
            paths = sorted(directory.glob("*.json"))
            # Registration under this tiny guard defines ordering, independent of
            # clock changes. Sequence numbers may restart when the queue is empty.
            try:
                sequence = max((int(p.name.split("-", 1)[0]) for p in paths), default=0) + 1
            except ValueError as exc:
                raise WriteDependencyError(root, operation, "invalid queue ticket name") from exc
            ticket = directory / f"{sequence:020d}-{secrets.token_hex(12)}.json"
            handle = ticket.open("x+b")
            locker.lock(handle, exclusive=True, blocking=False)
            ticket_locked = True
            wait.ticket = ticket.stem
            metadata = dict(ticket=ticket.stem, pid=os.getpid(), operation=operation,
                            enqueued_at=time.time())
            handle.write(json.dumps(metadata).encode())
            handle.flush()
        while True:
            wait.check()
            with file_lock(root / "write-queue.lock", wait):
                ahead = False
                for path in sorted(directory.glob("*.json")):
                    wait.check()
                    if path == ticket:
                        break
                    if _live(path, locker, wait=wait):
                        ahead = True
                    else:
                        _os_compat.unlink_if_unlocked(
                            path,
                            is_win32=locker.close_before_unlink(),
                            retry_delays=(),
                        )
                if not ahead:
                    wait.check()
                    break
            wait.pause()
        key = _store_key(root)
        token = _held.set({**_held.get(), key: wait})
        yield wait
    except OSError as exc:
        failed = True
        raise WriteDependencyError(root, operation, str(exc), wait.ticket) from exc
    except BaseException:
        failed = True
        raise
    finally:
        cleanup_error = None
        cleanup_interrupt = None
        if token is not None:
            _held.reset(token)
        if locker.close_before_unlink():
            try:
                if handle is not None or ticket is not None:
                    with _cleanup_queue_lock(root / "write-queue.lock", locker) as (_, cleanup_interrupt):
                        if ticket_locked and handle is not None:
                            try:
                                locker.unlock(handle)
                            except BaseException as exc:
                                cleanup_error = cleanup_error or exc
                        if handle is not None:
                            try:
                                handle.close()
                            except BaseException as exc:
                                cleanup_error = cleanup_error or exc
                        if ticket is not None:
                            try:
                                _os_compat.unlink_if_unlocked(ticket, is_win32=True)
                            except BaseException as exc:
                                cleanup_error = cleanup_error or exc
            except BaseException as exc:
                cleanup_error = cleanup_error or exc
            release_error = cleanup_error or cleanup_interrupt
            if release_error is not None:
                # Reporting a failed release must preserve the admission body's outcome.
                try:
                    detail = " ".join(str(release_error).splitlines())
                    _os_compat.emit_line(
                        f"howhard: ticket {wait.ticket} cleanup: {detail}; other writers may wait until process exit",
                        sys.stderr,
                    )
                except BaseException:
                    pass
        else:
            if ticket is not None:
                try:
                    ticket.unlink(missing_ok=True)
                except OSError as exc:
                    cleanup_error = cleanup_error or exc
            if handle is not None:
                try:
                    handle.close()
                except OSError as exc:
                    cleanup_error = cleanup_error or exc
            if not failed and cleanup_error is not None:
                raise WriteDependencyError(root, operation, str(cleanup_error), wait.ticket) from cleanup_error
