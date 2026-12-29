# Cross-platform write admission locking

## Objective

howhard serializes concurrent store mutations with a store-local FIFO queue
([concurrent clients](concurrency.md)). Before issue #241, `src/howhard/writes.py`
imported `fcntl` at module import time and called `fcntl.flock` directly. That blocked
even importing `howhard` on native Windows (`sys.platform == "win32"`), where `fcntl`
does not exist, and left three POSIX assumptions unaddressed:

1. **Advisory vs mandatory locking.** POSIX `flock` is advisory: `status()` can read a
   live ticket file's JSON metadata even while the owner holds an exclusive whole-file
   lock. Win32 `LockFileEx` enforces mandatory byte-range locks: reading any locked byte
   from another handle fails with `ERROR_LOCK_VIOLATION` (33).
2. **Unlinking open files.** POSIX lets a departing writer unlink its ticket path before
   closing the handle that owns its lock. Windows refuses `unlink` on an open handle
   opened through Python's C runtime (`ERROR_SHARING_VIOLATION`, 32).
3. **Error classification and ABI safety.** Python's `ctypes.windll.kernel32` defaults
   to `use_last_error=False`, which allows runtime internals to overwrite `GetLastError`
   before Python inspects it. Leaving `argtypes` undeclared risks truncating 64-bit
   Windows `HANDLE` values to 32-bit signed integers.

The design goal is one small, stdlib-only OS-compatibility seam (`src/howhard/_os_compat.py`)
that preserves POSIX `fcntl.flock` behavior unchanged on Linux and macOS, implements
correct Win32 `LockFileEx`/`UnlockFileEx` semantics through `ctypes`, adds zero new runtime
dependencies to `howhard` (which already depends on NumPy, FastEmbed, USearch, and
zstandard), and exposes an injectable boundary so Win32 logic is tested on Linux as well as
on native Windows CI.

## POSIX vs Win32 design tradeoffs

| Aspect | POSIX (`_PosixLocker`) | Windows (`_Win32Locker`) |
| --- | --- | --- |
| Primitive | `fcntl.flock` (lazy import inside `_PosixLocker.__init__`) | `ctypes.WinDLL("kernel32", use_last_error=True)` with `LockFileEx` / `UnlockFileEx` |
| Scope | Whole open file description (advisory) | Single sentinel byte `[0x7FFFFFFF, 0x80000000)` (mandatory) |
| Shared / exclusive non-blocking flags | `LOCK_SH \| LOCK_NB`, `LOCK_EX \| LOCK_NB` | `0x1` (`LOCKFILE_FAIL_IMMEDIATELY`), `0x3` (`LOCKFILE_EXCLUSIVE_LOCK \| LOCKFILE_FAIL_IMMEDIATELY`) |
| Shared / exclusive blocking flags | `LOCK_SH`, `LOCK_EX` | `0x0`, `0x2` (`LOCKFILE_EXCLUSIVE_LOCK`) |
| Contention signal | `BlockingIOError` (`EAGAIN` / `EWOULDBLOCK`) | `LockFileEx` returns `0` with `ctypes.get_last_error() == 33` (`ERROR_LOCK_VIOLATION`) and `not blocking`, mapped to `BlockingIOError` |
| Dependency / OS error | Any other `OSError` -> `WriteDependencyError` | Any other code (including `ERROR_ACCESS_DENIED` = 5, `ERROR_INVALID_HANDLE` = 6, `ERROR_SHARING_VIOLATION` = 32 on `LockFileEx`, or `33` when `blocking=True`) -> `OSError` -> `WriteDependencyError` |
| Ticket teardown order | `ticket.unlink(missing_ok=True)` then `handle.close()` | Under bounded `write-queue.lock`: `locker.unlock(handle)` then `handle.close()` then `unlink_if_unlocked(ticket)` |
| Store reentrancy key | `(os.getpid(), "id", st.st_dev, st.st_ino)` when both are nonzero; otherwise `(os.getpid(), "path", realpath)` with Win32 extended-length prefix stripped | Same (handles `C:\Store` vs `\\?\C:\Store` and preserves distinct case-sensitive NTFS directories) |
| Process crash recovery | Kernel closes file descriptors and drops `flock` locks | Kernel closes process handles and drops `LockFileEx` locks |

### Why a sentinel byte at `0x7FFFFFFF` instead of byte `0` or whole-file locking

Locking `[0, 1)` or `[0, 0xFFFFFFFF)` would break `writes.status()` on Windows because
`status()` reads each live ticket's JSON metadata through a separate handle via
`path.read_bytes()`. Placing a 1-byte lock at `WIN32_LOCK_OFFSET = 0x7FFF_FFFF`
(`WIN32_LOCK_LENGTH = 1`) solves this without changing file contents or creating sidecar
files:

- `0x7FFF_FFFF` equals `2,147,483,647` (`2^31 - 1`), covering `[2,147,483,647, 2,147,483,648)`.
- It fits in both signed and unsigned 32-bit offsets (`Offset = 0x7FFFFFFF`,
  `OffsetHigh = 0x00000000`).
- It leaves `2,147,483,647` bytes of headroom below FAT32's maximum offset
  `0xFFFFFFFF` (`4,294,967,295`).
- It does not overlap SQLite's Windows VFS `PENDING_BYTE` at `0x40000000`
  (`1,073,741,824`; gap of `1,073,741,823` bytes), though howhard never applies this
  locker to SQLite database files.
- `LockFileEx` permits locking beyond EOF without extending the file. A representative
  ticket payload (`{"ticket": "00000000000000000001-aaaaaaaaaaaaaaaaaaaaaaaa", "pid": 123456, "operation": "storage write", "enqueued_at": 1767000000.123456}`)
  is `138` bytes (with a `45`-character ticket stem; the literal `"..."` placeholder would
  be `96` bytes) — a factor of `15,561,476×` smaller than the sentinel offset.

### Why `close_before_unlink` instead of `FILE_SHARE_DELETE`

Python's `open()` on Windows shares read and write access (`FILE_SHARE_READ | FILE_SHARE_WRITE`)
without `FILE_SHARE_DELETE`. Using `FILE_SHARE_DELETE` via `CreateFileW` would still leave
an unlinked file visible in `directory.glob("*.json")` until the last handle closes, and
would cause new opens during that window to fail with `ERROR_ACCESS_DENIED` (5).

Instead, `_Win32Locker.close_before_unlink()` returns `True`, so `admit()` serializes
its ticket teardown (`unlock` -> `close` -> `unlink_if_unlocked(ticket)`) under a bounded
`write-queue.lock` guard (`_cleanup_queue_lock`, up to `1.0 s`, falling back to unguarded
release if the guard stays contended or is interrupted so teardown never deadlocks or leaks a ticket lock).
Holding `write-queue.lock` across `unlock`, `close`, and `unlink` prevents waiting
`admit()` peers from probing or reaping a departing writer's unlocked ticket concurrently
and colliding on Windows NTFS `STATUS_DELETE_PENDING` (`ERROR_ACCESS_DENIED`, `5`).
If a concurrent non-locking `status()` reader or scanner happens to hold the ticket open
during that window, `unlink_if_unlocked` retries on `PermissionError` with `winerror == 32`
(`ERROR_SHARING_VIOLATION`) using bounded delays `(0.001, 0.002, 0.005, 0.010, 0.020)`
seconds (`6` total attempts, `0.038 s` = `38 ms` maximum sleep), while `_live()` and
`status()` retry transient Windows `PermissionError` (`errno.EACCES` / `winerror` `5` or
`32`) on ticket `open()` / `read_bytes()` over `(0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100)`
seconds (`188 ms` total, checking `wait.check()` inside `admit()`) so transient
`STATUS_DELETE_PENDING` resolves to `FileNotFoundError` while persistent ACL denials still
raise `WriteDependencyError`. If the file is still pinned by an external open handle after
the unlink retries, `unlink_if_unlocked` returns `False` instead of crashing: the lock is
already released, `status()` ignores non-live tickets, and a later writer's reaping pass
makes a single non-sleeping attempt (`retry_delays=()`), checking `wait.check()` before
every ticket and before admitting so pinned tickets never stall the queue guard or bypass
deadlines/cancellation. On POSIX, `unlink_if_unlocked` performs one plain
`path.unlink(missing_ok=True)` with zero retries and never swallows `PermissionError`. On
Windows, `unlink_if_unlocked` re-raises `ERROR_ACCESS_DENIED` (`5`) and any other
`PermissionError` winerror (such as `19`, `ERROR_WRITE_PROTECT`) immediately because Win32
`os.unlink` collapses permanent ACL denial and transient delete-pending states into the
same error code (`5`).

### ABI layout and error capture

`_Overlapped` matches the Win32 `OVERLAPPED` structure using `ctypes.c_size_t`
(`ULONG_PTR`), `ctypes.c_uint32` (`DWORD`), and `ctypes.c_void_p` (`HANDLE`):

| Field | C type | 64-bit offset | 64-bit size |
| --- | --- | ---: | ---: |
| `Internal` | `ULONG_PTR` (`c_size_t`) | 0 | 8 |
| `InternalHigh` | `ULONG_PTR` (`c_size_t`) | 8 | 8 |
| `Offset` | `DWORD` (`c_uint32`) | 16 | 4 |
| `OffsetHigh` | `DWORD` (`c_uint32`) | 20 | 4 |
| `hEvent` | `HANDLE` (`c_void_p`) | 24 | 8 |

Total size on 64-bit platforms is `32` bytes (`20` bytes on 32-bit platforms).
`configure_win32_kernel32` declares `ctypes.c_void_p` for `hFile` and `ctypes.c_int` for
`BOOL` return values, rejecting invalid handles (`None`, `0`, `-1`, `0xFFFFFFFF`,
`0xFFFFFFFFFFFFFFFF`) with `OSError(errno.EBADF, ...)`. Every call clears thread-local
last error with `set_last_error(0)` immediately before invoking `LockFileEx` or
`UnlockFileEx` and reads `get_last_error()` immediately on failure.

## Checked numeric examples

All numbers below were computed directly against `src/howhard/_os_compat.py` and
`src/howhard/writes.py` with Python 3.12:

- **Waiting poll budget.** `Wait.pause()` calls `self.check()` before sleeping
  `min(0.025, max(0, deadline - now))` seconds after each `BlockingIOError`, and the loop
  calls `wait.check()` again at the top of each iteration (`2N + 1` checks for `N` sleeps):
  - `timeout = 0.2 s` -> `8` sleeps of `25 ms` -> `17` nominal checks.
  - `timeout = 10.0 s` -> `400` sleeps of `25 ms` -> `801` nominal checks.
  - `timeout = 30.0 s` (default) -> `1,200` sleeps of `25 ms` -> `2,401` nominal checks.
- **Transient unlink retry budget (Windows only).**
  `UNLINK_RETRY_DELAYS = (0.001, 0.002, 0.005, 0.010, 0.020)`:
  `1 + 2 + 5 + 10 + 20 = 38 ms` total sleep across `6` unlink attempts before deferring
  reaping to a later writer.
- **Transient ticket probe/read retry budget and cleanup guard bound (Windows only).**
  `_WIN32_DELETE_PENDING_RETRY_DELAYS = (0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100)`:
  `1 + 2 + 5 + 10 + 20 + 50 + 100 = 188 ms` maximum sleep across `8` attempts in
  `_live()` and `status()` before re-raising persistent ACL denial as
  `WriteDependencyError` (respecting `wait.check()` inside `admit()`). `_cleanup_queue_lock`
  bounds cleanup `write-queue.lock` acquisition to `1.0 s` / `80` attempts before falling
  back to unguarded release.
- **Byte-range layout.**
  `offset = 0x7FFF_FFFF = 2,147,483,647`, `length = 1`, `end = 0x8000_0000 = 2,147,483,648`.
  A `138`-byte ticket sits in `[0, 138)`, leaving `2,147,483,509` unused bytes before
  the locked sentinel byte.
- **Lock flag bitmasks.**
  Shared non-blocking = `0x1`, exclusive non-blocking = `0x3`, shared blocking = `0x0`,
  exclusive blocking = `0x2`.

## Worked scenarios

1. **Two readers and a waiting writer on Windows.** Reader A and Reader B call
   `file_lock(storage.lock, wait, shared=True)`. Both invoke `LockFileEx` with flags
   `0x1` on `[0x7FFFFFFF, 0x80000000)` and succeed concurrently. Writer C calls
   `file_lock(storage.lock, wait, shared=False)` (flags `0x3`), receives
   `ERROR_LOCK_VIOLATION` (33), raises `BlockingIOError` inside `_Win32Locker.lock`,
   and polls every `25 ms` until both readers call `UnlockFileEx` (or until C's
   monotonic deadline raises `WriteTimeout`).
2. **Live queue inspection under mandatory locking.** Writer A creates
   `write-queue/00000000000000000001-<hex>.json`, locks byte `0x7FFFFFFF` exclusively,
   and writes `138` bytes of JSON at offset `0`. Process B calls `writes.status(root)`:
   `_live()` probes byte `0x7FFFFFFF`, sees `ERROR_LOCK_VIOLATION` (33), closes its probe
   handle, and returns `True`; `path.read_bytes()` reads `[0, 138)` without colliding
   with the locked sentinel byte.
3. **Reader pins a departing ticket file on Windows.** Reader B holds the ticket open
   while Writer A exits `admit()`. A calls `UnlockFileEx`, closes its own handle, and
   calls `unlink_if_unlocked`. Each retry sees `ERROR_SHARING_VIOLATION` (32); after
   `38 ms` A returns cleanly without raising. `status()` reports no live entry because
   the sentinel byte is unlocked. Writer C registers sequence `2`, observes `_live(ticket_1) == False`,
   skips it (does not wait), and proceeds. Once B closes its handle, Writer D's reaping
   pass removes ticket `1`.
4. **Unexpected OS error vs contention.** A misconfigured ACL causes `LockFileEx` to
   return `0` with `ERROR_ACCESS_DENIED` (5), or a broken handle produces
   `ERROR_INVALID_HANDLE` (6), or a share-mode failure produces `ERROR_SHARING_VIOLATION` (32).
   None of these maps to `BlockingIOError`; `admit()` immediately raises
   `WriteDependencyError` without burning the timeout budget.
5. **Process crash while admitted.** Writer A is terminated with `SIGKILL` (POSIX) or
   `TerminateProcess` (Windows) while holding its ticket. The kernel closes A's handles
   and releases both `storage.lock` and the ticket's sentinel byte. Writer B probes
   A's ticket with `_live()`, acquires and releases the sentinel byte, reaps the dead
   file, and enters its turn immediately.
6. **Exception during `with admit(...)` plus cleanup failure.** `admit()` tracks
   `failed = True` on any exception and records the first `OSError` raised by unlock,
   close, or unlink into `cleanup_error` while ensuring every cleanup step runs. If the
   body raised `RuntimeError`, `WriteCancelled`, or `KeyboardInterrupt` (`failed = True`),
   the original active exception propagates untouched. If the body completed normally
   (`failed = False`) and unlock, close, or unlink raised `OSError`, `admit()` raises
   `WriteDependencyError` wrapping that first cleanup error.

## Non-trigger cases

- **No queue entry or blocking lock when reading queue status.** `writes.status()` never
  registers a ticket, waits, or unlinks files. It performs only a non-blocking probe
  (`LOCK_NB` / `LOCKFILE_FAIL_IMMEDIATELY`) and metadata read; on an abandoned (unlocked)
  ticket it briefly acquires and immediately releases the probe lock before skipping it.
- **No `fcntl` or `msvcrt` import cross-contamination.** `_PosixLocker` imports `fcntl`
  lazily only when `platform != "win32"`. `_Win32Locker` imports `msvcrt` and calls
  `ctypes.WinDLL("kernel32", use_last_error=True)` only when `platform == "win32"` and
  no test doubles are injected.
- **No retry on `ERROR_SHARING_VIOLATION` from `LockFileEx`, `ERROR_ACCESS_DENIED` on
  `unlink_if_unlocked`, or non-sharing unlink failures.** Only non-blocking
  `ERROR_LOCK_VIOLATION` (33) triggers bounded lock waiting; only Windows
  `ERROR_SHARING_VIOLATION` (`32`) on departing ticket unlink triggers bounded unlink
  retries (`unlink_if_unlocked` fails fast on `ERROR_ACCESS_DENIED` = `5`); and Windows
  ticket `open()` / `read_bytes()` retries are strictly bounded to `188 ms` before
  re-raising persistent ACL denial as `WriteDependencyError`.
- **Reentrant `admit()` does not create a second ticket or acquire a second lock.**
  Nested calls resolving to the same `(pid, "id", st_dev, st_ino)` (or extended-prefix
  normalized fallback path `realpath` -> `abspath` -> `fspath` when file IDs are zero or
  `os.stat` / `os.path.realpath` raises `OSError`) yield the existing `Wait` handle
  immediately. Distinct case-sensitive NTFS directories carry distinct `(st_dev, st_ino)`
  values and never share a turn. Pre-lock `Path.resolve()`, `current()`, and `state.check()`
  `OSError` failures across `writes.admit()`, `writes.status()`, `storage.reading()`,
  `storage.locked()`, and `state.check()` are wrapped within `WriteDependencyError`.

## Honest limits

- **Local filesystems only.** Like `flock`, `LockFileEx` coordinates processes sharing
  one local OS kernel and local filesystem. Network mounts (NFS, SMB) are outside the
  guarantee and can return different error codes or degrade atomicity.
- **Scope across epic #240.** This layer covers `src/howhard/writes.py` and its callers
  (`storage.py`, `state.py`, `retrieval.py`) for write admission (#241), Windows
  state/scratch root discovery, `prototypes.py` scratch-path normalization, and runtime
  path/encoding/newline handling (#243). Provider and skill-check process-tree teardown is
  documented in [cross-platform process-tree teardown](process-trees.md) (#242), and
  native Windows full-suite, installed-wheel, plugin, and docs CI coverage is documented in
  [contributor workflow](contributing.md) (#244).
- **No forced lease expiry or cross-process preemption.** A suspended but living process
  still owns its kernel lock; waiting clients stop at their own `--write-timeout`.
- **Single-file tickets smaller than 2 GiB.** The sentinel byte assumes ticket metadata
  never reaches `0x7FFF_FFFF` bytes. A corrupted file exceeding that size triggers a
  mandatory-lock read error (`WriteDependencyError`), failing closed.
- **Open-handle deferral window.** On Windows, if an external process keeps a handle open
  to an already-released ticket for longer than `38 ms`, the file remains on disk (never
  reported as live and never blocking writers) until a later `admit()` reaping pass runs
  after the handle closes.
- **Win32 `ERROR_ACCESS_DENIED` (`5`) ambiguity.** Because `os.unlink` / `DeleteFileW`
  cannot distinguish permanent ACL denial from a transient delete-pending file owned by
  an external `FILE_SHARE_DELETE` handle, `unlink_if_unlocked` fails fast with
  `WriteDependencyError` rather than silently hiding ACL misconfigurations.
- **Antivirus or indexer interference.** Third-party Windows scanners opening lock files
  with exclusive share modes or holding `FILE_SHARE_DELETE` handles past the `188 ms`
  probe/read retry window still fail cleanly as `WriteDependencyError` rather than
  retrying indefinitely.
