# Cross-platform process-tree teardown

## Objective

howhard runs external provider commands in `src/howhard/llm.py` (`run_json`) and
skill-installation smoke checks in `scripts/check-skills.py`. Before issue #242, both
call sites hardcoded POSIX-only process-group primitives:

- `subprocess.Popen(..., start_new_session=True)`
- `os.killpg(process.pid, signal.SIGKILL)` (and `signal.SIGTERM` in
  `scripts/check-skills.py`)

On native Windows (`sys.platform == "win32"`), `os.killpg` does not exist and
`start_new_session=True` maps to `DETACHED_PROCESS` rather than a process-tree
container. A naive `process.kill()` fallback only terminates the direct child PID and
leaves grandchildren (such as wrapper shells or spawned Node/Python helpers) running as
orphans holding inherited `stdout`/`stderr` pipes open.

The design goal is to extend `src/howhard/_os_compat.py` with a stdlib-only
(`ctypes` Win32) process-tree runner (`run_process_tree` / `make_process_tree_runner`)
that:

1. Preserves POSIX `start_new_session=True` and `os.killpg` behavior unchanged on Linux
   and macOS.
2. Uses Win32 Job Objects with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and creation-time
   suspended assignment on Windows so immediate descendant spawning has zero orphan
   window.
3. Prevents indefinite `process.communicate()` hangs on pipe EOF after termination.
4. Releases all OS handles (`CloseHandle`) on every exit path (success, timeout,
   startup failure, and nested-job fallback).

## POSIX process groups vs Win32 Job Objects

| Aspect | POSIX (`_PosixProcessTree`) | Windows (`_Win32ProcessTree`) |
| --- | --- | --- |
| Isolation primitive | `start_new_session=True` (`setsid`) | `CreateJobObjectW(None, None)` + `SetInformationJobObject` |
| Assignment timing | Atomic at `fork`/`exec` | `CREATE_SUSPENDED \| CREATE_NEW_PROCESS_GROUP` -> `AssignProcessToJobObject` -> `ResumeThread` |
| Parent crash safety | Kernel sends `SIGHUP` only to foreground/controlling-tty sessions; explicit `killpg` on exception | `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`): kernel terminates all job processes when the last job handle closes |
| Teardown signal | `os.killpg(pid, SIGKILL)` (or `SIGTERM` for `graceful_timeout`, then `SIGKILL`) | `TerminateJobObject(hJob, 1)` |
| Pipe EOF safety | `_drain_process(process, drain_timeout)` closes pipes if an escaped process holds them open | Same |
| Nested-container fallback | Not applicable | `AssignProcessToJobObject` returning `ERROR_ACCESS_DENIED` (`5`) closes empty job, resumes thread, and falls back to `process.kill()` on timeout |
| Handle cleanup | None beyond `Popen` | `CloseHandle` on snapshot, thread, and job handles in `finally` |

## Creation-to-assignment race and handle lifetimes

### Why `CREATE_SUSPENDED` eliminates the orphan window

If a parent calls `subprocess.Popen(argv)` normally and then calls
`AssignProcessToJobObject(hJob, process._handle)`, there is a race window between
`CreateProcess` and `AssignProcessToJobObject`. A fast child (for example, a wrapper
that immediately spawns a background worker) can fork a grandchild *before* the parent
assigns the child to the job. On Windows, a grandchild spawned before job assignment is
not a member of the job and survives `TerminateJobObject`.

`_Win32ProcessTree.spawn()` eliminates this window by passing
`CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP` (`0x00000204`) to `Popen`:

1. `CreateJobObjectW(None, None)` creates an unnamed, non-inherited job handle
   (`lpJobAttributes = None` -> `bInheritHandle = FALSE`), so children never inherit
   `hJob` and cannot keep the job alive across parent exit.
2. `SetInformationJobObject` sets `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` with
   `BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`).
   `JOB_OBJECT_LIMIT_BREAKAWAY_OK` is intentionally omitted so descendants cannot opt
   out of the job.
3. `Popen` creates the child with its primary thread suspended — zero user-mode
   instructions execute yet.
4. `AssignProcessToJobObject(hJob, process._handle)` binds the suspended child to `hJob`.
5. `_resume_process(process.pid)` opens a `TH32CS_SNAPTHREAD` (`0x4`) snapshot via
   `CreateToolhelp32Snapshot`, locates the child's thread(s) by
   `th32OwnerProcessID == process.pid`, calls `OpenThread(THREAD_SUSPEND_RESUME, 0, tid)`
   and `ResumeThread`, and closes every thread and snapshot handle in `finally`.

Because CPython's `subprocess.Popen` closes the primary thread handle immediately inside
`_execute_child`, enumerating the suspended process's thread via `CreateToolhelp32Snapshot`
keeps the implementation 100% compatible with `subprocess.Popen` without reimplementing
`CreateProcessW` argument quoting or pipe inheritance.

### ABI struct layouts and 64-bit handle safety

`configure_win32_process_kernel32` declares `ctypes.c_void_p` for all `HANDLE`
arguments and return types (`CreateJobObjectW`, `CreateToolhelp32Snapshot`, `OpenThread`,
`SetInformationJobObject`, `AssignProcessToJobObject`, `TerminateJobObject`,
`CloseHandle`, `ResumeThread`) and `ctypes.c_int` for `BOOL` returns, preventing 64-bit
handle truncation.

64-bit Windows (`ctypes.sizeof(ctypes.c_void_p) == 8`) struct layouts verified with
Python 3.12:

- `_JobObjectBasicLimitInformation`: `64` bytes (`LimitFlags` at offset `16`, `4`-byte
  padding before `MinimumWorkingSetSize` at offset `24`, `4`-byte padding before
  `Affinity` at offset `48`).
- `_IoCounters`: `48` bytes (six `c_uint64` counters).
- `_JobObjectExtendedLimitInformation`: `144` bytes (`BasicLimitInformation` at `0`,
  `IoInfo` at `64`, `ProcessMemoryLimit` at `112`, `JobMemoryLimit` at `120`,
  `PeakProcessMemoryUsed` at `128`, `PeakJobMemoryUsed` at `136`).
- `_ThreadEntry32`: `28` bytes (seven `32`-bit fields; `dwSize` initialized to `28` before
  `Thread32First` / `Thread32Next`).

## Checked numeric examples

All constants and sizes below were verified directly against `src/howhard/_os_compat.py`
in Python 3.12:

- `JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9`
- `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000` (`8192`)
- `CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP = 0x204` (`516`)
- `TH32CS_SNAPTHREAD = 0x4`, `THREAD_SUSPEND_RESUME = 0x2`
- `PIPE_DRAIN_TIMEOUT_SECONDS = 5.0` (bounded post-kill pipe drain before closing
  inherited `stdin`/`stdout`/`stderr` streams and calling `process.wait(timeout=1.0)`)

## Worked scenarios

1. **Normal completion.** `run_process_tree` creates and configures `hJob`, spawns the
   child suspended, assigns it to `hJob`, resumes it, receives `(stdout, stderr)` from
   `process.communicate(timeout=...)`, and closes `hJob` in `finally`. Zero handles leak.
2. **Provider timeout with immediate grandchild.** A synthetic provider spawns a
   long-lived grandchild holding `stdout`/`stderr` open and sleeps. When
   `process.communicate(timeout=...)` raises `TimeoutExpired`, `terminate()` calls
   `TerminateJobObject(hJob, 1)` on Windows (`os.killpg(..., SIGKILL)` on POSIX), killing
   both child and grandchild. All pipe write ends close, `_drain_process` sees EOF
   immediately, `hJob` closes, and `llm.run_json` raises `LLMError`.
3. **Startup failure (missing binary).** `Popen` raises `FileNotFoundError` (`OSError`).
   The `except BaseException` block closes `hJob` before re-raising; `llm.run_json`
   wraps it in `LLMError("LLM command could not start: ...")`.
4. **Leaked pipe write end.** If a process outside the job (e.g., under nested-job
   fallback) keeps `stdout`/`stderr` open after `process.kill()`, `_drain_process` bounds
   `communicate(timeout=drain_timeout)` to `5.0` seconds, skips `stream.close()` on
   `stdout`/`stderr` when the corresponding `Popen` `_readerthread` (`stdout_thread` /
   `stderr_thread`) is still alive (avoiding CPython's `BufferedReader.close()` C-mutex
   deadlock while the daemon reader thread holds the stream until EOF), always closes
   `process.stdin` in `finally:`, and calls `process.wait(timeout=1.0)` instead of hanging
   indefinitely.

## Non-trigger cases and honest limits

- **In-process callers without a provider subprocess.** `prepare`, `retrieve`, `decide`,
  and `observe` when using calling-agent forecasts never spawn a subprocess and never
  touch `run_process_tree`.
- **Pre-Windows 8 nested jobs.** Windows 8 / Server 2012 and newer support nested jobs
  natively. On older Windows kernels or restricted sandboxes where
  `AssignProcessToJobObject` fails with `ERROR_ACCESS_DENIED` (`5`), `_Win32ProcessTree`
  closes the empty job handle, resumes the child, and falls back to `process.kill()` on
  timeout (which terminates only the direct child, not grandchildren).
- **Large `stdin` payloads on Windows.** CPython's Windows `Popen._communicate` writes
  `input` synchronously via `_stdin_write` before starting `stdout_thread.join(timeout)`,
  so a provider on Windows that stalls without reading `stdin` when `input` exceeds the
  ~4 KiB pipe buffer cannot time out until `stdin` drains or closes.
- **Graceful `SIGTERM` on Windows.** `scripts/check-skills.py` passes
  `graceful_timeout=10` for POSIX `SIGTERM` -> `SIGKILL` escalation. On Windows,
  `TerminateJobObject` terminates the job immediately without a prior `SIGTERM` phase.
