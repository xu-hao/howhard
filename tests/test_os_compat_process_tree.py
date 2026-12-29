"""Cross-platform process-tree teardown tests for _os_compat, llm, and check-skills (#242)."""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from howhard import _os_compat
from howhard import llm


def _pid_alive(pid):
    if pid <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_uint32(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_for_file(path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
        time.sleep(0.02)
    pytest.fail(f"timed out waiting for {path}")


def _wait_for_exit(pid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.02)
    pytest.fail(f"process {pid} survived past {timeout}s")


def test_win32_job_struct_layouts_and_kernel32_signatures():
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    basic = _os_compat._JobObjectBasicLimitInformation
    io_counters = _os_compat._IoCounters
    extended = _os_compat._JobObjectExtendedLimitInformation
    thread_entry = _os_compat._ThreadEntry32

    if ptr_size == 8:
        assert ctypes.sizeof(basic) == 64
        assert basic.PerProcessUserTimeLimit.offset == 0
        assert basic.PerJobUserTimeLimit.offset == 8
        assert basic.LimitFlags.offset == 16
        assert basic.MinimumWorkingSetSize.offset == 24
        assert basic.MaximumWorkingSetSize.offset == 32
        assert basic.ActiveProcessLimit.offset == 40
        assert basic.Affinity.offset == 48
        assert basic.PriorityClass.offset == 56
        assert basic.SchedulingClass.offset == 60
        assert ctypes.sizeof(io_counters) == 48
        assert ctypes.sizeof(extended) == 144
        assert extended.BasicLimitInformation.offset == 0
        assert extended.IoInfo.offset == 64
        assert extended.ProcessMemoryLimit.offset == 112
        assert extended.JobMemoryLimit.offset == 120
        assert extended.PeakProcessMemoryUsed.offset == 128
        assert extended.PeakJobMemoryUsed.offset == 136
    else:
        assert ctypes.sizeof(basic) == 48
        assert ctypes.sizeof(io_counters) == 48
        assert ctypes.sizeof(extended) == 112

    assert ctypes.sizeof(thread_entry) == 28
    assert _os_compat.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS == 9
    assert _os_compat.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE == 0x0000_2000
    assert _os_compat.CREATE_SUSPENDED == 0x0000_0004
    assert _os_compat.CREATE_NEW_PROCESS_GROUP == 0x0000_0200
    assert _os_compat.TH32CS_SNAPTHREAD == 0x0000_0004
    assert _os_compat.THREAD_SUSPEND_RESUME == 0x0002

    fake = SimpleNamespace(
        CreateJobObjectW=lambda *a: 1,
        SetInformationJobObject=lambda *a: 1,
        AssignProcessToJobObject=lambda *a: 1,
        TerminateJobObject=lambda *a: 1,
        CloseHandle=lambda *a: 1,
        CreateToolhelp32Snapshot=lambda *a: 1,
        Thread32First=lambda *a: 1,
        Thread32Next=lambda *a: 1,
        OpenThread=lambda *a: 1,
        ResumeThread=lambda *a: 1,
    )
    _os_compat.configure_win32_process_kernel32(fake)
    assert fake.CreateJobObjectW.argtypes == [ctypes.c_void_p, ctypes.c_wchar_p]
    assert fake.CreateJobObjectW.restype is ctypes.c_void_p
    assert fake.SetInformationJobObject.argtypes == [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    assert fake.SetInformationJobObject.restype is ctypes.c_int
    assert fake.AssignProcessToJobObject.argtypes == [ctypes.c_void_p, ctypes.c_void_p]
    assert fake.AssignProcessToJobObject.restype is ctypes.c_int
    assert fake.TerminateJobObject.argtypes == [ctypes.c_void_p, ctypes.c_uint32]
    assert fake.TerminateJobObject.restype is ctypes.c_int
    assert fake.CloseHandle.argtypes == [ctypes.c_void_p]
    assert fake.CloseHandle.restype is ctypes.c_int
    assert fake.CreateToolhelp32Snapshot.argtypes == [ctypes.c_uint32, ctypes.c_uint32]
    assert fake.CreateToolhelp32Snapshot.restype is ctypes.c_void_p
    assert fake.Thread32First.argtypes == [ctypes.c_void_p, ctypes.POINTER(thread_entry)]
    assert fake.Thread32First.restype is ctypes.c_int
    assert fake.Thread32Next.argtypes == [ctypes.c_void_p, ctypes.POINTER(thread_entry)]
    assert fake.Thread32Next.restype is ctypes.c_int
    assert fake.OpenThread.argtypes == [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    assert fake.OpenThread.restype is ctypes.c_void_p
    assert fake.ResumeThread.argtypes == [ctypes.c_void_p]
    assert fake.ResumeThread.restype is ctypes.c_uint32


def _make_fake_kernel32(
    *,
    job_handle=None,
    proc_handle=None,
    snap_handle=None,
    thread_handle=None,
    assign_result=1,
    assign_error=0,
    set_info_result=1,
    terminate_result=1,
    events=None,
):
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    if job_handle is None:
        job_handle = 0x0000_0123_4567_8901 if ptr_size == 8 else 0x1234_5678
    if proc_handle is None:
        proc_handle = 0x0000_0234_5678_9A02 if ptr_size == 8 else 0x2345_6789
    if snap_handle is None:
        snap_handle = 0x0000_0345_6789_AB03 if ptr_size == 8 else 0x3456_789A
    if thread_handle is None:
        thread_handle = 0x0000_0456_789A_BC04 if ptr_size == 8 else 0x4567_89AB
    log = [] if events is None else events
    last_error = [0]
    thread_iter = [0]

    def create_job(attrs, name):
        log.append(("CreateJobObjectW", attrs, name))
        return job_handle

    def set_info(h_job, info_class, info_ptr, length):
        info = ctypes.cast(info_ptr, ctypes.POINTER(_os_compat._JobObjectExtendedLimitInformation)).contents
        log.append(("SetInformationJobObject", getattr(h_job, "value", h_job), info_class, info.BasicLimitInformation.LimitFlags, length))
        return set_info_result

    def assign(h_job, h_proc):
        log.append(("AssignProcessToJobObject", getattr(h_job, "value", h_job), getattr(h_proc, "value", h_proc)))
        if not assign_result:
            last_error[0] = assign_error
        return assign_result

    def terminate(h_job, exit_code):
        log.append(("TerminateJobObject", getattr(h_job, "value", h_job), exit_code))
        return terminate_result

    def close_handle(handle):
        log.append(("CloseHandle", getattr(handle, "value", handle)))
        return 1

    def create_snap(flags, pid):
        log.append(("CreateToolhelp32Snapshot", flags, pid))
        thread_iter[0] = 0
        return snap_handle

    def thread_first(h_snap, entry_ptr):
        entry = entry_ptr._obj
        assert entry.dwSize == ctypes.sizeof(_os_compat._ThreadEntry32)
        entry.th32OwnerProcessID = 4242
        entry.th32ThreadID = 9001
        thread_iter[0] = 1
        log.append(("Thread32First", getattr(h_snap, "value", h_snap)))
        return 1

    def thread_next(h_snap, entry_ptr):
        log.append(("Thread32Next", getattr(h_snap, "value", h_snap)))
        return 0

    def open_thread(access, inherit, tid):
        log.append(("OpenThread", access, inherit, tid))
        return thread_handle

    def resume_thread(h_thread):
        log.append(("ResumeThread", getattr(h_thread, "value", h_thread)))
        return 1

    fake = SimpleNamespace(
        CreateJobObjectW=create_job,
        SetInformationJobObject=set_info,
        AssignProcessToJobObject=assign,
        TerminateJobObject=terminate,
        CloseHandle=close_handle,
        CreateToolhelp32Snapshot=create_snap,
        Thread32First=thread_first,
        Thread32Next=thread_next,
        OpenThread=open_thread,
        ResumeThread=resume_thread,
    )
    return fake, log, last_error, (job_handle, proc_handle, snap_handle, thread_handle)


def test_win32_process_tree_assigns_suspended_before_resume_and_closes_handle():
    events = []
    fake, log, last_error, handles = _make_fake_kernel32(events=events)
    job_handle, proc_handle, snap_handle, thread_handle = handles

    class FakeProcess:
        def __init__(self):
            self.pid = 4242
            self._handle = proc_handle
            self.returncode = 0
            self.stdin = None
            self.stdout = None
            self.stderr = None

        def communicate(self, input=None, timeout=None):
            events.append(("communicate", input, timeout))
            return ("{}", "")

    def fake_popen(argv, **kwargs):
        events.append(("Popen", argv, kwargs.get("creationflags")))
        return FakeProcess()

    proc, stdout, stderr = _os_compat.run_process_tree(
        ["dummy.exe"],
        input="{}",
        timeout=5.0,
        platform="win32",
        kernel32=fake,
        get_last_error=lambda: last_error[0],
        set_last_error=lambda c: last_error.__setitem__(0, c),
        popen=fake_popen,
    )
    assert stdout == "{}"
    assert stderr == ""
    assert proc.returncode == 0

    names = [e[0] for e in log]
    assert names.index("CreateJobObjectW") < names.index("SetInformationJobObject")
    assert names.index("SetInformationJobObject") < names.index("Popen")
    assert names.index("Popen") < names.index("AssignProcessToJobObject")
    assert names.index("AssignProcessToJobObject") < names.index("ResumeThread")
    assert names.index("ResumeThread") < names.index("communicate")
    assert ("CloseHandle", job_handle) in log
    assert ("CloseHandle", thread_handle) in log
    assert ("CloseHandle", snap_handle) in log

    create_call = next(e for e in log if e[0] == "CreateJobObjectW")
    assert create_call == ("CreateJobObjectW", None, None)
    popen_call = next(e for e in log if e[0] == "Popen")
    assert popen_call[2] & _os_compat.CREATE_SUSPENDED
    assert popen_call[2] & _os_compat.CREATE_NEW_PROCESS_GROUP
    set_call = next(e for e in log if e[0] == "SetInformationJobObject")
    assert set_call[1] == job_handle
    assert set_call[2] == _os_compat.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS
    assert set_call[3] == _os_compat.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE


def test_win32_process_tree_timeout_terminates_job_and_prevents_pipe_eof_hang():
    events = []
    fake, log, last_error, handles = _make_fake_kernel32(events=events)
    job_handle, proc_handle, _, _ = handles
    closed_streams = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed_streams.append(self.name)

    class FakeProcess:
        def __init__(self):
            self.pid = 4242
            self._handle = proc_handle
            self.returncode = None
            self.stdin = FakeStream("stdin")
            self.stdout = FakeStream("stdout")
            self.stderr = FakeStream("stderr")
            self._calls = 0

        def communicate(self, input=None, timeout=None):
            self._calls += 1
            events.append(("communicate", self._calls, timeout))
            raise subprocess.TimeoutExpired(["dummy.exe"], timeout)

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            self.returncode = 1
            return 1

    with pytest.raises(subprocess.TimeoutExpired):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            input="{}",
            timeout=1.0,
            drain_timeout=0.05,
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=lambda argv, **kw: FakeProcess(),
        )

    assert ("TerminateJobObject", job_handle, 1) in log
    assert ("CloseHandle", job_handle) in log
    assert set(closed_streams) == {"stdin", "stdout", "stderr"}


def test_win32_process_tree_startup_failure_closes_job_handle():
    events = []
    fake, log, last_error, handles = _make_fake_kernel32(events=events)
    job_handle = handles[0]

    def fail_popen(argv, **kwargs):
        raise FileNotFoundError(2, "No such file", argv[0])

    with pytest.raises(FileNotFoundError):
        _os_compat.run_process_tree(
            ["missing.exe"],
            timeout=1.0,
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=fail_popen,
        )

    assert ("CloseHandle", job_handle) in log


def test_win32_process_tree_nested_job_access_denied_falls_back_cleanly():
    events = []
    fake, log, last_error, handles = _make_fake_kernel32(
        assign_result=0,
        assign_error=_os_compat.ERROR_ACCESS_DENIED,
        events=events,
    )
    job_handle, proc_handle, _, _ = handles
    killed = []

    class FakeProcess:
        def __init__(self):
            self.pid = 4242
            self._handle = proc_handle
            self.returncode = None
            self.stdin = None
            self.stdout = None
            self.stderr = None

        def communicate(self, input=None, timeout=None):
            if not killed:
                raise subprocess.TimeoutExpired(["dummy.exe"], timeout)
            return ("", "")

        def kill(self):
            killed.append(True)
            self.returncode = 1

    with pytest.raises(subprocess.TimeoutExpired):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            timeout=1.0,
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=lambda argv, **kw: FakeProcess(),
        )

    assert killed == [True]
    assert any(e[0] == "ResumeThread" for e in log)
    assert ("CloseHandle", job_handle) in log
    assert not any(e[0] == "TerminateJobObject" for e in log)


def test_win32_process_tree_job_creation_and_assignment_error_cleanup():
    # 1. CreateJobObjectW failure raises OSError without leaking.
    fake, log, last_error, _ = _make_fake_kernel32(job_handle=0)
    last_error[0] = _os_compat.ERROR_ACCESS_DENIED
    with pytest.raises(OSError):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=lambda *a, **kw: None,
        )

    # 2. SetInformationJobObject failure closes job handle before raising.
    fake, log, last_error, handles = _make_fake_kernel32(set_info_result=0)
    last_error[0] = _os_compat.ERROR_INVALID_HANDLE
    with pytest.raises(OSError):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=lambda *a, **kw: None,
        )
    assert ("CloseHandle", handles[0]) in log

    # 3. Non-5 AssignProcessToJobObject failure terminates suspended child and closes job handle.
    fake, log, last_error, handles = _make_fake_kernel32(
        assign_result=0,
        assign_error=_os_compat.ERROR_INVALID_HANDLE,
    )
    killed = []

    class FakeProc:
        pid = 4242
        _handle = handles[1]
        returncode = None
        stdin = stdout = stderr = None

        def kill(self):
            killed.append(True)

        def wait(self, timeout=None):
            return 1

    with pytest.raises(OSError):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=lambda *a, **kw: FakeProc(),
        )
    assert killed == [True]
    assert ("TerminateJobObject", handles[0], 1) in log
    assert ("CloseHandle", handles[0]) in log


def test_drain_process_does_not_block_on_alive_reader_thread_and_closes_stdin():
    import threading

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(2.5)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    reader = threading.Thread(target=proc.stdout.read, daemon=True)
    reader.start()
    proc.stdout_thread = reader
    time.sleep(0.05)

    def fake_communicate(timeout=None):
        raise subprocess.TimeoutExpired(proc.args, timeout)

    proc.communicate = fake_communicate
    started = time.monotonic()
    try:
        _os_compat._drain_process(proc, drain_timeout=0.05)
        elapsed = time.monotonic() - started
        assert elapsed < 1.5, f"_drain_process blocked for {elapsed:.2f}s on alive reader thread"
        assert proc.stdin.closed
        assert not proc.stdout.closed
        assert proc.stderr.closed
    finally:
        proc.kill()
        proc.wait(timeout=5.0)
        reader.join(timeout=2.0)
        if not proc.stdout.closed:
            proc.stdout.close()


def test_win32_spawn_resume_failure_and_pipe_cleanup():
    # 1. Thread32First failure fails fast, kills child, closes pipes and job handle.
    fake, log, last_error, handles = _make_fake_kernel32()
    fake.Thread32First = lambda h_snap, entry_ptr: (last_error.__setitem__(0, _os_compat.ERROR_INVALID_HANDLE), 0)[1]

    class FakeStream:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeProc:
        def __init__(self):
            self.pid = 4242
            self._handle = handles[1]
            self.returncode = None
            self.stdin = FakeStream()
            self.stdout = FakeStream()
            self.stderr = FakeStream()
            self.killed = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = 1

        def wait(self, timeout=None):
            return 1

    proc_holder = []

    def make_proc(*a, **kw):
        p = FakeProc()
        proc_holder.append(p)
        return p

    with pytest.raises(OSError):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            platform="win32",
            kernel32=fake,
            get_last_error=lambda: last_error[0],
            set_last_error=lambda c: last_error.__setitem__(0, c),
            popen=make_proc,
        )
    p = proc_holder[0]
    assert p.killed
    assert p.stdin.closed and p.stdout.closed and p.stderr.closed
    assert ("CloseHandle", handles[0]) in log

    # 2. Zero matching threads for an alive process fails fast instead of leaving it suspended.
    fake2, log2, last_error2, handles2 = _make_fake_kernel32()

    def wrong_pid_first(h_snap, entry_ptr):
        entry = entry_ptr._obj
        entry.th32OwnerProcessID = 99999
        entry.th32ThreadID = 9001
        return 1

    fake2.Thread32First = wrong_pid_first
    proc_holder2 = []

    def make_proc2(*a, **kw):
        p2 = FakeProc()
        p2._handle = handles2[1]
        proc_holder2.append(p2)
        return p2

    with pytest.raises(OSError):
        _os_compat.run_process_tree(
            ["dummy.exe"],
            platform="win32",
            kernel32=fake2,
            get_last_error=lambda: last_error2[0],
            set_last_error=lambda c: last_error2.__setitem__(0, c),
            popen=make_proc2,
        )
    p2 = proc_holder2[0]
    assert p2.killed
    assert p2.stdin.closed and p2.stdout.closed and p2.stderr.closed
    assert ("CloseHandle", handles2[0]) in log2


def test_real_llm_run_json_kills_grandchild_and_pipe_on_timeout(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "provider.py"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "pid_file = pathlib.Path(sys.argv[1])\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "                         stdout=sys.stdout, stderr=sys.stderr)\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    started = time.monotonic()
    with pytest.raises(llm.LLMError, match="timed out"):
        llm.run_json([sys.executable, str(script), str(pid_file)], {"hello": "world"}, timeout=0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    grandchild_pid = int(_wait_for_file(pid_file))
    _wait_for_exit(grandchild_pid, timeout=5.0)


def test_real_llm_run_json_success_and_missing_binary(tmp_path):
    script = tmp_path / "ok.py"
    script.write_text(
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "print(json.dumps({'echo': data['x']}))\n",
        encoding="utf-8",
    )
    value, elapsed = llm.run_json([sys.executable, str(script)], {"x": 42}, timeout=5.0)
    assert value == {"echo": 42}
    assert elapsed >= 0.0

    with pytest.raises(llm.LLMError, match="could not start"):
        llm.run_json([str(tmp_path / "does-not-exist-binary")], {"x": 1}, timeout=1.0)


def test_real_run_process_tree_graceful_timeout_kills_grandchild(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "sleeper.py"
    script.write_text(
        "import pathlib, signal, subprocess, sys, time\n"
        "if hasattr(signal, 'SIGTERM'):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pid_file = pathlib.Path(sys.argv[1])\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "                         stdout=sys.stdout, stderr=sys.stderr)\n"
        "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _os_compat.run_process_tree(
            [sys.executable, str(script), str(pid_file)],
            timeout=0.3,
            graceful_timeout=0.1,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    grandchild_pid = int(_wait_for_file(pid_file))
    _wait_for_exit(grandchild_pid, timeout=5.0)
