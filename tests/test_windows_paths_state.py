"""Behavioral tests for Windows state roots, scratch-path normalization, and OS hardening (#243)."""

from copy import deepcopy
import errno
import io
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys

import pytest

from howhard import Engine, WriteDependencyError, load_config
from howhard.accounting import collect
from howhard.cli import main
from howhard.context import capture_project
from howhard.prototypes import canonical_task_text, synthesize_representative
from howhard.report import report
from howhard import payload_store, state, storage, writes
from howhard.validation import HowHardError
from test_dynamic_prototypes import SpyLLM, TopicSimilarityDouble
from test_execution_accounting import codex_events


CANDIDATES = [
    {"model": "fixture/fast", "effort": "medium", "usd_per_mtok": 0.4},
    {"model": "fixture/strong", "effort": "high", "usd_per_mtok": 1.2},
]


def _git(directory, *args):
    subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True)


@pytest.mark.parametrize(
    "raw_prompt,expected_fragment",
    [
        # POSIX /var/tmp and /tmp must remain unchanged.
        (
            "You are the assigned leaf worker for issue #243: Repair rollback boundary "
            "after commit 86ec46a1a75f963b in /var/tmp/howhard-243-wt/scratch.json",
            "Repair rollback boundary after commit in",
        ),
        (
            "Repair rollback boundary regression from #987 in /tmp/repro-987.log",
            "Repair rollback boundary regression from in",
        ),
        # Windows %TEMP%, %TMP%, %LOCALAPPDATA%\Temp, PowerShell $env:TEMP (mixed case & slashes).
        (
            r"Repair rollback boundary in %TEMP%\howhard-243\scratch.json",
            "Repair rollback boundary in",
        ),
        (
            "Repair rollback boundary in %temp%/howhard-243/ユニコード.json",
            "Repair rollback boundary in",
        ),
        (
            r"Repair rollback boundary in %TMP%\repro.log and $env:TEMP\trace.jsonl",
            "Repair rollback boundary in and",
        ),
        (
            r"Repair rollback boundary in %LOCALAPPDATA%\Temp\howhard-243\out.json",
            "Repair rollback boundary in",
        ),
        # Canonical C:\Users\...\AppData\Local\Temp\... across drive letters, slashes, case,
        # spaces in Windows usernames, 8.3 short names, Unicode, and \\?\ extended prefixes.
        (
            r"Repair rollback boundary in C:\Users\Alice\AppData\Local\Temp\wt-243\task.json",
            "Repair rollback boundary in",
        ),
        (
            "Repair rollback boundary in d:/users/alice/appdata/local/temp/wt-243/task.json",
            "Repair rollback boundary in",
        ),
        (
            r"Repair rollback boundary in C:\Users\Jane Doe\AppData\Local\Temp\wt-243\task.json",
            "Repair rollback boundary in",
        ),
        (
            r"Repair rollback boundary in C:\Users\RUNNER~1\AppData\Local\Temp\wt-243\task.json",
            "Repair rollback boundary in",
        ),
        (
            r"Repair rollback boundary in C:\Users\浩\AppData\Local\Temp\ユニコード\task.json",
            "Repair rollback boundary in",
        ),
        (
            r"Repair rollback boundary in \\?\C:\Users\Jane Doe\AppData\Local\Temp\wt-243\task.json",
            "Repair rollback boundary in",
        ),
        # System / drive temporary roots and quoted scratch paths containing spaces in subpaths.
        (
            r"Repair rollback boundary in C:\Windows\Temp\diag-1.txt and D:\Temp\run.json",
            "Repair rollback boundary in and",
        ),
        (
            'Repair rollback boundary in "C:\\Users\\Jane Doe\\AppData\\Local\\Temp\\my scratch\\repro file.json"',
            'Repair rollback boundary in ""',
        ),
        (
            "Repair rollback boundary in '\\\\?\\D:\\Temp\\space dir\\notes 1.txt'",
            "Repair rollback boundary in ''",
        ),
        (
            "Repair rollback boundary in `%TEMP%\\ユニコード 浩\\task 1.txt`",
            "Repair rollback boundary in ``",
        ),
    ],
)
def test_canonical_task_text_strips_windows_and_posix_scratch_paths(raw_prompt, expected_fragment):
    normalized = canonical_task_text("task", raw_prompt, is_win32=True)
    assert normalized == expected_fragment


def test_canonical_task_text_strips_configured_win32_temp_env_roots(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    # Include a space-containing TEMP nested under AppData\Local\Temp so longer configured
    # roots win over the shorter static AppData\Local\Temp prefix.
    monkeypatch.setenv("TEMP", r"C:\Users\runneradmin\AppData\Local\Temp\Isolated Temp ユニコード")
    monkeypatch.setenv("TMP", r"E:\CI Scratch\Runner Temp")
    monkeypatch.setenv("LOCALAPPDATA", r"G:\Profiles\Jane Doe\LocalData")

    raw = (
        r"Validate state check using C:\Users\runneradmin\AppData\Local\Temp\Isolated Temp ユニコード\job-243\repro.json "
        r"and e:/ci scratch/runner temp/job-12/out.log "
        r"and G:\Profiles\Jane Doe\LocalData\Temp\run.txt and src\howhard\state.py"
    )
    assert canonical_task_text("task", raw) == r"Validate state check using and and and src\howhard\state.py"


@pytest.mark.parametrize(
    "ordinary_path",
    [
        "src/howhard/state.py",
        r"src\howhard\prototypes.py",
        "src/tmp/helper.py",
        "C:/Projects/howhard/tmp/fixture.json",
        r"C:\Projects\howhard\src\howhard\state.py",
        r"C:\Projects\howhard\temp\fixture.json",
        r"D:\Work\My Repo\docs\configuration.md",
        r"C:\Temporary\project\main.py",
        r"C:\Template\app.py",
        r"C:\Users\Alice\AppData\Local\Templates\doc.md",
        r"C:\Users\Alice\AppData\Local\howhard\payloads.sqlite3",
        r"C:\Users\Jane Doe\Projects\howhard\README.md",
    ],
)
def test_ordinary_paths_survive_task_text_normalization(ordinary_path):
    prompt = f"Inspect {ordinary_path} for regressions"
    normalized = canonical_task_text("task", prompt, is_win32=True)
    assert ordinary_path in normalized


def test_warm_prototype_reuses_forecasts_across_windows_and_posix_scratch_variants(tmp_path, monkeypatch):
    from howhard import prototypes
    from functools import partial

    monkeypatch.setattr(prototypes, "canonical_task_text", partial(canonical_task_text, is_win32=True))
    spy = SpyLLM()
    engine = Engine(directory=tmp_path, llm=spy, retrieval=TopicSimilarityDouble())

    cold_prompt = (
        r"You are the assigned leaf worker for issue #243: Repair rollback boundary "
        r"in C:\Users\Jane Doe\AppData\Local\Temp\howhard-243\scratch.json"
    )
    rep = synthesize_representative("task", {"task_text": cold_prompt, "project_context": None})
    assert "AppData" not in rep["representative_task"]
    assert "Jane Doe" not in rep["representative_task"]
    assert "rollback boundary" in rep["representative_task"]

    first = engine.pick("task", cold_prompt, native_candidates=CANDIDATES, seed=7)
    assert len(spy.calls) == 2

    spy.calls.clear()
    for variant in (
        r"Repair rollback boundary in %TEMP%\howhard-999\other.log",
        'Repair rollback boundary in "\\\\?\\D:\\Temp\\my scratch\\repro 2.json"',
        "Repair rollback boundary in /var/tmp/howhard-999/repro.log",
    ):
        warm = engine.pick("task", variant, native_candidates=CANDIDATES, seed=7)
        assert spy.calls == []
        assert warm["chosen"] == first["chosen"]
        assert warm["semantic"]["backend"] == "prototype-materialized"


def test_howhard_state_dir_env_override_and_precedence(tmp_path, monkeypatch, capsys):
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / "README.md").write_text("Project source\n", encoding="utf-8")
    env_store = tmp_path / "env-store"
    cli_store = tmp_path / "cli-store"

    # Empty/whitespace HOWHARD_STATE_DIR fails closed.
    monkeypatch.setenv("HOWHARD_STATE_DIR", "   ")
    with pytest.raises(HowHardError, match="HOWHARD_STATE_DIR"):
        load_config(directory=project_dir)

    # HOWHARD_STATE_DIR overrides default .howhard and explicit howhard.toml default store.
    monkeypatch.setenv("HOWHARD_STATE_DIR", str(env_store))
    monkeypatch.chdir(project_dir)
    assert main(["paths", "--json"]) == 0
    paths = json.loads(capsys.readouterr().out)
    assert Path(paths["project_root"]) == project_dir.resolve()
    assert Path(paths["state_root"]) == env_store.resolve()

    (project_dir / "howhard.toml").write_text('[classes.standard]\nC_loud = 42.0\n', encoding="utf-8")
    cfg_env = load_config(directory=project_dir)
    assert cfg_env.state_root == env_store.resolve()

    # Explicit --state-dir / state_directory overrides HOWHARD_STATE_DIR.
    assert main(["paths", "--state-dir", str(cli_store), "--json"]) == 0
    paths_cli = json.loads(capsys.readouterr().out)
    assert Path(paths_cli["state_root"]) == cli_store.resolve()
    assert Engine(directory=project_dir, state_directory=cli_store).config.state_root == cli_store.resolve()


def test_win32_localappdata_temp_env_expansion_and_user_roots_via_injection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_app = tmp_path / "LocalAppData"
    temp_root = local_app / "Temp"
    user_profile = tmp_path / "UserProfile"
    project_dir = tmp_path / "My Project ユニコード"
    local_app.mkdir()
    temp_root.mkdir()
    user_profile.mkdir()
    project_dir.mkdir()
    (project_dir / "README.md").write_text("Windows project\n", encoding="utf-8")

    # On POSIX, literal %LOCALAPPDATA% is NOT expanded.
    if sys.platform != "win32":
        posix_literal = tmp_path / "%LOCALAPPDATA%" / "posix-store"
        _, posix_store, _, _ = state.roots(project_dir, state_directory=str(posix_literal))
        assert "%LOCALAPPDATA%" in str(posix_store)

    # Under win32 mode, %LOCALAPPDATA% (case-insensitive) and %TEMP% expand in state overrides.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LocalAppData", str(local_app))
    monkeypatch.setenv("TEMP", str(temp_root))
    monkeypatch.setenv("USERPROFILE", str(user_profile))

    engine = Engine(directory=project_dir, state_directory=r"%localappdata%\howhard\stores\proj-ユニコード")
    expected_store = (local_app / "howhard" / "stores" / "proj-ユニコード").resolve()
    assert engine.config.state_root == expected_store
    engine.memory.add("Windows store", "Stored under expanded LOCALAPPDATA")
    assert len(engine.memory.list()) == 1

    assert state.user_state_root() == (local_app / "howhard").resolve()
    monkeypatch.delenv("LocalAppData", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert state.user_state_root() == (user_profile / "AppData" / "Local" / "howhard").resolve()
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))

    scratch = state.scratch_roots()
    assert temp_root.resolve() in scratch


def test_win32_containment_and_git_path_unicode_extended_prefix_injection(tmp_path, monkeypatch):
    # 1. git_path must decode UTF-8 Unicode Git output cleanly even under cp1252 locale and strip \\?\.
    unicode_repo = tmp_path / "ユニコード 浩 Repo"
    unicode_repo.mkdir()
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        # Ensure binary capture (no locale-dependent text=True without utf-8).
        assert not kwargs.get("text") or kwargs.get("encoding") == "utf-8"
        return subprocess.CompletedProcess(argv, 0, stdout=(str(unicode_repo) + "\r\n").encode("utf-8"), stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    resolved = state.git_path(Path("\\\\?\\" + str(unicode_repo)), "--show-toplevel", is_win32=True)
    assert resolved == unicode_repo.resolve()
    c_arg = calls[0][0][calls[0][0].index("-C") + 1]
    assert not c_arg.startswith("\\\\?\\")

    # 2. Win32 case-insensitive, mixed-separator, and \\?\ capture-root containment check.
    from howhard import _os_compat

    assert _os_compat.is_same_or_subpath(r"c:/Users/Jane Doe/Project/sub", r"C:\users\jane doe\project", is_win32=True)
    assert _os_compat.is_same_or_subpath(r"\\?\C:\Users\Jane Doe\Project", r"c:/users/jane doe/project", is_win32=True)
    assert not _os_compat.is_same_or_subpath(r"D:\Users\Jane Doe\Project", r"C:\Users\Jane Doe", is_win32=True)


def test_store_key_and_boundaries_wrap_oserror_in_write_dependency_error(tmp_path, monkeypatch):
    # 1. writes._store_key and writes.current must never leak OSError when stat + realpath + abspath fail.
    target = Path("relative-unreadable-store")

    def fail_stat(p, *a, **kw):
        err = OSError(errno.ENAMETOOLONG, "winerror 206 filename exceeds range")
        err.winerror = 206
        raise err

    def fail_realpath(p, *a, **kw):
        err = OSError(errno.ENAMETOOLONG, "realpath winerror 206")
        err.winerror = 206
        raise err

    def fail_abspath(p):
        raise FileNotFoundError(errno.ENOENT, "cwd unlinked")

    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        m.setattr(os, "stat", fail_stat)
        m.setattr(os.path, "realpath", fail_realpath)
        assert writes.current(r"\\?\C:\VeryLong\Store") is None
        key_ext = writes._store_key(r"\\?\C:\VeryLong\Store")
        assert key_ext[1] == "path" and not key_ext[2].startswith("\\\\?\\")

        m.setattr(os.path, "abspath", fail_abspath)
        assert writes.current(target) is None
        assert writes._store_key(target) == (os.getpid(), "path", "relative-unreadable-store")

    # 2. writes.status() and writes.admit() wrap Path.resolve() OSError in WriteDependencyError.
    bad_store = tmp_path / "unresolvable-store"
    real_resolve = Path.resolve

    def fail_resolve(self, *a, **kw):
        if self == bad_store or self.name == "pending.lock":
            raise PermissionError(errno.EACCES, "resolve denied")
        return real_resolve(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", fail_resolve)
        with pytest.raises(WriteDependencyError):
            writes.status(bad_store)
        with pytest.raises(WriteDependencyError):
            with writes.admit(bad_store, operation="resolve-fail"):
                pytest.fail("must not admit when resolve raises OSError")

    # 3. state.check(), storage.reading(), and storage.locked() wrap Path.exists()/resolve() OSError.
    proj = tmp_path / "proj"
    proj.mkdir()
    engine = Engine(directory=proj)
    cfg = deepcopy(engine.config)

    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", fail_resolve)
        with pytest.raises(WriteDependencyError):
            with storage.reading(cfg):
                pytest.fail("reading must wrap journal lock resolve OSError")
        with pytest.raises(WriteDependencyError):
            with storage.locked(cfg):
                pytest.fail("locked must wrap journal lock resolve OSError")

    real_exists = Path.exists

    def fail_exists(self):
        if self in (cfg.identity_path, cfg.state_root / "store.json"):
            raise PermissionError(errno.EACCES, "exists denied")
        return real_exists(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "exists", fail_exists)
        with pytest.raises(WriteDependencyError):
            state.check(cfg)
        with pytest.raises(WriteDependencyError):
            with storage.reading(cfg):
                pytest.fail("reading must wrap state.check OSError")


def test_cp1252_console_output_and_utf8_audit_files_do_not_fail(tmp_path, monkeypatch):
    project_dir = tmp_path / "ユニコード 浩"
    project_dir.mkdir()
    inv_path = project_dir / "candidates.json"
    inv_path.write_text(json.dumps([{"model": "fixture/null-effort", "effort": None}]), encoding="utf-8")

    # Strict cp1252 stdout/stderr streams must not crash on em-dash '—', Greek 'π', or CJK paths.
    out_buf, err_buf = io.BytesIO(), io.BytesIO()
    cp1252_out = io.TextIOWrapper(out_buf, encoding="cp1252", errors="strict")
    cp1252_err = io.TextIOWrapper(err_buf, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_out)
    monkeypatch.setattr(sys, "stderr", cp1252_err)
    monkeypatch.chdir(project_dir)

    assert main(["pick", "task", "--candidates", str(inv_path), "--seed", "3"]) == 0
    cp1252_out.flush()
    rendered = out_buf.getvalue().decode("cp1252")
    assert "fixture/null-effort" in rendered

    # Error diagnostic containing CJK path on strict cp1252 stderr returns exit code 2 without UnicodeEncodeError.
    missing = project_dir / "missing-ユニコード.json"
    assert main(["pick", "task", "--candidates", str(missing)]) == 2
    cp1252_err.flush()
    err_text = err_buf.getvalue().decode("cp1252")
    assert "howhard:" in err_text

    # report.py must read UTF-8 inference.jsonl and decision-events.jsonl explicitly rather than locale encoding.
    engine = Engine(directory=project_dir)
    inf_path = engine.config.state_root / "inference.jsonl"
    inf_path.write_bytes(
        (
            json.dumps(
                {
                    "request_hash": "a" * 64,
                    "at_utc": "2026-12-29T00:00:00+00:00",
                    "kind": "filter",
                    "phase": "baseline",
                    "status": "completed",
                    "backend": "ユニコード-backend-π",
                    "seconds": 0.1,
                    "cost_usd": 0.0,
                },
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    )
    real_read_text = Path.read_text

    def strict_cp1252_default_read_text(self, encoding=None, errors=None):
        return real_read_text(self, encoding=encoding or "cp1252", errors=errors or "strict")

    monkeypatch.setattr(Path, "read_text", strict_cp1252_default_read_text)
    summary = report(engine)
    assert summary["inference"]["calls"] == 1


def test_accounting_collect_without_o_nonblock_and_with_crlf_utf8_bom_inputs(tmp_path, monkeypatch):
    # 1. Simulate Windows lacking os.O_NONBLOCK and writing CRLF JSONL telemetry.
    if hasattr(os, "O_NONBLOCK"):
        monkeypatch.delattr(os, "O_NONBLOCK")
    events_path = tmp_path / "codex-crlf.jsonl"
    raw_crlf = "\r\n".join(json.dumps(e) for e in codex_events()) + "\r\n"
    events_path.write_bytes(raw_crlf.encode("utf-8"))
    manifest = {
        "format": "howhard-usage-manifest-v1",
        "execution_id": "exec-win",
        "host_version": "0.166.0",
        "adapter": "codex-exec-v1",
        "source": str(events_path),
        "session_id": "session",
        "scope": "self",
        "start": 0,
        "end": events_path.stat().st_size,
        "completed": True,
        "provider": "openai",
        "model": "fixture/fast",
        "service_tier": None,
    }
    envelope = collect(manifest)
    assert envelope["status"] == "complete"
    assert envelope["segments"][0]["reported_tokens"] == 120

    monkeypatch.setattr(sys, "platform", "win32")
    # 2. PowerShell UTF-8 BOM + CRLF in howhard.toml, .howhard-description, README.md, and --text-file.
    bom_proj = tmp_path / "bom-project"
    bom_proj.mkdir()
    (bom_proj / "howhard.toml").write_bytes(b'\xef\xbb\xbfproject = "local"\r\n')
    (bom_proj / ".howhard-description").write_bytes(
        b"\xef\xbb\xbfWindows project description line one.\r\nLine two without CR.\r\n"
    )
    (bom_proj / "README.md").write_bytes(b"# Title\r\n\r\nOpening README paragraph with CRLF.\r\n")
    task_file = bom_proj / "task.txt"
    task_file.write_bytes(b"\xef\xbb\xbfYou are the assigned worker: Repair CRLF handling\r\n")

    cfg = load_config(directory=bom_proj)
    snap = capture_project(cfg)
    assert "\ufeff" not in snap["description"]
    assert "\r" not in snap["description"]
    assert "\r" not in snap["text"]

    engine = Engine(cfg)
    inv_file = bom_proj / "candidates.json"
    inv_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(CANDIDATES).encode("utf-8") + b"\r\n")
    monkeypatch.chdir(bom_proj)
    out_buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out_buf)
    assert (
        main(
            [
                "context",
                "specified-implementation",
                "--text-file",
                str(task_file),
                "--candidates",
                str(inv_file),
                "--json",
            ]
        )
        == 0
    )
    pending = json.loads(out_buf.getvalue())
    assert not pending["request"]["context"]["task_text"].startswith("\ufeff")
    retrieved = engine.retrieve(pending["request_id"], [{"tool": "project.read", "path": "README.md"}])
    read_entry = retrieved["request"]["retrieval"][-1]["result"]
    assert read_entry["path"] == "README.md"
    assert "\r" not in read_entry["text"]


def test_sqlite_ro_uri_and_drive_relative_project_read_guards(tmp_path, monkeypatch):
    from howhard import _os_compat, semantic

    tricky_dir = tmp_path / "ユニコード Space #243"
    tricky_dir.mkdir()
    (tricky_dir / "README.md").write_text("Safe content\n", encoding="utf-8")
    if sys.platform != "win32":
        (tricky_dir / "C:README.md").write_text("Drive-relative trap\n", encoding="utf-8")
    engine = Engine(directory=tricky_dir)
    choice = engine.pick("task", "Repair rollback", native_candidates=CANDIDATES, seed=5)
    assert payload_store.get(engine.config, "decisions", choice["decision_id"]) is not None

    # 1. project.read must refuse Windows drive-relative paths such as 'C:README.md'.
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(HowHardError, match="outside project|excluded"):
        semantic.tool(engine, {"tool": "project.read", "path": "C:README.md"})

    # 2. SQLite read-only URI handles \\?\ extended prefixes, UNC paths, spaces, Unicode, and '#'.
    ext_uri = _os_compat.sqlite_ro_uri(PureWindowsPath(r"\\?\C:\Users\浩\Work #243\payloads.sqlite3"), is_win32=True)
    assert ext_uri.startswith("file:///C:/Users/") and ext_uri.endswith("?mode=ro")
    assert "%3F" not in ext_uri

    unc_uri = _os_compat.sqlite_ro_uri(PureWindowsPath(r"\\?\UNC\fileserver\share\dir a\payloads.sqlite3"), is_win32=True)
    assert unc_uri == "file:////fileserver/share/dir%20a/payloads.sqlite3?mode=ro"


def test_native_filesystem_unicode_spaces_linked_worktrees_isolation_and_exclusion(tmp_path):
    """Real filesystem exercise on both POSIX and native Windows (windows-latest)."""
    base = tmp_path / "Workspace ユニコード 243"
    repo = base / "Primary Repo"
    wt_one = base / "Linked Worktree One"
    wt_two = base / "Linked Worktree Two"
    separate = base / "Separate Project"
    repo.mkdir(parents=True)
    separate.mkdir(parents=True)

    _git(repo, "init", "-q")
    (repo / "README.md").write_text("Primary checkout description.\n", encoding="utf-8")
    (repo / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "init")

    try:
        _git(repo, "worktree", "add", "-qb", "wt-one", str(wt_one))
        _git(repo, "worktree", "add", "-qb", "wt-two", str(wt_two))

        e1 = Engine(directory=wt_one)
        # Exercise forward-slash, mixed-case, and \\?\ extended-prefix access on native Windows.
        wt_two_arg = str(wt_two)
        if sys.platform == "win32":
            raw = str(wt_two.resolve())
            wt_two_arg = "\\\\?\\" + raw[0].lower() + raw[1:].replace("\\", "/")
        e2 = Engine(directory=wt_two_arg)

        assert e1.config.state_root == e2.config.state_root
        assert e1.config.identity_path == e2.config.identity_path
        assert e1.config.project_identity == e2.config.project_identity
        assert e1.config.project_root != e2.config.project_root

        picked = e1.pick("task", "Repair rollback", native_candidates=CANDIDATES, seed=11)
        e1.observe_decision(picked["decision_id"], "clean", id="wt-exec-1", seconds=12.5)
        e2.refresh()
        assert e2.evidence("wt-exec-1")["outcome"] == "clean"

        # Request prepared via \\?\ / mixed-case worktree path reloads cleanly from standard worktree path.
        req_two = e2.prepare("task", "Repair rollback", native_candidates=CANDIDATES)
        e2_plain = Engine(directory=wt_two)
        if req_two["baseline_request"] is None:
            decided = e2_plain.decide(req_two["request_id"], {"memory_filters": [], "reason": "warm"})
        else:
            from conftest import fixture_filter

            decided = e2_plain.decide(req_two["request_id"], fixture_filter(req_two["baseline_request"]))
        assert decided["stage"] == "forecast"

        # Sibling worktree still cannot decide wt_two's request.
        with pytest.raises(HowHardError, match="another worktree"):
            e1.decide(req_two["request_id"], {"memory_filters": [], "reason": "wrong tree"})

        # Separate project refuses claimed shared store without mutating it.
        before_files = {
            p.relative_to(e1.config.state_root): p.read_bytes()
            for p in e1.config.state_root.rglob("*")
            if p.is_file()
        }
        with pytest.raises(HowHardError, match="another project"):
            Engine(directory=separate, state_directory=e1.config.state_root)
        after_files = {
            p.relative_to(e1.config.state_root): p.read_bytes()
            for p in e1.config.state_root.rglob("*")
            if p.is_file()
        }
        assert before_files == after_files

        # Nested custom state directory (and junction on Windows) is excluded from capture and project.read.
        nested_store = separate / "Nested State ユニコード"
        (separate / "README.md").write_text("Separate plain project.\n", encoding="utf-8")
        sep_engine = Engine(directory=separate, state_directory=nested_store)
        (nested_store / "secret.py").write_text("PRIVATE = 1\n", encoding="utf-8")
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(nested_store), str(separate / "junction-alias"))
            alias_rel = "junction-alias/secret.py"
        else:
            (separate / "symlink-alias").symlink_to(nested_store, target_is_directory=True)
            alias_rel = "symlink-alias/secret.py"

        snap = capture_project(sep_engine.config)
        assert snap["parameters"]["files"] == 1
        assert "PRIVATE" not in snap["text"]
        sep_req = sep_engine.prepare("task", "Check exclusion", native_candidates=CANDIDATES)
        for blocked in ("Nested State ユニコード/secret.py", alias_rel):
            with pytest.raises(HowHardError, match="outside|excluded|state"):
                sep_engine.retrieve(sep_req["request_id"], [{"tool": "project.read", "path": blocked}])
    finally:
        for tree in (wt_one, wt_two):
            if tree.exists():
                _git(repo, "worktree", "remove", "--force", str(tree))


def test_native_windows_localappdata_temp_cli_and_directory_move(tmp_path, monkeypatch, capsys):
    """Exercise isolated %LOCALAPPDATA% and %TEMP% roots, CLI overrides, and move survival."""
    fake_local = tmp_path / "Isolated LocalAppData ユニコード"
    fake_temp = tmp_path / "Isolated Temp ユニコード"
    fake_local.mkdir()
    fake_temp.mkdir()

    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
        monkeypatch.setenv("TEMP", str(fake_temp))
        monkeypatch.setenv("TMP", str(fake_temp))
        store_spec = r"%LOCALAPPDATA%\howhard\cli-store"
        scratch_prompt = rf"Repair rollback in {fake_temp}\job-243\repro.json and src\howhard\state.py"
        norm = canonical_task_text("task", scratch_prompt)
        assert "repro.json" not in norm
        assert r"src\howhard\state.py" in norm
        assert state.user_state_root() == (fake_local / "howhard").resolve()
        assert fake_temp.resolve() in state.scratch_roots()
    else:
        store_spec = str(fake_local / "howhard" / "cli-store")

    proj = tmp_path / "Original Plain Project"
    proj.mkdir()
    (proj / "README.md").write_text("Project before move.\n", encoding="utf-8")
    inv_file = fake_temp / "candidates.json"
    inv_file.write_text(json.dumps(CANDIDATES), encoding="utf-8")

    monkeypatch.chdir(proj)
    monkeypatch.setenv("HOWHARD_STATE_DIR", store_spec)
    assert main(["paths", "--json"]) == 0
    reported = json.loads(capsys.readouterr().out)
    assert Path(reported["state_root"]) == (fake_local / "howhard" / "cli-store").resolve()
    monkeypatch.delenv("HOWHARD_STATE_DIR", raising=False)

    # Plain directory default store moves cleanly with the project on rename.
    engine = Engine(directory=proj)
    decision = engine.pick("task", "Repair rollback", native_candidates=CANDIDATES, seed=3)
    engine.observe_decision(decision["decision_id"], "clean", id="before-move", seconds=5.0)
    moved = tmp_path / "Moved Plain Project ユニコード"
    monkeypatch.chdir(tmp_path)
    proj.rename(moved)
    restored = Engine(directory=moved)
    assert restored.config.project_identity == engine.config.project_identity
    assert restored.evidence("before-move")["outcome"] == "clean"


def test_review_r1_config_journal_and_log_win32_env_expansion(tmp_path, monkeypatch):
    """[blocking] load_config() must expand %VAR% and ~ in logs/journal before joining with base."""
    proj = tmp_path / "proj"
    local_app = tmp_path / "LocalApp"
    home_dir = tmp_path / "UserHome"
    proj.mkdir()
    local_app.mkdir()
    home_dir.mkdir()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setenv("USERPROFILE", str(home_dir))

    (proj / "howhard.toml").write_text(
        'project = "local"\n'
        'journal = "%LOCALAPPDATA%\\\\howhard\\\\pending.jsonl"\n'
        '[[logs]]\n'
        'path = "~\\\\howhard\\\\outcomes.jsonl"\n'
        'project = "local"\n',
        encoding="utf-8",
    )
    cfg = load_config(directory=proj)
    assert cfg.path(cfg.data["journal"]).resolve() == (local_app / "howhard" / "pending.jsonl").resolve()
    assert cfg.path(cfg.data["logs"][0]["path"]).resolve() == (home_dir / "howhard" / "outcomes.jsonl").resolve()
    assert not str(cfg.path(cfg.data["journal"])).startswith(str(proj))

    # Duplicate log and journal resolving to the same expanded %LOCALAPPDATA% target must be rejected in load_config.
    dup_proj = tmp_path / "dup-proj"
    dup_proj.mkdir()
    (dup_proj / "howhard.toml").write_text(
        'project = "local"\n'
        'journal = "%LOCALAPPDATA%\\\\howhard\\\\same.jsonl"\n'
        '[[logs]]\n'
        'path = "%localappdata%/howhard/same.jsonl"\n'
        'project = "local"\n',
        encoding="utf-8",
    )
    with pytest.raises(HowHardError, match="distinct"):
        load_config(directory=dup_proj)

    # Simulated Windows drive-letter %LOCALAPPDATA% on POSIX host must also not prepend proj base.
    win_drive_proj = tmp_path / "win-drive-proj"
    win_drive_proj.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Alice\AppData\Local")
    (win_drive_proj / "howhard.toml").write_text(
        'project = "local"\n'
        'journal = "%LOCALAPPDATA%\\\\howhard\\\\pending.jsonl"\n'
        '[[logs]]\n'
        'path = "%LOCALAPPDATA%\\\\howhard\\\\outcomes.jsonl"\n'
        'project = "local"\n',
        encoding="utf-8",
    )
    drive_cfg = load_config(directory=win_drive_proj)
    assert str(win_drive_proj) not in str(drive_cfg.path(drive_cfg.data["journal"]))


def test_review_r1_empty_env_var_fails_closed(tmp_path, monkeypatch):
    """[non-blocking] Empty %VAR% in path expansion must fail closed instead of resolving to drive root."""
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", "")

    with pytest.raises(HowHardError, match="LOCALAPPDATA"):
        load_config(directory=proj, state_directory=r"%LOCALAPPDATA%\howhard")

    monkeypatch.setenv("HOWHARD_STATE_DIR", r"%LOCALAPPDATA%\howhard")
    with pytest.raises(HowHardError, match="LOCALAPPDATA"):
        load_config(directory=proj)


def test_review_r1_crlf_boundary_truncation_at_32770_bytes(tmp_path, monkeypatch):
    """[non-blocking] >= 32770-byte file with CRLF straddling byte 32767 must report truncated=True."""
    from howhard import semantic

    monkeypatch.setattr(sys, "platform", "win32")
    proj = tmp_path / "crlf-trunc"
    proj.mkdir()
    readme = proj / "README.md"
    # 32767 'a' bytes + '\r\n' (bytes 32767..32769) + 'Z' (byte 32769) = 32770 bytes total.
    readme.write_bytes(b"a" * 32767 + b"\r\nZ")
    engine = Engine(directory=proj)
    res = semantic.tool(engine, {"tool": "project.read", "path": "README.md"})
    assert res["truncated"] is True
    assert res["text"] == "a" * 32767 + "\n"

    # Exact 32769-byte file ending with '\r\n' at bytes 32767..32769 has 32768 normalized chars -> truncated=False.
    readme.write_bytes(b"a" * 32767 + b"\r\n")
    engine_exact = Engine(directory=proj)
    res_exact = semantic.tool(engine_exact, {"tool": "project.read", "path": "README.md"})
    assert res_exact["truncated"] is False
    assert res_exact["text"] == "a" * 32767 + "\n"


@pytest.mark.parametrize(
    "raw_prompt,expected",
    [
        ("Inspect file:///tmp/repro.json before fix", "Inspect before fix"),
        ("Inspect file:///var/tmp/wt-243/repro.json before fix", "Inspect before fix"),
        ("Inspect file:///C:/Temp/repro.json before fix", "Inspect before fix"),
        ("Inspect file:///C:/Users/Alice/AppData/Local/Temp/repro.json before fix", "Inspect before fix"),
        ("Check C:\\temp. Next step", "Check . Next step"),
        ("Check %TMP%! Next step", "Check ! Next step"),
        # Ordinary paths with Temp prefix must still survive intact.
        ("Inspect C:\\Temp.bak\\app.py before fix", "Inspect C:\\Temp.bak\\app.py before fix"),
        ("Inspect https://example.com/tmp/spec.md before fix", "Inspect https://example.com/tmp/spec.md before fix"),
    ],
)
def test_review_r1_file_uri_and_bare_root_punctuation_normalization(raw_prompt, expected):
    assert canonical_task_text("task", raw_prompt, is_win32=True) == expected


def test_review_r1_case_sensitive_samefile_and_payload_store_message(tmp_path, monkeypatch):
    """[non-blocking] same_path_text distinguishes case-sensitive directories via samefile; payload_store names junction."""
    from howhard import _os_compat

    dir_a = tmp_path / "WorkTreeA"
    dir_b = tmp_path / "worktreea"
    dir_a.mkdir()
    if not dir_b.exists():
        dir_b.mkdir()
    if not os.path.samefile(dir_a, dir_b):
        assert _os_compat.same_path_text(dir_a, dir_b, is_win32=True) is False
    assert _os_compat.same_path_text(dir_a, dir_a, is_win32=True) is True

    # Simulate distinct file IDs under win32 even on a case-insensitive host.
    with monkeypatch.context() as m:
        m.setattr(os.path, "samefile", lambda a, b: False)
        assert _os_compat.same_path_text(r"C:\Work\TreeA", r"C:\Work\treea", is_win32=True) is False

    # payload_store symlink/junction error message explicitly mentions both symlink and junction.
    proj = tmp_path / "payload-link-proj"
    proj.mkdir()
    cfg = load_config(directory=proj)
    cfg.state_root.mkdir(parents=True, exist_ok=True)
    target_db = tmp_path / "outside.sqlite3"
    target_db.write_bytes(b"")
    monkeypatch.setattr(_os_compat, "is_link_or_junction", lambda p: Path(p).name == "payloads.sqlite3")
    with pytest.raises(HowHardError, match="symlink or junction"):
        payload_store._connect(cfg)




@pytest.mark.skipif(os.name == "nt", reason="POSIX forecast compatibility")
def test_posix_legacy_forecast(tmp_path):
    class ExactMatch(TopicSimilarityDouble):
        def score(self, query, documents):
            return [12.0 if query == document else -18.0 for document in documents]

    spy = SpyLLM()
    engine = Engine(directory=tmp_path, llm=spy, retrieval=ExactMatch())
    engine.pick("task", "Review", native_candidates=CANDIDATES, seed=7)
    spy.calls.clear()
    result = engine.pick("task", "Review ./tmp/index.md", native_candidates=CANDIDATES, seed=7)
    assert result["semantic"]["backend"] == "prototype-materialized"
    assert spy.calls == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX snapshot compatibility")
def test_posix_legacy_snapshot(tmp_path):
    from howhard import semantic
    from howhard.context import digest

    path = tmp_path / "README.md"
    path.write_bytes(b"hello\r\n")
    engine = Engine(directory=tmp_path)
    snapshot = capture_project(engine.config)
    stamps = [["README.md", path.stat().st_size, path.stat().st_mtime_ns]]
    snapshot["fingerprint"] = digest([snapshot["parameters"], "\fREADME.md\nhello\r\n\n\f",
                                      snapshot["revision"], stamps, []])
    result = semantic.tool(engine, {"tool": "project.read", "path": path.name}, project_snapshot=snapshot)
    assert result["text"] == "hello\r\n"


def test_win32_literal_read(tmp_path, monkeypatch):
    from howhard import semantic

    monkeypatch.setenv("USERNAME", "alice")
    project = tmp_path / "%USERNAME%"
    project.mkdir()
    (project / "howhard.toml").write_text('project = "local"', encoding="utf-8")
    for name in ("%USERNAME%.md", "alice.md"):
        (project / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "win32")
    engine = Engine(directory=project)
    assert engine.config.project_root == project
    assert engine.config.state_root == project / ".howhard"
    snapshot = capture_project(engine.config)
    result = semantic.tool(engine, {"tool": "project.read", "path": "%USERNAME%.md"}, project_snapshot=snapshot)
    assert result["text"] == "%USERNAME%.md"


def test_derived_journal_lock_in_literal_store(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("USERNAME", "alice")
    monkeypatch.setenv("STORE", str(tmp_path / "%USERNAME%"))
    (tmp_path / "howhard.toml").write_text(
        '[[logs]]\npath = ".howhard/pending.lock"\nproject = "local"\n', encoding="utf-8"
    )
    with pytest.raises(HowHardError, match="distinct"):
        load_config(directory=tmp_path, state_directory="%STORE%")


def test_explicit_config_path_expands_at_intake(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("CFGDIR", str(tmp_path))
    (tmp_path / "settings.toml").write_text('project = "local"', encoding="utf-8")
    assert load_config("%CFGDIR%/settings.toml").data["project"] == "local"


def test_explicit_journal_path_expands_at_intake(tmp_path, monkeypatch):
    from howhard import _os_compat

    monkeypatch.setattr(_os_compat, "is_win32_platform", lambda override=None: True if override is None else override)
    target = tmp_path / "%USERNAME%"
    monkeypatch.setenv("DEST", str(target))
    monkeypatch.setenv("USERNAME", "alice")
    engine = Engine(directory=tmp_path, journal_path="%DEST%/pending.jsonl")
    expected = target / "pending.jsonl"
    assert engine.config.data["journal"] == str(expected)
    _, blobs = storage.snapshot(engine.config)
    assert blobs[-1][0] == expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX permits carriage returns in filenames")
def test_posix_capture_and_read_preserve_carriage_returns(tmp_path):
    from howhard import semantic
    from howhard.context import project_description

    (tmp_path / "README.md\r").write_bytes(b"# Polar\r\n\r\nPolar expeditions.\r\n")
    (tmp_path / "README.rst").write_bytes(b"Rainforest monitoring measures rainfall.\r\n")
    engine = Engine(directory=tmp_path)
    snapshot = capture_project(engine.config)
    assert "README.md\r\n" in snapshot["text"]
    assert "Rainforest" in project_description(snapshot)
    result = semantic.tool(engine, {"tool": "project.read", "path": "README.rst"})
    assert result["text"] == "Rainforest monitoring measures rainfall.\r\n"


def test_reused_configuration_honors_changed_journal(tmp_path):
    config = Engine(directory=tmp_path, journal_path=tmp_path / "first.jsonl").config
    config.data["journal"] = "second.jsonl"
    engine = Engine(config)
    _, blobs = storage.snapshot(engine.config)
    assert blobs[-1][0] == tmp_path / "second.jsonl"
