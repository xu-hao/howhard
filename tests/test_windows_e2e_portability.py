"""Native Windows portability, scripts, and end-to-end synthetic CLI checks (#244)."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from howhard import llm

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verify_wheel_venv_executable_layout_posix_and_win32(tmp_path):
    mod = _load_script_module("howhard_verify_wheel_244", "scripts/verify-wheel.py")
    venv = tmp_path / "venv"
    assert mod.venv_executable(venv, "python", platform="win32") == venv / "Scripts" / "python.exe"
    assert mod.venv_executable(venv, "howhard", platform="win32") == venv / "Scripts" / "howhard.exe"
    assert mod.venv_executable(venv, "python", platform="linux") == venv / "bin" / "python"
    assert mod.venv_executable(venv, "howhard", platform="linux") == venv / "bin" / "howhard"


def test_verify_wheel_isolated_env_isolates_windows_and_posix_without_host_leaks(tmp_path):
    mod = _load_script_module("howhard_verify_wheel_env_244", "scripts/verify-wheel.py")
    win_root = tmp_path / "win-wheel"
    win_root.mkdir()
    fake_win_env = {
        "PATH": r"C:\Windows\System32;C:\Python312",
        "PYTHONPATH": r"C:\repo\src",
        "HOWHARD_LLM": "bad",
        "HOWHARD_LLM_COMMAND": '["echo"]',
        "HOWHARD_STATE_DIR": r"C:\host-store",
        "USERPROFILE": r"C:\Users\RealUser",
        "APPDATA": r"C:\Users\RealUser\AppData\Roaming",
        "LOCALAPPDATA": r"C:\Users\RealUser\AppData\Local",
        "LocalAppData": r"C:\Users\RealUser\AppData\Local-MixedCase",
        "TEMP": r"C:\Users\RealUser\AppData\Local\Temp",
        "TMP": r"C:\Users\RealUser\AppData\Local\Temp",
        "HOME": r"C:\Users\RealUser",
        "XDG_CONFIG_HOME": r"C:\Users\RealUser\.config",
        "SYSTEMROOT": r"C:\Windows",
        "WINDIR": r"C:\Windows",
        "COMSPEC": r"C:\Windows\System32\cmd.exe",
        "PATHEXT": ".COM;.EXE;.BAT;.CMD",
    }
    win_iso = mod.isolated_wheel_env(win_root, base_env=fake_win_env, platform="win32")
    for removed in ("PYTHONPATH", "HOWHARD_LLM", "HOWHARD_LLM_COMMAND", "HOWHARD_STATE_DIR", "XDG_CONFIG_HOME", "LocalAppData"):
        assert removed not in win_iso
    for preserved in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
        assert win_iso[preserved] == fake_win_env[preserved]
    for isolated_key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "HOME", "TMPDIR"):
        target = Path(win_iso[isolated_key])
        assert target.is_dir()
        assert target.is_relative_to(win_root)

    posix_root = tmp_path / "posix-wheel"
    posix_root.mkdir()
    fake_posix_env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": "/repo/src",
        "HOWHARD_LLM": "bad",
        "HOWHARD_LLM_COMMAND": '["echo"]',
        "HOWHARD_STATE_DIR": "/example-home/user/.local/state/howhard",
        "HOME": "/example-home/user",
        "TMPDIR": "/tmp",
        "XDG_CONFIG_HOME": "/example-home/user/.config",
        "XDG_STATE_HOME": "/example-home/user/.local/state",
    }
    posix_iso = mod.isolated_wheel_env(posix_root, base_env=fake_posix_env, platform="linux")
    for removed in ("PYTHONPATH", "HOWHARD_LLM", "HOWHARD_LLM_COMMAND", "HOWHARD_STATE_DIR"):
        assert removed not in posix_iso
    for isolated_key in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        target = Path(posix_iso[isolated_key])
        assert target.is_dir()
        assert target.is_relative_to(posix_root)


def test_verify_wheel_archive_checks_honest_win32_without_weakening_posix():
    mod = _load_script_module("howhard_verify_wheel_archive_244", "scripts/verify-wheel.py")
    Entry = mod.ArchiveEntry
    tracked_exec = mod.EXECUTABLE
    tracked_reg = mod.REGULAR
    tracked_link = Entry(0o755, "symlink", "AGENTS.md")

    # Tracked 100755 script: POSIX requires 0755; Win32 accepts 0644 or 0755, still refuses 0600/0700/setgid.
    assert mod.archive_member_matches(Entry(0o755, "file"), tracked_exec, platform="linux")
    assert not mod.archive_member_matches(Entry(0o644, "file"), tracked_exec, platform="linux")
    assert mod.archive_member_matches(Entry(0o644, "file"), tracked_exec, platform="win32")
    assert mod.archive_member_matches(Entry(0o755, "file"), tracked_exec, platform="win32")
    for bad_mode in (0o600, 0o700, 0o2644, 0o2755):
        assert not mod.archive_member_matches(Entry(bad_mode, "file"), tracked_exec, platform="win32")

    # Tracked 100644 regular file: unexpected execute and private modes remain refused on BOTH platforms.
    assert mod.archive_member_matches(Entry(0o644, "file"), tracked_reg, platform="win32")
    for bad_mode in (0o755, 0o600, 0o2644):
        assert not mod.archive_member_matches(Entry(bad_mode, "file"), tracked_reg, platform="linux")
        assert not mod.archive_member_matches(Entry(bad_mode, "file"), tracked_reg, platform="win32")

    # Tracked 120000 symlink: POSIX requires exact 0755 symlink; Win32 accepts 0644/0755 symlink with matching target
    # or 0644 plain file whose exact bytes equal the symlink target, refusing wrong target/content/mode.
    assert mod.archive_member_matches(Entry(0o755, "symlink", "AGENTS.md"), tracked_link, platform="linux")
    assert not mod.archive_member_matches(Entry(0o644, "symlink", "AGENTS.md"), tracked_link, platform="linux")
    assert not mod.archive_member_matches(
        Entry(0o644, "file"), tracked_link, platform="linux", read_bytes=lambda: b"AGENTS.md",
    )
    assert mod.archive_member_matches(Entry(0o755, "symlink", "AGENTS.md"), tracked_link, platform="win32")
    assert mod.archive_member_matches(Entry(0o644, "symlink", "AGENTS.md"), tracked_link, platform="win32")
    assert not mod.archive_member_matches(Entry(0o755, "symlink", "OTHER.md"), tracked_link, platform="win32")
    assert not mod.archive_member_matches(Entry(0o600, "symlink", "AGENTS.md"), tracked_link, platform="win32")
    assert mod.archive_member_matches(
        Entry(0o644, "file"), tracked_link, platform="win32", read_bytes=lambda: b"AGENTS.md",
    )
    assert not mod.archive_member_matches(
        Entry(0o644, "file"), tracked_link, platform="win32", read_bytes=lambda: b"OTHER.md",
    )
    assert not mod.archive_member_matches(
        Entry(0o644, "file"), tracked_link, platform="win32", read_bytes=lambda: b"",
    )
    assert not mod.archive_member_matches(
        Entry(0o755, "file"), tracked_link, platform="win32", read_bytes=lambda: b"AGENTS.md",
    )
    assert not mod.archive_member_matches(
        Entry(0o600, "file"), tracked_link, platform="win32", read_bytes=lambda: b"AGENTS.md",
    )

    # Untracked paths and non-regular types are refused everywhere.
    assert not mod.archive_member_matches(Entry(0o644, "file"), None, platform="win32")
    assert not mod.archive_member_matches(Entry(0o644, "unsupported type"), tracked_reg, platform="win32")


def test_verify_wheel_uses_raw_zip_orig_filename_to_catch_windows_backslashes(tmp_path):
    """CPython's ZipInfo.__init__ normalizes '\\' to '/' on Windows; wheel_entries must inspect orig_filename."""
    import stat
    import zipfile

    mod = _load_script_module("howhard_verify_wheel_zip_orig_244", "scripts/verify-wheel.py")
    # Simulate what CPython on Windows produces when reading a ZIP with a literal backslash entry:
    # orig_filename retains "howhard\\evil.py" while filename was rewritten to "howhard/evil.py".
    info = zipfile.ZipInfo("howhard/evil.py")
    info.orig_filename = "howhard\\evil.py"
    info.external_attr = (stat.S_IFREG | 0o644) << 16

    class FakeArchive:
        def infolist(self):
            return [info]

        def read(self, member):
            return b""

    names = [name for name, _, _ in mod.wheel_entries(FakeArchive())]
    assert names == ["howhard\\evil.py"]
    with pytest.raises(AssertionError, match=r"howhard\\evil\.py.*normalized relative POSIX path"):
        mod.assert_archive_members(
            tmp_path / "fixture.whl",
            mod.wheel_entries(FakeArchive()),
            lambda name, _: mod.REGULAR if name == "howhard/evil.py" else None,
            platform="win32",
        )
    # Null-byte smuggling in orig_filename is also rejected.
    assert not mod.is_normalized_relative_posix_path("howhard/evil.py\x00.txt", is_directory=False)


def test_check_plugins_static_manifests_and_claude_md_posix_vs_win32(tmp_path):
    mod = _load_script_module("howhard_check_plugins_244", "scripts/check-plugins.py")

    # CLAUDE.md check: plain file accepted only on win32 when content matches AGENTS.md; POSIX requires symlink.
    repo_plain = tmp_path / "plain"
    repo_plain.mkdir()
    (repo_plain / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    (repo_plain / "CLAUDE.md").write_text("AGENTS.md", encoding="utf-8")
    mod.check_claude_md(repo_plain, platform="win32")
    with pytest.raises(AssertionError, match="symlink"):
        mod.check_claude_md(repo_plain, platform="linux")

    (repo_plain / "CLAUDE.md").write_text("WRONG.md", encoding="utf-8")
    with pytest.raises(AssertionError, match="AGENTS.md"):
        mod.check_claude_md(repo_plain, platform="win32")

    # --manifests-only succeeds cleanly with empty PATH (no claude/agy clients).
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = {**os.environ, "PATH": str(empty_bin)}
    ok = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check-plugins.py"), "--manifests-only"],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "manifests-only" in ok.stdout.lower() or "host-specific" in ok.stdout.lower()

    # Default invocation (without --manifests-only) fails loudly when claude/agy are missing.
    missing = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check-plugins.py")],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )
    assert missing.returncode != 0
    assert "claude" in (missing.stdout + missing.stderr).lower()


def test_evidence_similarity_imports_without_fcntl():
    code = (
        "import sys; "
        "sys.modules['fcntl'] = None; "
        "import test_evidence_similarity; "
        "assert sys.modules['fcntl'] is None"
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_llm_run_json_decodes_utf8_and_wraps_invalid_utf8_as_llm_error(tmp_path):
    utf8_script = tmp_path / "utf8_provider.py"
    utf8_script.write_text(
        "import json, sys\n"
        "sys.stdin.read()\n"
        "payload = json.dumps({'reason': 'Preserve \\u03c4-ordering \\u2014 \\u5de5\\u5177'}, ensure_ascii=False)\n"
        "sys.stdout.buffer.write(payload.encode('utf-8') + b'\\n')\n",
        encoding="utf-8",
    )
    data, _ = llm.run_json([sys.executable, str(utf8_script)], {"ping": 1}, timeout=10.0)
    assert data == {"reason": "Preserve τ-ordering — 工具"}

    bad_utf8_script = tmp_path / "bad_utf8_provider.py"
    bad_utf8_script.write_text(
        "import sys\n"
        "sys.stdin.read()\n"
        "sys.stdout.buffer.write(b'{\"reason\": \"\\xff\\xfe\"}\\n')\n",
        encoding="utf-8",
    )
    with pytest.raises(llm.LLMError, match="invalid JSON"):
        llm.run_json([sys.executable, str(bad_utf8_script)], {"ping": 1}, timeout=10.0)


def test_isolated_cli_synthetic_e2e_import_route_record_and_learn(tmp_path):
    """Exercise isolated CLI import, paths, context, retrieve, decide, observe, usage, and memory learning."""
    mod = _load_script_module("howhard_verify_wheel_e2e_244", "scripts/verify-wheel.py")
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("# e2e\n\nSynthetic project for cross-platform CLI smoke.\n", encoding="utf-8", newline="\n")

    env = mod.isolated_wheel_env(tmp_path / "iso")
    env["PYTHONPATH"] = str(ROOT / "src")

    def cli(*args):
        result = subprocess.run(
            [sys.executable, "-m", "howhard", *args],
            cwd=project,
            env=env,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, f"howhard {args} failed:\n{result.stdout}\n{result.stderr}"
        return json.loads(result.stdout)

    paths = cli("paths", "--json")
    assert Path(paths["project_root"]).resolve() == project.resolve()
    assert Path(paths["state_root"]).resolve() == (project / ".howhard").resolve()

    inventory = tmp_path / "candidates.json"
    inventory.write_text(
        json.dumps([{"model": "synthetic-e2e-model", "effort": "high", "usd_per_mtok": 1.0}]),
        encoding="utf-8",
        newline="\n",
    )
    prepared = cli("context", "bookkeeping", "--candidates", str(inventory), "--text", "Repair rollback check", "--json")
    assert prepared["stage"] == "filter"

    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps([{"tool": "project.read", "path": "README.md"}]), encoding="utf-8", newline="\n")
    retrieved = cli("retrieve", prepared["request_id"], "--file", str(queries), "--json")
    assert retrieved["request"]["retrieval"][-1]["request"]["tool"] == "project.read"

    order = [c["key"] for c in retrieved["baseline_request"]["cells"]]
    filter_file = tmp_path / "filter.json"
    filter_file.write_text(
        json.dumps({"filter": {"P_clear": {key: 0.9 for key in order}}, "memory_filters": [], "reason": "synthetic filter"}),
        encoding="utf-8",
        newline="\n",
    )
    forecast_stage = cli("decide", retrieved["request_id"], "--file", str(filter_file), "--json")
    assert forecast_stage["stage"] == "forecast"

    forecasts = [
        {"family": c["family"], "effort": c["effort"], "clean": 0.9, "loud": 0.08, "silent": 0.02, "tokens": 1200, "seconds": 12}
        for c in forecast_stage["baseline_request"]["cells"]
    ]
    forecast_file = tmp_path / "forecast.json"
    forecast_file.write_text(
        json.dumps({"forecasts": forecasts, "memory_forecasts": [], "reason": "synthetic forecast"}),
        encoding="utf-8",
        newline="\n",
    )
    picked = cli("decide", forecast_stage["request_id"], "--file", str(forecast_file), "--seed", "7", "--json")
    assert picked["chosen"]["model"] == "synthetic-e2e-model"

    observed = cli("observe", picked["decision_id"], "clean", "--id", "e2e-run-1", "--json")
    assert observed["observed"]["id"] == "e2e-run-1"

    events = tmp_path / "owned-events.jsonl"
    events.write_text(
        json.dumps({"type": "thread.started", "thread_id": "e2e-session"}) + "\n"
        + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 200, "cached_input_tokens": 50, "output_tokens": 40}}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({
            "format": "howhard-usage-manifest-v1",
            "execution_id": "e2e-run-1",
            "host_version": "0.174.0",
            "adapter": "codex-exec-v1",
            "source": str(events),
            "session_id": "e2e-session",
            "scope": "self",
            "start": 0,
            "end": events.stat().st_size,
            "completed": True,
            "provider": "fixture",
            "model": "synthetic-e2e-model",
            "service_tier": None,
        }),
        encoding="utf-8",
        newline="\n",
    )
    collected = cli("usage", "collect", "--manifest", str(manifest), "--json")
    assert collected["status"] == "complete" and collected["segments"][0]["reported_tokens"] == 240
    cli("usage", "attach", "e2e-run-1", "--manifest", str(manifest), "--id", "e2e-usage-1", "--json")
    effective = cli("evidence", "e2e-run-1", "--json")
    assert effective["tokens"] == 240 and effective["outcome"] == "clean"

    learn_ctx = cli("memory", "learn-context", "e2e-run-1", "--json")
    writer_file = tmp_path / "writer.json"
    writer_file.write_text(
        json.dumps({
            "operations": [
                {
                    "op": "add",
                    "title": "Rollback boundary check",
                    "body": "Verify rollback boundary with synthetic fixture inputs.",
                    "evidence_ids": ["e2e-run-1"],
                }
            ],
            "reason": "synthetic learning fixture",
        }),
        encoding="utf-8",
        newline="\n",
    )
    learned = cli(
        "memory", "learn", "e2e-run-1",
        "--file", str(writer_file),
        "--expected-revision", str(learn_ctx["memory_revision"]),
        "--event-key", learn_ctx["event_key"],
        "--json",
    )
    assert learned["status"] == "updated"
    memories = cli("memory", "list", "--json")["memories"]
    assert [m["title"] for m in memories] == ["Rollback boundary check"]

    stats = cli("report", "--json")
    assert stats["runs"] == 1 and stats["outcomes"]["clean"] == 1
