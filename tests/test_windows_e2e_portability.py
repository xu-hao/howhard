"""Native Windows portability, scripts, and end-to-end synthetic CLI checks (#244)."""

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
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


def _installs_windows_capable_howhard(line):
    """True when the pip command installs howhard, and only howhard, from a tag that runs on Windows."""
    words = shlex.split(line)
    requirements = words[words.index("install") + 1:] if "install" in words else []
    tag = len(requirements) == 1 and re.fullmatch(
        r"howhard @ git\+https://github\.com/xu-hao/howhard\.git@v([0-9]+)\.([0-9]+)\.([0-9]+)", requirements[0])
    return bool(tag) and tuple(map(int, tag.groups())) >= (7, 4, 0)


_TAGGED = "howhard @ git+https://github.com/xu-hao/howhard.git@v"


@pytest.mark.parametrize("line", [
    f'python -m pip install "{_TAGGED}7.4.0"',
    f'python -m pip install "{_TAGGED}7.4.1"',
    f'python -m pip install "{_TAGGED}7.10.0"',
    f'python -m pip install "{_TAGGED}8.0.0"',
])
def test_windows_install_check_accepts_later_releases(line):
    assert _installs_windows_capable_howhard(line)


@pytest.mark.parametrize("line", [
    'python -m pip install "howhard==7.3.3" --find-links "https://github.com/xu-hao/howhard.git@v7.4.0"',
    f'python -m pip install "howhard==7.3.3" "{_TAGGED}7.4.0"',
    f'python -m pip install "{_TAGGED}7.3.3"',
    f'python -m pip install "{_TAGGED}7.4.0rc1"',
    'python -m pip install "howhard @ git+https://github.com/xu-hao/howhard.git@main"',
    'python -m pip install howhard',
    f'python -m pip install other --find-links "{_TAGGED}7.4.0"',
])
def test_windows_install_check_rejects_other_requirements(line):
    assert not _installs_windows_capable_howhard(line)


@pytest.mark.parametrize("rel", ["README.md", "docs/quickstart.md"])
def test_windows_docs_install_tag_with_windows_support(rel):
    """7.4.0 is the first release that runs on native Windows."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    blocks = re.findall(r"^```powershell\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    commands = [line.split("#", 1)[0] for block in blocks for line in block.splitlines()]
    installs = [line for line in commands if "pip install" in line]
    assert installs, f"{rel} has no PowerShell pip install command"
    for line in installs:
        assert _installs_windows_capable_howhard(line), f"{rel} must install howhard 7.4.0 or later from its tag: {line}"


def test_verify_wheel_rejects_drive_qualified_duplicates_and_case_collisions(tmp_path):
    """Archive validation refuses drive-qualified paths, duplicate members, and case collisions."""
    mod = _load_script_module("howhard_verify_wheel_collisions_244", "scripts/verify-wheel.py")
    Entry = mod.ArchiveEntry

    for bad_path in ("C:/howhard/evil.py", "d:/howhard/evil.py", "C:howhard/evil.py", "c:evil.py", "//server/share/a.py"):
        assert not mod.is_normalized_relative_posix_path(bad_path, is_directory=False), bad_path

    for plat in ("linux", "win32"):
        with pytest.raises(AssertionError, match="normalized relative POSIX path"):
            mod.assert_archive_members(
                tmp_path / "drive.whl",
                [("C:/howhard/worker.py", Entry(0o644, "file"), None)],
                lambda name, _: mod.REGULAR,
                platform=plat,
            )
        with pytest.raises(AssertionError, match="normalized relative POSIX path"):
            mod.assert_archive_members(
                tmp_path / "drive-rel.whl",
                [("C:howhard/worker.py", Entry(0o644, "file"), None)],
                lambda name, _: mod.REGULAR,
                platform=plat,
            )
        with pytest.raises(AssertionError, match="duplicate"):
            mod.assert_archive_members(
                tmp_path / "dup.whl",
                [
                    ("howhard/worker.py", Entry(0o644, "file"), None),
                    ("howhard/worker.py", Entry(0o644, "file"), None),
                ],
                lambda name, _: mod.REGULAR,
                platform=plat,
            )
        with pytest.raises(AssertionError, match="case-insensitive collision"):
            mod.assert_archive_members(
                tmp_path / "case.whl",
                [
                    ("howhard/worker.py", Entry(0o644, "file"), None),
                    ("howhard/Worker.py", Entry(0o644, "file"), None),
                ],
                lambda name, _: mod.REGULAR,
                platform=plat,
            )


def test_verify_wheel_isolates_pip_model_caches_and_venv_at_subprocess_boundary(tmp_path):
    """isolated_wheel_env isolates pip and model caches and venv creation receives the isolated env."""
    mod = _load_script_module("howhard_verify_wheel_pip_iso_244", "scripts/verify-wheel.py")
    poison = tmp_path / "poison-host"
    poison.mkdir()
    poison_env = {
        **os.environ,
        "HOME": str(poison / "home"),
        "USERPROFILE": str(poison / "home"),
        "APPDATA": str(poison / "appdata"),
        "LOCALAPPDATA": str(poison / "localappdata"),
        "XDG_CACHE_HOME": str(poison / "xdg-cache"),
        "XDG_DATA_HOME": str(poison / "xdg-data"),
        "XDG_STATE_HOME": str(poison / "xdg-state"),
        "PIP_CACHE_DIR": str(poison / "pip-cache"),
        "PIP_CONFIG_FILE": str(poison / "pip.conf"),
        "PIP_EXTRA_INDEX_URL": "https://poison.invalid/simple",
        "FASTEMBED_CACHE_PATH": str(poison / "fastembed"),
        "HF_HOME": str(poison / "hf"),
        "HF_HUB_CACHE": str(poison / "hf-hub"),
        "HUGGINGFACE_HUB_CACHE": str(poison / "hf-hub-legacy"),
        "TRANSFORMERS_CACHE": str(poison / "transformers"),
        "SENTENCE_TRANSFORMERS_HOME": str(poison / "st"),
        "TORCH_HOME": str(poison / "torch"),
    }

    for plat in ("linux", "win32"):
        iso_root = tmp_path / f"iso-{plat}"
        iso = mod.isolated_wheel_env(iso_root, base_env=poison_env, platform=plat)
        assert "PIP_EXTRA_INDEX_URL" not in iso
        assert iso["PIP_CONFIG_FILE"] == ("NUL" if plat == "win32" else "/dev/null")
        assert iso["PIP_NO_CACHE_DIR"] == "1"
        assert iso["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"
        for cache_key in (
            "PIP_CACHE_DIR",
            "FASTEMBED_CACHE_PATH",
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "TRANSFORMERS_CACHE",
            "SENTENCE_TRANSFORMERS_HOME",
            "TORCH_HOME",
        ):
            assert cache_key in iso, f"missing {cache_key} for {plat}"
            assert Path(iso[cache_key]).is_relative_to(iso_root), f"{cache_key} leaked outside {iso_root}"
            assert str(poison) not in iso[cache_key]

    # Verify verify-wheel.py passes the isolated env into venv creation as well.
    source_text = (ROOT / "scripts/verify-wheel.py").read_text(encoding="utf-8")
    assert "create_isolated_venv" in source_text

    # Subprocess boundary probe: create a real venv via create_isolated_venv and check child env + zero host writes.
    iso_real = tmp_path / "iso-real"
    env_real = mod.isolated_wheel_env(iso_real, base_env=poison_env)
    venv_dir = tmp_path / "real-venv"
    mod.create_isolated_venv(venv_dir, env_real, cwd=tmp_path)
    py_exe = mod.venv_executable(venv_dir, "python")
    probe = json.loads(subprocess.check_output(
        [
            str(py_exe), "-c",
            "import json, os; print(json.dumps({k: os.environ.get(k) for k in ("
            "'PIP_CACHE_DIR','PIP_CONFIG_FILE','PIP_NO_CACHE_DIR','PIP_EXTRA_INDEX_URL',"
            "'HF_HOME','HF_HUB_CACHE','FASTEMBED_CACHE_PATH','TRANSFORMERS_CACHE','TORCH_HOME')}))",
        ],
        cwd=tmp_path,
        env=env_real,
        text=True,
        encoding="utf-8",
    ))
    assert probe["PIP_EXTRA_INDEX_URL"] is None
    assert probe["PIP_NO_CACHE_DIR"] == "1"
    for key in ("PIP_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "FASTEMBED_CACHE_PATH", "TRANSFORMERS_CACHE", "TORCH_HOME"):
        assert Path(probe[key]).is_relative_to(iso_real)

    # Verify howhard state & retrieval cache lookup inside the isolated env ignores poisoned host dirs
    # and runs paths/context/decide/observe without writing anything under poison-host.
    cli_env = {**env_real, "PYTHONPATH": str(ROOT / "src")}
    cli_proj = tmp_path / "iso-proj"
    cli_proj.mkdir()
    cache_probe = json.loads(subprocess.check_output(
        [
            sys.executable, "-c",
            "import json; from pathlib import Path; from howhard import retrieval, state; "
            "print(json.dumps({"
            "'user_state_root': str(state.user_state_root()), "
            "'fastembed_cache': retrieval._fastembed_local_cache(Path('nonexistent-local')), "
            "'hf_cache': retrieval._hf_prewarmed_cache(Path('nonexistent-local'), 'x/y', 'rev')"
            "}))",
        ],
        cwd=cli_proj,
        env=cli_env,
        text=True,
        encoding="utf-8",
    ))
    assert Path(cache_probe["user_state_root"]).is_relative_to(iso_real)
    assert cache_probe["fastembed_cache"] is not None and Path(cache_probe["fastembed_cache"]).is_relative_to(iso_real)
    assert cache_probe["hf_cache"] is None
    assert str(poison) not in json.dumps(cache_probe)
    assert list(poison.iterdir()) == []


def test_is_link_or_junction_win32_python311_fallback_without_path_is_junction(tmp_path, monkeypatch):
    """is_link_or_junction detects Win32 junctions via os.lstat reparse tags when Path.is_junction is absent (Python 3.11)."""
    from types import SimpleNamespace
    from howhard import _os_compat

    monkeypatch.delattr(Path, "is_junction", raising=False)
    sample = tmp_path / "dir"
    sample.mkdir()

    mount_stat = SimpleNamespace(st_reparse_tag=0xA0000003, st_file_attributes=0x0400)
    symlink_stat = SimpleNamespace(st_reparse_tag=0xA000000C, st_file_attributes=0x0400)
    plain_dir_stat = SimpleNamespace(st_reparse_tag=0, st_file_attributes=0x10)
    cloud_stat = SimpleNamespace(st_reparse_tag=0x9000001A, st_file_attributes=0x0400)

    assert _os_compat.is_link_or_junction(sample, is_win32=True, lstat=lambda p: mount_stat) is True
    assert _os_compat.is_link_or_junction(sample, is_win32=True, lstat=lambda p: symlink_stat) is True
    assert _os_compat.is_link_or_junction(sample, is_win32=True, lstat=lambda p: plain_dir_stat) is False
    assert _os_compat.is_link_or_junction(sample, is_win32=True, lstat=lambda p: cloud_stat) is False
    assert _os_compat.is_link_or_junction(sample, is_win32=False, lstat=lambda p: mount_stat) is False

    if sys.platform == "win32":
        import _winapi
        from howhard import Engine
        from howhard.validation import HowHardError

        target = tmp_path / "real-target"
        target.mkdir()
        junction = tmp_path / "real-junction"
        _winapi.CreateJunction(str(target), str(junction))
        try:
            assert _os_compat.is_link_or_junction(junction) is True
            # Verify migrate-payloads refuses a real Windows junction even without Path.is_junction.
            migrate_mod = _load_script_module("howhard_migrate_311_244", "scripts/migrate-payloads.py")
            proj = tmp_path / "mig-proj"
            engine = Engine(directory=proj)
            dec_junction = engine.config.state_root / "decisions"
            _winapi.CreateJunction(str(target), str(dec_junction))
            try:
                with pytest.raises(HowHardError, match="refusing legacy directory symlink"):
                    migrate_mod.migrate_store(engine.config)
            finally:
                os.rmdir(dec_junction)
        finally:
            os.rmdir(junction)


def test_check_skills_verifies_claude_target_inside_project_contents_and_dangling_removal(tmp_path):
    """scripts/check-skills.py verifies installed Claude skill path/target/contents and catches dangling aliases."""
    import shutil

    mod = _load_script_module("howhard_check_skills_244", "scripts/check-skills.py")
    project = tmp_path / "project"
    agents_skill = project / ".agents" / "skills" / "howhard"
    claude_dir = project / ".claude" / "skills"
    claude_skill = claude_dir / "howhard"
    shutil.copytree(ROOT / "skills" / "howhard", agents_skill)
    claude_dir.mkdir(parents=True)

    # 1. Valid link to .agents/skills/howhard passes.
    used_junction = False
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(agents_skill), str(claude_skill))
        used_junction = True
    else:
        claude_skill.symlink_to(agents_skill, target_is_directory=True)
    try:
        mod.verify_installed_skill(ROOT, project, "howhard")
    finally:
        if used_junction:
            os.rmdir(claude_skill)
        else:
            claude_skill.unlink()

    # 2. Link/junction pointing OUTSIDE the disposable project fails even with matching files!
    outside = tmp_path / "outside-howhard"
    shutil.copytree(ROOT / "skills" / "howhard", outside)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(outside), str(claude_skill))
    else:
        claude_skill.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(AssertionError):
            mod.verify_installed_skill(ROOT, project, "howhard")
    finally:
        if sys.platform == "win32":
            os.rmdir(claude_skill)
        else:
            claude_skill.unlink()

    # 3. Copy under .claude/skills/howhard with tampered file fails on Windows check too.
    shutil.copytree(ROOT / "skills" / "howhard", claude_skill)
    (claude_skill / "SKILL.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        mod.verify_installed_skill(ROOT, project, "howhard", platform="win32")
    shutil.rmtree(claude_skill)

    # 4. Parent-directory escape: .claude/skills itself links/junctions outside project.
    outside_skills = tmp_path / "outside-skills"
    shutil.copytree(ROOT / "skills" / "howhard", outside_skills / "howhard")
    shutil.rmtree(claude_dir)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(outside_skills), str(claude_dir))
    else:
        claude_dir.symlink_to(outside_skills, target_is_directory=True)
    try:
        with pytest.raises(AssertionError):
            mod.verify_installed_skill(ROOT, project, "howhard", platform="win32")
    finally:
        if sys.platform == "win32":
            os.rmdir(claude_dir)
        else:
            claude_dir.unlink()
    claude_dir.mkdir(parents=True)

    # 5. Extra unexpected file in either installed copy fails exact file-set verification.
    shutil.copytree(ROOT / "skills" / "howhard", claude_skill)
    (claude_skill / "unexpected.txt").write_text("extra\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        mod.verify_installed_skill(ROOT, project, "howhard", platform="win32")
    (claude_skill / "unexpected.txt").unlink()
    mod.verify_installed_skill(ROOT, project, "howhard", platform="win32")
    (agents_skill / "unexpected.txt").write_text("extra\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        mod.verify_installed_skill(ROOT, project, "howhard", platform="win32")
    (agents_skill / "unexpected.txt").unlink()
    shutil.rmtree(claude_skill)

    # 6. Dangling alias left after .agents/skills/howhard removal is caught by verify_removed_skill!
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(agents_skill), str(claude_skill))
    else:
        claude_skill.symlink_to(agents_skill, target_is_directory=True)
    shutil.rmtree(agents_skill)
    try:
        with pytest.raises(AssertionError):
            mod.verify_removed_skill(project, "howhard")
    finally:
        if sys.platform == "win32":
            os.rmdir(claude_skill)
        else:
            claude_skill.unlink()
    mod.verify_removed_skill(project, "howhard")


def test_check_plugins_rejects_claude_md_trailing_newline_and_malformed_frontmatter(tmp_path, monkeypatch):
    """scripts/check-plugins.py requires exact Windows CLAUDE.md bytes and rejects malformed YAML frontmatter."""
    import shutil

    mod = _load_script_module("howhard_check_plugins_strict_244", "scripts/check-plugins.py")

    # 1. Windows CLAUDE.md plain-file check requires exact b"AGENTS.md" (no trailing newline).
    repo_nl = tmp_path / "nl"
    repo_nl.mkdir()
    (repo_nl / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    for bad_bytes in (b"AGENTS.md\n", b"AGENTS.md\r\n", b"AGENTS.md ", b"OTHER.md"):
        (repo_nl / "CLAUDE.md").write_bytes(bad_bytes)
        with pytest.raises(AssertionError):
            mod.check_claude_md(repo_nl, platform="win32")
    (repo_nl / "CLAUDE.md").write_bytes(b"AGENTS.md")
    mod.check_claude_md(repo_nl, platform="win32")

    # 2. Malformed YAML frontmatter (unclosed [, {, quotes, empty/null, non-scalar,
    # embedded mapping separators, mixed space+tab indentation, duplicate keys) fails loudly
    # both with PyYAML (when available) and on the stdlib-only fallback path.
    bad_frontmatters = [
        "---\nname: howhard\ndescription: [\n---\nbody\n",
        "---\nname: howhard\ndescription: {\n---\nbody\n",
        "---\nname: howhard\ndescription: []\n---\nbody\n",
        "---\nname: howhard\ndescription: \"unterminated\n---\nbody\n",
        "---\nname: howhard\ndescription: 'unterminated\n---\nbody\n",
        "---\nname: howhard\ndescription: null\n---\nbody\n",
        "---\nname: howhard\ndescription: \"\"\n---\nbody\n",
        "---\nname: howhard\nnot a mapping line\n---\nbody\n",
        "---\nname: howhard\ndescription: valid: invalid\n---\nbody\n",
        "---\nname: howhard\ndescription: valid:\n---\nbody\n",
        "---\nname: howhard\ndescription: valid\n \tcontinuation\n---\nbody\n",
        "---\nname: howhard\ndescription: |\n  line1\n \tline2\n---\nbody\n",
        "---\nname: howhard\ndescription: ok\nname: duplicate\n---\nbody\n",
        "---\nname: howhard\ndescription: true\n---\nbody\n",
    ]
    valid_quoted = tmp_path / "valid-quoted.md"
    valid_quoted.write_text("---\nname: howhard\ndescription: \"valid: quoted\"\n---\nbody\n", encoding="utf-8")

    for use_stdlib_only in (False, True):
        with monkeypatch.context() as m:
            if use_stdlib_only and hasattr(mod, "_YAML_MODULE"):
                m.setattr(mod, "_YAML_MODULE", None)
            for idx, content in enumerate(bad_frontmatters):
                bad_skill = tmp_path / f"bad-{use_stdlib_only}-{idx}.md"
                bad_skill.write_text(content, encoding="utf-8")
                with pytest.raises(AssertionError):
                    mod._parse_frontmatter(bad_skill)
            assert mod._parse_frontmatter(valid_quoted)["description"] == "valid: quoted"
            assert mod._parse_frontmatter(ROOT / "skills/howhard/SKILL.md")["name"] == "howhard"
            assert mod._parse_frontmatter(ROOT / "skills/attribute-failure/SKILL.md")["name"] == "attribute-failure"

    # 3. Subprocess check: --manifests-only --root fails on malformed frontmatter in a disposable checkout.
    bad_checkout = tmp_path / "bad-checkout"
    bad_checkout.mkdir()
    for rel in (
        "src/howhard/__init__.py",
        "plugin.json",
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
        ".antigravity-plugin/plugin.json",
        ".agents/plugins/marketplace.json",
        "AGENTS.md",
        "AGENTS.snippet.md",
    ):
        dst = bad_checkout / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    shutil.copytree(ROOT / "skills", bad_checkout / "skills")
    if sys.platform == "win32":
        (bad_checkout / "CLAUDE.md").write_bytes(b"AGENTS.md")
    else:
        (bad_checkout / "CLAUDE.md").symlink_to("AGENTS.md")

    # Mutate SKILL.md to malformed YAML frontmatter and verify subprocess exits non-zero.
    (bad_checkout / "skills/howhard/SKILL.md").write_text("---\nname: howhard\ndescription: [\n---\nbody\n", encoding="utf-8")
    bad_res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check-plugins.py"), "--manifests-only", "--root", str(bad_checkout)],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
    )
    assert bad_res.returncode != 0, bad_res.stdout + bad_res.stderr

