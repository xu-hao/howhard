"""The root AGENTS.snippet.md at its packaging boundaries (#164).

Builds and renders run on disposable copies under tmp_path, with no network, and doubles
stand in for the native plugin clients.
"""

import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from xml.etree import ElementTree
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SNIPPET = "AGENTS.snippet.md"
SDIST_INPUTS = ("pyproject.toml", "README.md", "LICENSE", SNIPPET, "docs/skills.md")
LINK = re.compile(r"""\]\(\s*<?([^)\s>]+)|\b(?:src|href)\s*=\s*["']([^"']*)|^\s*\[[^\]\n]+\]:\s*<?([^\s>]+)"""
                  r"""|^```\{(?:image|figure|include|literalinclude)\}\s+(\S+)""", re.MULTILINE)


def link_targets(page):
    return ["".join(groups) for groups in LINK.findall(page.read_text(encoding="utf-8"))]


def isolated_environment(tmp_path, **values):
    """An environment whose home and temporary files stay under tmp_path."""
    home, temporary = tmp_path / "home", tmp_path / "tmp"
    home.mkdir(exist_ok=True)
    temporary.mkdir(exist_ok=True)
    if sys.platform == "win32":
        appdata = home / "AppData" / "Roaming"
        localappdata = home / "AppData" / "Local"
        appdata.mkdir(parents=True, exist_ok=True)
        localappdata.mkdir(parents=True, exist_ok=True)
        strip = {
            "PYTHONPATH", "HOWHARD_STATE_DIR", "HOME", "TMPDIR", "TEMP", "TMP",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", *(k.upper() for k in values),
        }
        environment = {
            key: value for key, value in os.environ.items()
            if key.upper() not in strip and not key.upper().startswith("XDG_")
        }
        return {
            **environment,
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(appdata),
            "LOCALAPPDATA": str(localappdata),
            "TEMP": str(temporary),
            "TMP": str(temporary),
            "TMPDIR": str(temporary),
            **values,
        }
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"PYTHONPATH", "HOWHARD_STATE_DIR"} and not key.startswith("XDG_")}
    return {**environment, "HOME": str(home), "TMPDIR": str(temporary), **values}


def run(tmp_path, *command, cwd=None, umask=-1, **values):
    kwargs = {"umask": umask} if umask != -1 else {}
    result = subprocess.run(command, cwd=cwd or tmp_path, env=isolated_environment(tmp_path, **values),
                            text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=120, **kwargs)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def checkout_copy(tmp_path):
    """The packaging inputs alone, so that a build writes nothing into the checkout."""
    source = tmp_path / "source"
    shutil.copytree(ROOT / "src/howhard", source / "src/howhard",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in SDIST_INPUTS:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, source / name)
    return source


def unpacked_sdist(tmp_path, source):
    output, unpacked = tmp_path / "dist", tmp_path / "unpacked"
    run(tmp_path, sys.executable, "-m", "build", "--sdist", "--no-isolation",
        "--outdir", str(output), str(source))
    [sdist] = output.glob("howhard-*.tar.gz")
    with tarfile.open(sdist) as archive:
        archive.extractall(unpacked, filter="data")
    return unpacked / sdist.name.removesuffix(".tar.gz")


def test_readme_links_and_pictures_are_absolute():
    """The README is the PyPI page too, where a relative link or picture leads nowhere."""
    targets = link_targets(ROOT / "README.md")
    assert targets
    assert [target for target in targets if not target.startswith("https://")] == []


def test_source_distribution_pages_link_only_to_files_it_ships(tmp_path):
    if not (ROOT / ".git").exists():
        pytest.skip("Copying the tracked files requires a Git checkout")
    source = tmp_path / "tracked"
    for name in run(tmp_path, "git", "ls-files", "-z", cwd=ROOT).stdout.rstrip("\0").split("\0"):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, source / name)
    distribution = unpacked_sdist(tmp_path, source)
    missing = []
    for page in sorted(distribution.rglob("*.md")):
        for target in link_targets(page):
            path = target.partition("#")[0]
            if path and not re.match(r"[a-z][a-z0-9+.-]*:", path) and not (page.parent / path).exists():
                missing.append(f"{page.relative_to(distribution).as_posix()} -> {target}")
    assert missing == []


def test_source_distribution_ships_the_snippet(tmp_path):
    distribution = unpacked_sdist(tmp_path, checkout_copy(tmp_path))
    assert (distribution / SNIPPET).read_bytes() == (ROOT / SNIPPET).read_bytes()


def test_skills_page_from_the_source_distribution_renders_the_one_snippet(tmp_path):
    pytest.importorskip("sphinx")
    pytest.importorskip("myst_parser")
    source = checkout_copy(tmp_path)
    # A line that exists only in this copy: the page can show it only by reading the file.
    edited = (source / SNIPPET).read_text(encoding="utf-8") + "- Line added by this test.\n"
    (source / SNIPPET).write_text(edited, encoding="utf-8", newline="\n")
    distribution = unpacked_sdist(tmp_path, source)
    configuration, rendered = tmp_path / "configuration", tmp_path / "rendered"
    configuration.mkdir()
    (configuration / "conf.py").write_text(
        'extensions = ["myst_parser"]\nsource_suffix = {".md": "markdown"}\nmaster_doc = "skills"\n',
        encoding="utf-8", newline="\n",
    )
    run(tmp_path, sys.executable, "-m", "sphinx", "-b", "xml", "-c", str(configuration),
        str(distribution / "docs"), str(rendered))
    blocks = [block.text for block in ElementTree.parse(rendered / "skills.xml").iter("literal_block")
              if Path(block.get("source", "")).name == SNIPPET]
    assert [block.rstrip("\n") for block in blocks] == [edited.rstrip("\n")]


def test_strict_antigravity_payload_ships_the_snippet(tmp_path):
    clients, recorded = tmp_path / "bin", tmp_path / "strict-payload.json"
    clients.mkdir()
    # Both doubles accept every validation; the strict JSON one records the payload it saw.
    body = f"""import json, sys
from pathlib import Path
if "--strict" in sys.argv and "--json" in sys.argv:
    payload = Path(sys.argv[3])
    Path({str(recorded)!r}).write_text(json.dumps({{
        path.relative_to(payload).as_posix(): path.read_text(encoding="utf-8")
        for path in payload.rglob("*") if path.is_file()}}), encoding="utf-8")
print(json.dumps({{"findings": [], "components": {{"skills": 2}}}}))
"""
    if sys.platform == "win32":
        helper = clients / "double.py"
        helper.write_text(body, encoding="utf-8", newline="\n")
        for name in ("claude", "agy"):
            (clients / f"{name}.cmd").write_text(
                f'@echo off\r\n"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8",
            )
        system_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        client_path = f"{clients}{os.pathsep}{system_root}\\System32"
    else:
        double = f"#!{sys.executable}\n" + body
        for name in ("claude", "agy"):
            (clients / name).write_text(double, encoding="utf-8", newline="\n")
            (clients / name).chmod(0o755)
        client_path = str(clients)
    run(tmp_path, sys.executable, str(ROOT / "scripts/check-plugins.py"), PATH=client_path)
    payload = json.loads(recorded.read_text(encoding="utf-8"))
    assert payload[SNIPPET] == (ROOT / SNIPPET).read_text(encoding="utf-8")
    assert {".antigravity-plugin/plugin.json", "skills/howhard/SKILL.md",
            "skills/attribute-failure/SKILL.md"} <= set(payload)
    # The payload is the host's own: contributor rules and the portable manifest stay out.
    assert not {"AGENTS.md", "plugin.json"} & set(payload)


def test_verify_wheel_reads_version_from_checkout_not_installed_metadata(tmp_path):
    import importlib.util

    script = ROOT / "scripts/verify-wheel.py"
    source_text = script.read_text(encoding="utf-8")
    assert "importlib.metadata" not in source_text
    spec = importlib.util.spec_from_file_location("howhard_verify_wheel", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake_pkg = tmp_path / "src/howhard"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text('__version__ = "99.88.77"\n', encoding="utf-8")
    assert module.read_checkout_version(tmp_path) == "99.88.77"
    assert module.read_checkout_version(ROOT) == __import__("howhard").__version__


def _write_release_fixture(tmp_path, version="99.88.77"):
    """Create a Git-indexed checkout and matching valid wheel and sdist inputs."""
    metadata = f"howhard-{version}.dist-info"
    sdist_root = f"howhard-{version}"
    wheel_files = {
        "howhard/data/default_config.toml": (0o644, ""),
        "howhard/data/context.toml": (0o644, ""),
        "howhard/data/semantic.toml": (0o644, ""),
        f"{metadata}/METADATA": (0o644, f"Version: {version}\nLicense-Expression: MIT\n"),
        f"{metadata}/licenses/LICENSE": (0o644, "Fixture license text\n"),
        f"{metadata}/entry_points.txt": (0o644, "[console_scripts]\nhowhard = howhard.cli:main\n"),
    }
    manifest = json.dumps({"name": "howhard", "version": version, "license": "MIT"})
    marketplace = json.dumps({"name": "howhard", "plugins": [{"name": "howhard"}]})
    # Give the release check an index independent of the fixture archives' stored modes.
    tracked = {
        "docs/tracked.md": (0o644, ""),
        "scripts/check": (0o755, ""),
        "scripts/migrate-payloads.py": (0o755, ""),
        "src/howhard/__init__.py": (0o644, f'__version__ = "{version}"\n'),
        "src/howhard/worker.py": (0o644, ""),
        "src/howhard/worker-script.py": (0o755, ""),
        "tests/conftest.py": (0o644, ""),
        "tests/fixtures/decision-v10/receipt.json": (0o644, ""),
        "tests/fixtures/decision-v10/outcomes.jsonl": (0o644, ""),
        "tests/fixtures/decision-v10/native-models.json": (0o644, ""),
        "tests/fixtures/decision-v10/make_fixture.py": (0o644, ""),
        "LICENSE": (0o644, "Fixture license text\n"),
        "AGENTS.snippet.md": (0o644, ""),
        "benchmarks/__init__.py": (0o644, ""),
        "benchmarks/rule_retrieval.py": (0o644, ""),
        "benchmarks/bench_rule_retrieval.py": (0o644, ""),
        "benchmarks/rule_cases.json": (0o644, ""),
        "skills/howhard/SKILL.md": (0o644, ""),
        "skills/howhard/references/hosts.md": (0o644, ""),
        "skills/howhard/references/workflow.md": (0o644, ""),
        "skills/howhard/references/accounting.md": (0o644, ""),
        "skills/attribute-failure/SKILL.md": (0o644, ""),
        "plugin.json": (0o644, manifest),
        ".claude-plugin/plugin.json": (0o644, manifest),
        ".antigravity-plugin/plugin.json": (0o644, manifest),
        ".agents/plugins/marketplace.json": (0o644, marketplace),
        ".claude-plugin/marketplace.json": (0o644, marketplace),
    }
    tracked.update({f"src/{name}": (0o644, "") for name in wheel_files if name.startswith("howhard/")})
    for name, (file_mode, content) in tracked.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        if sys.platform != "win32":
            path.chmod(file_mode)
    run(tmp_path, "git", "init", "--quiet", "--template=")
    if sys.platform == "win32":
        (tmp_path / "CLAUDE.md").write_text("docs/tracked.md", encoding="utf-8", newline="\n")
        run(
            tmp_path, "git", "add", "--",
            "src", "docs", "scripts", "tests", "LICENSE", "AGENTS.snippet.md", "benchmarks", "skills",
            "plugin.json", ".claude-plugin", ".antigravity-plugin", ".agents",
        )
        exec_paths = [name for name, (file_mode, _) in tracked.items() if file_mode == 0o755]
        run(tmp_path, "git", "update-index", "--chmod=+x", "--", *exec_paths)
        blob = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            input=b"docs/tracked.md",
            cwd=tmp_path,
            env=isolated_environment(tmp_path),
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8").strip()
        run(tmp_path, "git", "update-index", "--add", "--cacheinfo", f"120000,{blob},CLAUDE.md")
    else:
        (tmp_path / "CLAUDE.md").symlink_to("docs/tracked.md")
        run(
            tmp_path, "git", "-c", "core.filemode=true", "add", "--",
            "src", "docs", "scripts", "tests", "LICENSE", "AGENTS.snippet.md", "benchmarks", "skills",
            "plugin.json", ".claude-plugin", ".antigravity-plugin", ".agents", "CLAUDE.md",
        )
    dist = tmp_path / "dist"
    dist.mkdir()
    return dist / f"howhard-{version}-py3-none-any.whl", dist / f"{sdist_root}.tar.gz", wheel_files, tracked


def _write_valid_sdist(sdist, version, tracked):
    sdist_root = f"howhard-{version}"
    directories = {sdist_root}
    for name in tracked:
        parent = Path(name).parent
        while parent != Path("."):
            directories.add(f"{sdist_root}/{parent.as_posix()}")
            parent = parent.parent
    with tarfile.open(sdist, "w:gz") as archive:
        for directory in sorted(directories):
            info = tarfile.TarInfo(directory)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            archive.addfile(info)
        for name, (file_mode, content) in sorted(tracked.items()):
            data = content.encode("utf-8")
            info = tarfile.TarInfo(f"{sdist_root}/{name}")
            info.type = tarfile.REGTYPE
            info.mode = file_mode
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo(f"{sdist_root}/CLAUDE.md")
        link.type = tarfile.SYMTYPE
        link.mode = 0o755
        link.linkname = "docs/tracked.md"
        archive.addfile(link)
        pkg_info = tarfile.TarInfo(f"{sdist_root}/PKG-INFO")
        pkg_info.type = tarfile.REGTYPE
        pkg_info.mode = 0o644
        archive.addfile(pkg_info, io.BytesIO())


def _write_wheel(wheel, wheel_files, *, extra=None):
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, (file_mode, content) in wheel_files.items():
            info = zipfile.ZipInfo(name)
            info.filename = name
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFREG | file_mode) << 16
            archive.writestr(info, content)
        if extra is not None:
            name, file_mode, member_kind, link_target = extra
            info = zipfile.ZipInfo(name)
            info.filename = name
            info.create_system = 3  # Unix
            type_bits = {
                "file": stat.S_IFREG,
                "directory": stat.S_IFDIR,
                "symlink": stat.S_IFLNK,
                "fifo": stat.S_IFIFO,
            }[member_kind]
            info.external_attr = (type_bits | file_mode) << 16
            archive.writestr(info, "" if link_target is None else link_target)


def test_release_check_accepts_valid_fixture_archives(tmp_path):
    version = "99.88.77"
    wheel, sdist, wheel_files, tracked = _write_release_fixture(tmp_path, version)
    _write_wheel(wheel, wheel_files)
    _write_valid_sdist(sdist, version, tracked)
    run(tmp_path, sys.executable, str(ROOT / "scripts/verify-wheel.py"), "--archives-only")


@pytest.mark.parametrize(
    "artifact, member, mode, member_kind, link_target, expected",
    [
        pytest.param("wheel", "howhard/worker.py", 0o600, "file", None, "0644", id="private-wheel-file"),
        pytest.param("sdist", "howhard-99.88.77/docs/tracked.md", 0o600, "file", None, "0644", id="private-sdist-file"),
        pytest.param("sdist", "howhard-99.88.77/docs", 0o744, "directory", None, "0755", id="private-sdist-directory"),
        pytest.param("wheel", "howhard/worker.py", 0o2644, "file", None, "0644", id="setgid"),
        pytest.param("sdist", "howhard-99.88.77/scripts/check", 0o644, "file", None, "0755", id="missing-execute"),
        pytest.param("wheel", "howhard/worker.py", 0o755, "file", None, "0644", id="unexpected-execute"),
        pytest.param("wheel", "howhard/editor-backup.py", 0o644, "file", None, "a Git-tracked path", id="untracked-wheel"),
        pytest.param("sdist", "howhard-99.88.77/scripts/backup.pyc", 0o644, "file", None, "a Git-tracked path", id="untracked-sdist"),
        pytest.param(
            "sdist", "howhard-99.88.77/CLAUDE.md", 0o755, "symlink", "scripts/check",
            "0755, symlink to 'docs/tracked.md'", id="wrong-symlink-target",
        ),
        pytest.param("wheel", "howhard/pipe", 0o644, "fifo", None, "a Git-tracked path", id="untracked-wheel-fifo"),
        pytest.param("sdist", "howhard-99.88.77/scripts/pipe", 0o644, "fifo", None, "a Git-tracked path", id="untracked-sdist-fifo"),
        pytest.param("wheel", "./howhard/evil.py", 0o644, "file", None, "a normalized relative POSIX path", id="dot-segment-wheel"),
        pytest.param("wheel", "./outside.py", 0o644, "file", None, "a normalized relative POSIX path", id="dot-segment-wheel-outside"),
        pytest.param("wheel", "howhard/../evil.py", 0o644, "file", None, "a normalized relative POSIX path", id="parent-segment-wheel"),
        pytest.param("wheel", "/howhard/evil.py", 0o644, "file", None, "a normalized relative POSIX path", id="absolute-wheel"),
        pytest.param("wheel", "howhard\\evil.py", 0o644, "file", None, "a normalized relative POSIX path", id="backslash-wheel"),
        pytest.param("wheel", "howhard//evil.py", 0o644, "file", None, "a normalized relative POSIX path", id="empty-segment-wheel"),
        pytest.param("wheel", "howhard//", 0o755, "directory", None, "a normalized relative POSIX path", id="empty-segment-wheel-directory"),
        pytest.param("wheel", "./", 0o755, "directory", None, "a normalized relative POSIX path", id="dot-wheel-directory"),
        pytest.param("sdist", "howhard-99.88.77/./docs/tracked.md", 0o644, "file", None, "a normalized relative POSIX path", id="dot-segment-sdist"),
        pytest.param("sdist", "howhard-99.88.77/docs/../scripts/check", 0o755, "file", None, "a normalized relative POSIX path", id="parent-segment-sdist"),
        pytest.param("sdist", "/howhard-99.88.77/docs/tracked.md", 0o644, "file", None, "a normalized relative POSIX path", id="absolute-sdist"),
        pytest.param("sdist", "howhard-99.88.77/docs\\tracked.md", 0o644, "file", None, "a normalized relative POSIX path", id="backslash-sdist"),
        pytest.param("sdist", "howhard-99.88.77/docs//tracked.md", 0o644, "file", None, "a normalized relative POSIX path", id="empty-segment-sdist"),
        pytest.param("sdist", "howhard-99.88.77/docs//", 0o755, "directory", None, "a normalized relative POSIX path", id="empty-segment-sdist-directory"),
    ],
)
def test_release_check_rejects_invalid_archive_members(
    tmp_path, artifact, member, mode, member_kind, link_target, expected,
):
    version = "99.88.77"
    wheel, sdist, wheel_files, tracked = _write_release_fixture(tmp_path, version)

    extra = None
    if artifact == "wheel":
        if member_kind == "file":
            wheel_files[member] = (mode, "")
        else:
            extra = (member, mode, member_kind, link_target)
        if mode == 0o600:
            # One diagnostic must include all offending members.
            wheel_files["howhard/worker-script.py"] = (0o700, "")
        _write_valid_sdist(sdist, version, tracked)
    _write_wheel(wheel, wheel_files, extra=extra)

    if artifact == "sdist":
        # This also omits required sdist contents to verify that member errors come first.
        with tarfile.open(sdist, "w:gz") as archive:
            info = tarfile.TarInfo(member)
            info.type = {
                "file": tarfile.REGTYPE,
                "directory": tarfile.DIRTYPE,
                "symlink": tarfile.SYMTYPE,
                "fifo": tarfile.FIFOTYPE,
            }[member_kind]
            info.mode = mode
            if link_target is not None:
                info.linkname = link_target
            archive.addfile(info)

    cmd = [sys.executable, str(ROOT / "scripts/verify-wheel.py"), "--archives-only"]
    if sys.platform == "win32" and member == "howhard-99.88.77/scripts/check" and mode == 0o644:
        cmd.extend(["--platform", "linux"])
    result = subprocess.run(
        cmd,
        cwd=tmp_path, env=isolated_environment(tmp_path), text=True, encoding="utf-8", errors="replace",
        capture_output=True, timeout=10,
    )
    archive_name = wheel.name if artifact == "wheel" else sdist.name
    if member_kind == "symlink":
        stored = f"{mode:04o}, symlink to {link_target!r}"
    elif member_kind == "fifo":
        stored = f"{mode:04o}, unsupported type"
    else:
        stored = f"{mode:04o}"
    offenders = f"{member} (stored {stored}, expected {expected})"
    if artifact == "wheel" and mode == 0o600:
        offenders += ", howhard/worker-script.py (stored 0700, expected 0755)"
    assert result.returncode != 0, result.stdout + result.stderr
    assert (
        f"AssertionError: Invalid members in {archive_name}: {offenders}"
        in result.stderr.splitlines()
    ), result.stdout + result.stderr


@pytest.mark.parametrize(
    "defect, expected",
    [
        ("wheel-text-missing", "LICENSE is missing from the wheel"),
        ("wheel-text-differs", "LICENSE in the wheel differs from the checkout"),
        ("wheel-metadata", "The wheel metadata does not declare the MIT license"),
        ("sdist-text-missing", "LICENSE is missing from the source distribution"),
        ("plugin.json", "plugin.json does not declare the MIT license"),
        (".claude-plugin/plugin.json", ".claude-plugin/plugin.json does not declare the MIT license"),
        (".antigravity-plugin/plugin.json", ".antigravity-plugin/plugin.json does not declare the MIT license"),
    ],
)
def test_release_check_rejects_archives_without_the_license(tmp_path, defect, expected):
    version = "99.88.77"
    wheel, sdist, wheel_files, tracked = _write_release_fixture(tmp_path, version)
    metadata = f"howhard-{version}.dist-info"
    if defect == "wheel-text-missing":
        del wheel_files[f"{metadata}/licenses/LICENSE"]
    elif defect == "wheel-text-differs":
        wheel_files[f"{metadata}/licenses/LICENSE"] = (0o644, "Another license\n")
    elif defect == "wheel-metadata":
        wheel_files[f"{metadata}/METADATA"] = (0o644, f"Version: {version}\n")
    elif defect == "sdist-text-missing":
        del tracked["LICENSE"]
    else:
        tracked[defect] = (0o644, json.dumps({"name": "howhard", "version": version}))
    _write_wheel(wheel, wheel_files)
    _write_valid_sdist(sdist, version, tracked)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify-wheel.py"), "--archives-only"],
        cwd=tmp_path, env=isolated_environment(tmp_path), text=True, encoding="utf-8", errors="replace",
        capture_output=True, timeout=10,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert f"AssertionError: {expected}" in result.stderr.splitlines(), result.stdout + result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX umask is not supported on Windows")
def test_release_build_matches_git_modes_under_restrictive_umask(tmp_path):
    if not (ROOT / ".git").exists():
        pytest.skip("The committed build fixture requires a Git checkout")
    source = tmp_path / "checkout"
    run(tmp_path, "git", "clone", "--quiet", "--no-local", str(ROOT), str(source), umask=0o077)
    tracked = {}
    listing = run(tmp_path, "git", "ls-files", "-s", "-z", cwd=source).stdout
    for entry in listing.rstrip("\0").split("\0"):
        fields, name = entry.split("\t", 1)
        git_mode = fields.split()[0]
        tracked[name] = 0o755 if git_mode in {"100755", "120000"} else 0o644
        if git_mode != "120000":
            assert stat.S_IMODE((source / name).stat().st_mode) == tracked[name] & 0o700

    run(tmp_path, sys.executable, "-m", "build", "--no-isolation", cwd=source, umask=0o077)
    run(tmp_path, sys.executable, "scripts/verify-wheel.py", "--archives-only", cwd=source, umask=0o077)
    [wheel] = (source / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            expected = tracked[f"src/{info.filename}"] if info.filename.startswith("howhard/") else 0o644
            assert stat.S_IMODE(info.external_attr >> 16) == expected, info.filename
    [sdist] = (source / "dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        for info in archive:
            name = info.name.partition("/")[2]
            expected = 0o755 if info.isdir() else 0o644 if name == "PKG-INFO" else tracked[name]
            assert info.mode == expected, info.name


def test_release_build_and_archive_check_succeed_on_clean_clone(tmp_path):
    if not (ROOT / ".git").exists():
        pytest.skip("The committed build fixture requires a Git checkout")
    source = tmp_path / "checkout"
    run(tmp_path, "git", "clone", "--quiet", "--no-local", str(ROOT), str(source))
    run(tmp_path, sys.executable, "-m", "build", "--no-isolation", cwd=source)
    run(tmp_path, sys.executable, str(ROOT / "scripts/verify-wheel.py"), "--archives-only", cwd=source)
