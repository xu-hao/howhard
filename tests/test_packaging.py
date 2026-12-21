"""The root AGENTS.snippet.md at its packaging boundaries (#164).

Builds and renders run on disposable copies under tmp_path, with no network, and doubles
stand in for the native plugin clients.
"""

import json
import os
from pathlib import Path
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
SDIST_INPUTS = ("pyproject.toml", "README.md", SNIPPET, "docs/skills.md")


def isolated_environment(tmp_path, **values):
    """An environment whose home and temporary files stay under tmp_path."""
    home, temporary = tmp_path / "home", tmp_path / "tmp"
    home.mkdir(exist_ok=True)
    temporary.mkdir(exist_ok=True)
    environment = {key: value for key, value in os.environ.items()
                   if key != "PYTHONPATH" and not key.startswith("XDG_")}
    return {**environment, "HOME": str(home), "TMPDIR": str(temporary), **values}


def run(tmp_path, *command, cwd=None, umask=-1, **values):
    result = subprocess.run(command, cwd=cwd or tmp_path, env=isolated_environment(tmp_path, **values),
                            umask=umask, text=True, capture_output=True, timeout=120)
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


def test_source_distribution_ships_the_snippet(tmp_path):
    distribution = unpacked_sdist(tmp_path, checkout_copy(tmp_path))
    assert (distribution / SNIPPET).read_bytes() == (ROOT / SNIPPET).read_bytes()


def test_skills_page_from_the_source_distribution_renders_the_one_snippet(tmp_path):
    pytest.importorskip("sphinx")
    pytest.importorskip("myst_parser")
    source = checkout_copy(tmp_path)
    # A line that exists only in this copy: the page can show it only by reading the file.
    edited = (source / SNIPPET).read_text(encoding="utf-8") + "- Line added by this test.\n"
    (source / SNIPPET).write_text(edited, encoding="utf-8")
    distribution = unpacked_sdist(tmp_path, source)
    configuration, rendered = tmp_path / "configuration", tmp_path / "rendered"
    configuration.mkdir()
    (configuration / "conf.py").write_text(
        'extensions = ["myst_parser"]\nsource_suffix = {".md": "markdown"}\nmaster_doc = "skills"\n')
    run(tmp_path, sys.executable, "-m", "sphinx", "-b", "xml", "-c", str(configuration),
        str(distribution / "docs"), str(rendered))
    blocks = [block.text for block in ElementTree.parse(rendered / "skills.xml").iter("literal_block")
              if Path(block.get("source", "")).name == SNIPPET]
    assert [block.rstrip("\n") for block in blocks] == [edited.rstrip("\n")]


def test_strict_antigravity_payload_ships_the_snippet(tmp_path):
    clients, recorded = tmp_path / "bin", tmp_path / "strict-payload.json"
    clients.mkdir()
    # Both doubles accept every validation; the strict JSON one records the payload it saw.
    double = f"""#!{sys.executable}
import json, sys
from pathlib import Path
if "--strict" in sys.argv and "--json" in sys.argv:
    payload = Path(sys.argv[3])
    Path({str(recorded)!r}).write_text(json.dumps({{
        path.relative_to(payload).as_posix(): path.read_text(encoding="utf-8")
        for path in payload.rglob("*") if path.is_file()}}))
print(json.dumps({{"findings": [], "components": {{"skills": 2}}}}))
"""
    for name in ("claude", "agy"):
        (clients / name).write_text(double)
        (clients / name).chmod(0o755)
    run(tmp_path, sys.executable, str(ROOT / "scripts/check-plugins.py"), PATH=str(clients))
    payload = json.loads(recorded.read_text())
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


@pytest.mark.parametrize(
    "artifact, member, mode, link_target, expected",
    [
        pytest.param("wheel", "howhard/worker.py", 0o600, None, "0644", id="private-wheel-file"),
        pytest.param("sdist", "docs/tracked.md", 0o600, None, "0644", id="private-sdist-file"),
        pytest.param("sdist", "docs/", 0o744, None, "0755", id="private-sdist-directory"),
        pytest.param("wheel", "howhard/worker.py", 0o2644, None, "0644", id="setgid"),
        pytest.param("sdist", "scripts/check", 0o644, None, "0755", id="missing-execute"),
        pytest.param("wheel", "howhard/worker.py", 0o755, None, "0644", id="unexpected-execute"),
        pytest.param("wheel", "howhard/editor-backup.py", 0o644, None, "a Git-tracked path", id="untracked-wheel"),
        pytest.param("sdist", "scripts/backup.pyc", 0o644, None, "a Git-tracked path", id="untracked-sdist"),
        pytest.param(
            "sdist", "CLAUDE.md", 0o755, "scripts/check", "0755, symlink to 'docs/tracked.md'",
            id="wrong-symlink-target",
        ),
    ],
)
def test_release_check_rejects_invalid_archive_members(tmp_path, artifact, member, mode, link_target, expected):
    version = "99.88.77"
    package = tmp_path / "src/howhard"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / f"howhard-{version}-py3-none-any.whl"
    sdist = dist / f"howhard-{version}.tar.gz"
    metadata = f"howhard-{version}.dist-info"
    wheel_files = {
        "howhard/data/default_config.toml": (0o644, ""),
        "howhard/data/context.toml": (0o644, ""),
        "howhard/data/semantic.toml": (0o644, ""),
        f"{metadata}/METADATA": (0o644, f"Version: {version}\n"),
        f"{metadata}/entry_points.txt": (0o644, "[console_scripts]\nhowhard = howhard.cli:main\n"),
    }
    # Give the release check an index independent of the fixture archives' stored modes.
    tracked = {
        "docs/tracked.md": 0o644,
        "scripts/check": 0o755,
        "src/howhard/worker.py": 0o644,
        "src/howhard/worker-script.py": 0o755,
    }
    tracked.update({f"src/{name}": 0o644 for name in wheel_files if name.startswith("howhard/")})
    for name, file_mode in tracked.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        path.chmod(file_mode)
    (tmp_path / "CLAUDE.md").symlink_to("docs/tracked.md")
    run(tmp_path, "git", "init", "--quiet", "--template=")
    run(tmp_path, "git", "-c", "core.filemode=true", "add", "--", "src", "docs", "scripts", "CLAUDE.md")

    if artifact == "wheel":
        wheel_files[member] = (mode, "")
        if mode == 0o600:
            # One diagnostic must include all offending members.
            wheel_files["howhard/worker-script.py"] = (0o700, "")
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, (file_mode, content) in wheel_files.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFREG | file_mode) << 16
            archive.writestr(info, content)

    if artifact == "sdist":
        # This also omits required sdist contents to verify that mode errors come first.
        is_directory = member.endswith("/")
        member = f"howhard-{version}/{member.rstrip('/')}"
        with tarfile.open(sdist, "w:gz") as archive:
            info = tarfile.TarInfo(member)
            info.type = tarfile.DIRTYPE if is_directory else tarfile.REGTYPE
            info.mode = mode
            if link_target is not None:
                info.type = tarfile.SYMTYPE
                info.linkname = link_target
            archive.addfile(info)

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify-wheel.py")],
        cwd=tmp_path, env=isolated_environment(tmp_path), text=True, capture_output=True, timeout=10,
    )
    archive_name = wheel.name if artifact == "wheel" else sdist.name
    stored = f"{mode:04o}" if link_target is None else f"{mode:04o}, symlink to {link_target!r}"
    offenders = f"{member} (stored {stored}, expected {expected})"
    if artifact == "wheel" and mode == 0o600:
        offenders += ", howhard/worker-script.py (stored 0700, expected 0755)"
    assert result.returncode != 0, result.stdout + result.stderr
    assert (
        f"AssertionError: Invalid members in {archive_name}: {offenders}"
        in result.stderr.splitlines()
    ), result.stdout + result.stderr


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
