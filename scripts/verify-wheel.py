"""Check built artifacts at their packaging boundary, including the version source."""

import argparse
import ast
from collections.abc import Callable, Iterable, Iterator, Mapping
import configparser
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

_WIN32_ISOLATED_KEYS = frozenset({
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
})
_STRIPPED_ENV_KEYS = frozenset({
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "HOWHARD_LLM",
    "HOWHARD_LLM_COMMAND",
    "HOWHARD_STATE_DIR",
})
_MODEL_CACHE_ENV_KEYS = frozenset({
    "FASTEMBED_CACHE_PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "SENTENCE_TRANSFORMERS_HOME",
    "TORCH_HOME",
})
_WIN32_PRESERVED_KEYS = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT")


def read_checkout_version(root: Path = Path(".")) -> str:
    """Read ``__version__`` directly from ``src/howhard/__init__.py`` in the checkout."""
    tree = ast.parse((root / "src" / "howhard" / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value.strip():
                        return node.value.value.strip()
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__version__":
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value.strip():
                return node.value.value.strip()
    raise RuntimeError("Could not find string __version__ in src/howhard/__init__.py")


def venv_executable(venv: Path, name: str, *, platform: str | None = None) -> Path:
    """Resolve an executable inside a virtual environment for POSIX or Windows."""
    target = sys.platform if platform is None else platform
    if target == "win32":
        return venv / "Scripts" / f"{name}.exe"
    return venv / "bin" / name


def isolated_wheel_env(
    root: Path,
    base_env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> dict[str, str]:
    """Build an isolated subprocess environment under ``root`` without touching host user directories."""
    target = sys.platform if platform is None else platform
    source = os.environ if base_env is None else base_env
    root.mkdir(parents=True, exist_ok=True)
    home = root / "home"
    tmp = root / "tmp"
    pip_cache = root / "pip-cache"
    model_cache = root / "model-cache"
    hf_home = model_cache / "hf"
    hf_hub = hf_home / "hub"
    fastembed_cache = model_cache / "fastembed"
    transformers_cache = model_cache / "transformers"
    st_home = model_cache / "sentence-transformers"
    torch_home = model_cache / "torch"
    for directory in (
        home, tmp, pip_cache, hf_home, hf_hub, fastembed_cache, transformers_cache, st_home, torch_home,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    cache_overrides = {
        "PIP_CONFIG_FILE": "NUL" if target == "win32" else "/dev/null",
        "PIP_CACHE_DIR": str(pip_cache),
        "PIP_NO_CACHE_DIR": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "FASTEMBED_CACHE_PATH": str(fastembed_cache),
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_hub),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub),
        "TRANSFORMERS_CACHE": str(transformers_cache),
        "SENTENCE_TRANSFORMERS_HOME": str(st_home),
        "TORCH_HOME": str(torch_home),
    }

    if target == "win32":
        appdata = home / "AppData" / "Roaming"
        localappdata = home / "AppData" / "Local"
        appdata.mkdir(parents=True, exist_ok=True)
        localappdata.mkdir(parents=True, exist_ok=True)
        preserved_upper = {k.upper(): k for k in _WIN32_PRESERVED_KEYS}
        env: dict[str, str] = {}
        preserved_values: dict[str, str] = {}
        for key, value in source.items():
            upper = key.upper()
            if (
                upper in _STRIPPED_ENV_KEYS
                or upper in _WIN32_ISOLATED_KEYS
                or upper in _MODEL_CACHE_ENV_KEYS
                or upper.startswith("XDG_")
                or upper.startswith("PIP_")
            ):
                continue
            if upper in preserved_upper:
                preserved_values[preserved_upper[upper]] = value
                continue
            env[key] = value
        env.update(preserved_values)
        env.update({
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(appdata),
            "LOCALAPPDATA": str(localappdata),
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "TMPDIR": str(tmp),
        })
        env.update(cache_overrides)
        return env

    xdg_config = home / ".config"
    xdg_data = home / ".local" / "share"
    xdg_state = home / ".local" / "state"
    xdg_cache = home / ".cache"
    for directory in (xdg_config, xdg_data, xdg_state, xdg_cache):
        directory.mkdir(parents=True, exist_ok=True)
    env = {
        key: value
        for key, value in source.items()
        if (
            key not in _STRIPPED_ENV_KEYS
            and key not in _MODEL_CACHE_ENV_KEYS
            and not key.startswith("XDG_")
            and not key.startswith("PIP_")
        )
    }
    env.update({
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "XDG_CONFIG_HOME": str(xdg_config),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_STATE_HOME": str(xdg_state),
        "XDG_CACHE_HOME": str(xdg_cache),
    })
    env.update(cache_overrides)
    return env


def create_isolated_venv(venv: Path, environment: Mapping[str, str], *, cwd: Path | None = None) -> None:
    """Create a clean virtual environment with the isolated environment applied."""
    subprocess.run(
        [sys.executable, "-m", "venv", str(venv)],
        cwd=cwd,
        env=dict(environment),
        check=True,
    )


@dataclass(frozen=True)
class ArchiveEntry:
    mode: int
    kind: str
    target: str | None = None

    def describe(self, show_kind: bool) -> str:
        if self.kind == "symlink":
            return f"{self.mode:04o}, symlink to {self.target!r}"
        return f"{self.mode:04o}, {self.kind}" if show_kind else f"{self.mode:04o}"


REGULAR = ArchiveEntry(0o644, "file")
EXECUTABLE = ArchiveEntry(0o755, "file")
DIRECTORY = ArchiveEntry(0o755, "directory")


def indexed_entries(root: Path = Path(".")) -> dict[str, ArchiveEntry]:
    listing = subprocess.check_output(["git", "ls-files", "-s", "-z"], cwd=root)
    entries = {".": DIRECTORY}
    for record in listing.split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        mode, object_id, stage = metadata.split()
        assert stage == b"0", f"Unmerged index entry: {name.decode('utf-8', errors='replace')}"
        if mode == b"120000":
            target = subprocess.check_output(["git", "cat-file", "blob", object_id], cwd=root)
            entry = ArchiveEntry(0o755, "symlink", target.decode("utf-8"))
        elif mode == b"100755":
            entry = EXECUTABLE
        elif mode == b"100644":
            entry = REGULAR
        else:
            continue
        filename = name.decode("utf-8")
        entries[filename] = entry
        for parent in PurePosixPath(filename).parents:
            entries.setdefault(parent.as_posix(), DIRECTORY)
    return entries


def wheel_entries(
    archive: zipfile.ZipFile,
) -> Iterator[tuple[str, ArchiveEntry, Callable[[], bytes] | None]]:
    for member in archive.infolist():
        name = getattr(member, "orig_filename", member.filename)
        unix_mode = member.external_attr >> 16
        mode = stat.S_IMODE(unix_mode)
        if stat.S_ISLNK(unix_mode):
            yield name, ArchiveEntry(mode, "symlink", archive.read(member).decode("utf-8")), None
        elif member.is_dir() or stat.S_ISDIR(unix_mode):
            yield name, ArchiveEntry(mode, "directory"), None
        elif stat.S_IFMT(unix_mode) in (0, stat.S_IFREG):
            yield name, ArchiveEntry(mode, "file"), (lambda m=member: archive.read(m))
        else:
            yield name, ArchiveEntry(mode, "unsupported type"), None


def raw_tar_member_name(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    """Return a tar member's name before tarfile strips trailing slashes."""
    if "path" in member.pax_headers:
        return member.pax_headers["path"]
    if not member.isdir():
        return member.name
    position = archive.fileobj.tell()
    try:
        offset = member.offset
        while True:
            archive.fileobj.seek(offset)
            header = archive.fileobj.read(tarfile.BLOCKSIZE)
            typeflag = header[156:157]
            size = int(header[124:136].rstrip(b"\0 ") or b"0", 8)
            if typeflag == tarfile.GNUTYPE_LONGNAME:
                return archive.fileobj.read(size).split(b"\0", 1)[0].decode(archive.encoding, archive.errors)
            if typeflag in (tarfile.XHDTYPE, tarfile.SOLARIS_XHDTYPE, tarfile.GNUTYPE_LONGLINK):
                offset += tarfile.BLOCKSIZE + ((size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
                continue
            name = header[0:100].split(b"\0", 1)[0].decode(archive.encoding, archive.errors)
            prefix = header[345:500].split(b"\0", 1)[0].decode(archive.encoding, archive.errors)
            return f"{prefix}/{name}" if prefix else name
    finally:
        archive.fileobj.seek(position)


def _read_tar_bytes(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    extracted = archive.extractfile(member)
    if extracted is None:
        return b""
    with extracted:
        return extracted.read()


def sdist_entries(
    archive: tarfile.TarFile,
) -> Iterator[tuple[str, ArchiveEntry, Callable[[], bytes] | None]]:
    for member in archive:
        name = raw_tar_member_name(archive, member)
        if member.isdir() and is_normalized_relative_posix_path(name, is_directory=True):
            name = member.name
        if member.issym():
            yield name, ArchiveEntry(member.mode, "symlink", member.linkname), None
        elif member.isdir():
            yield name, ArchiveEntry(member.mode, "directory"), None
        elif member.isreg():
            yield name, ArchiveEntry(member.mode, "file"), (lambda m=member: _read_tar_bytes(archive, m))
        else:
            yield name, ArchiveEntry(member.mode, "unsupported type"), None


def expected_wheel_entry(
    name: str, member: ArchiveEntry, tracked: dict[str, ArchiveEntry], metadata_dir: str,
) -> ArchiveEntry | None:
    if name == "howhard" or name.startswith("howhard/"):
        return tracked.get(f"src/{name}")
    if name in tracked:
        return tracked[name]
    if member.kind == "symlink":
        return None
    if member.kind == "directory":
        return DIRECTORY
    if name.startswith(f"{metadata_dir}/"):
        return REGULAR
    return EXECUTABLE if member.mode & stat.S_IXUSR else REGULAR


def archive_member_matches(
    member: ArchiveEntry,
    expected: ArchiveEntry | None,
    *,
    platform: str | None = None,
    read_bytes: Callable[[], bytes] | None = None,
) -> bool:
    """Compare an archived member against its Git-indexed expectation.

    POSIX requires exact mode, kind, and symlink target matches. On Windows, NTFS does
    not carry POSIX execute bits for non-.exe scripts (so flit_core stores tracked 100755
    scripts as 0644) and checkouts with ``core.symlinks=false`` materialize tracked 120000
    symlinks as 0644 regular files containing the exact UTF-8 symlink target bytes (or as
    0644 file symlinks when ``core.symlinks=true``). Untracked files, private/special mode
    bits, unexpected execute bits, unsupported types, and wrong targets stay refused on all
    platforms.
    """
    if expected is None:
        return False
    if member == expected:
        return True
    target = sys.platform if platform is None else platform
    if target != "win32":
        return False
    if expected == EXECUTABLE and member == REGULAR:
        return True
    if expected.kind == "symlink" and expected.target is not None:
        if member.kind == "symlink" and member.target == expected.target and member.mode in (0o755, 0o644):
            return True
        if member == REGULAR and read_bytes is not None:
            return read_bytes() == expected.target.encode("utf-8")
    return False


def is_normalized_relative_posix_path(name: str, *, is_directory: bool) -> bool:
    if not name or "\0" in name or "\\" in name or name.startswith("/"):
        return False
    if len(name) >= 2 and name[0].isascii() and name[0].isalpha() and name[1] == ":":
        return False
    if PureWindowsPath(name).drive:
        return False
    if is_directory and name.endswith("/"):
        name = name[:-1]
        if not name:
            return False
    return all(part not in {"", ".", ".."} for part in name.split("/"))


def assert_archive_members(
    path: Path,
    members: Iterable[tuple[str, ArchiveEntry] | tuple[str, ArchiveEntry, Callable[[], bytes] | None]],
    expected_entry: Callable[[str, ArchiveEntry], ArchiveEntry | None],
    *,
    platform: str | None = None,
) -> None:
    offenders = []
    seen_exact: set[str] = set()
    seen_casefold: dict[str, str] = {}
    for item in members:
        if len(item) == 3:
            name, member, reader = item
        else:
            name, member = item
            reader = None
        is_directory = member.kind == "directory"
        if not is_normalized_relative_posix_path(name, is_directory=is_directory):
            show_kind = member.kind == "unsupported type"
            offenders.append(
                f"{name} (stored {member.describe(show_kind)}, expected a normalized relative POSIX path)"
            )
            continue
        lookup_name = name.removesuffix("/") if is_directory else name
        folded = lookup_name.casefold()
        if lookup_name in seen_exact:
            show_kind = member.kind == "unsupported type"
            offenders.append(f"{name} (stored {member.describe(show_kind)}, duplicate archive member)")
            continue
        if folded in seen_casefold:
            show_kind = member.kind == "unsupported type"
            prior = seen_casefold[folded]
            offenders.append(
                f"{name} (stored {member.describe(show_kind)}, case-insensitive collision with {prior!r})"
            )
            continue
        seen_exact.add(lookup_name)
        seen_casefold[folded] = lookup_name
        expected = expected_entry(lookup_name, member)
        if not archive_member_matches(member, expected, platform=platform, read_bytes=reader):
            show_kind = member.kind == "unsupported type" or (expected is not None and member.kind != expected.kind)
            wanted = expected.describe(show_kind) if expected else "a Git-tracked path"
            offenders.append(f"{name} (stored {member.describe(show_kind)}, expected {wanted})")
    assert not offenders, f"Invalid members in {path.name}: {', '.join(offenders)}"


def _load_tar_json(archive: tarfile.TarFile, member_name: str) -> dict:
    extracted = archive.extractfile(member_name)
    assert extracted is not None, f"Missing archive member {member_name}"
    with extracted:
        return json.loads(extracted.read().decode("utf-8"))


def main(*, archives_only: bool = False, platform: str | None = None) -> None:
    target = sys.platform if platform is None else platform
    expected = read_checkout_version()
    tracked = indexed_entries()
    metadata_dir = f"howhard-{expected}.dist-info"
    license_text = Path("LICENSE").read_bytes()
    wheel = Path("dist") / f"howhard-{expected}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert_archive_members(
            wheel, wheel_entries(archive),
            lambda name, member: expected_wheel_entry(name, member, tracked, metadata_dir),
            platform=target,
        )
        names = archive.namelist()
        for resource in ("default_config.toml", "context.toml", "semantic.toml"):
            assert f"howhard/data/{resource}" in names, resource
        assert not any(name.startswith("howhard/skills/") for name in names)
        assert not any(name.startswith("benchmarks/") for name in names)
        assert not any(name.startswith("scripts/") or "migrate" in name for name in names)
        for retired in ("cache", "outcomes", "prior", "regression", "gaussian", "transfer"):
            assert f"howhard/{retired}.py" not in names
        assert "howhard/data/default_prior.toml" not in names
        metadata = archive.read(f"{metadata_dir}/METADATA").decode("utf-8").replace("\r\n", "\n")
        assert f"Version: {expected}\n" in metadata
        assert "License-Expression: MIT\n" in metadata, "The wheel metadata does not declare the MIT license"
        license_name = f"{metadata_dir}/licenses/LICENSE"
        assert license_name in names, "LICENSE is missing from the wheel"
        assert archive.read(license_name) == license_text, "LICENSE in the wheel differs from the checkout"
        entrypoints = configparser.ConfigParser(delimiters=("=",), interpolation=None, default_section="")
        entrypoints.optionxform = str
        entrypoints.read_string(archive.read(f"{metadata_dir}/entry_points.txt").decode("utf-8"))
        assert {group: dict(entrypoints[group]) for group in entrypoints.sections()} == {
            "console_scripts": {"howhard": "howhard.cli:main"},
        }
    sdist_root = f"howhard-{expected}"
    sdist = Path("dist") / f"{sdist_root}.tar.gz"
    expected_sdist = {f"{sdist_root}/{name}": entry for name, entry in tracked.items() if name != "."}
    expected_sdist.update({sdist_root: DIRECTORY, f"{sdist_root}/PKG-INFO": REGULAR})
    with tarfile.open(sdist) as archive:
        assert_archive_members(sdist, sdist_entries(archive), lambda name, _: expected_sdist.get(name), platform=target)
        sdist_names = set(archive.getnames())
        assert f"howhard-{expected}/tests/conftest.py" in sdist_names
        for name in ("receipt.json", "outcomes.jsonl", "native-models.json", "make_fixture.py"):
            assert f"howhard-{expected}/tests/fixtures/decision-v10/{name}" in sdist_names
        assert f"howhard-{expected}/scripts/migrate-payloads.py" in sdist_names
        assert f"howhard-{expected}/AGENTS.snippet.md" in sdist_names
        assert f"howhard-{expected}/LICENSE" in sdist_names, "LICENSE is missing from the source distribution"
        for name in ("__init__.py", "rule_retrieval.py", "bench_rule_retrieval.py", "rule_cases.json"):
            assert f"howhard-{expected}/benchmarks/{name}" in sdist_names
        for name in ("SKILL.md", "references/hosts.md", "references/workflow.md", "references/accounting.md"):
            assert f"howhard-{expected}/skills/howhard/{name}" in sdist_names
        assert f"howhard-{expected}/skills/attribute-failure/SKILL.md" in sdist_names
        for name in ("plugin.json", ".claude-plugin/plugin.json", ".antigravity-plugin/plugin.json"):
            manifest = _load_tar_json(archive, f"howhard-{expected}/{name}")
            assert manifest["name"] == "howhard" and manifest["version"] == expected
            assert manifest.get("license") == "MIT", f"{name} does not declare the MIT license"
        for name in (".agents/plugins/marketplace.json", ".claude-plugin/marketplace.json"):
            marketplace = _load_tar_json(archive, f"howhard-{expected}/{name}")
            assert marketplace["name"] == "howhard"
            assert [plugin["name"] for plugin in marketplace["plugins"]] == ["howhard"]

    if archives_only:
        print(f"Verified howhard {expected} source distribution and wheel archive")
        return

    # Exercise an installed wheel outside the source checkout. No editable install or
    # inherited PYTHONPATH can supply its resources or entry point.
    with tempfile.TemporaryDirectory(prefix="howhard-wheel-") as directory:
        root = Path(directory)
        project = root / "project"
        project.mkdir()
        (project / "README.md").write_text(
            "# wheel-smoke\n\nSynthetic project for verifying the installed howhard wheel.\n",
            encoding="utf-8",
            newline="\n",
        )
        environment = isolated_wheel_env(root / "env", platform=target)
        venv = root / "venv"
        create_isolated_venv(venv, environment, cwd=project)
        python = venv_executable(venv, "python", platform=target)
        subprocess.run(
            [str(python), "-m", "pip", "install", "--quiet", str(wheel.resolve())],
            cwd=project,
            env=environment,
            check=True,
        )
        code = (
            'from importlib.resources import files; import importlib.util; import howhard; '
            'from howhard.retrieval import FastEmbedReranker; import zstandard; '
            'assert importlib.util.find_spec("torch") is None; '
            'assert files("howhard").joinpath("data/semantic.toml").is_file(); '
            'print(howhard.__version__)'
        )
        installed_version = subprocess.check_output(
            [str(python), "-c", code], cwd=project, env=environment, text=True, encoding="utf-8",
        ).strip()
        assert installed_version == expected
        command = venv_executable(venv, "howhard", platform=target)

        def run_cli(*args: str) -> str:
            return subprocess.check_output(
                [str(command), *args], cwd=project, env=environment, text=True, encoding="utf-8",
            )

        assert run_cli("--version").strip() == f"howhard {expected}"
        paths = json.loads(run_cli("paths", "--json"))
        assert Path(paths["project_root"]).resolve() == project.resolve()
        assert Path(paths["state_root"]).resolve() == (project / ".howhard").resolve()

        inventory = root / "candidates.json"
        inventory.write_text(
            json.dumps([{"model": "wheel-native-model", "effort": "ultra"}]),
            encoding="utf-8",
            newline="\n",
        )
        prepared = json.loads(run_cli(
            "context", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling", "--json",
        ))
        assert prepared["stage"] == "filter"
        queries = root / "queries.json"
        queries.write_text(
            json.dumps([{"tool": "project.read", "path": "README.md"}]),
            encoding="utf-8",
            newline="\n",
        )
        prepared = json.loads(run_cli("retrieve", prepared["request_id"], "--file", str(queries), "--json"))
        assert prepared["request"]["retrieval"][-1]["request"]["tool"] == "project.read"

        order = [c["key"] for c in prepared["baseline_request"]["cells"]]
        filter_response = root / "filter.json"
        filter_response.write_text(
            json.dumps({"filter": {"P_clear": {key: .9 for key in order}},
                        "memory_filters": [], "reason": "installed synthetic filter fixture"}),
            encoding="utf-8",
            newline="\n",
        )
        prepared = json.loads(run_cli("decide", prepared["request_id"], "--file", str(filter_response), "--json"))
        assert prepared["stage"] == "forecast"
        forecasts = [
            {"family": c["family"], "effort": c["effort"], "clean": .9, "loud": .09, "silent": .01, "tokens": 1000, "seconds": 10}
            for c in prepared["baseline_request"]["cells"]
        ]
        response = root / "forecasts.json"
        response.write_text(
            json.dumps({"forecasts": forecasts, "memory_forecasts": [], "reason": "installed protocol fixture"}),
            encoding="utf-8",
            newline="\n",
        )
        picked = json.loads(run_cli("decide", prepared["request_id"], "--file", str(response), "--seed", "42", "--json"))
        assert picked["seed"] == 42 and picked["chosen"]["model"] == "wheel-native-model"
        assert set(picked["semantic"]["worlds"]) == {"llm"}
        assert not (project / ".howhard/posterior.npz").exists()
        observed = json.loads(run_cli("observe", picked["decision_id"], "clean", "--json"))
        assert observed["observed"]["task_text"] == "repair spelling"
        assert observed["observed"]["project_context"] == picked["context"]["project_context"]
        entry = json.loads(run_cli(
            "memory", "add", "--title", "Installed memory", "--body", "An editable semantic memory", "--json",
        ))
        removed = json.loads(run_cli("memory", "remove", entry["id"], "--json"))
        assert removed["active"] is False
        native_choice = picked
        first = json.loads(run_cli("observe", native_choice["decision_id"], "clean", "--id", "wheel-execution", "--json"))["observed"]
        assert json.loads(run_cli("observe", native_choice["decision_id"], "clean", "--id", "wheel-execution", "--json"))["observed"] == first
        evidence = json.loads(run_cli("evidence", "wheel-execution", "--json"))
        assert evidence["model"] == "wheel-native-model"
        # Synthetic telemetry proves the installed collector and append-only attachment path.
        events = root / "owned-codex.jsonl"
        events.write_text(
            json.dumps({"type": "thread.started", "thread_id": "wheel-session"}) + "\n"
            + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100,
                          "cached_input_tokens": 40, "output_tokens": 20}}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest = root / "usage-manifest.json"
        manifest.write_text(
            json.dumps({"format": "howhard-usage-manifest-v1", "execution_id": "wheel-execution",
                        "host_version": "0.166.0", "adapter": "codex-exec-v1", "source": str(events),
                        "session_id": "wheel-session", "scope": "self", "start": 0,
                        "end": events.stat().st_size, "completed": True, "provider": "fixture",
                        "model": "wheel-native-model", "service_tier": None}),
            encoding="utf-8",
            newline="\n",
        )
        collected = json.loads(run_cli("usage", "collect", "--manifest", str(manifest), "--json"))
        assert collected["status"] == "complete" and collected["segments"][0]["reported_tokens"] == 120
        first_usage = json.loads(run_cli("usage", "attach", "wheel-execution", "--manifest", str(manifest), "--id", "wheel-usage", "--json"))["observed"]
        assert json.loads(run_cli("usage", "attach", "wheel-execution", "--manifest", str(manifest), "--id", "wheel-usage", "--json"))["observed"] == first_usage
        effective = json.loads(run_cli("evidence", "wheel-execution", "--json"))
        assert effective["tokens"] == 120 and effective["outcome"] == "clean"
        # Warm prototype routing completes both context --auto-decide and pick without any configured LLM provider.
        warm_auto = json.loads(run_cli(
            "context", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling typo", "--auto-decide", "--seed", "42", "--json",
        ))
        assert warm_auto["chosen"]["model"] == "wheel-native-model" and "decision_id" in warm_auto
        warm_pick = json.loads(run_cli(
            "pick", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling typo", "--seed", "42", "--json",
        ))
        assert warm_pick["chosen"]["model"] == "wheel-native-model" and warm_pick["semantic"]["backend"] == "prototype-materialized"
        # Memory learning round-trip with synthetic writer output after warm provider-free checks.
        learn_context = json.loads(run_cli("memory", "learn-context", "wheel-execution", "--json"))
        writer_response = root / "writer.json"
        writer_response.write_text(
            json.dumps({
                "operations": [{
                    "op": "add",
                    "title": "Wheel learned memory",
                    "body": "Synthetic installed-CLI learning verification",
                    "evidence_ids": ["wheel-execution"],
                }],
                "reason": "installed synthetic writer fixture",
            }),
            encoding="utf-8",
            newline="\n",
        )
        learned = json.loads(run_cli(
            "memory", "learn", "wheel-execution",
            "--file", str(writer_response),
            "--expected-revision", str(learn_context["memory_revision"]),
            "--event-key", learn_context["event_key"],
            "--json",
        ))
        assert learned["status"] == "updated"
        memories = json.loads(run_cli("memory", "list", "--json"))["memories"]
        assert [m["title"] for m in memories] == ["Wheel learned memory"]
        # The installed command imports names for runs whose receipt stores none; a v11 decision is skipped.
        names = root / "names.json"
        names.write_text(
            json.dumps({"hosts": {warm_pick["decision_id"]: "wheel-host"}, "agents": {"wheel-native-model": "wheel-agent"}}),
            encoding="utf-8",
            newline="\n",
        )
        imported = json.loads(run_cli("names", "import", "--file", str(names), "--json"))
        assert imported["hosts"]["skipped"] == 1 and imported["agents"]["stored"] == 1
        again = json.loads(run_cli("names", "import", "--file", str(names), "--json"))
        assert again["agents"] == {"stored": 0, "unchanged": 1, "replaced": 0, "skipped": 0}
        stats = json.loads(run_cli("report", "--json"))
        assert stats["runs"] == 2 and stats["outcomes"]["clean"] == 2
    print(f"Verified howhard {expected} source distribution and clean installed wheel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-only", action="store_true", help="check the archives without installing the wheel")
    parser.add_argument("--platform", default=None, help=argparse.SUPPRESS)
    cli_args = parser.parse_args()
    main(archives_only=cli_args.archives_only, platform=cli_args.platform)
