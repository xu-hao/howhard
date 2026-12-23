"""Check built artifacts at their packaging boundary, including the version source."""

import argparse
import ast
from collections.abc import Callable, Iterable, Iterator
import configparser
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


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


def indexed_entries() -> dict[str, ArchiveEntry]:
    listing = subprocess.check_output(["git", "ls-files", "-s", "-z"])
    entries = {".": DIRECTORY}
    for record in listing.split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        mode, object_id, stage = metadata.split()
        assert stage == b"0", f"Unmerged index entry: {os.fsdecode(name)}"
        if mode == b"120000":
            target = subprocess.check_output(["git", "cat-file", "blob", object_id])
            entry = ArchiveEntry(0o755, "symlink", os.fsdecode(target))
        elif mode == b"100755":
            entry = EXECUTABLE
        elif mode == b"100644":
            entry = REGULAR
        else:
            continue
        filename = os.fsdecode(name)
        entries[filename] = entry
        for parent in PurePosixPath(filename).parents:
            entries.setdefault(parent.as_posix(), DIRECTORY)
    return entries


def wheel_entries(archive: zipfile.ZipFile) -> Iterator[tuple[str, ArchiveEntry]]:
    for member in archive.infolist():
        unix_mode = member.external_attr >> 16
        mode = stat.S_IMODE(unix_mode)
        if stat.S_ISLNK(unix_mode):
            yield member.filename, ArchiveEntry(mode, "symlink", os.fsdecode(archive.read(member)))
        elif member.is_dir() or stat.S_ISDIR(unix_mode):
            yield member.filename, ArchiveEntry(mode, "directory")
        elif stat.S_IFMT(unix_mode) in (0, stat.S_IFREG):
            yield member.filename, ArchiveEntry(mode, "file")
        else:
            yield member.filename, ArchiveEntry(mode, "unsupported type")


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


def sdist_entries(archive: tarfile.TarFile) -> Iterator[tuple[str, ArchiveEntry]]:
    for member in archive:
        name = raw_tar_member_name(archive, member)
        if member.isdir() and is_normalized_relative_posix_path(name, is_directory=True):
            name = member.name
        if member.issym():
            yield name, ArchiveEntry(member.mode, "symlink", member.linkname)
        elif member.isdir():
            yield name, ArchiveEntry(member.mode, "directory")
        elif member.isreg():
            yield name, ArchiveEntry(member.mode, "file")
        else:
            yield name, ArchiveEntry(member.mode, "unsupported type")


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


def is_normalized_relative_posix_path(name: str, *, is_directory: bool) -> bool:
    if not name or "\\" in name or name.startswith("/"):
        return False
    if is_directory and name.endswith("/"):
        name = name[:-1]
        if not name:
            return False
    return all(part not in {"", ".", ".."} for part in name.split("/"))


def assert_archive_members(
    path: Path,
    members: Iterable[tuple[str, ArchiveEntry]],
    expected_entry: Callable[[str, ArchiveEntry], ArchiveEntry | None],
) -> None:
    offenders = []
    for name, member in members:
        is_directory = member.kind == "directory"
        if not is_normalized_relative_posix_path(name, is_directory=is_directory):
            show_kind = member.kind == "unsupported type"
            offenders.append(
                f"{name} (stored {member.describe(show_kind)}, expected a normalized relative POSIX path)"
            )
            continue
        lookup_name = name.removesuffix("/") if is_directory else name
        expected = expected_entry(lookup_name, member)
        if member != expected:
            show_kind = member.kind == "unsupported type" or (expected is not None and member.kind != expected.kind)
            wanted = expected.describe(show_kind) if expected else "a Git-tracked path"
            offenders.append(f"{name} (stored {member.describe(show_kind)}, expected {wanted})")
    assert not offenders, f"Invalid members in {path.name}: {', '.join(offenders)}"


def main(*, archives_only: bool = False) -> None:
    expected = read_checkout_version()
    tracked = indexed_entries()
    metadata_dir = f"howhard-{expected}.dist-info"
    license_text = Path("LICENSE").read_bytes()
    wheel = Path("dist") / f"howhard-{expected}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert_archive_members(
            wheel, wheel_entries(archive),
            lambda name, member: expected_wheel_entry(name, member, tracked, metadata_dir),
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
        metadata = archive.read(f"{metadata_dir}/METADATA").decode()
        assert f"Version: {expected}\n" in metadata
        assert "License-Expression: MIT\n" in metadata, "The wheel metadata does not declare the MIT license"
        license_name = f"{metadata_dir}/licenses/LICENSE"
        assert license_name in names, "LICENSE is missing from the wheel"
        assert archive.read(license_name) == license_text, "LICENSE in the wheel differs from the checkout"
        entrypoints = configparser.ConfigParser(delimiters=("=",), interpolation=None, default_section="")
        entrypoints.optionxform = str
        entrypoints.read_string(archive.read(f"{metadata_dir}/entry_points.txt").decode())
        assert {group: dict(entrypoints[group]) for group in entrypoints.sections()} == {
            "console_scripts": {"howhard": "howhard.cli:main"},
        }
    sdist_root = f"howhard-{expected}"
    sdist = Path("dist") / f"{sdist_root}.tar.gz"
    expected_sdist = {f"{sdist_root}/{name}": entry for name, entry in tracked.items() if name != "."}
    expected_sdist.update({sdist_root: DIRECTORY, f"{sdist_root}/PKG-INFO": REGULAR})
    with tarfile.open(sdist) as archive:
        assert_archive_members(sdist, sdist_entries(archive), lambda name, _: expected_sdist.get(name))
        assert f"howhard-{expected}/tests/conftest.py" in archive.getnames()
        for name in ("receipt.json", "outcomes.jsonl", "native-models.json", "make_fixture.py"):
            assert f"howhard-{expected}/tests/fixtures/decision-v10/{name}" in archive.getnames()
        assert f"howhard-{expected}/scripts/migrate-payloads.py" in archive.getnames()
        assert f"howhard-{expected}/AGENTS.snippet.md" in archive.getnames()
        assert f"howhard-{expected}/LICENSE" in archive.getnames(), "LICENSE is missing from the source distribution"
        for name in ("__init__.py", "rule_retrieval.py", "bench_rule_retrieval.py", "rule_cases.json"):
            assert f"howhard-{expected}/benchmarks/{name}" in archive.getnames()
        for name in ("SKILL.md", "references/hosts.md", "references/workflow.md", "references/accounting.md"):
            assert f"howhard-{expected}/skills/howhard/{name}" in archive.getnames()
        assert f"howhard-{expected}/skills/attribute-failure/SKILL.md" in archive.getnames()
        for name in ("plugin.json", ".claude-plugin/plugin.json", ".antigravity-plugin/plugin.json"):
            manifest = json.load(archive.extractfile(f"howhard-{expected}/{name}"))
            assert manifest["name"] == "howhard" and manifest["version"] == expected
            assert manifest.get("license") == "MIT", f"{name} does not declare the MIT license"
        for name in (".agents/plugins/marketplace.json", ".claude-plugin/marketplace.json"):
            marketplace = json.load(archive.extractfile(f"howhard-{expected}/{name}"))
            assert marketplace["name"] == "howhard"
            assert [plugin["name"] for plugin in marketplace["plugins"]] == ["howhard"]

    if archives_only:
        print(f"Verified howhard {expected} source distribution and wheel archive")
        return

    # Exercise an installed wheel outside the source checkout. No editable install or
    # inherited PYTHONPATH can supply its resources or entry point.
    with tempfile.TemporaryDirectory(prefix="howhard-wheel-") as directory:
        root = Path(directory)
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("HOWHARD_LLM", None)
        environment.pop("HOWHARD_LLM_COMMAND", None)
        subprocess.run([sys.executable, "-m", "venv", str(root / "venv")], check=True)
        python = root / "venv/bin/python"
        subprocess.run([str(python), "-m", "pip", "install", "--quiet", str(wheel.resolve())],
                       cwd=root, env=environment, check=True)
        code = 'from importlib.resources import files; import importlib.util; import howhard; from howhard.retrieval import FastEmbedReranker; import zstandard; assert importlib.util.find_spec("torch") is None; assert files("howhard").joinpath("data/semantic.toml").is_file(); print(howhard.__version__)'
        installed_version = subprocess.check_output([str(python), "-c", code], cwd=root, env=environment, text=True).strip()
        assert installed_version == expected
        command = root / "venv/bin/howhard"
        assert subprocess.check_output([str(command), "--version"], cwd=root, env=environment, text=True).strip() == f"howhard {expected}"
        inventory = root / "candidates.json"
        inventory.write_text(json.dumps([{"model": "wheel-native-model", "effort": "ultra"}]))
        prepared = json.loads(subprocess.check_output([str(command), "context", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling", "--json"], cwd=root, env=environment, text=True))
        assert prepared["stage"] == "filter"
        order = [c["key"] for c in prepared["baseline_request"]["cells"]]
        filter_response = root / "filter.json"
        filter_response.write_text(json.dumps({"filter": {"P_clear": {key: .9 for key in order}},
                                                "memory_filters": [], "reason": "installed synthetic filter fixture"}))
        prepared = json.loads(subprocess.check_output([str(command), "decide", prepared["request_id"], "--file", str(filter_response), "--json"], cwd=root, env=environment, text=True))
        assert prepared["stage"] == "forecast"
        forecasts = [{"family": c["family"], "effort": c["effort"], "clean": .9, "loud": .09, "silent": .01, "tokens": 1000, "seconds": 10} for c in prepared["baseline_request"]["cells"]]
        response = root / "forecasts.json"
        response.write_text(json.dumps({"forecasts": forecasts, "memory_forecasts": [], "reason": "installed protocol fixture"}))
        picked = json.loads(subprocess.check_output([str(command), "decide", prepared["request_id"], "--file", str(response), "--seed", "42", "--json"], cwd=root, env=environment, text=True))
        assert picked["seed"] == 42 and picked["chosen"]["model"] == "wheel-native-model"
        assert set(picked["semantic"]["worlds"]) == {"llm"}
        assert not (root / ".howhard/posterior.npz").exists()
        observed = json.loads(subprocess.check_output([str(command), "observe", picked["decision_id"], "clean", "--json"], cwd=root, env=environment, text=True))
        assert observed["observed"]["task_text"] == "repair spelling"
        assert observed["observed"]["project_context"] == picked["context"]["project_context"]
        entry = json.loads(subprocess.check_output([str(command), "memory", "add", "--title", "Installed memory", "--body", "An editable semantic memory", "--json"], cwd=root, env=environment, text=True))
        removed = json.loads(subprocess.check_output([str(command), "memory", "remove", entry["id"], "--json"], cwd=root, env=environment, text=True))
        assert removed["active"] is False
        native_choice = picked
        observation = [str(command), "observe", native_choice["decision_id"], "clean", "--id", "wheel-execution", "--json"]
        first = json.loads(subprocess.check_output(observation, cwd=root, env=environment, text=True))["observed"]
        assert json.loads(subprocess.check_output(observation, cwd=root, env=environment, text=True))["observed"] == first
        evidence = json.loads(subprocess.check_output([str(command), "evidence", "wheel-execution", "--json"], cwd=root, env=environment, text=True))
        assert evidence["model"] == "wheel-native-model"
        # Synthetic telemetry proves the installed collector and append-only attachment path.
        events = root / "owned-codex.jsonl"
        events.write_text(json.dumps({"type": "thread.started", "thread_id": "wheel-session"}) + "\n" +
                          json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100,
                                      "cached_input_tokens": 40, "output_tokens": 20}}) + "\n")
        manifest = root / "usage-manifest.json"
        manifest.write_text(json.dumps({"format": "howhard-usage-manifest-v1", "execution_id": "wheel-execution",
                                       "host_version": "0.166.0", "adapter": "codex-exec-v1", "source": str(events),
                                       "session_id": "wheel-session", "scope": "self", "start": 0,
                                       "end": events.stat().st_size, "completed": True, "provider": "fixture",
                                       "model": "wheel-native-model", "service_tier": None}))
        collected = json.loads(subprocess.check_output([str(command), "usage", "collect", "--manifest", str(manifest), "--json"], cwd=root, env=environment, text=True))
        assert collected["status"] == "complete" and collected["segments"][0]["reported_tokens"] == 120
        attach = [str(command), "usage", "attach", "wheel-execution", "--manifest", str(manifest), "--id", "wheel-usage", "--json"]
        first_usage = json.loads(subprocess.check_output(attach, cwd=root, env=environment, text=True))["observed"]
        assert json.loads(subprocess.check_output(attach, cwd=root, env=environment, text=True))["observed"] == first_usage
        effective = json.loads(subprocess.check_output([str(command), "evidence", "wheel-execution", "--json"], cwd=root, env=environment, text=True))
        assert effective["tokens"] == 120 and effective["outcome"] == "clean"
        # Warm prototype routing completes both context --auto-decide and pick without any configured LLM provider.
        warm_auto = json.loads(subprocess.check_output([str(command), "context", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling typo", "--auto-decide", "--seed", "42", "--json"], cwd=root, env=environment, text=True))
        assert warm_auto["chosen"]["model"] == "wheel-native-model" and "decision_id" in warm_auto
        warm_pick = json.loads(subprocess.check_output([str(command), "pick", "bookkeeping", "--candidates", str(inventory), "--text", "repair spelling typo", "--seed", "42", "--json"], cwd=root, env=environment, text=True))
        assert warm_pick["chosen"]["model"] == "wheel-native-model" and warm_pick["semantic"]["backend"] == "prototype-materialized"
        # The installed command imports names for runs whose receipt stores none; a v11 decision is skipped.
        names = root / "names.json"
        names.write_text(json.dumps({"hosts": {warm_pick["decision_id"]: "wheel-host"}, "agents": {"wheel-native-model": "wheel-agent"}}))
        imported = json.loads(subprocess.check_output([str(command), "names", "import", "--file", str(names), "--json"], cwd=root, env=environment, text=True))
        assert imported["hosts"]["skipped"] == 1 and imported["agents"]["stored"] == 1
        again = json.loads(subprocess.check_output([str(command), "names", "import", "--file", str(names), "--json"], cwd=root, env=environment, text=True))
        assert again["agents"] == {"stored": 0, "unchanged": 1, "replaced": 0, "skipped": 0}
    print(f"Verified howhard {expected} source distribution and clean installed wheel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-only", action="store_true", help="check the archives without installing the wheel")
    main(archives_only=parser.parse_args().archives_only)
