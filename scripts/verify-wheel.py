"""Check built artifacts at their packaging boundary, including the version source."""

import ast
from collections.abc import Iterable
import configparser
import json
import os
from pathlib import Path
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


def assert_readable_members(path: Path, members: Iterable[tuple[str, int, bool]]) -> None:
    offenders = []
    for name, mode, is_directory in members:
        required = stat.S_IROTH | stat.S_IXOTH if is_directory else stat.S_IROTH
        if (mode & required) != required:
            offenders.append(f"{name} ({stat.S_IMODE(mode):04o})")
    assert not offenders, f"Files in {path.name} that others cannot read: {', '.join(offenders)}"


def main() -> None:
    expected = read_checkout_version()
    wheel = Path("dist") / f"howhard-{expected}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert_readable_members(wheel, (
            (member.filename, member.external_attr >> 16, member.is_dir())
            for member in archive.infolist()
        ))
        names = archive.namelist()
        for resource in ("default_config.toml", "context.toml", "semantic.toml"):
            assert f"howhard/data/{resource}" in names, resource
        assert not any(name.startswith("howhard/skills/") for name in names)
        assert not any(name.startswith("benchmarks/") for name in names)
        assert not any(name.startswith("scripts/") or "migrate" in name for name in names)
        for retired in ("cache", "outcomes", "prior", "regression", "gaussian", "transfer"):
            assert f"howhard/{retired}.py" not in names
        assert "howhard/data/default_prior.toml" not in names
        metadata = archive.read(f"howhard-{expected}.dist-info/METADATA").decode()
        assert f"Version: {expected}\n" in metadata
        entrypoints = configparser.ConfigParser(delimiters=("=",), interpolation=None, default_section="")
        entrypoints.optionxform = str
        entrypoints.read_string(archive.read(f"howhard-{expected}.dist-info/entry_points.txt").decode())
        assert {group: dict(entrypoints[group]) for group in entrypoints.sections()} == {
            "console_scripts": {"howhard": "howhard.cli:main"},
        }
    sdist = Path("dist") / f"howhard-{expected}.tar.gz"
    with tarfile.open(sdist) as archive:
        assert_readable_members(sdist, ((member.name, member.mode, member.isdir()) for member in archive))
        assert f"howhard-{expected}/tests/conftest.py" in archive.getnames()
        for name in ("receipt.json", "outcomes.jsonl", "native-models.json", "make_fixture.py"):
            assert f"howhard-{expected}/tests/fixtures/decision-v10/{name}" in archive.getnames()
        assert f"howhard-{expected}/scripts/migrate-payloads.py" in archive.getnames()
        assert f"howhard-{expected}/AGENTS.snippet.md" in archive.getnames()
        for name in ("__init__.py", "rule_retrieval.py", "bench_rule_retrieval.py", "rule_cases.json"):
            assert f"howhard-{expected}/benchmarks/{name}" in archive.getnames()
        for name in ("SKILL.md", "references/hosts.md", "references/workflow.md", "references/accounting.md"):
            assert f"howhard-{expected}/skills/howhard/{name}" in archive.getnames()
        assert f"howhard-{expected}/skills/attribute-failure/SKILL.md" in archive.getnames()
        for name in ("plugin.json", ".claude-plugin/plugin.json", ".antigravity-plugin/plugin.json"):
            manifest = json.load(archive.extractfile(f"howhard-{expected}/{name}"))
            assert manifest["name"] == "howhard" and manifest["version"] == expected
        for name in (".agents/plugins/marketplace.json", ".claude-plugin/marketplace.json"):
            marketplace = json.load(archive.extractfile(f"howhard-{expected}/{name}"))
            assert marketplace["name"] == "howhard"
            assert [plugin["name"] for plugin in marketplace["plugins"]] == ["howhard"]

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
    main()
