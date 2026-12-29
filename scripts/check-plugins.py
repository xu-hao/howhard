"""Explicit read-only plugin manifest and native CLI validation; no installs or agent calls."""

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_MANIFESTS = (
    "plugin.json",
    ".claude-plugin/plugin.json",
    ".antigravity-plugin/plugin.json",
)
MARKETPLACES = (
    ".agents/plugins/marketplace.json",
    ".claude-plugin/marketplace.json",
)
EXPECTED_SKILLS = {
    "howhard": (
        "SKILL.md",
        "references/hosts.md",
        "references/workflow.md",
        "references/accounting.md",
    ),
    "attribute-failure": ("SKILL.md",),
}


def read_checkout_version(root: Path = ROOT) -> str:
    """Read ``__version__`` directly from ``src/howhard/__init__.py``."""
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


def check_claude_md(root: Path = ROOT, *, platform: str | None = None) -> None:
    """Verify CLAUDE.md links to AGENTS.md (accepting Git's plain-file checkout only on win32)."""
    target = sys.platform if platform is None else platform
    agents = root / "AGENTS.md"
    claude = root / "CLAUDE.md"
    assert agents.is_file(), "AGENTS.md is missing"
    assert claude.exists() or claude.is_symlink(), "CLAUDE.md is missing"
    if claude.is_symlink():
        link_target = os.readlink(claude)
        assert link_target == "AGENTS.md", f"CLAUDE.md symlink target must be 'AGENTS.md', got {link_target!r}"
        return
    if target == "win32":
        raw = claude.read_bytes()
        assert raw == b"AGENTS.md", (
            f"CLAUDE.md plain-file checkout on Windows must contain exact bytes b'AGENTS.md', got {raw!r}"
        )
        return
    raise AssertionError("CLAUDE.md must be a symlink to AGENTS.md on POSIX")


_YAML_NULL_LITERALS = frozenset({"null", "Null", "NULL", "~"})
_YAML_FLOW_OR_INDICATOR_STARTS = frozenset({"[", "]", "{", "}", "&", "*", "!", "%", "@", "`", ",", "?"})
_YAML_BLOCK_HEADERS = frozenset({"|", "|-", "|+", ">", ">-", ">+"})


def _validate_yaml_scalar(key: str, raw: str, path: Path) -> str:
    value = raw.strip()
    assert value, f"{path}: frontmatter field {key!r} is empty"
    if value[0] == '"':
        assert len(value) >= 2 and value[-1] == '"', f"{path}: unterminated double-quoted string for {key!r}"
        try:
            decoded = json.loads(value)
        except ValueError as exc:
            raise AssertionError(f"{path}: invalid double-quoted YAML scalar for {key!r}: {exc}") from exc
        assert isinstance(decoded, str) and decoded.strip(), f"{path}: empty quoted string for {key!r}"
        return decoded.strip()
    if value[0] == "'":
        assert len(value) >= 2 and value[-1] == "'", f"{path}: unterminated single-quoted string for {key!r}"
        inner = value[1:-1]
        # YAML single-quoted strings escape literal quotes only as doubled ''.
        remainder = inner.replace("''", "")
        assert "'" not in remainder, f"{path}: invalid single-quoted YAML scalar for {key!r}"
        decoded = inner.replace("''", "'").strip()
        assert decoded, f"{path}: empty quoted string for {key!r}"
        return decoded
    assert value not in _YAML_NULL_LITERALS, f"{path}: null YAML value for {key!r}"
    assert value[0] not in _YAML_FLOW_OR_INDICATOR_STARTS, (
        f"{path}: malformed or non-scalar YAML value for {key!r}: {value!r}"
    )
    return value


def _parse_frontmatter(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = text.split("\n")
    assert lines and lines[0].strip() == "---", f"{path} is missing YAML frontmatter"
    closing = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            closing = idx
            break
    assert closing is not None, f"{path} has unterminated YAML frontmatter"
    fields: dict[str, str] = {}
    index = 1
    while index < closing:
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            index += 1
            continue
        assert not line.startswith("\t"), f"{path}: tab indentation is invalid in YAML frontmatter"
        assert not line[0].isspace(), f"{path}: unexpected indented line in YAML frontmatter: {line!r}"
        assert ":" in line, f"{path}: malformed YAML frontmatter mapping line: {line!r}"
        key, rest = line.split(":", 1)
        key = key.strip()
        assert key and all(ch.isalnum() or ch in ("_", "-") for ch in key), (
            f"{path}: invalid YAML frontmatter key {key!r}"
        )
        assert key not in fields, f"{path}: duplicate YAML frontmatter key {key!r}"
        val = rest.strip()
        if val in _YAML_BLOCK_HEADERS:
            block_lines: list[str] = []
            index += 1
            while index < closing:
                cont = lines[index]
                if not cont.strip():
                    block_lines.append("")
                    index += 1
                    continue
                assert not cont.startswith("\t"), f"{path}: tab indentation in YAML block scalar for {key!r}"
                if not cont[0].isspace():
                    break
                block_lines.append(cont.strip())
                index += 1
            joined = " ".join(part for part in block_lines if part).strip()
            assert joined, f"{path}: empty YAML block scalar for {key!r}"
            fields[key] = joined
            continue
        # Collect optional indented continuation lines for plain/quoted wrapped scalars.
        parts = [val] if val else []
        index += 1
        while index < closing:
            cont = lines[index]
            if not cont.strip():
                index += 1
                continue
            if cont.startswith("\t"):
                raise AssertionError(f"{path}: tab indentation in YAML frontmatter continuation for {key!r}")
            if not cont[0].isspace():
                break
            parts.append(cont.strip())
            index += 1
        fields[key] = _validate_yaml_scalar(key, " ".join(parts), path)
    return fields


def check_manifests_and_skills(root: Path = ROOT, *, platform: str | None = None) -> str:
    """Validate plugin manifests, marketplaces, shared skills, snippet, and CLAUDE.md statically."""
    expected_version = read_checkout_version(root)
    for relative in PLUGIN_MANIFESTS:
        manifest = json.loads((root / relative).read_text(encoding="utf-8"))
        assert manifest.get("name") == "howhard", f"{relative}: unexpected name"
        assert manifest.get("version") == expected_version, (
            f"{relative}: version {manifest.get('version')!r} != {expected_version!r}"
        )
        assert manifest.get("license") == "MIT", f"{relative}: missing MIT license"
        assert isinstance(manifest.get("description"), str) and manifest["description"].strip(), (
            f"{relative}: missing description"
        )
    for relative in MARKETPLACES:
        marketplace = json.loads((root / relative).read_text(encoding="utf-8"))
        assert marketplace.get("name") == "howhard", f"{relative}: unexpected marketplace name"
        plugins = marketplace.get("plugins")
        assert isinstance(plugins, list) and [p.get("name") for p in plugins] == ["howhard"], (
            f"{relative}: unexpected plugins list"
        )
        source = plugins[0].get("source")
        source_path = source.get("path") if isinstance(source, dict) else source
        assert source_path == "./", f"{relative}: unexpected plugin source {source!r}"
    for skill, files in EXPECTED_SKILLS.items():
        skill_dir = root / "skills" / skill
        for rel_file in files:
            file_path = skill_dir / rel_file
            assert file_path.is_file(), f"Missing skill file: {file_path}"
            content = file_path.read_text(encoding="utf-8")
            assert content.strip(), f"Empty skill file: {file_path}"
        frontmatter = _parse_frontmatter(skill_dir / "SKILL.md")
        assert frontmatter.get("name") == skill, f"{skill}: frontmatter name mismatch"
        assert frontmatter.get("description"), f"{skill}: frontmatter description missing"
    snippet = (root / "AGENTS.snippet.md").read_text(encoding="utf-8")
    assert snippet.strip(), "AGENTS.snippet.md is empty"
    check_claude_md(root, platform=platform)
    return expected_version


def assemble_antigravity_payload(root: Path, payload: Path) -> Path:
    """Copy the exact host-only Antigravity plugin payload into ``payload``."""
    shutil.copytree(root / ".antigravity-plugin", payload / ".antigravity-plugin")
    shutil.copytree(root / "skills", payload / "skills")
    shutil.copyfile(root / "AGENTS.snippet.md", payload / "AGENTS.snippet.md")
    assert not (payload / "AGENTS.md").exists()
    assert not (payload / "plugin.json").exists()
    return payload


def resolve_client(name: str, *, path: str | None = None) -> str:
    """Resolve a host plugin CLI via ``shutil.which`` so Windows .cmd/.exe shims execute cleanly."""
    resolved = shutil.which(name, path=path)
    if not resolved:
        raise FileNotFoundError(
            f"Host plugin CLI {name!r} was not found on PATH; pass --manifests-only for static CI checks"
        )
    return resolved


def run(*command: str, cwd: Path = ROOT) -> str:
    executable = resolve_client(str(command[0]))
    argv = [executable, *map(str, command[1:])]
    print("$ " + " ".join(map(str, command)), flush=True)
    result = subprocess.run(
        argv,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=60,
    )
    print(result.stdout, flush=True)
    if result.stderr:
        print(result.stderr, flush=True)
    result.check_returncode()
    return result.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifests-only",
        action="store_true",
        help="validate manifests, shared skills, CLAUDE.md, and Antigravity payload without host claude/agy CLIs",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root to validate (default: checkout containing this script)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    version = check_manifests_and_skills(root)

    # The multiprovider checkout intentionally contains contributor AGENTS.md and a
    # portable manifest that Agy ignores. Validate its exact host payload strictly too.
    with tempfile.TemporaryDirectory(prefix="howhard-native-plugin-") as directory:
        payload = assemble_antigravity_payload(root, Path(directory))
        if args.manifests_only:
            print(
                f"Verified howhard {version} static plugin manifests, shared skills, CLAUDE.md, "
                "and Antigravity payload (--manifests-only; host-specific claude/agy CLI validation skipped)"
            )
            return 0
        run("claude", "plugin", "validate", str(root), "--strict", cwd=root)
        checkout = json.loads(run("agy", "plugin", "validate", str(root), "--json", cwd=root))
        assert not any(finding["severity"] == "error" for finding in checkout["findings"])
        assert checkout["components"]["skills"] == len(EXPECTED_SKILLS)
        strict = json.loads(run("agy", "plugin", "validate", str(payload), "--strict", "--json", cwd=root))
        assert strict["components"]["skills"] == len(EXPECTED_SKILLS)

    print(
        f"Verified howhard {version} static manifests, Claude native manifests, "
        "and Antigravity checkout/exact host payload; no installs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
