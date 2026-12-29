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


try:
    import yaml as _YAML_MODULE
except ImportError:  # pragma: no cover - stdlib-only fallback
    _YAML_MODULE = None

_YAML_NULL_OR_BOOL_LITERALS = frozenset({
    "null",
    "~",
    "true",
    "false",
    "yes",
    "no",
    "on",
    "off",
})
_YAML_FLOW_OR_INDICATOR_STARTS = frozenset({"[", "]", "{", "}", "&", "*", "!", "%", "@", "`", ",", "?"})
_YAML_BLOCK_HEADERS = frozenset({"|", "|-", "|+", ">", ">-", ">+"})


def _leading_whitespace(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _validate_yaml_key(key: object, path: Path) -> str:
    assert isinstance(key, str) and key and all(ch.isalnum() or ch in ("_", "-") for ch in key), (
        f"{path}: invalid YAML frontmatter key {key!r}"
    )
    return key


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
    assert value.lower() not in _YAML_NULL_OR_BOOL_LITERALS, f"{path}: non-string YAML literal for {key!r}: {value!r}"
    assert value[0] not in _YAML_FLOW_OR_INDICATOR_STARTS, (
        f"{path}: malformed or non-scalar YAML value for {key!r}: {value!r}"
    )
    assert ": " not in value and ":\t" not in value and not value.endswith(":"), (
        f"{path}: unquoted YAML mapping separator in plain scalar for {key!r}: {value!r}"
    )
    assert " #" not in value and "\t#" not in value, (
        f"{path}: unquoted YAML comment marker in plain scalar for {key!r}: {value!r}"
    )
    return value


def _parse_frontmatter_with_pyyaml(frontmatter_text: str, path: Path) -> dict[str, str]:
    yaml_mod = _YAML_MODULE
    assert yaml_mod is not None

    class _StrictFrontmatterLoader(yaml_mod.SafeLoader):
        pass

    def _construct_unique_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise AssertionError(f"{path}: duplicate YAML frontmatter key {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictFrontmatterLoader.add_constructor(
        yaml_mod.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_unique_mapping,
    )
    try:
        parsed = yaml_mod.load(frontmatter_text, Loader=_StrictFrontmatterLoader)
    except yaml_mod.YAMLError as exc:
        raise AssertionError(f"{path}: invalid YAML frontmatter: {exc}") from exc
    assert isinstance(parsed, dict) and parsed, f"{path}: YAML frontmatter must be a non-empty mapping"
    fields: dict[str, str] = {}
    for raw_key, raw_value in parsed.items():
        key = _validate_yaml_key(raw_key, path)
        assert isinstance(raw_value, str) and raw_value.strip(), (
            f"{path}: frontmatter field {key!r} must be a non-empty string, got {raw_value!r}"
        )
        fields[key] = raw_value.strip()
    return fields


def _parse_frontmatter_stdlib(frontmatter_lines: list[str], path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    index = 0
    total = len(frontmatter_lines)
    while index < total:
        line = frontmatter_lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            index += 1
            continue
        indent = _leading_whitespace(line)
        assert "\t" not in indent, f"{path}: tab indentation is invalid in YAML frontmatter"
        assert not indent, f"{path}: unexpected indented line in YAML frontmatter: {line!r}"
        assert ":" in line, f"{path}: malformed YAML frontmatter mapping line: {line!r}"
        key, rest = line.split(":", 1)
        key = _validate_yaml_key(key.strip(), path)
        assert key not in fields, f"{path}: duplicate YAML frontmatter key {key!r}"
        val = rest.strip()
        if val in _YAML_BLOCK_HEADERS:
            block_lines: list[str] = []
            index += 1
            while index < total:
                cont = frontmatter_lines[index]
                if not cont.strip():
                    block_lines.append("")
                    index += 1
                    continue
                cont_indent = _leading_whitespace(cont)
                assert "\t" not in cont_indent, f"{path}: tab indentation in YAML block scalar for {key!r}"
                if not cont_indent:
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
        while index < total:
            cont = frontmatter_lines[index]
            if not cont.strip():
                index += 1
                continue
            cont_indent = _leading_whitespace(cont)
            assert "\t" not in cont_indent, (
                f"{path}: tab indentation in YAML frontmatter continuation for {key!r}"
            )
            if not cont_indent:
                break
            parts.append(cont.strip())
            index += 1
        fields[key] = _validate_yaml_scalar(key, " ".join(parts), path)
    assert fields, f"{path}: YAML frontmatter must be a non-empty mapping"
    return fields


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
    body_lines = lines[1:closing]
    if _YAML_MODULE is not None:
        return _parse_frontmatter_with_pyyaml("\n".join(body_lines), path)
    return _parse_frontmatter_stdlib(body_lines, path)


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
