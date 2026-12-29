"""Explicit network-enabled integration smoke for the standard skills CLI.

Run through AGCoord with a task-owned npm_config_cache. This is not part of the
ordinary Python gate and never installs into global agent directories.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[1]
try:
    from howhard._os_compat import is_link_or_junction, run_process_tree
except ModuleNotFoundError:
    sys.path.insert(0, str(SOURCE / "src"))
    from howhard._os_compat import is_link_or_junction, run_process_tree

AGENTS = ["codex", "claude-code", "antigravity", "antigravity-cli"]
SKILLS = ["howhard", "attribute-failure"]


def verify_installed_skill(source: Path, project: Path, skill: str, *, platform: str | None = None) -> None:
    """Verify both .agents and .claude installed skill contents and link targets stay inside project."""
    target = sys.platform if platform is None else platform
    installed = project / ".agents/skills" / skill
    claude_skill = project / ".claude/skills" / skill
    expected_root = installed.resolve()
    project_root = project.resolve()
    assert expected_root.is_relative_to(project_root), f"{installed} escaped {project_root}"

    if target == "win32":
        if is_link_or_junction(claude_skill):
            resolved_claude = claude_skill.resolve()
            assert resolved_claude == expected_root, (
                f"{claude_skill} resolved to {resolved_claude}, expected {expected_root}"
            )
        else:
            assert claude_skill.is_dir(), f"{claude_skill} is neither a link/junction nor a directory"
    else:
        assert claude_skill.is_symlink(), f"{claude_skill} must be a symlink on POSIX"
        resolved_claude = claude_skill.resolve()
        assert resolved_claude == expected_root, (
            f"{claude_skill} resolved to {resolved_claude}, expected {expected_root}"
        )

    for original in (source / "skills" / skill).rglob("*"):
        if original.is_file():
            relative = original.relative_to(source / "skills" / skill)
            expected_bytes = original.read_bytes()
            assert (installed / relative).read_bytes() == expected_bytes, f"Mismatch at {installed / relative}"
            assert (claude_skill / relative).read_bytes() == expected_bytes, f"Mismatch at {claude_skill / relative}"


def verify_removed_skill(project: Path, skill: str) -> None:
    """Verify neither the installed skill nor any dangling symlink/junction remains after removal."""
    for location in (project / ".agents/skills" / skill, project / ".claude/skills" / skill):
        assert not location.exists(), f"Skill directory still exists after removal: {location}"
        assert not os.path.lexists(location), f"Dangling alias remains after removal: {location}"
        assert not is_link_or_junction(location), f"Link or junction remains after removal: {location}"


def run(project: Path, environment: dict[str, str], *arguments: str) -> str:
    npx = shutil.which("npx") or "npx"
    command = [npx, "--yes", "skills@1.7.4", *arguments]
    print("$ " + " ".join(command), flush=True)
    process, output, _ = run_process_tree(
        command,
        timeout=180,
        graceful_timeout=10,
        cwd=project,
        env=environment,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(output, flush=True)
    if process.returncode:
        raise SystemExit(process.returncode)
    return output


def main() -> None:
    environment = {**os.environ, "DO_NOT_TRACK": "1"}
    if not environment.get("npm_config_cache"):
        raise SystemExit("Set npm_config_cache to a task-owned temporary directory")

    with tempfile.TemporaryDirectory(prefix="howhard-standard-skills-") as temporary:
        project = Path(temporary)
        discovered = run(project, environment, "add", str(SOURCE), "--list")
        assert all(skill in discovered for skill in SKILLS)
        run(project, environment, "add", str(SOURCE), "--skill", *SKILLS, "--agent", *AGENTS, "--yes")
        for skill in SKILLS:
            verify_installed_skill(SOURCE, project, skill)
        for agent in AGENTS:
            listed = run(project, environment, "list", "--agent", agent)
            assert all(skill in listed for skill in SKILLS)
        run(project, environment, "add", str(SOURCE), "--skill", *SKILLS, "--agent", *AGENTS, "--yes")
        for skill in SKILLS:
            verify_installed_skill(SOURCE, project, skill)
        run(project, environment, "remove", *SKILLS, "--yes")
        for skill in SKILLS:
            verify_removed_skill(project, skill)
        listed = run(project, environment, "list", "--agent", *AGENTS)
        assert all(skill not in listed for skill in SKILLS)
    print("Verified both skills' discovery, all four agent IDs, references, repeat and removal")


if __name__ == "__main__":
    main()
