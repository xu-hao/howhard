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

source = Path(__file__).resolve().parents[1]
try:
    from howhard._os_compat import is_link_or_junction, run_process_tree
except ModuleNotFoundError:
    sys.path.insert(0, str(source / "src"))
    from howhard._os_compat import is_link_or_junction, run_process_tree

agents = ["codex", "claude-code", "antigravity", "antigravity-cli"]
skills = ["howhard", "attribute-failure"]
environment = {**os.environ, "DO_NOT_TRACK": "1"}
if not environment.get("npm_config_cache"):
    raise SystemExit("Set npm_config_cache to a task-owned temporary directory")


def run(project, *arguments):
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


with tempfile.TemporaryDirectory(prefix="howhard-standard-skills-") as temporary:
    project = Path(temporary)
    discovered = run(project, "add", str(source), "--list")
    assert all(skill in discovered for skill in skills)
    run(project, "add", str(source), "--skill", *skills, "--agent", *agents, "--yes")
    for skill in skills:
        installed = project / ".agents/skills" / skill
        for original in (source / "skills" / skill).rglob("*"):
            if original.is_file():
                relative = original.relative_to(source / "skills" / skill)
                assert (installed / relative).read_bytes() == original.read_bytes()
        claude_skill = project / ".claude/skills" / skill
        if sys.platform == "win32":
            assert is_link_or_junction(claude_skill) or claude_skill.is_dir()
        else:
            assert claude_skill.is_symlink()
    for agent in agents:
        listed = run(project, "list", "--agent", agent)
        assert all(skill in listed for skill in skills)
    run(project, "add", str(source), "--skill", *skills, "--agent", *agents, "--yes")
    for skill in skills:
        assert (project / ".agents/skills" / skill / "SKILL.md").read_bytes() == (source / "skills" / skill / "SKILL.md").read_bytes()
    run(project, "remove", *skills, "--yes")
    for skill in skills:
        assert not (project / ".agents/skills" / skill).exists()
        assert not (project / ".claude/skills" / skill).exists()
    listed = run(project, "list", "--agent", *agents)
    assert all(skill not in listed for skill in skills)
print("Verified both skills' discovery, all four agent IDs, references, repeat and removal")
