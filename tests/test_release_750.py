"""Release metadata and historical notes at public installation boundaries."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import howhard


ROOT = Path(__file__).resolve().parents[1]


def test_release_version_and_installation_examples():
    for name in ("plugin.json", ".claude-plugin/plugin.json", ".antigravity-plugin/plugin.json"):
        assert json.loads((ROOT / name).read_text(encoding="utf-8"))["version"] == howhard.__version__
    for name in ("README.md", "docs/quickstart.md"):
        page = (ROOT / name).read_text(encoding="utf-8")
        assert f"@v{howhard.__version__}" in page
        assert f"howhard {howhard.__version__}" in page
    result = subprocess.run([sys.executable, "-m", "howhard", "--version"],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == f"howhard {howhard.__version__}"


def test_release_notes_preserve_published_740_and_describe_750():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(howhard.__version__)} — \d{{4}}-\d{{2}}-\d{{2}}$", changelog, re.MULTILINE)
    notes_750 = changelog.split("## 7.5.0 — 2026-12-31\n", 1)[1].split("\n## 7.4.0", 1)[0]
    assert "#255" in notes_750 and "#257" in notes_750
    assert "v8" in notes_750 and "v9" in notes_750
    assert "cleanup-payloads --dry-run" in notes_750
    published_740 = changelog.split("## 7.4.0 — 2026-12-31\n", 1)[1].split("\n## 7.3.3", 1)[0]
    assert hashlib.sha256(published_740.encode("utf-8")).hexdigest() == (
        "85164a1a60ebdade85cb4ed40f88523c64a4c159d4262e190ee3f029e9371837"
    )
