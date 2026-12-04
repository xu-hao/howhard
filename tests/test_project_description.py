"""The project description that retrieval and the independent reader see instead of project files."""

import json
import subprocess
from pathlib import Path

import pytest
from tokenizers.implementations import BertWordPieceTokenizer

from conftest import inventory
from howhard import Engine, load_config
from howhard.context import DESCRIPTION_FILE, capture_project, derived_description, project_description
from howhard.retrieval import records, task_text
from howhard.validation import HowHardError

# The default reranker's own vocabulary: token counts here are the ones the model sees.
VOCAB = Path(__file__).parent / "fixtures" / "reranker-vocab.txt"

README = """# widget

[![build](https://ci.example/badge.svg)](https://ci.example)
<img src="logo.png" width="80" alt="widget logo">

*A tagline that says what widget is for.*

[Read the documentation](https://docs.example).

Widget turns ledger exports into reconciled monthly statements. It reads CSV and
OFX files, matches transactions across accounts, and flags the ones it cannot match.

## Install

```sh
pip install widget
```
"""
DERIVED = ("A tagline that says what widget is for. Widget turns ledger exports into reconciled monthly "
           "statements. It reads CSV and OFX files, matches transactions across accounts, and flags the ones "
           "it cannot match.")
# Usage sections long enough to fill the snapshot's documentation half on their own.
LONG = "\n".join(f"## Usage {i}\n\nRun `widget reconcile --month {i}` to rebuild statement {i} from the ledger "
                 f"exports, then review the unmatched transactions it lists before closing the month.\n"
                 for i in range(80))


def git(directory, *args):
    subprocess.run(["git", "-C", str(directory), "-c", "user.name=Test", "-c", "user.email=test@example.test", *args],
                   check=True, capture_output=True)


def test_record_text_keeps_characteristics_and_description_inside_the_reranker_window(tmp_path):
    (tmp_path / "README.md").write_text(README + LONG)
    snapshot = capture_project(load_config(directory=tmp_path))
    assert len(snapshot["text"]) > 8000 and "pip install widget" in snapshot["text"]
    text = task_text("bugfix", {"task_text": "Fix the rounding of reconciled monthly totals", "project_context": snapshot})
    # Characteristics and description follow the task and its category, with no project files between.
    assert text == ("Task: Fix the rounding of reconciled monthly totals\nTask category: bugfix\n"
                    f"Project characteristics: {json.dumps(snapshot['parameters'], sort_keys=True)}\n"
                    f"Project description: {DERIVED}")
    tokens = BertWordPieceTokenizer(str(VOCAB), lowercase=True).encode(text).ids
    assert len(tokens) <= 512  # Special tokens included: nothing of the record is cut off.


def test_description_is_derived_the_same_way_from_a_stored_record_and_a_fresh_capture(tmp_path):
    (tmp_path / "README.md").write_text(README)
    engine = Engine(directory=tmp_path)
    fresh = capture_project(engine.config)
    assert "description" not in fresh and project_description(fresh) == DERIVED
    chosen = engine.pick("bookkeeping", task_text="update the documentation", seed=1, native_candidates=inventory())
    engine.observe("bookkeeping", chosen["chosen"]["model"], chosen["chosen"]["effort"], "clean",
                   decision=chosen["decision_id"], id="run-1")
    # The project moves on; the stored run keeps the snapshot it was captured with.
    (tmp_path / "README.md").write_text("# widget\n\nA rewrite that does something else entirely now.\n")
    engine.refresh()
    [stored] = [r for r in engine.rows if r["id"] == "run-1"]
    assert stored["project_context"] == fresh
    [record] = records(rows=[stored])
    assert record["text"] == task_text("bookkeeping", {"task_text": "update the documentation", "project_context": fresh})
    assert record["text"].endswith(f"Project description: {DERIVED}")


def test_description_file_is_captured_used_and_bounded(tmp_path):
    (tmp_path / "README.md").write_text(README)
    (tmp_path / DESCRIPTION_FILE).write_text("  Widget reconciles ledger exports into monthly statements.\n"
                                             "It is a Python library with a command line.  \n")
    snapshot = capture_project(load_config(directory=tmp_path))
    assert snapshot["description"] == ("Widget reconciles ledger exports into monthly statements.\n"
                                       "It is a Python library with a command line.")
    written = "Widget reconciles ledger exports into monthly statements. It is a Python library with a command line."
    assert project_description(snapshot) == written
    assert task_text("bugfix", {"task_text": "x", "project_context": snapshot}).endswith(f"Project description: {written}")
    (tmp_path / DESCRIPTION_FILE).write_text("word " * 250)
    with pytest.raises(HowHardError, match=r"\.howhard-description: 1,249 characters; shorten it to at most 1,000"):
        capture_project(load_config(directory=tmp_path))
    (tmp_path / DESCRIPTION_FILE).write_text(" \n")  # An empty file is no description.
    assert "description" not in capture_project(load_config(directory=tmp_path))


def test_independent_reader_gets_the_description_not_the_project_files(tmp_path):
    (tmp_path / "README.md").write_text(README + LONG)
    (tmp_path / DESCRIPTION_FILE).write_text("Widget reconciles ledger exports into monthly statements.\n")
    pending = Engine(directory=tmp_path).prepare("bookkeeping", "update the documentation", native_candidates=inventory())
    project = pending["baseline_request"]["context"]["project_context"]
    assert project["description"] == "Widget reconciles ledger exports into monthly statements."
    assert set(project) == {"parameters", "revision", "description"}
    assert "pip install widget" not in json.dumps(pending["baseline_request"])
    assert pending["project_description"] == {"source": "file", "file": DESCRIPTION_FILE, "stale": None,
                                              "text": "Widget reconciles ledger exports into monthly statements."}


def test_context_names_the_commits_when_the_readme_changed_after_the_description(tmp_path):
    (tmp_path / "README.md").write_text(README)
    (tmp_path / DESCRIPTION_FILE).write_text("Widget reconciles ledger exports into monthly statements.\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "describe")
    engine = Engine(directory=tmp_path)

    def notice():
        return engine.prepare("bookkeeping", "update the documentation", native_candidates=inventory())["project_description"]

    assert notice()["stale"] is None
    (tmp_path / "README.md").write_text(README + "\nWidget now also exports statements as PDF.\n")
    git(tmp_path, "commit", "-qam", "readme")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD", "HEAD~1"], capture_output=True, text=True,
                          check=True).stdout.split()
    stale = notice()["stale"]
    assert (stale["readme_commit"], stale["description_commit"]) == (head[0], head[1])
    assert head[0][:12] in stale["notice"] and head[1][:12] in stale["notice"]
    (tmp_path / DESCRIPTION_FILE).write_text("Widget reconciles ledger exports into monthly statements and PDFs.\n")
    git(tmp_path, "commit", "-qam", "describe again")
    assert notice()["stale"] is None


@pytest.mark.parametrize("text,expected", [
    pytest.param(README + LONG, DERIVED, id="readme-opening-prose"),
    pytest.param("# widget\n\n- Reconciles ledger exports.\n- Flags unmatched transactions\n  across accounts\n\n## Use\n",
                 "Reconciles ledger exports. Flags unmatched transactions across accounts.", id="list-items"),
    pytest.param('[project]\nname = "widget"\ndescription = "Reconcile ledger exports into monthly statements"\n'
                 "# widget\n\n## Install\n\n```sh\npip install widget\n```\n",
                 "Reconcile ledger exports into monthly statements", id="manifest-fallback"),
    pytest.param('import os\n"""Widget internals for matching transactions."""\n'
                 "Indexes are rebuilt on each run and never stored anywhere at all.\n", "", id="source-heads-only"),
    pytest.param("# widget\n\n" + " ".join(f"Sentence {i} explains one more thing that widget does for its users." for i in range(20)),
                 # Each sentence is 67 characters: eight make 543, a ninth would make 611.
                 " ".join(f"Sentence {i} explains one more thing that widget does for its users." for i in range(8)),
                 id="cut-on-a-sentence-boundary"),
    pytest.param("# widget\n\nWidget reconciles ledger exports for accounts in\n| a | table |\n", "", id="unfinished-sentence-dropped"),
])
def test_derived_description(text, expected):
    assert derived_description(text) == expected


def test_top_level_readme_comes_before_nested_ones(tmp_path):
    # Folders such as .devcontainer/ and Docs/ sort before README.md by path.
    (tmp_path / "README.md").write_text(README)
    for folder in (".devcontainer", "Docs"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "README.md").write_text(f"# {folder}\n\nThis folder holds settings that only contributors need to read.\n")
    assert project_description(capture_project(load_config(directory=tmp_path))) == DERIVED


def test_prototype_keeps_the_description_its_run_had(tmp_path):
    from howhard.prototypes import synthesize_representative
    header = "".join(f'<a href="https://example.test/{i}"><img src="badge-{i}.svg" alt="badge {i}"></a>\n' for i in range(40))
    (tmp_path / "README.md").write_text(header + "\nWidget reconciles ledger exports into monthly statements. "
                                        "It reads CSV and OFX files.\n")
    snapshot = capture_project(load_config(directory=tmp_path))
    assert snapshot["text"].index("Widget reconciles") > 2048
    representative = synthesize_representative("bugfix", {"task_text": "Fix totals", "project_context": snapshot})
    assert project_description(representative["representative_context"]) == project_description(snapshot) == (
        "Widget reconciles ledger exports into monthly statements. It reads CSV and OFX files.")


def test_an_uncommitted_revision_of_the_description_is_not_stale(tmp_path):
    (tmp_path / "README.md").write_text(README)
    (tmp_path / DESCRIPTION_FILE).write_text("Widget reconciles ledger exports into monthly statements.\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "describe")
    (tmp_path / "README.md").write_text(README + "\nWidget now also exports statements as PDF.\n")
    git(tmp_path, "commit", "-qam", "readme")
    engine = Engine(directory=tmp_path)
    (tmp_path / DESCRIPTION_FILE).write_text("Widget reconciles ledger exports into monthly statements and PDFs.\n")
    assert engine.prepare("bookkeeping", "describe", native_candidates=inventory())["project_description"]["stale"] is None


@pytest.mark.parametrize("text,expected", [
    pytest.param("Widget\n======\n\n.. image:: https://img.shields.io/pypi/v/widget.svg\n    :target: https://pypi.org/project/widget\n"
                 "    :alt: PyPI version\n\nWidget reconciles ledger exports.\n", "Widget reconciles ledger exports.",
                 id="restructuredtext-badges"),
    pytest.param("# widget\n\n<!--\nThis README is generated from a template; do not edit it by hand.\n-->\n\n"
                 "Widget reconciles ledger exports.\n", "Widget reconciles ledger exports.", id="html-comment"),
    pytest.param("# widget\n\nWidget reconciles ledger exports into monthly statements. It reads CSV and",
                 "Widget reconciles ledger exports into monthly statements.", id="text-ends-mid-sentence"),
    pytest.param('r"""Widget internals for matching ledger transactions."""\n', "", id="raw-docstring"),
    pytest.param("-- Schema for the ledger tables used by every report\nCREATE TABLE ledger (id int);\n", "", id="sql-head"),
    pytest.param("# widget\n\n```sh\npip install widget\n```\n\n## License\n\nMIT licensed. See LICENSE for details.\n"
                 '[project]\nname = "widget"\ndescription = "Reconcile ledger exports into monthly statements"\n',
                 "Reconcile ledger exports into monthly statements", id="license-section-is-not-a-description"),
    pytest.param("# 工具\n\n这是一个用于对账的工具。它读取CSV文件并匹配交易。\n", "这是一个用于对账的工具。它读取CSV文件并匹配交易。",
                 id="text-without-spaces"),
])
def test_derived_description_review_cases(text, expected):
    assert derived_description(text) == expected


def captured(tmp_path, files):
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(content)
    return project_description(capture_project(load_config(directory=tmp_path)))


def test_description_stops_at_the_end_of_the_top_level_readme(tmp_path):
    assert captured(tmp_path, {
        "README.md": "# widget\n\nWidget reconciles ledger exports into statements.\n",
        ".devcontainer/README.md": "This folder holds the development container settings for contributors.\n",
        "Docs/README.md": "Build the docs with sphinx before you publish them anywhere.\n",
    }) == "Widget reconciles ledger exports into statements."


def test_a_readme_that_ends_without_a_full_stop_still_describes_the_project(tmp_path):
    assert captured(tmp_path, {"README.md": "# widget\n\nWidget reconciles ledger exports into monthly statements"}) == (
        "Widget reconciles ledger exports into monthly statements.")


def test_the_english_readme_is_preferred_to_a_translation(tmp_path):
    assert captured(tmp_path, {
        "README.cn.md": "# 工具\n\n这是一个用于对账的工具。它读取CSV文件。\n",
        "README.md": "# widget\n\nWidget reconciles ledger exports into monthly statements.\n",
    }) == "Widget reconciles ledger exports into monthly statements."


def test_readme_prose_that_starts_like_code_is_still_prose(tmp_path):
    assert captured(tmp_path, {"README.md": "# widget\n\nUPDATE your ledgers once a month and widget reconciles them.\n",
                               "widget.sql": "-- Schema for the ledger tables\nCREATE TABLE ledger (id int);\n"}) == (
        "UPDATE your ledgers once a month and widget reconciles them.")


@pytest.mark.parametrize("text,expected", [
    pytest.param("# setuptools\n\nSetuptools packages Python projects for distribution.\n",
                 "Setuptools packages Python projects for distribution.", id="title-word-like-an-aside"),
    pytest.param("Installer\n=========\n\nInstaller places applications on managed laptops.\n",
                 "Installer places applications on managed laptops.", id="underlined-title-like-an-aside"),
    pytest.param("# Release Please\n\nRelease Please writes release pull requests from commit history.\n\n"
                 "## Overview\n\nA later section that is not the opening prose.\n",
                 "Release Please writes release pull requests from commit history.", id="title-before-a-later-section"),
    pytest.param("# widget\n\n## Supported formats\n\nWidget reads CSV and OFX ledger exports from most banks.\n",
                 "Widget reads CSV and OFX ledger exports from most banks.", id="supported-is-not-support"),
    pytest.param("Widget\n======\n\n.. note::\n\n   This project is archived and unmaintained now.\n\n"
                 "Widget reconciles ledger exports.\n", "Widget reconciles ledger exports.", id="restructuredtext-note-body"),
    pytest.param("## Installation\n\npip install widget now please.\n\n## About\n\nWidget reconciles ledger exports.\n",
                 "Widget reconciles ledger exports.", id="section-heading-is-not-a-title"),
])
def test_derived_description_second_review_cases(text, expected):
    assert derived_description(text) == expected


def test_a_readme_cut_by_the_capture_limit_keeps_only_finished_sentences(tmp_path):
    (tmp_path / "README.md").write_text("# widget\n\nWidget reconciles ledger exports into monthly statements. "
                                        + "and more " * 2000)
    snapshot = capture_project(load_config(directory=tmp_path))
    assert len(snapshot["text"]) <= 16384 and snapshot["text"].endswith("\f…")
    assert project_description(snapshot) == "Widget reconciles ledger exports into monthly statements."
    # A README that fills the documentation half exactly is whole: its last sentence stays.
    budget = 16384 // 2
    tail = "Widget reconciles ledger exports. It reads CSV files"
    head = "\f" + "README.md" + "\n"
    (tmp_path / "README.md").write_text(" " * (budget - len(head) - 2 - len(tail)) + tail)
    snapshot = capture_project(load_config(directory=tmp_path))
    assert snapshot["text"].endswith(tail + "\n\f")
    assert project_description(snapshot) == "Widget reconciles ledger exports. It reads CSV files."
