"""The project description that retrieval and the readers see instead of project files."""

from copy import deepcopy
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers.implementations import BertWordPieceTokenizer

from conftest import forecast_request, inventory, row
from howhard import Engine, load_config, semantic
from howhard.context import DESCRIPTION_FILE, capture_project, derived_description, project_description
from howhard.decisions import load
from howhard.payload_store import get
from howhard.retrieval import RetrievalPipeline, records, task_text
from howhard.validation import HowHardError
from test_semantic import FixtureLLM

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
                          encoding="utf-8", check=True).stdout.split()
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
        (tmp_path / name).write_text(content, encoding="utf-8")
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


# The memory reader's request (#224): a short description stands where the captured project files were.

TASK = "Reconcile the monthly ledger export statements"
CELLS = inventory([("opus", "high"), ("sonnet", "medium")])
EARLIER = "Widget reconciles ledger exports into monthly statements."
CURRENT = "Widget reconciles ledger exports into monthly statements and exports them as PDF."
GADGET = ("# gadget\n\nGadget rotates service credentials for hosted databases.\n\n## Install\n\n"
          "```sh\npip install gadget\n```\n")
GADGET_DESCRIPTION = "Gadget rotates service credentials for hosted databases."
SHOWN = {"parameters", "revision", "description"}
QUERIES = [{"tool": "evidence.search", "query": "Rotate service credentials"},
           {"tool": "evidence.read", "id": "run-9"},
           {"tool": "project.read", "path": "README.md"}]


class TaskWords:
    """Retrieval double: precedents rank by the words their task line shares with the query's first line."""
    identity = "task-words-double-v1"
    dimensions = 32

    def encode(self, texts, *, query=False):
        return np.asarray([np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype=np.uint8) for t in texts],
                          dtype=np.float32) - 127

    def score(self, query, documents):
        wanted = set(query.splitlines()[0].casefold().split())
        return [len(wanted & set(d.splitlines()[0].casefold().split())) for d in documents]


class EvidenceReader(FixtureLLM):
    """A memory reader that asks once for precedents and a file, and then answers."""

    def complete(self, request):
        asked = any(item["request"]["tool"] == "evidence.read" for item in request.get("retrieval", ()))
        if request.get("phase") == "memory" and not asked:
            self.calls.append(deepcopy(request))
            return {"request_more": deepcopy(QUERIES)}
        return super().complete(request)


def shown(snapshot, description):
    """What a reader is given of a snapshot: its parameters, revision and description, not its files."""
    return {"parameters": snapshot["parameters"], "revision": snapshot["revision"], "description": description}


def project_contexts(value):
    """Every project context in a request, wherever it sits."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "project_context":
                yield item
            else:
                yield from project_contexts(item)
    elif isinstance(value, list):
        for item in value:
            yield from project_contexts(item)


@pytest.fixture
def ledger(project, tmp_path):
    """Ten recorded runs, each with the snapshot of its day, and a project that has moved on since.

    Runs 1-8 are about the new task and 9 and 10 are not, so only a search or a read by ID shows them.
    Runs 1-6 were captured under an earlier description file; runs 7 and 9 come from another project
    with no such file, whose description is derived from its README; runs 8 and 10 have no context.
    """
    config = project()
    root = config.base
    git(root, "init", "-q")
    (root / ".gitignore").write_text(".howhard/\n")
    (root / "README.md").write_text(README)
    (root / DESCRIPTION_FILE).write_text(EARLIER + "\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "describe")
    earlier = capture_project(config)
    (tmp_path / "gadget").mkdir()
    (tmp_path / "gadget" / "README.md").write_text(GADGET)
    gadget = capture_project(load_config(directory=tmp_path / "gadget"))
    assert project_description(gadget) == GADGET_DESCRIPTION
    contexts = [earlier] * 6 + [gadget, None, gadget, None]
    log = config.path(config.data["logs"][0]["path"])
    log.write_text("".join(json.dumps(row(i, task="Y", task_text=TASK if i <= 8 else "Rotate service credentials",
                                           project_context=context)) + "\n" for i, context in enumerate(contexts, 1)))
    # The project moves on: a new description, and an install note that no reader is shown.
    (root / DESCRIPTION_FILE).write_text(CURRENT + "\n")
    (root / "README.md").write_text(README + "\nRun `widget doctor` after each upgrade.\n")
    full = {f"run-{i}": context for i, context in enumerate(contexts, 1)}
    model = TaskWords()
    return SimpleNamespace(
        config=config, root=root, earlier=earlier, gadget=gadget, current=capture_project(config), full=full,
        shown={name: None if context is None else shown(context, EARLIER if context is earlier else GADGET_DESCRIPTION)
               for name, context in full.items()},
        stages=RetrievalPipeline(config.state_root, embedder=model, reranker=model))


def assert_described(request, engine, ledger):
    """Every snapshot in a memory reader's request is its description; the rest of each run is whole."""
    snapshots = list(project_contexts(request))
    assert snapshots and all(item is None or set(item) == SHOWN for item in snapshots)
    assert request["context"]["project_context"] == shown(ledger.current, CURRENT)
    rows = list(request["evidence"])
    for item in request["retrieval"]:
        if item["request"]["tool"] in ("evidence.search", "evidence.read"):
            rows += item["result"] if isinstance(item["result"], list) else [item["result"]]
    assert rows
    for item in rows:
        assert item["project_context"] == ledger.shown[item["id"]]
        assert {**item, "project_context": None} == {**engine.evidence(item["id"]), "project_context": None}
    # No project file is in the request except the ones the reader asked to read.
    rest = json.dumps({**request, "retrieval": [i for i in request["retrieval"] if i["request"]["tool"] != "project.read"]})
    assert not [marker for marker in ("pip install widget", "pip install gadget", "widget doctor") if marker in rest]
    assert not [s for s in (ledger.earlier, ledger.gadget, ledger.current) if s["fingerprint"] in rest]


def test_context_request_shows_the_description_not_the_project_files(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = engine.prepare("Y", TASK, native_candidates=CELLS)
    assert pending["stage"] == pending["request"]["kind"] == "filter"
    assert [r["id"] for r in pending["request"]["evidence"]] == [f"run-{i}" for i in range(1, 9)]
    assert_described(pending["request"], engine, ledger)
    # A run recorded with no project context has none to describe.
    assert pending["request"]["evidence"][7]["project_context"] is None


def test_retrieved_evidence_shows_the_description_not_the_project_files(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = engine.prepare("Y", TASK, native_candidates=CELLS)
    request = engine.retrieve(pending["request_id"], QUERIES)["request"]
    results = {item["request"]["tool"]: item["result"] for item in request["retrieval"]}
    assert {"run-9", "run-10"} <= {r["id"] for r in results["evidence.search"]}
    assert results["evidence.read"]["project_context"] == shown(ledger.gadget, GADGET_DESCRIPTION)
    # A file the reader asks to read is shown as it is.
    assert results["project.read"]["text"] == (ledger.root / "README.md").read_text(encoding="utf-8")
    assert_described(request, engine, ledger)


def test_forecast_request_shows_the_description_not_the_project_files(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = forecast_request(engine, engine.prepare("Y", TASK, native_candidates=CELLS))
    assert pending["stage"] == "forecast" and pending["request"]["kind"] == "predict"
    assert_described(pending["request"], engine, ledger)
    retrieved = engine.retrieve(pending["request_id"], QUERIES)
    assert retrieved["stage"] == "forecast"
    assert [item["request"]["tool"] for item in retrieved["request"]["retrieval"]][1:] == [q["tool"] for q in QUERIES]
    assert_described(retrieved["request"], engine, ledger)


def test_memory_reader_is_called_with_the_description_not_the_project_files(ledger):
    provider = EvidenceReader()
    engine = Engine(ledger.config, llm=provider, retrieval=ledger.stages)
    engine.pick("Y", TASK, native_candidates=CELLS, seed=1)
    memory = [call for call in provider.calls if call.get("phase") == "memory"]
    # Each stage asks once for more and then answers, so its second call carries what was retrieved.
    assert [(call["kind"], len(call["retrieval"])) for call in memory] == [
        ("filter", 1), ("filter", 4), ("predict", 1), ("predict", 4)]
    for call in memory:
        assert_described(call, engine, ledger)
    # The independent reader's requests carry descriptions as well.
    for call in provider.calls:
        assert all(item is None or set(item) == SHOWN for item in project_contexts(call))


def test_receipts_runs_and_the_writer_request_keep_the_full_snapshots(ledger):
    provider = EvidenceReader()
    engine = Engine(ledger.config, llm=provider, retrieval=ledger.stages)
    result = engine.pick("Y", TASK, native_candidates=CELLS, seed=1)
    receipt = load(ledger.config, result["decision_id"])
    assert receipt["context"]["project_context"] == ledger.current
    state = receipt["semantic"]
    assert {r["id"]: r["project_context"] for r in state["evidence"]} == {f"run-{i}": ledger.full[f"run-{i}"] for i in range(1, 9)}
    retrieved = {item["request"]["tool"]: item["result"] for item in state["retrieval"]}
    assert retrieved["evidence.read"] == engine.evidence("run-9")
    assert {r["id"]: r["project_context"] for r in retrieved["evidence.search"]} == {
        r["id"]: ledger.full[r["id"]] for r in retrieved["evidence.search"]}
    # The run recorded from the decision keeps the snapshot captured for it, and so does the writer's request.
    observed = engine.observe_decision(result["decision_id"], "clean", id="run-11")
    assert observed["project_context"] == ledger.current == engine.evidence("run-11")["project_context"]
    writer = provider.calls[-1]
    assert writer["kind"] == "learn" and writer["observation"]["project_context"] == ledger.current
    context = engine.memory_learning_context("run-11")["request"]
    assert context["observation"]["project_context"] == ledger.current
    full = {**ledger.full, "run-11": ledger.current}
    assert context["evidence"] and all(r["project_context"] == full[r["id"]] for r in context["evidence"])


def test_the_stored_request_keeps_the_snapshots_that_the_reader_is_shown_without(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = engine.prepare("Y", TASK, native_candidates=CELLS)
    retrieved = engine.retrieve(pending["request_id"], QUERIES[:2])
    stored = json.loads(get(ledger.config, "requests", retrieved["request_id"]))["payload"]
    assert stored["context"]["project_context"] == ledger.current
    assert {r["id"]: r["project_context"] for r in stored["evidence"]} == {f"run-{i}": ledger.full[f"run-{i}"] for i in range(1, 9)}
    assert stored["retrieval"][-1]["result"] == engine.evidence("run-9")
    before = deepcopy(stored)
    assert semantic.visible_request(stored) == retrieved["request"]
    assert stored == before


def test_project_read_still_checks_the_snapshot_that_the_reader_is_shown_without(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = engine.prepare("Y", TASK, native_candidates=CELLS)
    first = engine.retrieve(pending["request_id"], [QUERIES[1]])
    second = engine.retrieve(first["request_id"], [QUERIES[2]])
    assert second["request"]["retrieval"][-1]["result"]["text"] == (ledger.root / "README.md").read_text(encoding="utf-8")
    (ledger.root / "README.md").write_text("A different project state after the request")
    with pytest.raises(HowHardError, match="Project changed"):
        engine.retrieve(second["request_id"], [QUERIES[2]])


def test_a_precedent_read_by_id_keeps_the_exact_version_of_its_expert(ledger):
    engine = Engine(ledger.config, retrieval=ledger.stages)
    pending = forecast_request(engine, engine.prepare("Y", TASK, native_candidates=CELLS))
    assert "run-9" not in {r["id"] for r in pending["request"]["evidence"]}
    retrieved = engine.retrieve(pending["request_id"], [QUERIES[1]])
    prefix = "memory:execution:run-9:"
    [expert] = [e for e in retrieved["request"]["beliefs"]["experts"] if e["key"].startswith(prefix)]
    # The version follows from the whole run, not from the description of it that the reader is shown.
    version = semantic.execution_memory(engine.evidence("run-9"))["version"]
    assert expert["key"] == prefix + str(version)
    response = FixtureLLM().complete(retrieved["baseline_request"])
    response["memory_forecasts"] = [{"id": "execution:run-9", "version": version, "forecasts": [
        {**response["forecasts"][0], "clean": .9, "loud": .05, "silent": .05}]}]
    assert prefix + str(version) in engine.decide(retrieved["request_id"], response, seed=1)["semantic"]["worlds"]


def test_a_cached_answer_is_replayed_only_for_the_snapshot_it_was_made_for(ledger):
    provider = EvidenceReader()
    engine = Engine(ledger.config, llm=provider, retrieval=ledger.stages)
    engine.memory.add("Ledger rounding", "Round every ledger line before the totals are added.")
    engine.pick("Y", TASK, native_candidates=CELLS, seed=1)
    calls = len(provider.calls)
    again = engine.pick("Y", TASK, native_candidates=CELLS, seed=1)
    assert again["backend"]["inference_cached"] and len(provider.calls) == calls
    assert load(ledger.config, again["decision_id"])["context"]["project_context"] == ledger.current
    # An install note changes the project text and its fingerprint, but nothing that any reader is shown.
    (ledger.root / "README.md").write_text(README + "\nRun `widget doctor` after each upgrade, then `widget verify`.\n")
    changed = capture_project(ledger.config)
    assert changed["text"] != ledger.current["text"] and changed["fingerprint"] != ledger.current["fingerprint"]
    assert project_description(changed) == CURRENT and shown(changed, CURRENT) == shown(ledger.current, CURRENT)
    later = engine.pick("Y", TASK, native_candidates=CELLS, seed=1)
    assert load(ledger.config, later["decision_id"])["context"]["project_context"] == changed
