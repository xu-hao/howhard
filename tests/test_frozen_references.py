"""Frozen history at the CLI boundary."""

import json
import random
import sqlite3

import pytest

from howhard import Engine
from howhard.cli import main
from conftest import row
from test_request_dependencies import RelevantOnly


def cli(capsys, *args, expected=0):
    assert main([*args, "--json"]) == expected
    output = capsys.readouterr()
    return json.loads(output.out if expected == 0 else output.err)


def test_context_storage_grows_with_references_instead_of_run_content(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("howhard.cli.Engine", lambda config, **options:
                        Engine(config, retrieval=RelevantOnly(), **options))
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps([{"model": "claude-opus-5-5", "effort": "high"}]))
    log = tmp_path / ".howhard" / "outcomes.jsonl"
    log.parent.mkdir()
    rng = random.Random(255)
    previous_size = None
    for count in (1, 12):
        # Incompressible notes on unrelated runs isolate the cost of copying raw history.
        log.write_text("".join(json.dumps(row(i, task="unrelated", date="2026-10-29",
                                             note=rng.randbytes(4096).hex())) + "\n" for i in range(count)))
        result = cli(capsys, "context", "task", "--text", "Synthetic rollback",
                     "--candidates", str(candidates))
        with sqlite3.connect(log.parent / "payloads.sqlite3") as db:
            size, = db.execute("SELECT length(payload) FROM requests WHERE request_id = ?",
                               (result["request_id"],)).fetchone()
        with capsys.disabled():
            print(f"request with {count} run(s): {size} stored bytes")
        if previous_size is not None:
            assert size - previous_size < 2048
        previous_size = size

def put_legacy(engine, request_id):
    """Produce the complete canonical v8 shape written before physical packing."""
    from howhard.context import canonical, digest
    from howhard.payload_store import put
    from howhard.storage import locked

    bundle = engine._load_request(request_id)
    bundle["format"] = "howhard-agent-request-v8"
    digest_id = digest(bundle)
    raw = canonical(bundle) + b"\n"
    with locked(engine.config):
        put(engine.config, "requests", digest_id, raw)
    return digest_id, raw


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def observe(run, run_id, *, task="other", task_text="Synthetic rollback", note="", amends=None):
    args = ["observe", task, "claude-opus-5-5", "high", "clean", "--id", run_id, "--note", note]
    if amends is not None:
        args += ["--amends", amends]
    else:
        args += ["--native", "--text", task_text]
    return run(*args)


@pytest.fixture
def scenario(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("howhard.cli.Engine", lambda config, **options:
                        Engine(config, retrieval=RelevantOnly(), **options))
    candidates = write_json(tmp_path / "candidates.json",
                            [{"model": "claude-opus-5-5", "effort": "high", "usd_per_mtok": 1.0}])

    def run(*args, expected=0):
        assert main([*args, "--json"]) == expected, capsys.readouterr()
        capture = capsys.readouterr()
        text = capture.out if expected == 0 else capture.err
        return json.loads(text) if not text.startswith("howhard: ") else text

    def prepare():
        return run("context", "task", "--text", "Synthetic rollback", "--candidates", candidates)

    def step(pending):
        from conftest import fixture_filter
        from test_capability_filter import forecasts

        baseline = pending["baseline_request"]
        response = (fixture_filter(baseline) if pending["stage"] == "filter" else forecasts(baseline)) if baseline else (
            {"memory_filters" if pending["stage"] == "filter" else "memory_forecasts": [], "reason": "Fixture prior"})
        return run("decide", pending["request_id"], "--file", write_json(tmp_path / "response.json", response),
                   "--seed", "42")

    return run, prepare, step


def test_cli_replays_frozen_content_through_flush_and_other_clients(tmp_path, scenario):
    run, prepare, step = scenario
    observe(run, "z-first")
    assert run("flush")["ids"] == ["z-first"]
    observe(run, "a-next")
    hidden = run("memory", "add", "--title", "Unrelated", "--body", "Original guidance")
    initial = prepare()
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    legacy_id, _ = put_legacy(engine, initial["request_id"])
    first = step(initial)
    legacy = step({**initial, "request_id": legacy_id})
    assert first["capability"] == legacy["capability"]
    control = step(legacy)

    observe(run, "m-new")
    run("memory", "edit", hidden["id"], "--body", "Updated guidance")
    assert run("flush")["ids"] == ["a-next", "m-new"]
    result = step(first)
    for field in ("chosen", "request_snapshot", "selection", "capability", "semantic"):
        assert result[field] == control[field]
    assert [entry["id"] for entry in result["semantic"]["memories"]] == [
        hidden["id"], "execution:z-first", "execution:a-next"]
    assert result["semantic"]["memories"][0]["body"] == "Original guidance"


def test_cli_flush_keeps_pinned_replay_order_with_multiple_logs(tmp_path, scenario):
    run, prepare, step = scenario
    (tmp_path / "howhard.toml").write_text(
        '[[logs]]\npath = ".howhard/outcomes.jsonl"\nproject = "local"\n'
        '[[logs]]\npath = "secondary.jsonl"\nproject = "local"\n'
        '[task_types]\ntask = "standard"\nother = "standard"\n',
        encoding="utf-8",
    )
    observe(run, "z-first")
    run("flush")
    original = run("evidence", "z-first", "--raw")
    original.pop("project")
    secondary = [{**original, "id": "a-secondary"},
                 {**original, "id": "a-correction", "amends": "z-first", "outcome": "loud",
                  "cause": "unrecorded"}]
    (tmp_path / "secondary.jsonl").write_text("".join(json.dumps(row) + "\n" for row in secondary), encoding="utf-8")
    observe(run, "m-pending")
    observe(run, "m-correction", amends="z-first")
    pending = prepare()
    run("flush")
    assert run("evidence", "z-first")["outcome"] == "loud"
    queries = write_json(tmp_path / "queries.json", [{"tool": "evidence.search", "query": "rollback"}])
    result = run("retrieve", pending["request_id"], "--file", queries)
    assert [item["id"] for item in result["request"]["retrieval"][-1]["result"]] == [
        "z-first", "a-secondary", "m-pending"]
    assert result["request"]["retrieval"][-1]["result"][0]["outcome"] == "clean"
    assert step(result)["stage"] == "forecast"


def test_cli_reports_named_stale_dependency_with_unchanged_baseline(tmp_path, scenario):
    run, prepare, step = scenario
    memory = run("memory", "add", "--title", "Rollback", "--body", "Original guidance")
    pending = prepare()
    run("memory", "edit", memory["id"], "--body", "Updated guidance")
    queries = write_json(tmp_path / "queries.json", [{"tool": "memory.read", "id": memory["id"]}])
    error = run("retrieve", pending["request_id"], "--file", queries, expected=2)["error"]
    assert error["code"] == "stale_request"
    assert error["request_id"] == pending["request_id"]
    assert error["changes"][0]["id"] == memory["id"]
    assert (error["changes"][0]["old_version"], error["changes"][0]["new_version"]) == (1, 2)
    assert error["baseline_unchanged"]


@pytest.mark.parametrize("kind, damage", [("run", "missing"), ("run", "changed"),
                                         ("memory", "missing"), ("memory", "changed")])
def test_cli_refuses_a_damaged_reference_by_name(tmp_path, scenario, kind, damage):
    run, prepare, step = scenario
    observe(run, "synthetic-run")
    memory = run("memory", "add", "--title", "Unrelated", "--body", "Frozen text")
    pending = prepare()
    state = tmp_path / ".howhard"
    if kind == "run":
        log = state / "pending.jsonl"
        original = json.loads(log.read_bytes())
        log.write_text("" if damage == "missing" else json.dumps({**original, "note": "tampered"}) + "\n")
        reference_id = "synthetic-run"
    else:
        reference_id = memory["id"]
        with sqlite3.connect(state / "memory.sqlite3") as db:
            db.execute("DELETE FROM versions WHERE id = ?" if damage == "missing" else
                       "UPDATE versions SET body = 'tampered' WHERE id = ?", (reference_id,))
    queries = write_json(tmp_path / "queries.json", [{"tool": "memory.read", "id": memory["id"]}])
    error = run("retrieve", pending["request_id"], "--file", queries, expected=2)["error"]
    assert error["code"] == "frozen_reference"
    assert (error["kind"], error["id"], error["problem"]) == (kind, reference_id, damage)
    if kind == "memory":
        assert error["version"] == 1


@pytest.mark.parametrize("command, damage", [
    ("retrieve", "invalid-outcome"), ("decide", "missing-original"),
])
def test_cli_names_captured_run_when_log_validation_fails(tmp_path, scenario, command, damage):
    from conftest import fixture_filter

    run, prepare, _ = scenario
    observe(run, "synthetic-run")
    if damage == "missing-original":
        observe(run, "synthetic-amendment", amends="synthetic-run")
    pending = prepare()
    log = tmp_path / ".howhard" / "pending.jsonl"
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    if damage == "invalid-outcome":
        rows[0]["outcome"] = "invalid-outcome"
    else:
        rows.pop(0)
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    response = ([{"tool": "evidence.read", "id": "synthetic-run"}] if command == "retrieve"
                else fixture_filter(pending["baseline_request"]))
    error = run(command, pending["request_id"], "--file", write_json(tmp_path / "input.json", response), expected=2)
    assert isinstance(error, dict), error
    details = error["error"]
    assert details["code"] == "frozen_reference"
    assert (details["kind"], details["id"]) == ("run", "synthetic-run")
    assert details["problem"] == ("changed" if damage == "invalid-outcome" else "missing")


def test_cli_keeps_ordinary_validation_for_an_invalid_unreferenced_run(tmp_path, scenario):
    run, prepare, _ = scenario
    observe(run, "captured")
    pending = prepare()
    observe(run, "unrelated")
    log = tmp_path / ".howhard" / "pending.jsonl"
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    rows[1]["outcome"] = "invalid-outcome"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    queries = write_json(tmp_path / "queries.json", [{"tool": "evidence.read", "id": "captured"}])
    error = run("retrieve", pending["request_id"], "--file", queries, expected=2)
    assert isinstance(error, str) and "line 2.outcome: unknown outcome" in error


def test_cli_names_an_unreadable_captured_memory_version(tmp_path, scenario):
    run, prepare, _ = scenario
    memory = run("memory", "add", "--title", "Unrelated", "--body", "Original audit text")
    pending = prepare()
    with sqlite3.connect(tmp_path / ".howhard" / "memory.sqlite3") as db:
        db.execute("UPDATE versions SET evidence = '{' WHERE id = ?", (memory["id"],))
    queries = write_json(tmp_path / "queries.json", [{"tool": "memory.read", "id": memory["id"]}])
    error = run("retrieve", pending["request_id"], "--file", queries, expected=2)
    assert isinstance(error, dict), error
    details = error["error"]
    assert details["code"] == "frozen_reference"
    assert (details["kind"], details["id"], details["version"], details["problem"]) == (
        "memory", memory["id"], 1, "unreadable")


def test_cleanup_preserves_live_requests_receipts_and_exact_byte_variants(tmp_path, scenario, monkeypatch, capsys):
    from howhard.context import canonical, digest
    from howhard.decisions import load
    from howhard.payload_archive import decode
    from howhard.payload_store import get, put
    from howhard.storage import locked
    import zstandard

    run, prepare, step = scenario
    rng = random.Random(255)
    for n in range(4):
        observe(run, f"synthetic-{n}", task_text="Unrelated fixture task", note=rng.randbytes(2048).hex())
    memory = run("memory", "add", "--title", "Unrelated", "--body", "A preserved lesson")
    pending = prepare()
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    legacy_id, legacy_raw = put_legacy(engine, pending["request_id"])
    older = {**json.loads(legacy_raw), "format": "howhard-agent-request-v7"}
    older_id, older_raw = digest(older), canonical(older) + b"\n"
    expected = {}
    with locked(engine.config):
        for n in range(8):
            value = {**json.loads(legacy_raw), "host": f"synthetic-{n}"}
            identifier = digest(value)
            expected[identifier] = canonical(value) + b"\n"
            put(engine.config, "requests", identifier, expected[identifier])
        variant_id = next(iter(expected))
        canonical_variant = expected[variant_id]
        expected[variant_id] = b" " + canonical_variant + b"\n"
        put(engine.config, "requests", variant_id, expected[variant_id])
        put(engine.config, "requests", older_id, older_raw)

    result = step(step(pending))
    decision_id = result["decision_id"]
    receipt = load(engine.config, decision_id)
    original_receipt_bytes = get(engine.config, "decisions", decision_id)
    state = engine.config.state_root
    db_path = state / "payloads.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE decisions SET payload = ? WHERE decision_id = ?", (
            zstandard.ZstdCompressor(level=3).compress(original_receipt_bytes), decision_id))

    protected_files = {name: (state / name).read_bytes() for name in ("pending.jsonl", "memory.sqlite3")}
    before = db_path.read_bytes()
    plan = run("cleanup-payloads", "--dry-run")
    assert plan["dry_run"] and plan["requests"] == 9 and plan["decisions"] == 1
    assert plan["variants"] == plan["byte_variants_kept"] == 1
    assert plan["payload_bytes_reclaimed"] > 0 and plan["required_free_bytes"] >= 2 * len(before)
    assert db_path.read_bytes() == before

    with monkeypatch.context() as disk:
        from types import SimpleNamespace
        disk.setattr("howhard.payload_cleanup.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
        error = run("cleanup-payloads", expected=2)
        assert f"needs {plan['required_free_bytes']} free bytes; 0 available" in error
    assert db_path.read_bytes() == before

    cleaned = run("cleanup-payloads")
    assert not cleaned["dry_run"] and cleaned["requests"] == plan["requests"]
    assert cleaned["payload_bytes_reclaimed"] == plan["payload_bytes_reclaimed"]
    assert cleaned["file_bytes_reclaimed"] == len(before) - db_path.stat().st_size > 0
    with capsys.disabled():
        print(f"cleanup: {cleaned['archive_entries']} archive entries, "
              f"{cleaned['payload_bytes_reclaimed']} payload bytes saved, "
              f"{cleaned['file_bytes_reclaimed']} file bytes reclaimed, "
              f"{cleaned['required_free_bytes']} free bytes required")
    assert protected_files == {name: (state / name).read_bytes() for name in protected_files}
    assert get(engine.config, "requests", legacy_id) == legacy_raw
    assert get(engine.config, "requests", older_id) == older_raw
    assert get(engine.config, "decisions", decision_id) == original_receipt_bytes
    assert load(engine.config, decision_id) == receipt
    assert all(get(engine.config, "requests", key) == raw for key, raw in expected.items())
    with sqlite3.connect(db_path) as db:
        variant, = db.execute(
            "SELECT payload FROM payload_variants WHERE kind = 'requests' AND payload_id = ?", (variant_id,)
        ).fetchone()
        assert decode(db, variant) == canonical_variant
        # Four raw rows plus four execution memories and one authored memory, each stored once.
        assert db.execute("SELECT COUNT(*) FROM archived_history").fetchone()[0] == 9

    repeat = run("cleanup-payloads")
    assert repeat["requests"] == repeat["decisions"] == repeat["variants"] == repeat["required_free_bytes"] == 0
    assert step(pending)["stage"] == "forecast"
    assert step({**pending, "request_id": legacy_id})["stage"] == "forecast"
    queries = write_json(tmp_path / "queries.json", [{"tool": "memory.read", "id": memory["id"]}])
    older_error = run("retrieve", older_id, "--file", queries, expected=2)
    assert "format mismatch" in older_error and "howhard context" in older_error
    assert run("memory", "read", memory["id"])["body"] == "A preserved lesson"
    scored = run("observe", decision_id, "clean", "--id", "after-cleanup")
    assert scored["observed"]["decision_id"] == decision_id


def test_cleanup_refuses_corrupt_copies_without_changing_the_database(tmp_path, scenario):
    run, prepare, step = scenario
    observe(run, "synthetic")
    pending = prepare()
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    identifier, raw = put_legacy(engine, pending["request_id"])
    db_path = engine.config.state_root / "payloads.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE requests SET payload = ? WHERE request_id = ?", (b"corrupt", identifier))
    before = db_path.read_bytes()
    assert identifier in run("cleanup-payloads", expected=2)
    assert db_path.read_bytes() == before


def test_interrupted_cleanup_rolls_back_the_packing_transaction(tmp_path, scenario, monkeypatch):
    from howhard import payload_cleanup
    from howhard.context import canonical, digest
    from howhard.payload_store import put
    from howhard.storage import locked

    run, prepare, _ = scenario
    observe(run, "synthetic", task_text="Unrelated fixture task", note=random.Random(255).randbytes(4096).hex())
    pending = prepare()
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    legacy_id, raw = put_legacy(engine, pending["request_id"])
    with locked(engine.config):
        for number in range(4):
            copy = {**json.loads(raw), "host": f"synthetic-{number}"}
            put(engine.config, "requests", digest(copy), canonical(copy) + b"\n")
    db_path = engine.config.state_root / "payloads.sqlite3"
    before = db_path.read_bytes()
    scan = payload_cleanup._scan

    def interrupt(db, *, apply=False):
        result = scan(db, apply=apply)
        if apply:
            raise KeyboardInterrupt
        return result

    assert run("cleanup-payloads", "--dry-run")["requests"] == 5
    monkeypatch.setattr(payload_cleanup, "_scan", interrupt)
    assert run("cleanup-payloads", expected=130)["error"]["code"] == "write_cancelled"
    assert db_path.read_bytes() == before
    assert run("cleanup-payloads", "--dry-run")["requests"] == 5
    assert engine._load_request(legacy_id)["format"] == "howhard-agent-request-v8"


def test_complete_v8_request_keeps_history_unavailable_to_new_requests(tmp_path, scenario):
    run, prepare, step = scenario
    memory = run("memory", "add", "--title", "Unrelated", "--body", "Only in the old request")
    pending = prepare()
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    legacy_id, _ = put_legacy(engine, pending["request_id"])
    with sqlite3.connect(engine.config.state_root / "memory.sqlite3") as db:
        db.execute("DELETE FROM memories WHERE id = ?", (memory["id"],))
        db.execute("DELETE FROM versions WHERE id = ?", (memory["id"],))
    forecast = step({**pending, "request_id": legacy_id})
    result = step(forecast)
    assert result["semantic"]["memories"] == [memory]


def test_receipt_archive_does_not_depend_on_current_history(tmp_path, scenario):
    from howhard import FrozenReferenceError
    from howhard.decisions import load

    run, prepare, step = scenario
    observe(run, "synthetic-run")
    memory = run("memory", "add", "--title", "Unrelated", "--body", "Original audit text")
    result = step(step(prepare()))
    engine = Engine(directory=tmp_path, retrieval=RelevantOnly())
    state = engine.config.state_root
    (state / "pending.jsonl").unlink()
    (state / "memory.sqlite3").unlink()
    assert load(engine.config, result["decision_id"])["semantic"]["memories"] == result["semantic"]["memories"]
    with sqlite3.connect(state / "payloads.sqlite3") as db:
        from howhard.context import digest
        entry = next(m for m in result["semantic"]["memories"] if m["id"] == memory["id"])
        db.execute("DELETE FROM archived_history WHERE digest = ?", (digest(entry),))
    with pytest.raises(FrozenReferenceError, match=rf"memory '{memory['id']}' version 1 is missing"):
        load(engine.config, result["decision_id"])
