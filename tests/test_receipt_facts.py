"""Readers of stored decision receipts take their facts once and keep them beside the receipt (#183)."""

from datetime import datetime
import json
import sqlite3

import numpy as np
import pytest

from howhard import Engine, capability, decisions, payload_store, prediction, receipt_facts, refine, semantic
from howhard.context import canonical, digest
from howhard.validation import HowHardError
from test_band_edges import decided, fail, filtered
from test_capability_filter import inventory

PREPARED = "2026-12-04T00:00:00+00:00"


def routed_store(tmp_path):
    """Three stored decisions, one per host, and a finished run of each."""
    engine = Engine(directory=tmp_path)
    cells = inventory(4)
    ids = [decided(engine, filtered(engine, cells, 0, 3, host=host))["decision_id"] for host in ("alpha", "beta", None)]
    fail(engine, ids[0], "alpha-loud", "loud", days=3)
    fail(engine, ids[1], "beta-silent", "silent", ticket="T-1")
    fail(engine, ids[2], "unnamed-clean", "clean")
    return cells, ids


def counted_reads(monkeypatch):
    """The receipt IDs read from the payload store and validated through decisions.load."""
    asked, loaded = [], []
    real_get, real_load = payload_store.get, decisions.load

    def get(config, kind, identifier):
        if kind == "decisions":
            asked.append(identifier)
        return real_get(config, kind, identifier)

    def load(config, source, *, for_scoring=False):
        if isinstance(source, str):
            loaded.append(source)
        return real_load(config, source, for_scoring=for_scoring)

    monkeypatch.setattr(payload_store, "get", get)
    monkeypatch.setattr(decisions, "load", load)
    return asked, loaded


def _to_plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_plain(v) for v in value)
    return value


def _record_snapshot(record):
    """Every attribute and array of a refine.Record, in plain Python values for exact comparison."""
    return _to_plain({
        "total": record.total,
        "rows_digest": record.rows_digest,
        "root_index": record.root_index,
        "codes": record.codes,
        "prefixes": record.prefixes,
        "tickets": record.tickets,
        "host_codes": record.host_codes,
        "runs": record.runs,
        "table": record.table,
    })


def readings(engine):
    """What each reader of every stored receipt gives on the engine's record."""
    record = refine.Record(engine)
    return {"beliefs": semantic.beliefs(engine),
            "caught": capability.caught_record(engine, "alpha", {"prepared_at": PREPARED, "half_life_days": 14}),
            "routed": prediction.routed_runs(engine, set(), datetime.fromisoformat(PREPARED), 14.),
            "possible": refine._possible(engine),
            "record": _record_snapshot(record)}


def direct_reference(engine):
    """Independent reference readings computed directly from decisions.load without receipt_facts."""
    prepared = datetime.fromisoformat(PREPARED)
    loaded = {r["decision_id"]: decisions.load(engine.config, r["decision_id"], for_scoring=True)
              for r in engine.rows if r.get("decision_id")}
    # Direct routed_runs host and guess check for every finished routed run.
    routed_hosts = []
    for row in engine.rows:
        did = row.get("decision_id")
        if row["outcome"] not in ("clean", "loud", "silent") or not did:
            continue
        receipt = loaded[did]
        stored = prediction.stored_forecast(receipt)
        pair = row["family"], row["resolved_effort"]
        routed_hosts.append((stored["host"], stored["guesses"][pair]["loud"]["guess"]))
    # Direct caught_record hosts for failed runs.
    failed_hosts = [decisions.host(loaded[row["decision_id"]])
                    for row in engine.rows if row["outcome"] in ("loud", "silent") and row.get("decision_id")]
    return {"routed_hosts": routed_hosts, "failed_hosts": failed_hosts, "prepared": prepared}


def test_a_second_engine_reads_no_receipt_and_gets_the_same_readings(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    ref = direct_reference(first)
    asked, loaded = counted_reads(monkeypatch)
    taken = readings(first)
    # Cold miss validates and loads each receipt exactly once.
    assert sorted(asked) == sorted(ids)
    assert sorted(loaded) == sorted(ids)
    # Readings match direct receipt inspection (hosts and guesses are preserved, not dropped).
    assert [(r["host"], r["values"]["loud"][1]) for r in taken["routed"]] == ref["routed_hosts"]
    assert set(r["host"] for r in taken["routed"]) == {"alpha", "beta", None}
    assert taken["caught"]["F_host"] > 0 and taken["caught"]["F_all"] > taken["caught"]["F_host"]
    assert taken["record"]["total"] == 3
    assert len(taken["record"]["runs"]) == 3
    # The request commit keeps the facts the call took. (Scoring the request's own similar
    # runs still reads their receipts; that is bounded by the candidates, not the store.)
    filtered(first, cells, 0, 3, host="alpha")
    asked.clear()
    loaded.clear()
    warm = readings(Engine(directory=tmp_path))
    assert warm == taken
    assert asked == []
    assert loaded == []


def test_an_observation_keeps_the_facts_its_engine_took(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    counted = refine._possible(engine)  # Takes the facts of every routed receipt.
    engine.observe("task", cells[0]["model"], "high", "clean", native=True, task_text="Repair rollback", id="raw-clean")
    asked, loaded = counted_reads(monkeypatch)
    assert refine._possible(Engine(directory=tmp_path)) == counted
    assert asked == [] and loaded == []


def test_facts_are_taken_again_when_their_extraction_changes(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    taken = readings(first)
    filtered(first, cells, 0, 3, host="alpha")
    monkeypatch.setattr(receipt_facts, "EXTRACTION", receipt_facts.EXTRACTION + 1)
    asked, loaded = counted_reads(monkeypatch)
    changed = Engine(directory=tmp_path)
    assert readings(changed) == taken
    assert sorted(asked) == sorted(ids)
    assert sorted(loaded) == sorted(ids)
    filtered(changed, cells, 0, 3, host="alpha")
    asked.clear()
    loaded.clear()
    assert readings(Engine(directory=tmp_path)) == taken
    assert asked == [] and loaded == []


def test_extract_stores_only_the_chosen_cell_capability_and_forecast(tmp_path):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    readings(first)
    filtered(first, cells, 0, 3, host="alpha")
    db = sqlite3.connect(first.config.state_root / payload_store.NAME)
    try:
        rows = db.execute("SELECT decision_id, facts FROM receipt_facts").fetchall()
    finally:
        db.close()
    assert len(rows) == len(ids)
    for decision_id, text in rows:
        fact = json.loads(text)
        # Capability worlds keep only the chosen cell's key(s), not all 4 cells in the inventory.
        for world_probs in fact["beliefs"]["capability"].values():
            assert len(world_probs) == 1
        # Forecast keeps only the chosen cell's guess and agent, not every forecasted/candidate cell.
        assert "guesses" not in fact["forecast"]
        assert "agents" not in fact["forecast"]
        assert "guess" in fact["forecast"] and "agent" in fact["forecast"]


def test_warm_cache_still_validates_current_configuration(tmp_path):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    readings(first)
    filtered(first, cells, 0, 3, host="alpha")

    # Project mismatch raises decision.project even on a warm cache hit.
    renamed = Engine(directory=tmp_path)
    renamed.config.data["project"] = "other-project"
    with pytest.raises(HowHardError, match="decision.project"):
        semantic.beliefs(renamed)

    # Unknown risk class raises decision.risk_class even on a warm cache hit.
    no_class = Engine(directory=tmp_path)
    no_class.config.data["classes"] = {}
    with pytest.raises(HowHardError, match="decision.risk_class"):
        semantic.beliefs(no_class)

    # Chosen model registry mismatch raises decision.chosen even on a warm cache hit.
    bad_model = Engine(directory=tmp_path)
    chosen_model = bad_model.rows[0]["model"]
    bad_model.config.data["models"][chosen_model]["family"] = "wrong-family"
    with pytest.raises(HowHardError, match="decision.chosen"):
        semantic.beliefs(bad_model)


def test_deleted_receipt_is_dropped_by_same_engine_and_after_refresh(tmp_path):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    before = readings(engine)
    filtered(engine, cells, 0, 3, host="alpha")
    assert before["beliefs"]["unscored_runs"] == 0

    # Delete the first decision directly from the payload store.
    db = sqlite3.connect(engine.config.state_root / payload_store.NAME)
    try:
        with db:
            db.execute("DELETE FROM decisions WHERE decision_id=?", (ids[0],))
    finally:
        db.close()

    # Even before refresh(), semantic.beliefs sees the deletion and counts it as unscored.
    assert semantic.beliefs(engine)["unscored_runs"] == 1

    # After refresh(), all readers drop the deleted receipt and agree with a fresh engine.
    engine.refresh()
    after = readings(engine)
    fresh = readings(Engine(directory=tmp_path))
    assert after == fresh
    assert after["beliefs"]["unscored_runs"] == 1
    assert after["caught"]["F_host"] == 0
    assert len(after["routed"]) == 2
    assert after["possible"] == 2


def test_malformed_cache_row_is_ignored_and_reextracted_without_breaking_valid_rows(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    taken = readings(first)
    filtered(first, cells, 0, 3, host="alpha")

    for bad_payload in ("{broken json", "{}", "null", '{"scored": true}'):
        db = sqlite3.connect(first.config.state_root / payload_store.NAME)
        try:
            with db:
                db.execute("UPDATE receipt_facts SET facts=? WHERE decision_id=?", (bad_payload, ids[0]))
        finally:
            db.close()
        asked, loaded = counted_reads(monkeypatch)
        recovered = readings(Engine(directory=tmp_path))
        assert recovered == taken
        # Only the corrupted row is re-extracted; valid rows remain warm cache hits.
        assert asked == [ids[0]]
        assert loaded == [ids[0]]
        monkeypatch.undo()


def test_a_store_that_cannot_take_the_facts_now_still_answers(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    taken = readings(engine)

    # Fail only receipt_facts persistence inside the real request commit; request storage still succeeds.
    real_connect = payload_store._connect
    original_keep = receipt_facts.keep

    def fail_keep_connect(config, *, write=False):
        if write:
            raise HowHardError("payload store: busy")
        return real_connect(config, write=False)

    def keep_with_busy_store(eng):
        monkeypatch.setattr(payload_store, "_connect", fail_keep_connect)
        try:
            return original_keep(eng)
        finally:
            monkeypatch.setattr(payload_store, "_connect", real_connect)

    monkeypatch.setattr(receipt_facts, "keep", keep_with_busy_store)
    req = filtered(engine, cells, 0, 3, host="alpha")
    assert req["request_id"]
    assert set(engine.receipt_facts["pending"]) == set(ids)
    # Readers still answer identically even while writes remain refused.
    monkeypatch.setattr(payload_store, "_connect", fail_keep_connect)
    assert readings(engine) == taken


def test_engine_picks_up_table_created_later_by_another_engine(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    # Drop receipt_facts if created earlier so the store starts without the table.
    db = sqlite3.connect(Engine(directory=tmp_path).config.state_root / payload_store.NAME)
    try:
        with db:
            db.execute("DROP TABLE IF EXISTS receipt_facts")
    finally:
        db.close()

    engine_a = Engine(directory=tmp_path)
    # engine_a looks up only ids[0] before the table exists.
    assert receipt_facts.facts(engine_a, ids[0]) is not None

    # Another engine populates and persists receipt_facts for all three receipts.
    engine_b = Engine(directory=tmp_path)
    readings(engine_b)
    filtered(engine_b, cells, 0, 3, host="alpha")

    # engine_a now looks up ids[1] and ids[2] and reads them from the newly created table without loading receipts.
    asked, loaded = counted_reads(monkeypatch)
    assert receipt_facts.facts(engine_a, ids[1]) is not None
    assert receipt_facts.facts(engine_a, ids[2]) is not None
    assert asked == [] and loaded == []


def test_possible_handles_unhashable_format_without_type_error(tmp_path):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    bad = {"format": []}
    bad_id = digest(bad)
    payload_store.put(engine.config, "decisions", bad_id, canonical(bad) + b"\n")
    with pytest.raises(HowHardError, match="decision.format"):
        decisions.load(engine.config, bad_id, for_scoring=True)
    # Attach an observation pointing to the unhashable-format receipt and verify _possible does not raise TypeError.
    engine.rows.append({**engine.rows[0], "id": "obs-bad-format", "decision_id": bad_id})
    assert refine._possible(engine) == len(ids)
