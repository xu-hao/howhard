"""Readers of stored decision receipts take their facts once and keep them beside the receipt (#183)."""

from datetime import datetime

from howhard import Engine, capability, payload_store, prediction, receipt_facts, refine, semantic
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
    """The receipt IDs read from the payload store from now on, checked or raw."""
    asked, real = [], payload_store.get

    def get(config, kind, identifier):
        if kind == "decisions":
            asked.append(identifier)
        return real(config, kind, identifier)
    monkeypatch.setattr(payload_store, "get", get)
    return asked


def readings(engine):
    """What each reader of every stored receipt gives on the engine's record."""
    record = refine.Record(engine)
    return {"beliefs": semantic.beliefs(engine),
            "caught": capability.caught_record(engine, "alpha", {"prepared_at": PREPARED, "half_life_days": 14}),
            "routed": prediction.routed_runs(engine, set(), datetime.fromisoformat(PREPARED), 14.),
            "possible": refine._possible(engine),
            "record": (record.total, record.rows_digest)}


def test_a_second_engine_reads_no_receipt_and_gets_the_same_readings(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    taken = readings(first)
    # The request commit keeps the facts the call took. (Scoring the request's own similar
    # runs still reads their receipts; that is bounded by the candidates, not the store.)
    filtered(first, cells, 0, 3, host="alpha")
    asked = counted_reads(monkeypatch)
    assert readings(Engine(directory=tmp_path)) == taken
    assert asked == []


def test_an_observation_keeps_the_facts_its_engine_took(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    counted = refine._possible(engine)  # Takes the facts of every routed receipt.
    engine.observe("task", cells[0]["model"], "high", "clean", native=True, task_text="Repair rollback", id="raw-clean")
    asked = counted_reads(monkeypatch)
    assert refine._possible(Engine(directory=tmp_path)) == counted and asked == []


def test_facts_are_taken_again_when_their_extraction_changes(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    taken = readings(first)
    filtered(first, cells, 0, 3, host="alpha")
    monkeypatch.setattr(receipt_facts, "EXTRACTION", receipt_facts.EXTRACTION + 1)
    asked = counted_reads(monkeypatch)
    changed = Engine(directory=tmp_path)
    assert readings(changed) == taken and set(asked) == set(ids)
    filtered(changed, cells, 0, 3, host="alpha")
    asked.clear()
    assert readings(Engine(directory=tmp_path)) == taken and asked == []


def test_a_store_that_cannot_take_the_facts_now_still_answers(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    taken = readings(engine)

    def refused(config, *, write=False):
        raise HowHardError("payload store: busy")
    monkeypatch.setattr(payload_store, "_connect", lambda config, *, write=False, real=payload_store._connect: (
        refused(config) if write else real(config)))
    receipt_facts.keep(engine)
    assert engine.receipt_facts["pending"]  # Kept for a later turn.
    monkeypatch.undo()
    assert readings(Engine(directory=tmp_path)) == taken
