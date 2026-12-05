"""Readers of stored decision receipts take their facts once and keep them beside the receipt (#183)."""

from datetime import datetime
import json
import math
import sqlite3

import numpy as np
import pytest

from howhard import Engine, capability, decisions, payload_store, prediction, receipt_facts, refine, semantic
from howhard.context import DECISION_FORMAT, LEGACY_DECISION_V10, canonical, digest
from howhard.llm import SETTINGS
from howhard.accounting import usage_by_kind
from howhard.storage import effective_active_seconds, effective_rows
from howhard.success import log_amount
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


def direct_readings(engine, *, include_beliefs=True):
    """Independent reference readings computed directly from decisions.load without receipt_facts."""
    from howhard import evidence
    from howhard.names import family_agent, host as named_host

    prepared = datetime.fromisoformat(PREPARED)
    names = getattr(engine, "names", None)

    def load_direct(decision_id):
        if not decisions.exists(engine.config, decision_id):
            return None
        return decisions.load(engine.config, decision_id, for_scoring=True)

    # 1. Direct semantic.beliefs
    direct_beliefs = None
    if include_beliefs:
        snapshot = semantic.memory_snapshot(engine)
        priors = SETTINGS["belief"]
        entries = {"llm": priors["llm_prior"],
                   **{semantic.memory_key(m): priors["memory_prior"] for m in snapshot["memories"]},
                   "filter:llm": priors["llm_prior"],
                   **{"filter:" + semantic.memory_key(m): priors["memory_prior"] for m in snapshot["memories"]}}
        ev = {key: [] for key in entries}
        unscored = 0
        latest, roots = {}, {}
        for index, raw in enumerate(engine.raw_rows):
            roots[raw["id"]] = roots[raw["amends"]] if raw["amends"] else raw["id"]
            latest[roots[raw["id"]]] = index
        for row in sorted(engine.rows, key=lambda r: latest.get(r["id"], -1)):
            if row["outcome"] == "interrupted":
                continue
            did = row.get("decision_id")
            if not did:
                continue
            receipt = load_direct(did)
            if receipt is None:
                unscored += 1
                continue
            state = receipt["semantic"]
            if (receipt["task_type"], receipt["chosen"]["family"], receipt["chosen"]["effort"]) != (
                row["task_type"], row["family"], row["resolved_effort"]
            ):
                raise HowHardError(f"semantic evidence: receipt mismatch for {row['id']}")
            cell = row["family"], row["resolved_effort"]
            baseline = semantic.panel_lookup(state["worlds"]["llm"])[cell][row["outcome"]]
            floor = priors["probability_floor"]
            for key, panel in state["worlds"].items():
                if key in entries:
                    if key.startswith("memory:") and list(cell) not in state["exposures"].get(key, []):
                        continue
                    p = semantic.panel_lookup(panel)[cell][row["outcome"]]
                    score = math.log(max(floor, p)) - math.log(max(floor, baseline))
                    reference = semantic.panel_lookup(state["worlds"]["llm"])[cell]
                    candidate = semantic.panel_lookup(panel)[cell]
                    for field, measurement in (("tokens", row["tokens"]), ("seconds", effective_active_seconds(row))):
                        if measurement is not None:
                            observed = math.log(max(1, measurement))
                            residual = observed - math.log(max(1, candidate[field]))
                            base_residual = observed - math.log(max(1, reference[field]))
                            score += priors["resource_weight"] * (base_residual ** 2 - residual ** 2) / (2 * priors["resource_noise_sd"] ** 2)
                    ev[key].append(row["weight"] * score)
            actual = capability.cell_key(row)
            for key, probs in receipt["capability"]["worlds"].items():
                if key not in entries:
                    continue
                p = probs[actual]
                if key != "filter:llm" and p == receipt["capability"]["worlds"]["filter:llm"][actual]:
                    continue
                ref_clean = semantic.panel_lookup(state["worlds"]["llm"])[cell]["clean"]
                p, ref_clean = (p, ref_clean) if row["outcome"] == "clean" else (1 - p, 1 - ref_clean)
                ev[key].append(row["weight"] * (math.log(max(floor, p)) - math.log(max(floor, ref_clean))))
        scores = {key: math.log(prior) + priors["temperature"] * math.fsum(v * priors["recency"] ** age for age, v in enumerate(reversed(ev[key])))
                  for key, prior in entries.items()}
        peak = max(scores.values())
        mass = {key: math.exp(s - peak) for key, s in scores.items()}
        total_mass = math.fsum(mass.values())
        direct_beliefs = {
            "revision": snapshot["revision"], "kind": "tempered-predictive-evidence", "unscored_runs": unscored,
            "experts": [{"key": key, "weight": mass[key] / total_mass, "log_score": scores[key], "evidence_count": len(ev[key])}
                        for key in sorted(entries)],
        }

    # 2. Direct capability.caught_record
    failed = []
    for row in engine.rows:
        did = row.get("decision_id")
        if row["outcome"] not in ("loud", "silent") or not did:
            continue
        receipt = load_direct(did)
        if receipt is None:
            continue
        llm_cells = frozenset((c["family"], c["effort"]) for c in receipt["semantic"]["worlds"]["llm"])
        if (row["family"], row["resolved_effort"]) not in llm_cells:
            continue
        days = max(0.0, (prepared - datetime.fromisoformat(row["observed_at"])).total_seconds() / 86400.0)
        failed.append((row, named_host(receipt, did, names), evidence.age_factor(days, 14)))
    shares = evidence.ticket_shares([(r["ticket"], a) for r, _, a in failed])
    counted = [(r["outcome"] == "loud", name, a * s) for (r, name, a), s in zip(failed, shares)]
    direct_caught = {
        "host": "alpha",
        "F_all": float(math.fsum(a for _, _, a in counted)),
        "C_all": float(math.fsum(a for loud, _, a in counted if loud)),
        "F_host": float(math.fsum(a for _, name, a in counted if name == "alpha")),
        "C_host": float(math.fsum(a for loud, name, a in counted if loud and name == "alpha")),
    }

    # 3. Direct prediction.routed_runs
    direct_routed = []
    for row in engine.rows:
        did = row.get("decision_id")
        if row["outcome"] not in ("clean", "loud", "silent") or not did:
            continue
        receipt = load_direct(did)
        if receipt is None:
            continue
        stored = prediction.stored_forecast(receipt)
        pair = row["family"], row["resolved_effort"]
        guessed = stored["guesses"].get(pair)
        if guessed is None:
            continue
        values = {"loud": (1. if row["outcome"] == "loud" else 0., guessed["loud"]["guess"])}
        if row["outcome"] != "loud":
            values["silent"] = (1. if row["outcome"] == "silent" else 0., guessed["silent"]["guess"])
        usage = usage_by_kind(row.get("execution_usage")) or {}
        recorded = {"seconds": effective_active_seconds(row), "tokens": row.get("tokens"), **usage}
        for kind, amount in recorded.items():
            if amount is not None and amount > 0 and kind in guessed and guessed[kind]["positive"]:
                values[kind] = (log_amount(amount), guessed[kind]["guess"])
        days = max(0., (prepared - datetime.fromisoformat(row["observed_at"])).total_seconds() / 86400.)
        if stored["named"]:
            run_host, run_agent = stored["host"], stored["agents"].get((row["model"], row["effort"]))
        else:
            run_host, run_agent = named_host({}, did, names), family_agent(pair[0], names)
        direct_routed.append({"host": run_host, "agent": run_agent, "family": pair[0], "effort": pair[1],
                              "ticket": row["ticket"], "age": evidence.age_factor(days, 14.), "values": values})

    # 4. Direct refine._possible
    direct_possible = sum(
        refine.receipt_format(engine.config, row["decision_id"]) == DECISION_FORMAT
        for row in engine.rows if row["outcome"] in ("clean", "loud", "silent") and row.get("decision_id")
    )

    # 5. Direct refine.Record checks (guesses, scoring info, table g_loud/g_silent/g_sec)
    record_table_guesses = []
    chains, chain_roots = {}, {}
    for raw in engine.raw_rows:
        if raw["amends"] is None:
            chain_roots[raw["id"]] = raw["id"]
            chains[raw["id"]] = [raw]
        else:
            chain_roots[raw["id"]] = chain_roots[raw["amends"]]
            chains[chain_roots[raw["id"]]].append(raw)
    for chain in chains.values():
        did = chain[0].get("decision_id")
        if not did:
            continue
        receipt = load_direct(did)
        if receipt is None:
            continue
        original = effective_rows(engine.config, chain[:1])[0]
        pair = original["family"], original["resolved_effort"]
        guessed = prediction.stored_forecast(receipt)["guesses"].get(pair)
        for _ in chain:
            record_table_guesses.append((guessed["loud"]["guess"], guessed["silent"]["guess"], guessed["seconds"]["guess"]))
    record_run_guesses = {}
    for row in engine.rows:
        did = row.get("decision_id")
        if row["outcome"] not in ("clean", "loud", "silent") or not did:
            continue
        receipt = load_direct(did)
        if receipt is None:
            continue
        pair = row["family"], row["resolved_effort"]
        info = refine._scoring_info(receipt)
        if info is not None:
            stored_direct = prediction.stored_forecast(receipt)
            record_run_guesses[did, pair] = (
                stored_direct["guesses"][pair],
                info["epsilon"],
                stored_direct["agents"].get((row["model"], row["effort"])),
            )

    return {
        "beliefs": direct_beliefs,
        "caught": direct_caught,
        "routed": direct_routed,
        "possible": direct_possible,
        "record_table_guesses": record_table_guesses,
        "record_run_guesses": record_run_guesses,
    }


def test_a_second_engine_reads_no_receipt_and_gets_the_same_readings(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    first = Engine(directory=tmp_path)
    direct = direct_readings(first)
    asked, loaded = counted_reads(monkeypatch)
    taken = readings(first)
    # Cold miss validates and loads each receipt exactly once.
    assert sorted(asked) == sorted(ids)
    assert sorted(loaded) == sorted(ids)
    # Every reader matches the independent direct-load reference.
    assert taken["beliefs"] == direct["beliefs"]
    assert taken["caught"] == direct["caught"]
    assert taken["routed"] == direct["routed"]
    assert taken["possible"] == direct["possible"]
    assert list(zip(taken["record"]["table"]["g_loud"], taken["record"]["table"]["g_silent"],
                    taken["record"]["table"]["g_sec"])) == direct["record_table_guesses"]
    assert {(r["group"][0], r["pair"]): (r["guesses"], r["epsilon"], r["group"][2])
            for r in taken["record"]["runs"]} == direct["record_run_guesses"]
    assert set(r["host"] for r in taken["routed"]) == {"alpha", "beta", None}
    assert taken["caught"]["F_host"] > 0 and taken["caught"]["F_all"] > taken["caught"]["F_host"]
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


def test_extract_is_minimal_and_covers_non_chosen_forecasted_cells_without_reload(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    # Persist facts first via a normal request commit while all rows match their chosen cells.
    first = Engine(directory=tmp_path)
    readings(first)
    filtered(first, cells, 0, 3, host="alpha")

    engine = Engine(directory=tmp_path)
    receipt = decisions.load(engine.config, ids[0], for_scoring=True)
    # Pick a forecasted cell that was NOT the receipt's chosen cell.
    chosen_pair = (receipt["chosen"]["model"], receipt["chosen"]["effort"])
    llm_families = {(c["family"], c["effort"]) for c in receipt["semantic"]["worlds"]["llm"]}
    other = next(
        c for c in receipt["native_candidates"]
        if (c["model"], c["effort"]) != chosen_pair
        and (engine.config.data["models"][c["model"]]["family"], c["effort"]) in llm_families
    )
    # Engine.observe(..., decision_id=id) allows recording another forecasted cell against that receipt.
    engine.observe("task", other["model"], other["effort"], "silent", decision_id=ids[0],
                   task_text="Other forecasted cell", id="non-chosen-run")
    direct = direct_readings(Engine(directory=tmp_path), include_beliefs=False)

    # Inspect the stored JSON extract: capability keeps only the chosen cell, panels keep only belief fields.
    db = sqlite3.connect(first.config.state_root / payload_store.NAME)
    try:
        rows = db.execute("SELECT decision_id, facts FROM receipt_facts").fetchall()
    finally:
        db.close()
    assert len(rows) == len(ids)
    for _, text in rows:
        fact = json.loads(text)
        for world_probs in fact["beliefs"]["capability"].values():
            assert len(world_probs) == 1
        for panel_row in fact["beliefs"]["panels"].values():
            if panel_row is not None:
                assert set(panel_row) == {"clean", "loud", "silent", "tokens", "seconds"}

    # Warm engine reads ZERO receipts even for the non-chosen forecasted cell run.
    asked, loaded = counted_reads(monkeypatch)
    warm_engine = Engine(directory=tmp_path)
    warm_routed = prediction.routed_runs(warm_engine, set(), datetime.fromisoformat(PREPARED), 14.)
    warm_caught = capability.caught_record(warm_engine, "alpha", {"prepared_at": PREPARED, "half_life_days": 14})
    warm_record = refine.Record(warm_engine)
    snap = _record_snapshot(warm_record)
    assert warm_routed == direct["routed"]
    assert warm_caught == direct["caught"]
    assert warm_record.total == len(direct["record_run_guesses"])
    assert list(zip(snap["table"]["g_loud"], snap["table"]["g_silent"],
                    snap["table"]["g_sec"])) == direct["record_table_guesses"]
    assert {(r["group"][0], r["pair"]): (r["guesses"], r["epsilon"], r["group"][2])
            for r in snap["runs"]} == direct["record_run_guesses"]
    assert asked == [] and loaded == []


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

    # Project identity mismatch raises decision.project_identity even on a warm cache hit.
    wrong_id = Engine(directory=tmp_path)
    wrong_id.config.project_identity = "0" * 32
    with pytest.raises(HowHardError, match="decision.project_identity"):
        receipt_facts.facts(wrong_id, ids[0])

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


def test_deleted_receipt_is_dropped_and_keep_never_inserts_orphans(tmp_path):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    before = readings(engine)
    assert before["beliefs"]["unscored_runs"] == 0

    # Delete ids[0] BEFORE keep() runs: keep() must not insert an orphan row for ids[0].
    db = sqlite3.connect(engine.config.state_root / payload_store.NAME)
    try:
        with db:
            db.execute("DELETE FROM decisions WHERE decision_id=?", (ids[0],))
    finally:
        db.close()
    receipt_facts.keep(engine)
    db = sqlite3.connect(engine.config.state_root / payload_store.NAME)
    try:
        kept_ids = {r[0] for r in db.execute("SELECT decision_id FROM receipt_facts")}
    finally:
        db.close()
    assert ids[0] not in kept_ids and kept_ids == {ids[1], ids[2]}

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

    # Fetch one valid stored row to craft structurally subtle corruptions as well.
    db = sqlite3.connect(first.config.state_root / payload_store.NAME)
    try:
        valid_row = json.loads(db.execute("SELECT facts FROM receipt_facts WHERE decision_id=?", (ids[0],)).fetchone()[0])
    finally:
        db.close()
    def mutate(fn):
        copy_ = json.loads(json.dumps(valid_row))
        fn(copy_)
        return json.dumps(copy_, allow_nan=True)

    bad_payloads = [
        "{broken json",
        "{}",
        "null",
        '{"scored": true}',
        json.dumps({"format": DECISION_FORMAT, "scored": False}),
        mutate(lambda r: r["forecast"]["guesses"][0].__setitem__(2, {})),
        mutate(lambda r: r.__setitem__("scoring", None)),
        mutate(lambda r: r.__setitem__("scoring", {"prepared_at": None, "epsilon": "bad", "candidates": [{}]})),
        mutate(lambda r: r["scoring"].__setitem__("candidates", [{
            "id": "x", "family": "f", "effort": "high", "outcome": "clean",
            "run_weight": 1.0, "similarity": 0.5, "days": 1.0,
        }])),  # Valid prepared_at/epsilon, but candidate is missing agent/ticket/active_seconds.
        mutate(lambda r: r["scoring"].__setitem__("epsilon", 10 ** 400)),  # Huge int overflows math.isfinite.
        mutate(lambda r: r.__setitem__("host", {})),
        mutate(lambda r: r.__setitem__("host", {"format": DECISION_FORMAT, "host": []})),
        mutate(lambda r: r["forecast"].__setitem__("named", False)),
        mutate(lambda r: r["beliefs"].__setitem__("panels", {})),
        mutate(lambda r: r["beliefs"]["panels"].__setitem__("llm", None)),
        mutate(lambda r: r["beliefs"].__setitem__("exposed", {})),
        mutate(lambda r: r["beliefs"].__setitem__("capability", {"filter:llm": {}})),
        mutate(lambda r: r["beliefs"]["panels"]["llm"].__setitem__("clean", float("nan"))),
        mutate(lambda r: r["forecast"]["guesses"][0][2]["loud"].__setitem__(0, float("-inf"))),
    ]

    for bad_payload in bad_payloads:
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


def test_possible_handles_malformed_format_and_v10_null_selection_without_crashing(tmp_path):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)

    # 1. Unhashable format: []
    bad_fmt = {"format": []}
    bad_fmt_id = digest(bad_fmt)
    payload_store.put(engine.config, "decisions", bad_fmt_id, canonical(bad_fmt) + b"\n")
    with pytest.raises(HowHardError, match="decision.format"):
        decisions.load(engine.config, bad_fmt_id, for_scoring=True)

    # 2. v10 receipt with selection: None (must raise HowHardError, not AttributeError).
    v11 = decisions.load(engine.config, ids[0], for_scoring=True)
    v10_bad = {k: v for k, v in v11.items() if k not in ("host", "request_snapshot")}
    v10_bad["format"] = LEGACY_DECISION_V10
    v10_bad["native_candidates"] = [{k: v for k, v in c.items() if k != "agent"} for c in v10_bad["native_candidates"]]
    v10_bad["semantic"] = {k: v for k, v in v10_bad["semantic"].items()
                           if k not in ("evidence_candidates", "prediction", "stored_forecasts")}
    v10_bad["selection"] = None
    v10_bad_id = digest(v10_bad)
    payload_store.put(engine.config, "decisions", v10_bad_id, canonical(v10_bad) + b"\n")
    with pytest.raises(HowHardError, match="decision.selection"):
        decisions.load(engine.config, v10_bad_id, for_scoring=True)

    # 3. v10 receipt with selection.exploration: None (nested validator AttributeError must not escape _possible).
    v10_bad_exp = json.loads(json.dumps(v10_bad))
    v10_bad_exp["selection"] = {**v11["selection"], "exploration": None}
    v10_bad_exp_id = digest(v10_bad_exp)
    payload_store.put(engine.config, "decisions", v10_bad_exp_id, canonical(v10_bad_exp) + b"\n")

    # 4. v11 receipt with malformed semantic.sampling.cells: [None] (hits semantic.py:1004 TypeError)
    # and capability.memory_filters: [{"id": []}] (hits capability.py:882 TypeError).
    v11_bad_samp = json.loads(json.dumps(v11))
    v11_bad_samp["semantic"]["sampling"]["cells"] = [None]
    v11_bad_samp_id = digest(v11_bad_samp)
    payload_store.put(engine.config, "decisions", v11_bad_samp_id, canonical(v11_bad_samp) + b"\n")
    with pytest.raises(TypeError):
        decisions.load(engine.config, v11_bad_samp_id, for_scoring=True)

    v11_bad_mem = json.loads(json.dumps(v11))
    v11_bad_mem["capability"]["memory_filters"] = [{"id": []}]
    v11_bad_mem_id = digest(v11_bad_mem)
    payload_store.put(engine.config, "decisions", v11_bad_mem_id, canonical(v11_bad_mem) + b"\n")

    engine.rows.append({**engine.rows[0], "id": "obs-bad-format", "decision_id": bad_fmt_id})
    engine.rows.append({**engine.rows[0], "id": "obs-v10-null-selection", "decision_id": v10_bad_id})
    engine.rows.append({**engine.rows[0], "id": "obs-v10-null-exploration", "decision_id": v10_bad_exp_id})
    engine.rows.append({**engine.rows[0], "id": "obs-v11-bad-sampling", "decision_id": v11_bad_samp_id})
    engine.rows.append({**engine.rows[0], "id": "obs-v11-bad-memfilter", "decision_id": v11_bad_mem_id})
    # The two malformed v11 receipts still carry format==howhard-decision-v11 in raw JSON (just like origin/main).
    assert refine._possible(engine) == len(ids) + 2


def test_legacy_unscored_receipt_is_read_once_on_cold_miss(tmp_path, monkeypatch):
    cells, ids = routed_store(tmp_path)
    engine = Engine(directory=tmp_path)
    v6 = {"format": "howhard-decision-v6", "legacy": True}
    v6_id = digest(v6)
    payload_store.put(engine.config, "decisions", v6_id, canonical(v6) + b"\n")
    asked, loaded = counted_reads(monkeypatch)
    fact = receipt_facts.facts(engine, v6_id)
    assert fact == {"format": None, "scored": False}
    assert asked == [v6_id]
    assert loaded == [v6_id]
