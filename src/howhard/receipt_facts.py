"""What the readers of stored decision receipts take from each one, kept beside it (#183).

A stored receipt is several megabytes of JSON, nearly all of it forecasts for every cell.
Routing and refinement read a few kilobytes of it for every finished run on record: what
the decision guessed for each forecasted cell, its host and agents, the cells it forecast,
the run's own cell in each forecast and capability world, and the inputs of a rescoring.
Reading whole receipts for that cost about a minute and a half per routing call on a store
of a thousand runs, growing with every run; holding them all in memory instead would take
gigabytes.

Each receipt's facts are taken once, from the receipt as ``decisions.load`` checks and
reads it, and kept in ``payloads.sqlite3`` under the receipt's ID. A receipt never changes
under its ID, so its facts never go stale; ``fact_format()`` names the extraction and the
package version, so facts are taken again whenever either changes. Project, project
identity, risk class and chosen-cell registry checks still run on every read; full
content-hash and candidate-inventory validation runs when the facts are taken.

Facts taken during a call are used in the stored form only, so a call that takes them and
a later call that reads them see the same values.
"""

import json
import math
import sqlite3

from .context import (
    DECISION_FORMAT,
    LEGACY_DECISION_V7,
    LEGACY_DECISION_V8,
    LEGACY_DECISION_V9,
    LEGACY_DECISION_V10,
)
from .validation import HowHardError

EXTRACTION = 2
TABLE = "receipt_facts"
SCORED_FORMATS = (DECISION_FORMAT, LEGACY_DECISION_V10, LEGACY_DECISION_V9, LEGACY_DECISION_V8, LEGACY_DECISION_V7)
BELIEF_PANEL_FIELDS = ("clean", "loud", "silent", "tokens", "seconds")
RATE_KINDS = ("loud", "silent")
REQUIRED_AMOUNT_KINDS = ("seconds", "tokens")
OPTIONAL_AMOUNT_KINDS = ("input", "output", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h")
ALLOWED_GUESS_KINDS = set(RATE_KINDS) | set(REQUIRED_AMOUNT_KINDS) | set(OPTIONAL_AMOUNT_KINDS)


def fact_format():
    from . import __version__
    return f"howhard-receipt-facts-v{EXTRACTION}:{__version__}"


def state():
    """A new engine's facts: those known by ID, those taken but not yet kept, and whether the store was read."""
    return {"known": {}, "pending": {}, "read": False, "pending_dirty": False}


def reset(engine):
    """Clear in-memory cached facts so a refreshed engine rechecks the store."""
    state_ = engine.receipt_facts
    state_["known"].clear()
    state_["read"] = False
    if state_["pending"]:
        state_["pending_dirty"] = True


def prune_deleted(engine):
    """Drop in-memory cached facts whose receipt was removed from the payload store."""
    state_ = engine.receipt_facts
    formats = getattr(engine, "receipt_formats", None)
    if not state_["known"] and not state_["pending"] and not formats:
        return
    from .payload_store import _connect
    db = _connect(engine.config)
    if db is None:
        state_["known"].clear()
        state_["pending"].clear()
        state_["read"] = False
        state_["pending_dirty"] = False
        if formats is not None:
            formats.clear()
        return
    try:
        has_decisions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decisions'").fetchone() is not None
        present = {row[0] for row in db.execute("SELECT decision_id FROM decisions")} if has_decisions else set()
    finally:
        db.close()
    for bucket in (state_["known"], state_["pending"]):
        for decision_id in list(bucket):
            if decision_id not in present:
                bucket.pop(decision_id, None)
    if formats is not None:
        for decision_id in list(formats):
            if decision_id not in present:
                formats.pop(decision_id, None)


SCORING_CANDIDATE_KEYS = frozenset((
    "id", "family", "effort", "agent", "outcome",
    "active_seconds", "ticket", "run_weight", "similarity", "days",
))


def _is_number(value):
    if not isinstance(value, (int, float)) or type(value) is bool:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _encode(value):
    # Insertion order is kept: some readers sum over these values in order.
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _pack_guess(guess):
    packed = {}
    for kind, entry in guess.items():
        if kind in RATE_KINDS:
            packed[kind] = [entry["guess"], entry["s_stated"]]
        else:
            packed[kind] = [entry["guess"], entry["s_stated"], entry["positive"], entry["exact_zero"]]
    return packed


def _unpack_guess(raw):
    if not isinstance(raw, dict):
        raise ValueError("malformed guess map")
    for kind in (*RATE_KINDS, *REQUIRED_AMOUNT_KINDS):
        if kind not in raw:
            raise ValueError(f"missing guess kind {kind}")
    unpacked = {}
    for kind, item in raw.items():
        if kind not in ALLOWED_GUESS_KINDS or not isinstance(item, list):
            raise ValueError(f"malformed guess entry {kind}")
        if kind in RATE_KINDS:
            if len(item) != 2 or not (_is_number(item[0]) and _is_number(item[1])):
                raise ValueError(f"malformed rate guess {kind}")
            unpacked[kind] = {"guess": item[0], "s_stated": item[1]}
        else:
            if (len(item) != 4 or not (_is_number(item[0]) and _is_number(item[1]))
                    or type(item[2]) is not bool or type(item[3]) is not bool):
                raise ValueError(f"malformed amount guess {kind}")
            unpacked[kind] = {"guess": item[0], "s_stated": item[1], "positive": item[2], "exact_zero": item[3]}
    return unpacked


def _extract(receipt):
    """The facts of a receipt as ``decisions.load`` returns it; ``None`` for one too old to score."""
    if receipt is None:
        return {"format": None, "scored": False}
    from .capability import cell_key
    from .prediction import stored_forecast
    from .refine import _scoring_info
    from .semantic import panel_lookup
    semantic = receipt["semantic"]
    panels = {key: panel_lookup(panel) for key, panel in semantic["worlds"].items()}
    forecast = stored_forecast(receipt)
    chosen = receipt["chosen"]
    cell = chosen["family"], chosen["effort"]
    llm_cells = {(c["family"], c["effort"]) for c in semantic["worlds"]["llm"]}
    # Keep agent labels only for candidates whose (family, effort) was forecasted.
    cap_families = {(c["model"], c["effort"]): c["family"]
                    for c in receipt["capability"].get("cells", ())
                    if "model" in c and "effort" in c and "family" in c}
    agents = [
        [model, effort, agent]
        for (model, effort), agent in forecast["agents"].items()
        if (model, effort) not in cap_families or (cap_families[model, effort], effort) in llm_cells
    ]
    chosen_keys = {cell_key(chosen)}
    for item in receipt["capability"].get("cells", ()):
        if (item.get("family"), item.get("effort")) == cell and "key" in item:
            chosen_keys.add(item["key"])
    cap_worlds = {
        key: {ck: probs[ck] for ck in chosen_keys if ck in probs}
        for key, probs in receipt["capability"].get("worlds", {}).items()
    }
    belief_panels = {}
    for key in semantic["worlds"]:
        row = panels[key].get(cell)
        belief_panels[key] = None if row is None else {field: row[field] for field in BELIEF_PANEL_FIELDS}
    exposures = semantic.get("exposures", {})
    return {
        "format": receipt["format"], "scored": True,
        "check": {
            "project": receipt["project"],
            "project_identity": receipt["project_identity"],
            "risk_class": receipt["risk_class"],
            "chosen": {"model": chosen["model"], "family": chosen["family"], "effort": chosen["effort"]},
        },
        "host": {key: receipt[key] for key in ("format", "host") if key in receipt},
        "cells": [[c["family"], c["effort"]] for c in semantic["worlds"]["llm"]],
        "forecast": {
            "named": forecast["named"],
            "host": forecast["host"],
            "agents": agents,
            "guesses": [[family, effort, _pack_guess(guess)] for (family, effort), guess in forecast["guesses"].items()],
        },
        # A run's own cell is always the decision's chosen one; ``semantic.beliefs`` checks it.
        "beliefs": {
            "task_type": receipt["task_type"],
            "cell": list(cell),
            "panels": belief_panels,
            "exposed": {key: list(cell) in exposures.get(key, []) for key in semantic["worlds"]},
            "capability": cap_worlds,
        },
        "scoring": _scoring_info(receipt),
    }


def _validate_scoring(scoring, *, is_v11):
    if not is_v11:
        if scoring is not None:
            raise ValueError("legacy receipt_facts must not carry scoring")
        return
    if not isinstance(scoring, dict) or set(scoring) != {"prepared_at", "candidates", "epsilon"}:
        raise ValueError("malformed receipt_facts scoring")
    if type(scoring["prepared_at"]) is not int or not _is_number(scoring["epsilon"]) or not isinstance(scoring["candidates"], list):
        raise ValueError("malformed receipt_facts scoring fields")
    for item in scoring["candidates"]:
        if not isinstance(item, dict) or set(item) != SCORING_CANDIDATE_KEYS:
            raise ValueError("malformed receipt_facts scoring candidate")
        if not (isinstance(item["id"], str) and isinstance(item["family"], str)
                and (item["effort"] is None or isinstance(item["effort"], str))
                and (item["agent"] is None or isinstance(item["agent"], str))
                and item["outcome"] in ("clean", "loud", "silent")
                and (item["active_seconds"] is None or _is_number(item["active_seconds"]))
                and (item["ticket"] is None or isinstance(item["ticket"], str))
                and _is_number(item["run_weight"]) and _is_number(item["similarity"])
                and _is_number(item["days"])):
            raise ValueError("malformed receipt_facts scoring candidate fields")


def _decode(text):
    value = json.loads(text)
    if not isinstance(value, dict) or type(value.get("scored")) is not bool or "format" not in value:
        raise ValueError("malformed receipt_facts row")
    if not value["scored"]:
        if value["format"] is not None:
            raise ValueError("malformed unscored receipt_facts row")
        return value
    if value["format"] not in SCORED_FORMATS:
        raise ValueError("malformed scored receipt_facts format")
    is_v11 = value["format"] == DECISION_FORMAT
    check = value["check"]
    forecast = value["forecast"]
    beliefs = value["beliefs"]
    scoring = value["scoring"]
    if not (isinstance(check, dict) and isinstance(forecast, dict) and isinstance(beliefs, dict)
            and isinstance(value["host"], dict) and isinstance(value["cells"], list)):
        raise ValueError("malformed receipt_facts row")
    _validate_scoring(scoring, is_v11=is_v11)
    chosen_meta = check["chosen"]
    if not (isinstance(chosen_meta, dict)
            and isinstance(chosen_meta.get("model"), str)
            and isinstance(chosen_meta.get("family"), str)
            and (chosen_meta.get("effort") is None or isinstance(chosen_meta.get("effort"), str))
            and isinstance(check.get("project"), str)
            and isinstance(check.get("project_identity"), str)
            and isinstance(check.get("risk_class"), str)):
        raise ValueError("malformed receipt_facts check")
    cells = []
    for pair in value["cells"]:
        if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                and (pair[1] is None or isinstance(pair[1], str))):
            raise ValueError("malformed receipt_facts cells")
        cells.append((pair[0], pair[1]))
    if not (type(forecast.get("named")) is bool and forecast["named"] is is_v11 and "host" in forecast
            and (forecast["host"] is None or (is_v11 and isinstance(forecast["host"], str)))
            and isinstance(forecast.get("agents"), list) and isinstance(forecast.get("guesses"), list)):
        raise ValueError("malformed receipt_facts forecast")
    expected_host = {"format": DECISION_FORMAT, "host": forecast["host"]} if is_v11 else {"format": value["format"]}
    if value["host"] != expected_host:
        raise ValueError("malformed receipt_facts host")
    agents = {}
    for entry in forecast["agents"]:
        if not (isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str)
                and (entry[1] is None or isinstance(entry[1], str))
                and (entry[2] is None or isinstance(entry[2], str))):
            raise ValueError("malformed receipt_facts agents")
        agents[entry[0], entry[1]] = entry[2]
    guesses = {}
    for entry in forecast["guesses"]:
        if not (isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str)
                and (entry[1] is None or isinstance(entry[1], str))):
            raise ValueError("malformed receipt_facts guesses")
        guesses[entry[0], entry[1]] = _unpack_guess(entry[2])
    if not (isinstance(beliefs.get("task_type"), str) and isinstance(beliefs.get("cell"), list)
            and beliefs["cell"] == [chosen_meta["family"], chosen_meta["effort"]]
            and isinstance(beliefs.get("panels"), dict) and isinstance(beliefs.get("exposed"), dict)
            and isinstance(beliefs.get("capability"), dict)):
        raise ValueError("malformed receipt_facts beliefs")
    if "llm" not in beliefs["panels"] or beliefs["panels"]["llm"] is None:
        raise ValueError("malformed receipt_facts llm panel")
    if set(beliefs["exposed"]) != set(beliefs["panels"]):
        raise ValueError("malformed receipt_facts exposed keys")
    for panel_row in beliefs["panels"].values():
        if panel_row is not None and not (isinstance(panel_row, dict)
                                          and all(k in panel_row and _is_number(panel_row[k]) for k in BELIEF_PANEL_FIELDS)):
            raise ValueError("malformed receipt_facts belief panel")
    for exposed in beliefs["exposed"].values():
        if type(exposed) is not bool:
            raise ValueError("malformed receipt_facts exposed")
    if beliefs["capability"]:
        from .capability import cell_key
        chosen_key = cell_key(chosen_meta)
        if "filter:llm" not in beliefs["capability"]:
            raise ValueError("malformed receipt_facts capability missing filter:llm")
        for world_probs in beliefs["capability"].values():
            if (not isinstance(world_probs, dict) or chosen_key not in world_probs
                    or not all(isinstance(k, str) and _is_number(v) for k, v in world_probs.items())):
                raise ValueError("malformed receipt_facts capability")
    value["cells"] = frozenset(cells)
    value["forecast"] = {"named": forecast["named"], "host": forecast["host"], "agents": agents, "guesses": guesses}
    beliefs["cell"] = tuple(beliefs["cell"])
    return value


def _check_config(config, fact):
    """Re-run current-configuration checks from ``decisions.load`` on every cache hit."""
    if not fact["scored"]:
        return
    check = fact["check"]
    if check["project"] != config.data["project"]:
        raise HowHardError("decision.project: does not match this project")
    if check["project_identity"] != config.project_identity:
        raise HowHardError("decision.project_identity: does not match this project's identity")
    if check["risk_class"] not in config.data["classes"]:
        raise HowHardError("decision.risk_class: unknown class")
    chosen = check["chosen"]
    model = config.data["models"].get(chosen["model"])
    if model is None or model["family"] != chosen["family"] or chosen["effort"] not in model["efforts"]:
        raise HowHardError("decision.chosen: model, family or effort does not match the registry")


def _read(engine):
    """Every kept fact of the current format whose receipt is still stored, read once per engine."""
    state_ = engine.receipt_facts
    if state_["read"]:
        return
    from .payload_store import _connect
    db = _connect(engine.config)
    if db is None:
        return
    try:
        has_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone() is not None
        if has_table:
            query = f"SELECT f.decision_id, f.facts FROM {TABLE} f JOIN decisions d USING (decision_id) WHERE f.format=?"
            for decision_id, text in db.execute(query, (fact_format(),)):
                if decision_id in state_["known"]:
                    continue
                try:
                    state_["known"][decision_id] = _decode(text)
                except (ValueError, KeyError, TypeError, OverflowError):
                    continue
            state_["read"] = True
        if state_["pending_dirty"]:
            state_["pending_dirty"] = False
            if state_["pending"]:
                has_decisions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decisions'").fetchone() is not None
                present = {row[0] for row in db.execute("SELECT decision_id FROM decisions")} if has_decisions else set()
                for decision_id in list(state_["pending"]):
                    if decision_id not in present:
                        state_["pending"].pop(decision_id, None)
                    elif decision_id not in state_["known"]:
                        try:
                            state_["known"][decision_id] = _decode(state_["pending"][decision_id])
                        except (ValueError, KeyError, TypeError, OverflowError):
                            state_["pending"].pop(decision_id, None)
    finally:
        db.close()


def kept(engine, decision_id):
    """The facts kept for a stored receipt, or ``None`` without reading the receipt."""
    _read(engine)
    return engine.receipt_facts["known"].get(decision_id)


def facts(engine, decision_id):
    """The facts of a stored receipt, taken from it the first time; ``None`` when none is stored.

    A receipt ``decisions.load`` refuses raises as it does there.
    """
    known = engine.receipt_facts["known"]
    if decision_id in known:
        value = known[decision_id]
        _check_config(engine.config, value)
        return value
    value = kept(engine, decision_id)
    if value is not None:
        _check_config(engine.config, value)
        return value
    from .decisions import exists, load
    if not exists(engine.config, decision_id):
        return None
    receipt = load(engine.config, decision_id, for_scoring=True)
    text = _encode(_extract(receipt))
    value = _decode(text)
    _check_config(engine.config, value)
    engine.receipt_facts["pending"][decision_id] = text
    known[decision_id] = value
    return value


def keep(engine):
    """Store the facts this engine took; the caller holds the storage write turn.

    The facts are a cache: when the store cannot take them now, a later call takes them again.
    """
    pending = engine.receipt_facts["pending"]
    if not pending:
        return
    from .payload_store import _connect
    fmt = fact_format()
    rows = [(decision_id, fmt, text, decision_id) for decision_id, text in pending.items()]
    try:
        db = _connect(engine.config, write=True)
        try:
            with db:
                db.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                    decision_id TEXT PRIMARY KEY, format TEXT NOT NULL, facts TEXT NOT NULL)""")
                # Never insert an orphan row for a receipt deleted since extraction.
                db.executemany(
                    f"INSERT OR REPLACE INTO {TABLE} (decision_id, format, facts) "
                    "SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM decisions WHERE decision_id=?)",
                    rows)
        finally:
            db.close()
    except (HowHardError, sqlite3.Error, OSError):
        return
    for decision_id, _, _, _ in rows:
        pending.pop(decision_id, None)
