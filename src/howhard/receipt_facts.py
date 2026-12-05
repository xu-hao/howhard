"""What the readers of stored decision receipts take from each one, kept beside it (#183).

A stored receipt is several megabytes of JSON, nearly all of it forecasts for every cell.
Routing and refinement read a few kilobytes of it for every finished run on record: what
the decision guessed for the cell that ran, its host and agent, the cells it forecast, the
run's own cell in each forecast and capability world, and the inputs of a rescoring. Reading
whole receipts for that cost about a minute and a half per routing call on a store of a
thousand runs, growing with every run; holding them all in memory instead would take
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
import sqlite3

from .validation import HowHardError

EXTRACTION = 1
TABLE = "receipt_facts"


def fact_format():
    from . import __version__
    return f"howhard-receipt-facts-v{EXTRACTION}:{__version__}"


def state():
    """A new engine's facts: those known by ID, those taken but not yet kept, and whether the store was read."""
    return {"known": {}, "pending": {}, "read": False}


def reset(engine):
    """Clear in-memory cached facts so a refreshed engine rechecks the store."""
    engine.receipt_facts["known"].clear()
    engine.receipt_facts["read"] = False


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


def _encode(value):
    # Insertion order is kept: some readers sum over these values in order.
    return json.dumps(value, separators=(",", ":"), allow_nan=True)


def _extract(receipt, receipt_format):
    """The facts of a receipt as ``decisions.load`` returns it; ``None`` for one too old to score."""
    if receipt is None:
        return {"format": receipt_format, "scored": False}
    from .capability import cell_key
    from .context import DECISION_FORMAT
    from .decisions import host as decision_host
    from .prediction import guesses as cell_guesses
    from .refine import _scoring_info
    from .semantic import panel_lookup
    semantic = receipt["semantic"]
    panels = {key: panel_lookup(panel) for key, panel in semantic["worlds"].items()}
    experts = semantic["beliefs"]["experts"]
    chosen = receipt["chosen"]
    cell = chosen["family"], chosen["effort"]
    chosen_pair = chosen["model"], chosen["effort"]
    covered = all(e["key"] in panels for e in experts)
    guess = cell_guesses(panels, experts, cell) if covered and all(cell in panels[e["key"]] for e in experts) else None
    agent = None
    for candidate in receipt["native_candidates"]:
        if (candidate["model"], candidate["effort"]) == chosen_pair:
            agent = candidate.get("agent")
    chosen_keys = {cell_key(chosen)}
    for item in receipt["capability"].get("cells", ()):
        if (item.get("family"), item.get("effort")) == cell and "key" in item:
            chosen_keys.add(item["key"])
    cap_worlds = {
        key: {ck: probs[ck] for ck in chosen_keys if ck in probs}
        for key, probs in receipt["capability"].get("worlds", {}).items()
    }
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
            "named": receipt["format"] == DECISION_FORMAT,
            "host": decision_host(receipt),
            "chosen": [chosen["model"], chosen["effort"]],
            "agent": agent,
            "guess": guess,
        },
        # A run's own cell is always the decision's chosen one; ``semantic.beliefs`` checks it.
        "beliefs": {
            "task_type": receipt["task_type"],
            "cell": list(cell),
            "panels": {key: panels[key].get(cell) for key in semantic["worlds"]},
            "exposed": {key: list(cell) in exposures.get(key, []) for key in semantic["worlds"]},
            "capability": cap_worlds,
        },
        "scoring": _scoring_info(receipt),
    }


def _decode(text):
    value = json.loads(text)
    if not isinstance(value, dict) or type(value.get("scored")) is not bool or "format" not in value:
        raise ValueError("malformed receipt_facts row")
    if not value["scored"]:
        return value
    check = value["check"]
    forecast = value["forecast"]
    beliefs = value["beliefs"]
    if not (isinstance(check, dict) and isinstance(forecast, dict) and isinstance(beliefs, dict)
            and isinstance(value["host"], dict) and isinstance(value["cells"], list)
            and "scoring" in value):
        raise ValueError("malformed receipt_facts row")
    chosen_meta = check["chosen"]
    if not (isinstance(chosen_meta, dict)
            and all(isinstance(chosen_meta.get(k), str) for k in ("model", "family", "effort"))
            and isinstance(check.get("project"), str)
            and isinstance(check.get("project_identity"), str)
            and isinstance(check.get("risk_class"), str)):
        raise ValueError("malformed receipt_facts check")
    if not (type(forecast.get("named")) is bool and isinstance(forecast.get("chosen"), list)
            and len(forecast["chosen"]) == 2 and "host" in forecast and "agent" in forecast and "guess" in forecast):
        raise ValueError("malformed receipt_facts forecast")
    if not (isinstance(beliefs.get("task_type"), str) and isinstance(beliefs.get("cell"), list)
            and len(beliefs["cell"]) == 2 and isinstance(beliefs.get("panels"), dict)
            and isinstance(beliefs.get("exposed"), dict) and isinstance(beliefs.get("capability"), dict)):
        raise ValueError("malformed receipt_facts beliefs")
    value["cells"] = frozenset(tuple(pair) for pair in value["cells"])
    forecast["chosen"] = tuple(forecast["chosen"])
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
                except (ValueError, KeyError, TypeError):
                    continue
            state_["read"] = True
        if state_["pending"]:
            has_decisions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decisions'").fetchone() is not None
            present = {row[0] for row in db.execute("SELECT decision_id FROM decisions")} if has_decisions else set()
            for decision_id in list(state_["pending"]):
                if decision_id not in present:
                    state_["pending"].pop(decision_id, None)
                elif decision_id not in state_["known"]:
                    try:
                        state_["known"][decision_id] = _decode(state_["pending"][decision_id])
                    except (ValueError, KeyError, TypeError):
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
    if receipt is None:
        from .refine import receipt_format
        text = _encode(_extract(None, receipt_format(engine.config, decision_id)))
    else:
        text = _encode(_extract(receipt, None))
    value = _decode(text)
    _check_config(engine.config, value)
    engine.receipt_facts["pending"][decision_id] = text
    known[decision_id] = value
    return value


def forecast_for(engine, decision_id, fact, model, effort, pair):
    """The forecast metadata and merged guesses for one run's cell.

    Every normally observed run matches the decision's chosen cell and reads the kept extract;
    a synthetic row naming another cell of the same decision falls back to ``decisions.load``.
    """
    if fact is None or not fact["scored"]:
        return None
    stored = fact["forecast"]
    if pair == fact["beliefs"]["cell"] and (model, effort) == stored["chosen"]:
        return {"named": stored["named"], "host": stored["host"],
                "agent": stored["agent"], "guess": stored["guess"]}
    from .decisions import load
    from .prediction import stored_forecast
    receipt = load(engine.config, decision_id, for_scoring=True)
    if receipt is None:
        return None
    full = stored_forecast(receipt)
    return {"named": full["named"], "host": full["host"],
            "agent": full["agents"].get((model, effort)),
            "guess": full["guesses"].get(pair)}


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
