"""What the readers of stored decision receipts take from each one, kept beside it (#183).

A stored receipt is several megabytes of JSON, nearly all of it forecasts for every cell.
Routing and refinement read a few kilobytes of it for every finished run on record: what
the decision guessed for each cell, its host, the cells it forecast, the run's own cell in
each forecast source, and the inputs of a rescoring. Reading whole receipts for that cost
about a minute and a half per routing call on a store of a thousand runs, growing with
every run; holding them all in memory instead would take gigabytes.

Each receipt's facts are taken once, from the receipt as ``decisions.load`` checks and
reads it, and kept in ``payloads.sqlite3`` under the receipt's ID. A receipt never changes
under its ID, so its facts never go stale; ``FORMAT`` names the extraction and the package
version, so facts are taken again whenever either changes. The checks ``load`` makes
against the current configuration (its project, risk classes and model registry) run when
the facts are taken, not on every later read.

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


def _encode(value):
    # Insertion order is kept: some readers sum over these values in order.
    return json.dumps(value, separators=(",", ":"), allow_nan=True)


def _extract(receipt, receipt_format):
    """The facts of a receipt as ``decisions.load`` returns it; ``None`` for one too old to score."""
    if receipt is None:
        return {"format": receipt_format, "scored": False}
    from .prediction import stored_forecast
    from .refine import _scoring_info
    from .semantic import panel_lookup
    semantic = receipt["semantic"]
    forecast = stored_forecast(receipt)
    cell = receipt["chosen"]["family"], receipt["chosen"]["effort"]
    exposures = semantic.get("exposures", {})
    return {
        "format": receipt["format"], "scored": True,
        "host": {key: receipt[key] for key in ("format", "host") if key in receipt},
        "cells": [[c["family"], c["effort"]] for c in semantic["worlds"]["llm"]],
        "forecast": {"named": forecast["named"], "host": forecast["host"],
                     "agents": [[model, effort, agent] for (model, effort), agent in forecast["agents"].items()],
                     "guesses": [[family, effort, guess] for (family, effort), guess in forecast["guesses"].items()]},
        # A run's own cell is always the decision's chosen one; ``semantic.beliefs`` checks it.
        "beliefs": {"task_type": receipt["task_type"], "cell": list(cell),
                    "panels": {key: panel_lookup(panel).get(cell) for key, panel in semantic["worlds"].items()},
                    "exposed": {key: list(cell) in exposures.get(key, []) for key in semantic["worlds"]},
                    "capability": receipt["capability"].get("worlds", {})},
        "scoring": _scoring_info(receipt)}


def _decode(text):
    value = json.loads(text)
    if not value["scored"]:
        return value
    forecast = value["forecast"]
    value["cells"] = frozenset(tuple(pair) for pair in value["cells"])
    value["forecast"] = {"named": forecast["named"], "host": forecast["host"],
                         "agents": {(model, effort): agent for model, effort, agent in forecast["agents"]},
                         "guesses": {(family, effort): guess for family, effort, guess in forecast["guesses"]}}
    value["beliefs"]["cell"] = tuple(value["beliefs"]["cell"])
    return value


def _read(engine):
    """Every kept fact of the current format whose receipt is still stored, read once per engine."""
    facts = engine.receipt_facts
    if facts["read"]:
        return
    facts["read"] = True
    from .payload_store import _connect
    db = _connect(engine.config)
    if db is None:
        return
    try:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone() is None:
            return
        rows = db.execute(f"SELECT f.decision_id, f.facts FROM {TABLE} f JOIN decisions d USING (decision_id) "
                          "WHERE f.format=?", (fact_format(),)).fetchall()
    finally:
        db.close()
    for decision_id, text in rows:
        facts["known"].setdefault(decision_id, _decode(text))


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
        return known[decision_id]
    value = kept(engine, decision_id)
    if value is not None:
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
    engine.receipt_facts["pending"][decision_id] = text
    known[decision_id] = value = _decode(text)
    return value


def keep(engine):
    """Store the facts this engine took; the caller holds the storage write turn.

    The facts are a cache: when the store cannot take them now, a later call takes them again.
    """
    pending = engine.receipt_facts["pending"]
    if not pending:
        return
    from .payload_store import _connect
    rows = [(decision_id, fact_format(), text) for decision_id, text in pending.items()]
    try:
        db = _connect(engine.config, write=True)
        try:
            with db:
                db.executemany(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?)", rows)
        finally:
            db.close()
    except (HowHardError, sqlite3.Error, OSError):
        return
    for decision_id, _, _ in rows:
        pending.pop(decision_id, None)
