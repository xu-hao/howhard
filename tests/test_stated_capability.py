"""The independent filter states P_clear for each option; the band is cut from those values (#175)."""

import json
import sqlite3

import pytest

from howhard import Engine
from howhard.decisions import load
from howhard.validation import HowHardError


def candidates(*pairs):
    return [{"model": model, "effort": effort} for model, effort in pairs]


def ladder(count):
    return candidates(*[(f"fixture/model-{i:03d}", "high") for i in range(count)])


def keys_by_option(request):
    return {(c["model"], c["effort"]): c["key"] for c in request["cells"]}


def stated(values, reason="Synthetic stated estimates"):
    return {"filter": {"P_clear": dict(values)}, "memory_filters": [], "reason": reason}


def forecasts(request):
    if request is None:
        return {"memory_forecasts": [], "reason": "Materialized calibrated forecasts"}
    return {"forecasts": [{"family": c["family"], "effort": c["effort"], "clean": .94, "loud": .05,
                           "silent": .01, "tokens": 1000, "seconds": 10} for c in request["cells"]],
            "memory_forecasts": [], "reason": "Synthetic calibrated forecasts"}


def decide(engine, cells, values_for):
    """Prepare, answer the filter with ``values_for(request)`` and finish; return the receipt."""
    pending = engine.prepare("task", "Repair rollback", native_candidates=cells)
    pending = engine.decide(pending["request_id"], stated(values_for(pending["baseline_request"])), seed=7)
    while "decision_id" not in pending:
        pending = engine.decide(pending["request_id"], forecasts(pending["baseline_request"]), seed=7)
    return load(engine.config, pending["decision_id"])


def by_value(request, values):
    """Map the inventory's cells, in listing order, to ``values``."""
    return {c["key"]: v for c, v in zip(request["cells"], values)}


def test_stated_values_are_the_prior_and_cut_the_band(tmp_path):
    engine = Engine(directory=tmp_path)
    values = [.05, .2, .45, .55, .7, .85, .92, .95]
    receipt = decide(engine, ladder(8), lambda request: by_value(request, values))
    cap = receipt["capability"]
    assert cap["format"] == "howhard-capability-v7"
    rows = {c["model"]: c for c in cap["cells"]}
    for i, value in enumerate(values):
        row = rows[f"fixture/model-{i:03d}"]
        # No position constant: the weakest option keeps the value it was given, not about 4e-10.
        assert row["prior"] == pytest.approx(value)
        assert row["P_clear"] == pytest.approx(value)
    band = [next(c["model"] for c in cap["cells"] if c["key"] == k) for k in cap["band"]]
    # From the first option at 0.5 or more to the first reliable one within the gain margin.
    assert band == [f"fixture/model-{i:03d}" for i in (3, 4, 5, 6)]


def test_a_higher_effort_rated_below_a_lower_one_is_accepted_kept_and_marked(tmp_path):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def overthinking(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .8, key["fixture/a", "xhigh"]: .6, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, overthinking)
    rows = [(c["model"], c["effort"], c["reversal"]) for c in receipt["capability"]["cells"]]
    assert rows == [("fixture/a", "xhigh", True), ("fixture/a", "high", False), ("fixture/b", "high", False)]


def test_equal_values_for_two_efforts_of_one_model_sort_the_lower_effort_first(tmp_path):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "xhigh"), ("fixture/a", "high"), ("fixture/b", "high"))

    def tied(request):
        key = keys_by_option(request)
        return {key["fixture/a", "xhigh"]: .7, key["fixture/a", "high"]: .7, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, tied)
    rows = [(c["model"], c["effort"], c["reversal"]) for c in receipt["capability"]["cells"]]
    assert rows == [("fixture/a", "high", False), ("fixture/a", "xhigh", False), ("fixture/b", "high", False)]


def test_a_band_wider_than_the_budget_keeps_the_cells_nearest_the_reliable_end(tmp_path):
    engine = Engine(directory=tmp_path)
    values = [.5 + .02 * i for i in range(19)] + [.95]
    receipt = decide(engine, ladder(20), lambda request: by_value(request, values))
    cap = receipt["capability"]
    budget = cap["policy"]["max_forecast_cells"]
    assert len(cap["band"]) == budget
    assert [c["prior"] for c in cap["cells"] if c["key"] in cap["band"]] == pytest.approx(values[-budget:])
    assert receipt["capability"]["refilter_rounds"] == 0


def test_an_inventory_that_never_reaches_the_minimum_is_not_refused(tmp_path):
    engine = Engine(directory=tmp_path)
    values = [.05, .1, .3, .2]
    receipt = decide(engine, ladder(4), lambda request: by_value(request, values))
    strongest = next(c["key"] for c in receipt["capability"]["cells"] if c["model"] == "fixture/model-002")
    assert receipt["capability"]["band"] == [strongest]


@pytest.mark.parametrize("defect", ["missing", "unknown", "above-one", "negative", "not-a-number", "ordinal"])
def test_a_malformed_stated_filter_is_refused_before_forecasting(tmp_path, defect):
    engine = Engine(directory=tmp_path)
    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(4))
    request = pending["baseline_request"]
    response = stated(by_value(request, [.2, .5, .8, .95]))
    values, first = response["filter"]["P_clear"], request["cells"][0]["key"]
    if defect == "missing":
        values.pop(first)
    elif defect == "unknown":
        values["cell:unknown"] = .5
    elif defect == "above-one":
        values[first] = 1.2
    elif defect == "negative":
        values[first] = -.1
    elif defect == "not-a-number":
        values[first] = "high"
    else:
        order = [c["key"] for c in request["cells"]]
        response["filter"] = {"order": order, "lower": order[0], "upper": order[-1]}
    with pytest.raises(HowHardError, match="filter"):
        engine.decide(pending["request_id"], response)
    from howhard.payload_store import decision_ids
    assert decision_ids(engine.config) == []


def test_the_prototype_stores_the_stated_values_and_a_repeat_task_reuses_them_without_a_filter(tmp_path):
    engine = Engine(directory=tmp_path)
    values = [.3, .6, .93]
    first = decide(engine, ladder(3), lambda request: by_value(request, values))
    with sqlite3.connect(engine.config.state_root / "payloads.sqlite3") as db:
        stored = {model: json.loads(prior) for model, prior in
                  db.execute("SELECT model, prior_json FROM prototype_cells ORDER BY model")}
    assert {m: (p["P_clear"], p["source"]) for m, p in stored.items()} == {
        f"fixture/model-{i:03d}": (pytest.approx(v), "stated") for i, v in enumerate(values)}

    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(3))
    assert pending["baseline_request"] is None
    pending = engine.decide(pending["request_id"], {"memory_filters": [], "reason": "Materialized prior"}, seed=7)
    while "decision_id" not in pending:
        pending = engine.decide(pending["request_id"], forecasts(pending["baseline_request"]), seed=7)
    repeat = load(engine.config, pending["decision_id"])
    assert [c["prior"] for c in repeat["capability"]["cells"]] == pytest.approx(
        [c["prior"] for c in first["capability"]["cells"]])


@pytest.mark.parametrize("tamper, message", [
    ("prior", "prior is not its stated values averaged"),
    ("reversal", "reversal flags do not follow"),
    ("refilter", "invalid re-filter count"),
    ("worlds", "prior probabilities do not match the filter"),
])
def test_a_stated_receipt_whose_numbers_do_not_follow_is_refused_on_load(tmp_path, tamper, message):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def overthinking(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .8, key["fixture/a", "xhigh"]: .6, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, overthinking)
    cap = receipt["capability"]
    if tamper == "prior":
        cap["cells"][0]["prior"] = .65
    elif tamper == "reversal":
        cap["cells"][0]["reversal"] = False
    elif tamper == "refilter":
        cap["refilter_rounds"] = 1
    else:
        first = cap["cells"][0]["key"]
        cap["worlds"]["filter:llm"][first] = .65
    with pytest.raises(HowHardError, match=message):
        load(engine.config, receipt)
