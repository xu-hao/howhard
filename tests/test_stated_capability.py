"""The independent filter states P_clear for each option; the band is cut from those values (#175)."""

import json
import math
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
    cells = candidates(("fixture/a", "low"), ("fixture/a", "high"), ("fixture/b", "high"))

    def tied(request):
        # The inventory lists a/high before a/low, so only the effort rule puts a/low first.
        assert [(c["model"], c["effort"]) for c in request["cells"]][:2] == [("fixture/a", "high"), ("fixture/a", "low")]
        key = keys_by_option(request)
        return {key["fixture/a", "low"]: .7, key["fixture/a", "high"]: .7, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, tied)
    rows = [(c["model"], c["effort"], c["reversal"]) for c in receipt["capability"]["cells"]]
    assert rows == [("fixture/a", "low", False), ("fixture/a", "high", False), ("fixture/b", "high", False)]


def test_equal_values_across_models_keep_inventory_order_whatever_their_efforts(tmp_path):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "xhigh"), ("fixture/b", "low"), ("fixture/c", "high"))

    def tied(request):
        key = keys_by_option(request)
        return {key["fixture/a", "xhigh"]: .7, key["fixture/b", "low"]: .7, key["fixture/c", "high"]: .95}

    receipt = decide(engine, cells, tied)
    assert [(c["model"], c["effort"]) for c in receipt["capability"]["cells"]] == [
        ("fixture/a", "xhigh"), ("fixture/b", "low"), ("fixture/c", "high")]


def test_a_higher_effort_rated_below_a_lower_one_by_any_margin_is_marked(tmp_path):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def barely(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .60000000001, key["fixture/a", "xhigh"]: .6, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, barely)
    rows = [(c["model"], c["effort"], c["reversal"]) for c in receipt["capability"]["cells"]]
    assert rows == [("fixture/a", "xhigh", True), ("fixture/a", "high", False), ("fixture/b", "high", False)]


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


@pytest.mark.parametrize("defect", ["missing", "unknown", "above-one", "huge-integer", "negative", "not-a-number", "ordinal"])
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
    elif defect == "huge-integer":
        values[first] = 10 ** 400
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
    ("posterior", "probabilities do not follow from the prior and the observations"),
    ("lower", "the order must cover every cell once and contain the band"),
    ("evidence", "invalid precedent count"),
    ("huge-prior", "expected a finite number"),
])
def test_a_stated_receipt_whose_numbers_do_not_follow_is_refused_on_load(tmp_path, tamper, message):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def overthinking(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .8, key["fixture/a", "xhigh"]: .6, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, overthinking) if tamper != "posterior" else decide(
        engine, ladder(8), lambda request: by_value(request, [.05, .2, .45, .55, .7, .85, .92, .95]))
    cap = receipt["capability"]
    if tamper == "prior":
        cap["cells"][0]["prior"] = .65
    elif tamper == "reversal":
        cap["cells"][0]["reversal"] = False
    elif tamper == "refilter":
        cap["refilter_rounds"] = 1
    elif tamper == "posterior":
        # The weakest cell, stated at 0.05, is not forecast: only the posterior check can see this.
        forecast = {(row["family"], row["effort"]) for row in receipt["semantic"]["worlds"]["llm"]}
        assert (cap["cells"][0]["family"], cap["cells"][0]["effort"]) not in forecast
        cap["cells"][0]["P_clear"] = cap["cells"][0]["P_timely"] = .06
    elif tamper == "lower":
        cap["lower"] = [cap["lower"]]
    elif tamper == "evidence":
        cap["evidence"] = None
    elif tamper == "huge-prior":
        cap["cells"][0]["prior"] = 10 ** 400
    else:
        first = cap["cells"][0]["key"]
        cap["worlds"]["filter:llm"][first] = .65
    with pytest.raises(HowHardError, match=message):
        load(engine.config, receipt)


def test_expert_weights_that_round_past_one_still_give_a_probability():
    from howhard.capability import mixture
    from howhard.semantic import normalize_support
    experts = [{"key": "filter:llm", "log_score": 0.}, {"key": "filter:memory:m:1", "log_score": -3.}]
    normalize_support(experts)
    weights = {e["key"]: e["weight"] for e in experts}
    assert math.fsum(weights.values()) > 1  # The rounding this guards against.
    assert mixture({"filter:llm": {"cell:k": 1.}, "filter:memory:m:1": {"cell:k": 1.}}, weights) == {"cell:k": 1.}


def test_experts_that_agree_give_their_value_exactly():
    from howhard.capability import mixture
    worlds = {"filter:llm": {"cell:k": .9}, "filter:memory:m:1": {"cell:k": .9}, "filter:memory:m:2": {"cell:k": .9}}
    weights = {"filter:llm": 2 / 3, "filter:memory:m:1": 1 / 6, "filter:memory:m:2": 1 / 6}
    assert math.fsum(weights[e] * worlds[e]["cell:k"] for e in worlds) < .9  # The rounding this guards against.
    assert mixture(worlds, weights) == {"cell:k": .9}


def test_runs_that_carry_no_threshold_evidence_leave_the_stated_values_and_the_band(tmp_path):
    from test_capability_filter import SimilarityDouble
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    values = [.55, .9, .94, .94]
    first = decide(engine, ladder(4), lambda request: by_value(request, values))
    for i in range(3):
        engine.observe("task", "fixture/model-000", "high", "loud", native=True, task_text="Repair rollback",
                       note="capability_caused=false; infrastructure outage", id=f"outage-{i}")
    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(4))
    pending = engine.decide(pending["request_id"], {"memory_filters": [], "reason": "Stored stated values"}, seed=7)
    cap = pending["capability"]
    assert cap["evidence"] and all(r["weight"] == 0 for r in cap["evidence"])
    assert [c["P_clear"] for c in cap["cells"]] == values
    assert cap["band"] == first["capability"]["band"] == cap["order"][:2]


def test_a_partly_covered_request_keeps_stored_values_and_states_the_new_effort(tmp_path):
    engine = Engine(directory=tmp_path)
    decide(engine, candidates(("fixture/a", "high"), ("fixture/b", "high")),
           lambda request: by_value(request, [.6, .93]))
    wider = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def fresh(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .3, key["fixture/a", "xhigh"]: .7, key["fixture/b", "high"]: .4}

    receipt = decide(engine, wider, fresh)
    cap = receipt["capability"]
    key = {(c["model"], c["effort"]): c["key"] for c in cap["cells"]}
    # The covered cells keep the values stored for them; the new effort takes the filter's own.
    assert cap["prior_sources"] == {key["fixture/a", "high"]: pytest.approx(.6), key["fixture/b", "high"]: pytest.approx(.93)}
    assert {k: cap["worlds"]["filter:llm"][k] for k in key.values()} == pytest.approx(
        {key["fixture/a", "high"]: .6, key["fixture/a", "xhigh"]: .7, key["fixture/b", "high"]: .93})
    with sqlite3.connect(engine.config.state_root / "payloads.sqlite3") as db:
        stored = {(model, effort): json.loads(prior) for model, effort, prior in
                  db.execute("SELECT model, effort, prior_json FROM prototype_cells")}
    assert stored["fixture/a", "xhigh"]["P_clear"] == pytest.approx(.7) and stored["fixture/a", "xhigh"]["source"] == "stated"


def test_a_prior_stored_from_list_position_is_not_reused_and_is_replaced(tmp_path):
    engine = Engine(directory=tmp_path)
    decide(engine, ladder(2), lambda request: by_value(request, [.6, .93]))
    legacy = {"P_clear": .4, "P_timely": .4, "stage1_rank": 0, "stage1_in_band": False}
    with sqlite3.connect(engine.config.state_root / "payloads.sqlite3") as db:
        db.execute("UPDATE prototype_cells SET prior_json = ? WHERE model = ?", (json.dumps(legacy), "fixture/model-000"))
    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(2))
    assert pending["baseline_request"] is not None  # The position-derived value does not cover its cell.
    pending = engine.decide(pending["request_id"], stated(by_value(pending["baseline_request"], [.2, .95])), seed=7)
    while "decision_id" not in pending:
        pending = engine.decide(pending["request_id"], forecasts(pending["baseline_request"]), seed=7)
    with sqlite3.connect(engine.config.state_root / "payloads.sqlite3") as db:
        (prior,), = db.execute("SELECT prior_json FROM prototype_cells WHERE model = ?", ("fixture/model-000",))
    stage1 = {k: v for k, v in json.loads(prior).items() if k != "forecasts"}
    assert stage1 == {"P_clear": pytest.approx(.2), "source": "stated"}


def test_a_band_cut_to_the_budget_feeds_the_core_reserved_slots_and_widening_across_agents(tmp_path):
    engine = Engine(directory=tmp_path)
    efforts = ("low", "medium", "high", "xhigh", "max")
    # Fifteen cells of agent alpha, three models with five efforts each, stated 0.50 to 0.92 in steps
    # of 0.03 with the models interleaved; agent beta has one weak, untried cell at 0.35.
    alpha = {(f"fixture/alpha-{i % 3}", efforts[i // 3]): .5 + .03 * i for i in range(15)}
    cells = [{"model": m, "effort": e, "agent": "alpha"} for m, e in alpha]
    cells.append({"model": "fixture/beta", "effort": "high", "agent": "beta"})

    pending = engine.prepare("task", "Repair rollback", native_candidates=cells)
    key = keys_by_option(pending["baseline_request"])
    values = {key[option]: value for option, value in alpha.items()} | {key["fixture/beta", "high"]: .35}
    pending = engine.decide(pending["request_id"], stated(values), seed=7)
    cap = pending["capability"]
    policy = cap["policy"]
    weakest_first = sorted(alpha, key=alpha.get)
    # All fifteen alpha cells are fit (0.92 is the first reliable one and the strongest); the budget of
    # twelve keeps the twelve strongest. The core is the first ten of those and holds all three models.
    assert cap["band"] == [key[o] for o in weakest_first[3:]]
    assert cap["core"] == cap["band"][:policy["max_forecast_cells"] - policy["reserved_forecast_cells"]]
    # Beta has no core cell and no run, and 0.35 reaches the unproven bar of 0.2: it takes one slot.
    # No other family lacks a core cell, so the other slot goes back to the band's next cell.
    assert [(item["key"], item["reason"]) for item in cap["reserved"]] == [(key["fixture/beta", "high"], "unproven-family")]
    asked = {(c["model"], c["effort"]) for c in pending["baseline_request"]["cells"]}
    assert asked == set(weakest_first[3:14]) | {("fixture/beta", "high")}
    assert len(asked) == policy["max_forecast_cells"]

    # Every forecast cell is excluded, but the budget is spent: widening stops and asks for nothing more.
    excluded = {"forecasts": [{"family": c["family"], "effort": c["effort"], "clean": .2, "loud": .1, "silent": .7,
                               "tokens": 1000, "seconds": 10} for c in pending["baseline_request"]["cells"]],
                "memory_forecasts": [], "reason": "Synthetic excluded forecasts"}
    decision = engine.decide(pending["request_id"], excluded, seed=7)
    receipt = load(engine.config, decision["decision_id"])
    assert receipt["capability"]["widening"] == [] and receipt["capability"]["widening_stop"] == "forecast-budget"


def test_a_tie_at_the_best_value_below_the_minimum_is_a_single_cell_band_even_with_no_gain_margin(tmp_path):
    path = tmp_path / "howhard.toml"
    path.write_text('[capability]\noverpowered_gain_margin = 0.0\n[task_types]\ntask = "standard"\n')
    engine = Engine(path)
    receipt = decide(engine, ladder(3), lambda request: by_value(request, [.1, .3, .3]))
    cap = receipt["capability"]
    assert cap["band"] == [next(c["key"] for c in cap["cells"] if c["model"] == "fixture/model-001")]


def test_a_receipt_whose_stored_prior_hides_a_changed_statement_is_refused(tmp_path):
    engine = Engine(directory=tmp_path)
    cells = candidates(("fixture/a", "high"), ("fixture/a", "xhigh"), ("fixture/b", "high"))

    def tied(request):
        key = keys_by_option(request)
        return {key["fixture/a", "high"]: .6, key["fixture/a", "xhigh"]: .6, key["fixture/b", "high"]: .95}

    receipt = decide(engine, cells, tied)
    cap = receipt["capability"]
    high = next(c["key"] for c in cap["cells"] if c["effort"] == "high" and c["model"] == "fixture/a")
    # A rise this small hides within the stored prior's tolerance, but it makes a/xhigh a reversal sorted first.
    cap["baseline"]["P_clear"][high] = cap["worlds"]["filter:llm"][high] = .60000000001
    with pytest.raises(HowHardError, match="decision.capability"):
        load(engine.config, receipt)


def evidence_receipt(tmp_path):
    """A receipt over an eight-cell ladder whose second decision counts one clean run of model-005."""
    from test_capability_filter import SimilarityDouble
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    decide(engine, ladder(8), lambda request: by_value(request, [.05, .05, .2, .45, .55, .7, .85, .95]))
    engine.observe("task", "fixture/model-005", "high", "clean", native=True, task_text="Repair rollback", id="run-1")
    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(8))
    pending = engine.decide(pending["request_id"], {"memory_filters": [], "reason": "Stored stated values"}, seed=7)
    while "decision_id" not in pending:
        pending = engine.decide(pending["request_id"], forecasts(pending["baseline_request"]), seed=7)
    receipt = load(engine.config, pending["decision_id"])
    assert [r["weight"] > 0 for r in receipt["capability"]["evidence"]] == [True]
    return engine, receipt


@pytest.mark.parametrize("tamper", ["weakest-posterior", "weakest-timely", "tied-order", "evidence-row"])
def test_a_receipt_with_evidence_whose_order_or_posterior_does_not_follow_is_refused(tmp_path, tamper):
    engine, receipt = evidence_receipt(tmp_path)
    cap = receipt["capability"]
    rows = cap["cells"]
    if tamper == "weakest-posterior":
        # The second weakest cell is not forecast and far below the band, and raising it keeps the order
        # monotone (the weakest is tied with it): only recomputing the posterior sees this.
        rows[1]["P_clear"] += 1e-4
    elif tamper == "weakest-timely":
        # Lower the third cell's timely probability: it is not forecast, stays above the cell before it
        # and below its P_clear, and is far below the band, so only the timely posterior check sees it.
        assert rows[2]["key"] not in cap["band"] and rows[2]["P_timely"] - rows[1]["P_timely"] > 2e-4
        rows[2]["P_timely"] -= 1e-4
    elif tamper == "tied-order":
        # The two cells stated at 0.05 trade places, each keeping its position's probabilities.
        cap["order"][0], cap["order"][1] = cap["order"][1], cap["order"][0]
        rows[0], rows[1] = ({**rows[1], **{k: rows[0][k] for k in ("position", "P_clear", "P_timely")}},
                            {**rows[0], **{k: rows[1][k] for k in ("position", "P_clear", "P_timely")}})
    else:
        del cap["evidence"][0]["weight"]
    with pytest.raises(HowHardError, match="decision.capability|capability evidence"):
        load(engine.config, receipt)


def test_a_band_is_checked_against_the_recomputed_probabilities_not_the_stored_copies(tmp_path):
    engine = Engine(directory=tmp_path)
    receipt = decide(engine, ladder(3), lambda request: by_value(request, [.55, .9, .94]))
    cap = receipt["capability"]
    middle = cap["order"][1]
    assert cap["band"] == cap["order"][:2]
    # Just below the reliable edge the band runs on to the third cell, yet the stored .9 copies are
    # within tolerance of the changed statement.
    cap["baseline"]["P_clear"][middle] = cap["worlds"]["filter:llm"][middle] = .89999999999
    with pytest.raises(HowHardError, match="band does not match"):
        load(engine.config, receipt)


def test_matched_prototypes_that_store_the_same_value_give_it_exactly(tmp_path, monkeypatch):
    from howhard import prototypes
    engine = Engine(directory=tmp_path)
    first = decide(engine, ladder(3), lambda request: by_value(request, [.55, .9, .94]))
    assert first["capability"]["band"] == first["capability"]["order"][:2]
    real = prototypes.match_context

    def three_equal_matches(reader, task_type, context):
        # Three prototypes that match equally and each stored the same values; 1/3 of .9, three times,
        # sums to 0.8999999999999999 in floating point.
        hits, rep = real(reader, task_type, context)
        (proto, score, _), = hits
        return [(proto, score, 1 / 3)] * 3, rep

    monkeypatch.setattr(prototypes, "match_context", three_equal_matches)
    pending = engine.prepare("task", "Repair rollback", native_candidates=ladder(3))
    assert pending["baseline_request"] is None
    middle = first["capability"]["order"][1]
    assert pending["request"]["no_memory_filter"]["P_clear"][middle] == .9
    # The band the filter stage cuts from the stored values (the stub's repeated prototype would make
    # stage two refuse its stored forecasts as duplicates, so the test ends here).
    pending = engine.decide(pending["request_id"], {"memory_filters": [], "reason": "Stored stated values"}, seed=7)
    assert pending["stage"] == "forecast"
    assert pending["capability"]["band"] == pending["capability"]["order"][:2]


def test_below_the_minimum_the_best_cell_clears_and_the_timely_interval_still_applies():
    from howhard.capability import stated_band
    policy = {"min_clear_probability": .5, "reliability_probability": .9, "overpowered_gain_margin": 0.,
              "max_forecast_cells": 8}
    order, clear = ["low", "high"], {"low": .3, "high": .3}
    # Tied at clearing and at clearing in time: the band is the first best cell.
    assert stated_band(order, clear, {"low": .2, "high": .2}, policy, None) == ["low"]
    # The stronger cell clears in time more often: the timely interval keeps it for the time comparison.
    assert stated_band(order, clear, {"low": .1, "high": .2}, policy, None) == ["low", "high"]


def test_a_repeated_pick_keeps_the_stored_value_over_a_replayed_filter_answer(tmp_path):
    from test_dynamic_prototypes import SpyLLM, TopicSimilarityDouble
    engine = Engine(directory=tmp_path, llm=SpyLLM(), retrieval=TopicSimilarityDouble())
    a, b = {"model": "fixture/a", "effort": "high"}, {"model": "fixture/b", "effort": "high"}
    first = load(engine.config, engine.pick("task", "Repair rollback boundary", native_candidates=[a], seed=7)["decision_id"])
    stored_a = first["capability"]["cells"][0]["prior"]
    # The two-cell filter states a different value for a; the partial hit keeps the stored one.
    partial = load(engine.config, engine.pick("task", "Repair rollback boundary", native_candidates=[a, b], seed=7)["decision_id"])
    key_a = next(c["key"] for c in partial["capability"]["cells"] if c["model"] == "fixture/a")
    assert partial["capability"]["baseline"]["P_clear"][key_a] != stored_a
    assert partial["capability"]["prior_sources"] == {key_a: pytest.approx(stored_a)}
    # The same pick again is fully covered: it must not replay the earlier raw filter answer.
    again = load(engine.config, engine.pick("task", "Repair rollback boundary", native_candidates=[a, b], seed=7)["decision_id"])
    assert next(c["prior"] for c in again["capability"]["cells"] if c["key"] == key_a) == pytest.approx(stored_a)
