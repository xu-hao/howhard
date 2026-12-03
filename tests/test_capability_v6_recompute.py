"""A v6 capability block's order and probabilities are recomputed on load from its prior and runs.

The receipts are ones a 6.0.1 build stored (``fixtures/decision-v11-capability-v6*``, each made
by its ``make_fixture.py``). An edit that keeps every stored number monotone and the band
unchanged must still be refused, and every receipt such a build stored must still load.
"""
from copy import deepcopy
import json

import pytest

from test_capability_filter import SimilarityDouble
from howhard import Engine
from howhard.context import canonical, digest
from howhard.decisions import load
from howhard.payload_store import put
from howhard.report import report
from howhard.storage import locked
from howhard.validation import HowHardError
from legacy_receipts import AUTHENTIC_V6_FLOOR, AUTHENTIC_V6_ROUNDING, AUTHENTIC_V6_TIE, authentic_v6


def store(engine, receipt):
    decision_id = digest(receipt)
    with locked(engine.config):
        put(engine.config, "decisions", decision_id, canonical(receipt) + b"\n")
    return decision_id


@pytest.fixture
def authentic(tmp_path):
    receipt = authentic_v6(tmp_path)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = receipt["capability"]
    assert (receipt["format"], capability["format"]) == ("howhard-decision-v11", "howhard-capability-v6")
    assert len(capability["evidence"]) == 7 and capability["band"] == capability["order"]
    # A slow clean run makes each cell's P_timely differ from its P_clear.
    assert all(c["P_timely"] < c["P_clear"] - .1 for c in capability["cells"])
    return engine, receipt


def test_the_receipt_a_6_0_1_build_stored_loads_observes_and_reports(authentic):
    engine, receipt = authentic
    decision_id = store(engine, receipt)
    assert load(engine.config, decision_id) == receipt
    observed = engine.observe_decision(decision_id, "clean", id="through-v6", active_seconds=300.)
    assert observed["decision_id"] == decision_id
    stats = report(engine)
    assert stats["missing_receipts"] == stats["unsupported_receipts"] == []


def set_clear(capability, index, value, *, timely=False):
    """Edit one cell's stored probability and every copy of it the receipt keeps, consistently."""
    cell = capability["cells"][index]
    if timely:
        cell["P_timely"] = value
        return
    cell["P_clear"] = value
    for row in capability["disagreements"]:
        if row["key"] == cell["key"]:
            row["P_clear"] = value
    if capability["executed"]["key"] == cell["key"]:
        capability["executed"]["P_clear"] = value


def raise_weakest(capability):
    # 0.615 -> 0.65: still below the next cell and above the lower edge, so the band is unchanged.
    set_clear(capability, 0, .65)


def lower_weakest_timely(capability):
    # 0.393 -> 0.38: still below the minimum, so the timely interval starts where it did.
    set_clear(capability, 0, .38, timely=True)


def lower_strongest(capability):
    # 0.99894 -> 0.9985: still above the next cell and within the upper margin of it.
    set_clear(capability, 2, .9985)


@pytest.mark.parametrize("edit", [raise_weakest, lower_weakest_timely, lower_strongest])
def test_a_v6_probability_that_does_not_follow_from_its_prior_and_runs_is_refused(authentic, edit):
    engine, receipt = authentic
    tampered = deepcopy(receipt)
    edit(tampered["capability"])
    decision_id = store(engine, tampered)
    with pytest.raises(HowHardError, match="probabilities do not follow from the prior and the observations"):
        load(engine.config, decision_id)


@pytest.mark.parametrize("python", ["py311", "py313"])
def test_a_v6_receipt_loads_whichever_python_summed_its_ranks(tmp_path, python):
    # Two cells' ranks tie in exact arithmetic. A 6.0.1 build on Python 3.11 summed one to
    # 0.9999999999999999 and stored A before B; on 3.13 both summed to 1.0 and it stored B first.
    receipt = authentic_v6(tmp_path, f"receipt-{python}.json", AUTHENTIC_V6_TIE)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = receipt["capability"]
    assert capability["format"] == "howhard-capability-v6" and not capability["evidence"]
    models = {c["key"]: c["model"] for c in capability["cells"]}
    first = "fixture/model-a" if python == "py311" else "fixture/model-b"
    assert models[capability["order"][0]] == first
    assert load(engine.config, store(engine, receipt)) == receipt


def test_a_v6_receipt_with_no_observation_keeps_the_band_its_floored_posterior_gave(tmp_path):
    # With no observation a 6.0.1 build still floored the posterior, leaving the upper cut cell at
    # 0.8999999999999999, below the reliable edge, so its band reached the next cell. Unfloored, the
    # cell is 0.9 and the band would stop there.
    receipt = authentic_v6(tmp_path, fixture=AUTHENTIC_V6_FLOOR)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = receipt["capability"]
    assert not capability["evidence"] and capability["cells"][2]["P_clear"] < .9
    assert capability["band"] == capability["order"]
    assert load(engine.config, store(engine, receipt)) == receipt


def test_a_v6_order_that_does_not_follow_from_the_filters_is_refused(tmp_path):
    # Swap the two cells that do not tie, C and D, with every copy of the order kept consistent:
    # each cell keeps the probability of its position, and the executed cell moves with its key.
    receipt = authentic_v6(tmp_path, "receipt-py313.json", AUTHENTIC_V6_TIE)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = deepcopy(receipt["capability"])
    c, d = capability["order"][2], capability["order"][3]
    swap = {c: d, d: c}
    capability["order"][2:4] = [d, c]
    first, second = capability["cells"][2], capability["cells"][3]
    for name in ("key", "model", "family", "effort", "agent"):
        first[name], second[name] = second[name], first[name]
    for field in ("band", "core"):
        capability[field] = [swap.get(k, k) for k in capability[field]]
    capability["lower"], capability["upper"] = (swap.get(capability[e], capability[e]) for e in ("lower", "upper"))
    executed = next(cell for cell in capability["cells"] if cell["key"] == capability["executed"]["key"])
    capability["executed"] = {k: executed[k] for k in ("key", "classification", "position", "P_clear")}
    tampered = {**deepcopy(receipt), "capability": capability}
    with pytest.raises(HowHardError, match="the order does not follow from the filters and the observations"):
        load(engine.config, store(engine, tampered))


def rounding_pair(tmp_path, scenario, python):
    receipt = authentic_v6(tmp_path, fixture=AUTHENTIC_V6_ROUNDING / f"{scenario}-{python}")
    other = "py313" if python == "py311" else "py311"
    return receipt, json.loads((AUTHENTIC_V6_ROUNDING / f"{scenario}-{other}" / "receipt.json").read_bytes())


@pytest.mark.parametrize("python", ["py311", "py313"])
def test_a_v6_receipt_whose_order_both_roundings_reach_loads_with_its_own_prior(tmp_path, python):
    # The two versions start from different orders and learn the same one, A, B, C, D, from the
    # runs; the first hypothesis whose order matches may not be the one the receipt was made with.
    receipt, other = rounding_pair(tmp_path, "learned", python)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = receipt["capability"]
    assert capability["order"] == other["capability"]["order"] and len(capability["evidence"]) == 2
    assert abs(capability["cells"][0]["P_clear"] - other["capability"]["cells"][0]["P_clear"]) > .4
    assert load(engine.config, store(engine, receipt)) == receipt


@pytest.mark.parametrize("python", ["py311", "py313"])
def test_a_v6_band_cut_from_a_prior_rounded_either_way_loads(tmp_path, python):
    # The weighted prior at B differs in its last place between the versions, and B's floored
    # posterior is 0.8999999999999999 on Python 3.11 and 0.9000000000000001 on 3.13: the
    # probabilities agree within the tolerance, but the band ends at C on one and at B on the other.
    receipt, other = rounding_pair(tmp_path, "prior", python)
    engine = Engine(directory=tmp_path, retrieval=SimilarityDouble())
    capability = receipt["capability"]
    assert capability["order"] == other["capability"]["order"] and not capability["evidence"]
    assert capability["band"] != other["capability"]["band"]
    assert load(engine.config, store(engine, receipt)) == receipt
