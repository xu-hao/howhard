"""A v6 capability block's order and probabilities are recomputed on load from its prior and runs.

The receipt is the one a 6.0.1 build stored (``fixtures/decision-v11-capability-v6``); an edit
that keeps every stored number monotone and the band unchanged must still be refused.
"""
from copy import deepcopy

import pytest

from test_capability_filter import SimilarityDouble
from howhard import Engine
from howhard.context import canonical, digest
from howhard.decisions import load
from howhard.payload_store import put
from howhard.report import report
from howhard.storage import locked
from howhard.validation import HowHardError
from legacy_receipts import authentic_v6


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
    assert len(capability["evidence"]) == 6 and capability["band"] == capability["order"][:2]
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
    # 0.592 -> 0.62: still below the next cell, above the minimum, and the band keeps its two cells.
    set_clear(capability, 0, .62)


def lower_weakest_timely(capability):
    set_clear(capability, 0, .58, timely=True)


def lower_strongest(capability):
    # 0.981 -> 0.975: still above the band's upper cell, so the band is unchanged.
    set_clear(capability, 2, .975)
    set_clear(capability, 2, .975, timely=True)


@pytest.mark.parametrize("edit", [raise_weakest, lower_weakest_timely, lower_strongest])
def test_a_v6_probability_that_does_not_follow_from_its_prior_and_runs_is_refused(authentic, edit):
    engine, receipt = authentic
    tampered = deepcopy(receipt)
    edit(tampered["capability"])
    decision_id = store(engine, tampered)
    with pytest.raises(HowHardError, match="probabilities do not follow from the prior and the observations"):
        load(engine.config, decision_id)
