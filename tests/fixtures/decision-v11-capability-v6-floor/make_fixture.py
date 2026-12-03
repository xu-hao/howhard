"""Write the v6 mass-floor fixture beside this file with a 6.0.1 build.

With no observation, a 6.0.1 build still applied the posterior's mass floor, which leaves the
filter's upper cut cell a little below ``reliability_probability`` (0.8999999999999998 rather
than 0.9). Once the asking host has a failed run on record, the band is cut from those
probabilities rather than copied from the filter, and the timely interval then reaches past
that cell; without the floor it would stop there. Here two earlier routed decisions, on other
tasks, failed: one loudly and one silently, which sets the clearing margin to about 0.026, above
the 0.025 between the two strongest cells, so the timely interval decides where the band ends.
Then the language model orders four cells A, B, C, D with its cuts at A and C. No run of this
task is recorded, so the block has no observations.

Nothing here is read by the tests; it records how the fixture was made. Run it against a
checkout of the v6.0.1 tag::

    PYTHONPATH=<v6.0.1 checkout>/src python make_fixture.py

Every input is synthetic: four fixture models, two made-up failed runs, forecasts and prices, a
fixed project identity and a project directory that holds nothing but the store.
"""

import json
from pathlib import Path
import sys
import tempfile

import howhard
from howhard import Engine
from howhard.context import canonical
from howhard.decisions import load

assert howhard.__version__ == "6.0.1", "make the v6 mass-floor fixture with a 6.0.1 build"

HERE = Path(__file__).resolve().parent
IDENTITY = "0123456789abcdef0123456789abcdef"
TASK = "Repair rollback"
MODELS = ["fixture/model-a", "fixture/model-b", "fixture/model-c", "fixture/model-d"]
CANDIDATES = [{"model": m, "effort": "high", "usd_per_mtok": float(i + 1)} for i, m in enumerate(MODELS)]
FORECAST = {"clean": .9, "loud": .07, "silent": .03, "tokens": 20000, "seconds": 600}


class Nothing:
    """No record matches; no model is loaded."""

    class reranker:
        @staticmethod
        def score(query, documents):
            return [8.] * len(documents)

    def search(self, records, query, limit=8, **kwargs):
        return {"records": [], "trace": {"seconds": 0, "selected": []}}


def decide(engine, task, order_cut):
    pending = engine.prepare("task", task, native_candidates=CANDIDATES)
    cells = pending["baseline_request"]["cells"]
    order = [next(c["key"] for c in cells if c["model"] == m) for m in MODELS]
    band = engine.decide(pending["request_id"], {"filter": {"order": order, "lower": order[0], "upper": order[order_cut]},
                                                 "memory_filters": [], "reason": "Synthetic fit band"})
    rows = [{"family": cell["family"], "effort": cell["effort"], **FORECAST} for cell in band["baseline_request"]["cells"]]
    result = engine.decide(band["request_id"], {"forecasts": rows, "memory_forecasts": [],
                                                "reason": "Synthetic forecasts"}, seed=7)
    return order, result


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "project"
        (root / ".howhard").mkdir(parents=True)
        (root / ".howhard" / "project.json").write_text(json.dumps({"format": "howhard-project-v1", "id": IDENTITY}) + "\n")
        engine = Engine(directory=root, retrieval=Nothing())
        for i, (task, outcome) in enumerate([("Rename a configuration field", "loud"), ("Bump a dependency", "silent")]):
            _, earlier = decide(engine, task, 3)
            engine.observe_decision(earlier["decision_id"], outcome, id=f"earlier-run-{i}", ticket=f"earlier-ticket-{i}",
                                    active_seconds=600., cause="capability")
        engine.flush()
        order, result = decide(engine, TASK, 2)
        receipt = load(engine.config, result["decision_id"])
        capability = receipt["capability"]
        assert (receipt["format"], capability["format"]) == ("howhard-decision-v11", "howhard-capability-v6")
        assert not capability["evidence"]
        share = capability["caught_share"]
        assert share["d_host"] < share["d_0"] and .025 < share["g"] < .05, share
        upper = capability["cells"][2]
        assert upper["P_clear"] < capability["policy"]["reliability_probability"], upper["P_clear"]
        assert capability["band"][-1] == order[3], "the floored upper cut must not end the band"
        (HERE / "receipt.json").write_bytes(canonical(receipt) + b"\n")
        for record in ("outcomes.jsonl", "native-models.json"):
            (HERE / record).write_bytes((engine.config.state_root / record).read_bytes())
        print([c["P_clear"] for c in capability["cells"]], [order.index(k) for k in capability["band"]], file=sys.stderr)


if __name__ == "__main__":
    main()
