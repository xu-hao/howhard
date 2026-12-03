"""Write the v6 rank-tie fixtures beside this file with a 6.0.1 build, once per Python version.

v6 ordered cells by their positions averaged over the experts' orders, summed with ``sum``.
Python 3.12 changed how ``sum`` rounds floats, so ranks that are tied in exact arithmetic can
come out tied on one version and a unit in the last place apart on another, and a 6.0.1 build
stored a different order for the same inputs. Here the language model orders the four cells
B, A, C, D and two memories order them C, A, D, B, with expert weights 2/3, 1/6 and 1/6: A's
rank sums to 0.9999999999999999 on Python 3.11 and to 1.0 on 3.12 and later, where it ties B.

Nothing here is read by the tests; it records how the fixtures were made. Run it with a 6.0.1
build on Python 3.11 and on a later Python; each run writes ``receipt-py3XX.json``::

    PYTHONPATH=<v6.0.1 checkout>/src python3.11 make_fixture.py
    PYTHONPATH=<v6.0.1 checkout>/src python3.13 make_fixture.py

Every input is synthetic: four fixture models, two made-up memories, forecasts and prices, a
fixed project identity and a project directory that holds nothing but the store. No run is
recorded, so the block has no observations.
"""

import json
from pathlib import Path
import sys
import tempfile

import howhard
from howhard import Engine
from howhard.context import canonical
from howhard.decisions import load

assert howhard.__version__ == "6.0.1", "make the v6 tie fixtures with a 6.0.1 build"

HERE = Path(__file__).resolve().parent
IDENTITY = "0123456789abcdef0123456789abcdef"
TASK = "Repair rollback"
MODELS = ["fixture/model-a", "fixture/model-b", "fixture/model-c", "fixture/model-d"]
CANDIDATES = [{"model": m, "effort": "high", "usd_per_mtok": float(i + 1)} for i, m in enumerate(MODELS)]
FORECAST = {"clean": .9, "loud": .07, "silent": .03, "tokens": 20000, "seconds": 600}


class Everything:
    """Every record is a close match; no model is loaded."""

    class reranker:
        @staticmethod
        def score(query, documents):
            return [8.] * len(documents)

    def search(self, records, query, limit=8, **kwargs):
        chosen = records[:limit]
        return {"records": [dict(r) for r in chosen],
                "trace": {"seconds": 0, "selected": [{"key": r["key"], "score": 8.} for r in chosen]}}


def ordinal(by_model, cells):
    order = [next(c["key"] for c in cells if c["model"] == m) for m in by_model]
    return {"order": order, "lower": order[0], "upper": order[-1]}


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "project"
        (root / ".howhard").mkdir(parents=True)
        (root / ".howhard" / "project.json").write_text(json.dumps({"format": "howhard-project-v1", "id": IDENTITY}) + "\n")
        engine = Engine(directory=root, retrieval=Everything())
        memories = [engine.memory.add(f"Rollback {i}", "Stronger models finish rollback repairs") for i in (1, 2)]
        pending = engine.prepare("task", TASK, native_candidates=CANDIDATES)
        cells = pending["baseline_request"]["cells"]
        a, b, c, d = MODELS
        response = {"filter": ordinal([b, a, c, d], cells), "reason": "Synthetic fit band",
                    "memory_filters": [{"id": m["id"], "version": m["version"], "filter": ordinal([c, a, d, b], cells)}
                                       for m in memories]}
        band = engine.decide(pending["request_id"], response)
        rows = [{"family": cell["family"], "effort": cell["effort"], **FORECAST} for cell in band["baseline_request"]["cells"]]
        result = engine.decide(band["request_id"], {"forecasts": rows, "memory_forecasts": [],
                                                    "reason": "Synthetic forecasts"}, seed=7)
        receipt = load(engine.config, result["decision_id"])
        capability = receipt["capability"]
        assert (receipt["format"], capability["format"]) == ("howhard-decision-v11", "howhard-capability-v6")
        assert not capability["evidence"] and len(capability["memory_filters"]) == 2
        weights = sorted(e["weight"] for e in capability["beliefs"]["experts"])
        assert weights == [1/6, 1/6, 2/3], weights
        model = {cell["key"]: cell["model"] for cell in capability["cells"]}
        version = f"py3{sys.version_info.minor}"
        (HERE / f"receipt-{version}.json").write_bytes(canonical(receipt) + b"\n")
        (HERE / "native-models.json").write_bytes((engine.config.state_root / "native-models.json").read_bytes())
        print(version, [model[k] for k in capability["order"]], file=sys.stderr)


if __name__ == "__main__":
    main()
