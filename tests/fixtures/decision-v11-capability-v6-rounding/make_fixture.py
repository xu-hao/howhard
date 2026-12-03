"""Write the v6 rounding fixtures beside this file with a 6.0.1 build, once per Python version.

Python 3.12 changed how ``sum`` rounds floats, and a 6.0.1 build summed both the experts' ranks
and their priors with it. Each scenario gives the same inputs to both versions:

- ``learned``: the language model orders four cells B, A, C, D with its cuts at A and C, and
  two memories order them C, A, D, B (expert weights 2/3, 1/6, 1/6). A's rank ties B's on 3.13
  only, so the two versions start from different orders. A silent failure at A and a clean run
  at B then teach both the same order, A, B, C, D, but from different priors.
- ``prior``: the language model and two memories all order three cells A, B, C with cuts at A
  and B. The weighted prior at B differs in its last place between the versions, and with no
  observation the floored posterior at B is 0.8999999999999999 on 3.11 and 0.9000000000000001
  on 3.13, so the band ends at C on one and at B on the other.

Nothing here is read by the tests; it records how the fixtures were made. Run it with a 6.0.1
build on Python 3.11 and on a later Python; each run writes ``<scenario>-py3XX/receipt.json``
beside the ``outcomes.jsonl`` and ``native-models.json`` it was made with::

    PYTHONPATH=<v6.0.1 checkout>/src python3.11 make_fixture.py
    PYTHONPATH=<v6.0.1 checkout>/src python3.13 make_fixture.py

Every input is synthetic: fixture models, made-up memories, runs, forecasts and prices, a fixed
project identity and a project directory that holds nothing but the store.
"""

import json
from pathlib import Path
import sys
import tempfile

import howhard
from howhard import Engine
from howhard.context import canonical
from howhard.decisions import load

assert howhard.__version__ == "6.0.1", "make the v6 rounding fixtures with a 6.0.1 build"

HERE = Path(__file__).resolve().parent
IDENTITY = "0123456789abcdef0123456789abcdef"
TASK = "Repair rollback"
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


def ordinal(by_model, cells, lower, upper):
    order = [next(c["key"] for c in cells if c["model"] == m) for m in by_model]
    return {"order": order, "lower": order[by_model.index(lower)], "upper": order[by_model.index(upper)]}


def scenario(name, models, runs, llm, memory):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "project"
        (root / ".howhard").mkdir(parents=True)
        (root / ".howhard" / "project.json").write_text(json.dumps({"format": "howhard-project-v1", "id": IDENTITY}) + "\n")
        engine = Engine(directory=root, retrieval=Everything())
        for i, (model, outcome) in enumerate(runs):
            extra = {} if outcome == "clean" else {"cause": "capability"}
            engine.observe("task", model, "high", outcome, native=True, task_text=TASK, id=f"run-{i}",
                           ticket=f"ticket-{i}", active_seconds=300., tokens=18000, **extra)
        engine.flush()
        memories = [engine.memory.add(f"Rollback {i}", "Stronger models finish rollback repairs") for i in (1, 2)]
        candidates = [{"model": m, "effort": "high", "usd_per_mtok": float(i + 1)} for i, m in enumerate(models)]
        pending = engine.prepare("task", TASK, native_candidates=candidates)
        cells = pending["baseline_request"]["cells"]
        response = {"filter": ordinal(llm[0], cells, *llm[1:]),
                    "reason": "Synthetic fit band",
                    "memory_filters": [{"id": m["id"], "version": m["version"], "filter": ordinal(memory[0], cells, *memory[1:])}
                                       for m in memories]}
        band = engine.decide(pending["request_id"], response)
        rows = [{"family": cell["family"], "effort": cell["effort"], **FORECAST} for cell in band["baseline_request"]["cells"]]
        result = engine.decide(band["request_id"], {"forecasts": rows, "memory_forecasts": [],
                                                    "reason": "Synthetic forecasts"}, seed=7)
        receipt = load(engine.config, result["decision_id"])
        capability = receipt["capability"]
        assert (receipt["format"], capability["format"]) == ("howhard-decision-v11", "howhard-capability-v6")
        assert len(capability["memory_filters"]) == 2 and len(capability["evidence"]) == len(runs)
        version = f"py3{sys.version_info.minor}"
        out = HERE / f"{name}-{version}"
        out.mkdir(exist_ok=True)
        (out / "receipt.json").write_bytes(canonical(receipt) + b"\n")
        if runs:
            (out / "outcomes.jsonl").write_bytes((engine.config.state_root / "outcomes.jsonl").read_bytes())
        (out / "native-models.json").write_bytes((engine.config.state_root / "native-models.json").read_bytes())
        model = {cell["key"]: cell["model"][-1] for cell in capability["cells"]}
        print(name, version, "weights", sorted(e["weight"] for e in capability["beliefs"]["experts"]),
              "order", [model[k] for k in capability["order"]], "band", [model[k] for k in capability["band"]],
              "P_clear", [c["P_clear"] for c in capability["cells"]], file=sys.stderr)


def main():
    a, b, c, d = (f"fixture/model-{x}" for x in "abcd")
    scenario("learned", [a, b, c, d], [(a, "silent"), (b, "clean")], ([b, a, c, d], a, c), ([c, a, d, b], c, b))
    scenario("prior", [a, b, c], [], ([a, b, c], a, b), ([a, b, c], a, b))


if __name__ == "__main__":
    main()
