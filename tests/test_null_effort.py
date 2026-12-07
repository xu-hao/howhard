"""Behavioral coverage for first-class null effort on fixed-effort models (#211)."""

from copy import deepcopy
import json
import sqlite3
import pytest

from howhard import Engine, load_config
from howhard.cli import main, render
from howhard import decisions, native, prediction, prototypes, receipt_facts, refine, success
from howhard.llm import ClaudeCLI
from howhard.report import report
from howhard.validation import HowHardError


class MixedEffortLLM:
    """Deterministic adapter supporting mixed null and string effort cells plus memory override."""

    def __init__(self, *, override_null_effort=False):
        self.override_null_effort = override_null_effort
        self.calls = []

    def complete(self, request):
        self.calls.append(request)
        if request["kind"] == "learn":
            return {"operations": [], "reason": "test"}
        if request["kind"] == "filter":
            if request.get("phase") == "baseline":
                p_clear = {}
                for idx, cell in enumerate(request["cells"]):
                    p_clear[cell["key"]] = 0.70 if cell["effort"] is None else 0.72 + 0.02 * idx
                return {"filter": {"P_clear": p_clear}, "reason": "mixed filter"}
            return {"memory_filters": [], "reason": "no memory filter"}
        if request.get("phase") == "baseline":
            rows = []
            for cell in request["cells"]:
                if cell["effort"] is None:
                    rows.append({
                        "family": cell["family"],
                        "effort": None,
                        "clean": 0.88,
                        "loud": 0.10,
                        "silent": 0.02,
                        "tokens": 6000,
                        "seconds": 25.0,
                    })
                else:
                    rows.append({
                        "family": cell["family"],
                        "effort": cell["effort"],
                        "clean": 0.84,
                        "loud": 0.13,
                        "silent": 0.03,
                        "tokens": 12000,
                        "seconds": 45.0,
                    })
            return {"forecasts": rows, "reason": "mixed baseline"}
        overrides = []
        if self.override_null_effort and request.get("memories"):
            mem = request["memories"][0]
            null_cells = [c for c in request["cells"] if c["effort"] is None]
            if null_cells:
                c = null_cells[0]
                overrides.append({
                    "id": mem["id"],
                    "version": mem["version"],
                    "forecasts": [{
                        "family": c["family"],
                        "effort": None,
                        "clean": 0.91,
                        "loud": 0.07,
                        "silent": 0.02,
                        "tokens": 5500,
                        "seconds": 22.0,
                    }],
                })
        return {"memory_forecasts": overrides, "reason": "memory override"}


def test_native_validate_and_registry_accept_null_effort_and_sort_with_strings(tmp_path):
    validated = native.validate([
        {"model": "agy/orchestrator", "effort": "high", "usd_per_mtok": 1.0, "agent": "agy"},
        {"model": "agy/orchestrator", "effort": None, "usd_per_mtok": 1.0, "agent": "agy"},
        {"model": "agy/fixed-only", "usd_per_mtok": 0.8, "agent": "agy"},
    ])
    assert [(c["model"], c["effort"]) for c in validated] == [
        ("agy/fixed-only", None),
        ("agy/orchestrator", None),
        ("agy/orchestrator", "high"),
    ]

    with pytest.raises(HowHardError, match="duplicate"):
        native.validate([
            {"model": "agy/fixed-only", "effort": None},
            {"model": "agy/fixed-only"},
        ])

    for bad in ("", "model_default", "bad effort", 123, True):
        with pytest.raises(HowHardError):
            native.validate([{"model": "agy/fixed-only", "effort": bad}])

    engine = Engine(directory=tmp_path)
    native.register(engine.config, validated)
    stored = json.loads((engine.config.state_root / "native-models.json").read_text())
    assert stored["models"]["agy/fixed-only"]["efforts"] == [None]
    assert stored["models"]["agy/orchestrator"]["efforts"] == [None, "high"]
    assert native.read(engine.config) == stored["models"]


def test_toml_config_supports_omitted_efforts_and_omitted_inventory_effort(tmp_path):
    cfg_path = tmp_path / "howhard.toml"
    cfg_path.write_text(
        '[models."agy/orchestrator"]\n'
        'family = "orchestrator"\n'
        '\n'
        '[inventories]\n'
        'router = [\n'
        '  { model = "agy/orchestrator", usd_per_mtok = 1.0, agent = "agy" },\n'
        '  { model = "claude-sonnet-5-5", effort = "high", usd_per_mtok = 1.2, agent = "claude" },\n'
        ']\n'
    )
    cfg = load_config(cfg_path)
    assert cfg.data["models"]["agy/orchestrator"]["efforts"] == [None]
    assert [(c["model"], c["effort"]) for c in cfg.data["inventories"]["router"]] == [
        ("agy/orchestrator", None),
        ("claude-sonnet-5-5", "high"),
    ]

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text('[models."agy/orchestrator"]\nfamily = "orchestrator"\nefforts = []\n')
    with pytest.raises(HowHardError, match="efforts"):
        load_config(bad_path)


def test_end_to_end_null_effort_decision_prototype_reuse_receipt_facts_and_report(tmp_path):
    candidates = [
        {"model": "agy/gemini-pro-orchestrator-neon", "effort": None, "usd_per_mtok": 0.5, "agent": "agy"},
        {"model": "agy/gemini-pro-orchestrator-neon", "effort": "high", "usd_per_mtok": 1.2, "agent": "agy"},
        {"model": "agy/gemini-4-neon-high", "effort": "high", "usd_per_mtok": 1.5, "agent": "agy"},
    ]
    llm = MixedEffortLLM(override_null_effort=True)
    engine = Engine(directory=tmp_path, llm=llm)
    engine.memory.add("Orchestrator note", "Fixed-effort orchestrator clears review tasks cleanly.")

    # First decision: cold start creates receipt, prototype_cells (with SQLite "" <-> None), and memory exposure.
    first = engine.pick(
        "review",
        native_candidates=candidates,
        task_text="Review null-effort candidate handling across modules.",
        host="agy",
        seed=7,
    )
    assert first["chosen"]["model"] == "agy/gemini-pro-orchestrator-neon"
    assert first["chosen"]["effort"] is None

    # Stored decision reloads and validates cleanly.
    loaded = decisions.load(engine.config, first["decision_id"], for_scoring=True)
    assert loaded["chosen"]["effort"] is None
    assert any(cell["effort"] is None for cell in loaded["selection"]["cells"])
    assert any(
        [first["chosen"]["family"], None] in pairs
        for pairs in loaded["semantic"]["exposures"].values()
    )

    # Human-readable CLI render shows em-dash for null effort, including in why explanations.
    with_why = deepcopy(first)
    with_why["why"] = [{"family": first["chosen"]["family"], "effort": None, "message": "higher expected cost"}]
    rendered = render(with_why)
    assert "effort=—" in rendered
    assert f"{first['chosen']['family']}/—" in rendered
    assert f"Why {first['chosen']['family']}/— lost: higher expected cost" in rendered

    # In-memory receipt dict omitting "effort" on a fixed-effort candidate still validates and resolves agent/forecasts.
    omitted_receipt = deepcopy(loaded)
    for cand in omitted_receipt["native_candidates"]:
        if cand.get("effort") is None:
            cand.pop("effort", None)
    validated_omitted = decisions.load(engine.config, omitted_receipt, for_scoring=True)
    assert validated_omitted["chosen"]["effort"] is None
    assert decisions.agent(omitted_receipt) == "agy"
    sf = prediction.stored_forecast(omitted_receipt)
    assert sf["agents"][(first["chosen"]["model"], None)] == "agy"

    # Observe via decision receipt inherits effort=None and syncs prototype_cells.
    obs = engine.observe_decision(
        first["decision_id"],
        "clean",
        id="exec-null-1",
        tokens=5200,
        seconds=20.0,
        cost_usd=0.01,
    )
    assert obs["effort"] is None

    # Stored prototype forecasts round-trip effort=None from SQLite.
    stored_fc = prototypes.stored_forecasts(engine.config, task_type="review")
    assert any(
        item["model"] == "agy/gemini-pro-orchestrator-neon" and item["effort"] is None
        for item in stored_fc
    )

    # Second decision reuses stored forecasts, reads evidence_candidates + corrected prediction + receipt_facts.
    second_engine = Engine(directory=tmp_path, llm=MixedEffortLLM(override_null_effort=True))
    second = second_engine.pick(
        "review",
        native_candidates=candidates,
        task_text="Review null-effort candidate handling across modules.",
        host="agy",
        seed=9,
    )
    assert second["chosen"]["effort"] is None
    loaded_second = decisions.load(second_engine.config, second["decision_id"], for_scoring=True)
    assert any(
        entry["effort"] is None
        for entry in loaded_second["semantic"]["stored_forecasts"]
    )

    # Receipt facts round-trip through SQLite and reload cleanly in a fresh engine.
    fact = receipt_facts.facts(second_engine, first["decision_id"])
    assert fact is not None and fact["scored"] is True
    assert fact["check"]["chosen"]["effort"] is None
    assert (first["chosen"]["family"], None) in fact["cells"]
    assert (first["chosen"]["model"], None) in fact["forecast"]["agents"]
    assert (first["chosen"]["family"], None) in fact["forecast"]["guesses"]

    second_engine.observe_decision(second["decision_id"], "clean", id="exec-null-2", tokens=5000, seconds=19.0)
    fresh = Engine(directory=tmp_path, llm=MixedEffortLLM())
    assert receipt_facts.facts(fresh, first["decision_id"])["check"]["chosen"]["effort"] is None
    rep = report(fresh)
    assert rep["runs"] == 2
    assert rep["forecast_metrics"]["llm"]["runs"] == 2
    assert refine._possible(fresh) >= 2


def test_cli_observe_three_arg_null_effort_and_decision_receipt(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # 3-argument raw native observe records effort=null.
    rc = main([
        "observe",
        "review",
        "agy/gemini-pro-orchestrator-neon",
        "clean",
        "--native",
        "--id",
        "raw-null-1",
        "--seconds",
        "12.5",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["observed"]["model"] == "agy/gemini-pro-orchestrator-neon"
    assert payload["observed"]["effort"] is None
    assert payload["observed"]["outcome"] == "clean"

    # Reload from disk and verify stored row and native-models.json.
    reloaded = Engine(directory=tmp_path)
    assert len(reloaded.rows) == 1
    assert reloaded.rows[0]["effort"] is None

    # 3-argument --amends and flush round-trip preserve effort=None.
    rc_amend = main([
        "observe",
        "review",
        "agy/gemini-pro-orchestrator-neon",
        "loud",
        "--amends",
        "raw-null-1",
        "--id",
        "raw-null-1-amend",
        "--note",
        "Correction preserves null effort",
        "--json",
    ])
    assert rc_amend == 0
    amended = json.loads(capsys.readouterr().out)["observed"]
    assert amended["effort"] is None
    assert amended["amends"] == "raw-null-1"
    assert main(["flush", "--json"]) == 0
    flushed = json.loads(capsys.readouterr().out)
    assert flushed["moved"] >= 2
    assert "raw-null-1" in flushed["ids"] and "raw-null-1-amend" in flushed["ids"]
    after_flush = Engine(directory=tmp_path)
    assert any(r["id"] == "raw-null-1" and r["effort"] is None and r["outcome"] == "loud" for r in after_flush.rows)

    # 3-argument form with a non-outcome 3rd arg is rejected.
    rc_bad = main(["observe", "review", "agy/gemini-pro-orchestrator-neon", "high", "--native"])
    assert rc_bad == 2
    assert "observe: expected" in capsys.readouterr().err

    # 2-argument decision receipt observe works when receipt has effort=null.
    cands_file = tmp_path / "cands.json"
    cands_file.write_text(json.dumps([
        {"model": "agy/gemini-pro-orchestrator-neon", "effort": None, "usd_per_mtok": 0.5, "agent": "agy"},
    ]))
    assert main(["pick", "review", "--candidates", str(cands_file), "--seed", "3", "--json"]) == 0
    picked = json.loads(capsys.readouterr().out)
    assert picked["chosen"]["effort"] is None
    assert main(["observe", picked["decision_id"], "clean", "--id", "dec-null-1", "--json"]) == 0
    obs = json.loads(capsys.readouterr().out)["observed"]
    assert obs["effort"] is None


def test_claude_cli_forecast_schema_allows_null_effort(monkeypatch):
    from howhard import llm as llm_mod

    captured = {}

    def fake_run_json(argv, payload, *, timeout=None):
        schema_idx = argv.index("--json-schema") + 1
        captured["schema"] = json.loads(argv[schema_idx])
        return (
            {
                "structured_output": {
                    "forecasts": [{
                        "family": "f",
                        "effort": None,
                        "clean": 0.8,
                        "loud": 0.15,
                        "silent": 0.05,
                        "tokens": 1000,
                        "seconds": 10.0,
                    }],
                    "reason": "ok",
                }
            },
            0.1,
        )

    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.setattr(llm_mod, "run_json", fake_run_json)
    cli = ClaudeCLI(executable="/bin/true")
    res = cli.complete({"kind": "forecast", "phase": "baseline"})
    assert res["forecasts"][0]["effort"] is None
    effort_schema = captured["schema"]["properties"]["forecasts"]["items"]["properties"]["effort"]
    assert effort_schema == {"type": ["string", "null"]}


def test_prototype_batch_backfill_handles_more_than_32_null_effort_rows(tmp_path):
    """Batch backfill (> BACKFILL_BATCH_THRESHOLD rows) encodes effort=None via _db_effort without IntegrityError."""
    n_rows = prototypes.BACKFILL_BATCH_THRESHOLD + 1
    seed_engine = Engine(directory=tmp_path)
    for i in range(n_rows):
        seed_engine.observe(
            "review",
            "agy/gemini-pro-orchestrator-neon",
            None,
            "clean",
            native=True,
            id=f"bf-null-{i}",
            tokens=4500,
            seconds=18.0,
            cost_usd=0.01,
            task_text=f"Review batch backfill null effort item {i}",
        )
    seed_engine.flush()

    # Clear payloads.sqlite3 so a fresh Engine enters the batch-backfill branch (> 32 rows, 0 prototypes).
    db_path = seed_engine.config.state_root / "payloads.sqlite3"
    if db_path.exists():
        db_path.unlink()

    engine = Engine(directory=tmp_path)
    assert len(engine.rows) == n_rows
    prototypes.sync_observations(engine)

    with sqlite3.connect(db_path) as db:
        proto_count = db.execute("SELECT COUNT(*) FROM prototypes").fetchone()[0]
        cell_rows = db.execute("SELECT model, effort FROM prototype_cells").fetchall()
    assert proto_count >= 1
    assert ("agy/gemini-pro-orchestrator-neon", "") in cell_rows

    # Decoding back from SQLite restores effort=None.
    with sqlite3.connect(db_path) as db:
        pids = [r[0] for r in db.execute("SELECT prototype_id FROM prototypes").fetchall()]
        loaded_cells = prototypes._load_cells(db, pids)
    assert any(
        ("agy/gemini-pro-orchestrator-neon", None) in cells_map
        for cells_map in loaded_cells.values()
    )


def test_selection_tie_break_orders_null_and_string_effort_without_type_error():
    """Mixing None and string efforts in eligible_cells / drawn_cell tie-breaking sorts deterministically."""
    null_cell = {"model": "agy/orchestrator", "family": "orch", "effort": None, "J": 10.0, "sampled_J": 10.0}
    str_cell = {"model": "agy/orchestrator", "family": "orch", "effort": "high", "J": 10.0, "sampled_J": 10.0}
    spreads = {("orch", None): 1.0, ("orch", "high"): 1.0}
    best, eligible = success.eligible_cells([str_cell, null_cell], spreads, {}, {"uncertainty_multiplier": 1.0})
    assert best["effort"] is None
    assert len(eligible) == 2
    drawn = success.drawn_cell([str_cell, null_cell])
    assert drawn["effort"] is None
