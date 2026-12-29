"""Offline public accounting boundaries; synthetic events are not provider claims."""
from conftest import forecast_request
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from howhard.accounting import CATEGORIES, MAX_SOURCE, MAX_SPAN, collect, price, validate
from howhard.validation import HowHardError


def counts(**values):
    return {k: values.get(k, 0) for k in CATEGORIES}


def card(**changes):
    return {"format": "howhard-rate-card-v1", "source": "fixture://contract", "version": "fixture-v1",
            "effective_at": "2026-11-07T00:00:00+00:00", "provider": "fixture-provider",
            "model": "fixture-model", "service_tier": None, "basis": "estimate",
            "rates": counts(input=2, output=8, cache_read=.2, cache_write=3, cache_write_5m=2.5, cache_write_1h=4), **changes}


def artifact(tmp_path, events, *, adapter="codex-exec-v1", **changes):
    path = tmp_path / "owned-events.jsonl"
    path.write_bytes(b"".join(json.dumps(e).encode() + b"\n" for e in events))
    return {"format": "howhard-usage-manifest-v1", "execution_id": "execution", "host_version": "0.166.0" if adapter.startswith("codex") else "2.1.318",
            "adapter": adapter, "source": str(path), "session_id": "session", "scope": "self", "start": 0,
            "end": path.stat().st_size, "completed": True, "provider": "fixture-provider",
            "model": "fixture-model", "service_tier": None, **changes}


def codex_usage(**changes):
    return {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20,
            "reasoning_output_tokens": 8, **changes}


def codex_events(**changes):
    return [{"type": "thread.started", "thread_id": "session"},
            {"type": "turn.completed", "usage": codex_usage(**changes)}]


def sdk_model(**changes):
    return {"inputTokens": 100, "outputTokens": 20, "cacheReadInputTokens": 40,
            "cacheCreationInputTokens": 30, "costUSD": .12, **changes}


def sdk_event(**changes):
    return {"type": "result", "uuid": "result-1", "session_id": "session", "subtype": "success",
            "is_error": False, "total_cost_usd": .12, "modelUsage": {"fixture-model": sdk_model()}, **changes}


def sdk_manifest(tmp_path, event=None, **changes):
    return artifact(tmp_path, [event or sdk_event()], adapter="claude-sdk-v1", scope="inclusive",
                    included_sessions=[], baseline={"session_id": "session", "modelUsage": {}}, **changes)


def claude_message(ident="message-1", **changes):
    usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 40,
             "cache_creation_input_tokens": 30, "cache_creation": {
                 "ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 15}}
    return {"type": "assistant", "sessionId": "session", "message": {
        "id": ident, "model": "fixture-model", "stop_reason": "end_turn", "usage": usage, **changes}}


def test_codex_cached_input_and_reasoning_are_counted_once_without_prices(tmp_path):
    result = collect(artifact(tmp_path, codex_events()))
    assert result["status"] == "complete"
    assert result["segments"][0]["tokens"] == counts(input=60, output=20, cache_read=40)
    assert result["segments"][0]["estimated_cost"] is None
    assert result["segments"][0]["billed_cost"] is None
    assert "source" not in result["provenance"]
    assert len(result["provenance"]["artifact_sha256"]) == 64


@pytest.mark.parametrize("changes", [{"cached_input_tokens": 101}, {"reasoning_output_tokens": 21},
                                      {"input_tokens": -1}, {"output_tokens": True}])
def test_impossible_codex_subsets_and_counts_are_refused(tmp_path, changes):
    with pytest.raises(HowHardError):
        collect(artifact(tmp_path, codex_events(**changes)))


def test_missing_category_stays_unknown_and_incomplete_boundary_stays_partial(tmp_path):
    manifest = artifact(tmp_path, codex_events(cached_input_tokens=None), completed=False)
    result = collect(manifest)
    assert result["status"] == "partial"
    assert result["segments"][0]["tokens"]["input"] is None
    assert result["segments"][0]["tokens"]["cache_read"] is None
    manifest = artifact(tmp_path, codex_events() + [{"type": "turn.started"}])
    assert collect(manifest)["status"] == "partial"


def test_claude_ttl_buckets_partition_creation_and_streamed_message_replaces(tmp_path):
    first = claude_message(stop_reason=None)
    final = claude_message()
    final["message"]["usage"]["output_tokens"] = 25
    result = collect(artifact(tmp_path, [first, final], adapter="claude-session-v1"))
    assert result["status"] == "complete" and len(result["segments"]) == 1
    assert result["segments"][0]["tokens"] == counts(input=100, output=25, cache_read=40,
                                                      cache_write=5, cache_write_5m=10, cache_write_1h=15)


def test_claude_invalid_ttl_partition_is_refused(tmp_path):
    event = claude_message()
    event["message"]["usage"]["cache_creation_input_tokens"] = 20
    with pytest.raises(HowHardError, match="TTL"):
        collect(artifact(tmp_path, [event], adapter="claude-session-v1"))


def test_claude_sdk_model_breakdown_is_estimated_never_billed(tmp_path):
    event = sdk_event(total_cost_usd=.14, modelUsage={"fixture-model": sdk_model(), "other-model": sdk_model(inputTokens=10, costUSD=.02)})
    result = collect(sdk_manifest(tmp_path, event))
    assert result["status"] == "complete"
    assert [s["model"] for s in result["segments"]] == ["fixture-model", "other-model"]
    assert sum(s["estimated_cost"]["usd"] for s in result["segments"]) == pytest.approx(.14)
    assert all(s["billed_cost"] is None for s in result["segments"])
    assert result["segments"][0]["tokens"] == counts(input=100, output=20, cache_read=40, cache_write=30)


def test_sdk_resumed_usage_subtracts_explicit_session_baseline(tmp_path):
    manifest = sdk_manifest(tmp_path)
    manifest["baseline"]["modelUsage"] = {"fixture-model": sdk_model(inputTokens=80, outputTokens=15,
                                                   cacheReadInputTokens=30, cacheCreationInputTokens=25, costUSD=.10)}
    result = collect(manifest)
    assert result["segments"][0]["tokens"] == counts(input=20, output=5, cache_read=10, cache_write=5)
    assert result["segments"][0]["estimated_cost"]["usd"] == pytest.approx(.02)
    assert len(result["provenance"]["baseline_sha256"]) == 64


def test_sdk_unknown_baseline_never_relabels_inherited_totals(tmp_path):
    manifest = sdk_manifest(tmp_path)
    manifest.pop("baseline")
    assert collect(manifest)["status"] == "unavailable"


@pytest.mark.parametrize("field", ["session_id", "inputTokens"])
def test_sdk_mismatched_or_decreasing_baseline_is_refused(tmp_path, field):
    manifest = sdk_manifest(tmp_path)
    if field == "session_id":
        manifest["baseline"][field] = "other-session"
    else:
        manifest["baseline"]["modelUsage"] = {"fixture-model": sdk_model(inputTokens=101)}
    with pytest.raises(HowHardError):
        collect(manifest)


def test_sdk_requires_explicit_inclusive_child_scope(tmp_path):
    manifest = sdk_manifest(tmp_path)
    manifest.pop("included_sessions")
    with pytest.raises(HowHardError, match="included_sessions|child"):
        collect(manifest)
    manifest = sdk_manifest(tmp_path)
    manifest["scope"] = "self"
    with pytest.raises(HowHardError, match="inclusive"):
        collect(manifest)


def test_claude_session_uses_real_model_and_refuses_sidechain_identity(tmp_path):
    first, second = claude_message(), claude_message("message-2", model="other-model")
    result = collect(artifact(tmp_path, [first, second], adapter="claude-session-v1"))
    assert [s["model"] for s in result["segments"]] == ["fixture-model", "other-model"]
    second["isSidechain"] = True
    with pytest.raises(HowHardError, match="scope|session"):
        collect(artifact(tmp_path, [first, second], adapter="claude-session-v1"))


def token_event(n, *, timestamp="2026-11-07T01:00:00Z"):
    return {"timestamp": timestamp, "type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": codex_usage(input_tokens=n), "last_token_usage": codex_usage()}}}


def test_codex_session_repeated_cumulative_event_deduplicates_last_usage(tmp_path):
    event = token_event(100)
    events = [{"type": "session_meta", "payload": {"id": "session"}}, event, deepcopy(event),
              {"type": "event_msg", "payload": {"type": "task_complete"}}]
    result = collect(artifact(tmp_path, events, adapter="codex-session-v1"))
    assert result["status"] == "complete" and len(result["segments"]) == 1
    assert result["segments"][0]["tokens"] == counts(input=60, output=20, cache_read=40)


def test_codex_session_cumulative_reset_is_refused(tmp_path):
    with pytest.raises(HowHardError, match="reset"):
        collect(artifact(tmp_path, [token_event(200), token_event(100)], adapter="codex-session-v1"))


@pytest.mark.parametrize("adapter,event", [("codex-exec-v1", {"type": "thread.started", "thread_id": "other"}),
    ("codex-session-v1", {"type": "session_meta", "payload": {"id": "other"}}),
    ("claude-session-v1", {"type": "assistant", "sessionId": "other"})])
def test_bound_source_session_identity_is_checked(tmp_path, adapter, event):
    with pytest.raises(HowHardError, match="session"):
        collect(artifact(tmp_path, [event], adapter=adapter))


@pytest.mark.parametrize("change", [{"start": 1}, {"end": 1}, {"end": MAX_SPAN + 1}, {"completed": "true"}])
def test_span_and_completion_are_explicit_and_bounded(tmp_path, change):
    with pytest.raises(HowHardError):
        collect(artifact(tmp_path, codex_events(), **change))


def test_source_size_limit_missing_file_and_malformed_records(tmp_path):
    manifest = artifact(tmp_path, codex_events())
    source = tmp_path / "owned-events.jsonl"
    with source.open("ab") as stream:
        stream.truncate(MAX_SOURCE + 1)
    with pytest.raises(HowHardError, match="oversized"):
        collect(manifest)
    source.unlink()
    with pytest.raises(HowHardError, match="read failed"):
        collect(manifest)
    source.write_bytes(b"{invalid}\n")
    manifest["end"] = source.stat().st_size
    with pytest.raises(HowHardError, match="JSON"):
        collect(manifest)


def test_category_prices_use_each_nonoverlapping_rate_and_unknown_coverage(tmp_path):
    tokens = counts(input=100, output=20, cache_read=40, cache_write=5, cache_write_5m=10, cache_write_1h=15)
    rates = card()
    assert price(tokens, rates) == pytest.approx((200 + 160 + 8 + 15 + 25 + 60) / 1e6)
    rates["rates"]["cache_write"] = None
    assert price(tokens, rates) is None
    assert price({**tokens, "cache_write": 0}, rates) is not None
    assert price({**tokens, "cache_read": None}, card()) is None
    manifest = artifact(tmp_path, codex_events(), rate_card=card(basis="charge"))
    result = collect(manifest)
    assert result["segments"][0]["estimated_cost"]["usd"] == pytest.approx((120 + 160 + 8) / 1e6)
    assert result["segments"][0]["billed_cost"] is None


def test_rate_card_provider_model_tier_must_match_artifact(tmp_path):
    with pytest.raises(HowHardError, match="mismatch"):
        collect(artifact(tmp_path, codex_events(), rate_card=card(model="other-model")))


def test_incomplete_boundary_cannot_claim_complete_estimate_or_rate_card_billing(tmp_path):
    usage = collect(artifact(tmp_path, codex_events(), rate_card=card()))
    invalid = deepcopy(usage)
    invalid["status"] = "partial"
    invalid["provenance"]["completed"] = False
    with pytest.raises(HowHardError, match="incomplete|boundary"):
        validate(invalid)
    invalid = deepcopy(usage)
    invalid["segments"][0]["billed_cost"] = invalid["segments"][0]["estimated_cost"]
    with pytest.raises(HowHardError, match="estimate|billed"):
        validate(invalid)


def test_attach_persists_once_preserves_outcome_and_retries_after_later_outcome(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution")
    original = deepcopy(engine.evidence("execution", raw=True))
    manifest = artifact(tmp_path, codex_events())
    attached = engine.attach_usage("execution", manifest, id="usage-1")
    assert len(engine.raw_rows) == 2 and len(engine.rows) == 1
    assert engine.evidence("execution", raw=True) == original
    assert engine.evidence("execution")["execution_usage"] == collect(manifest)
    engine.observe("task", "fixture-model", "high", "loud", amends="usage-1", id="outcome-1")
    assert engine.attach_usage("execution", manifest, id="usage-1") == attached
    assert len(engine.raw_rows) == 3
    assert engine.evidence("execution")["outcome"] == "loud"
    restored = Engine(directory=tmp_path)
    assert restored.evidence("execution")["execution_usage"] == collect(manifest)
    writer = restored.memory_learning_context("execution")["request"]
    assert writer["observation"]["execution_usage"] == collect(manifest)
    assert len(writer["outcome_history"]) == 3


def test_attach_failure_keeps_outcome_and_conflicting_id_never_appends(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution")
    manifest = artifact(tmp_path, codex_events())
    missing = {**manifest, "source": str(tmp_path / "missing.jsonl")}
    with pytest.raises(HowHardError, match="read failed"):
        engine.attach_usage("execution", missing, id="usage-1")
    assert len(Engine(directory=tmp_path).raw_rows) == 1
    engine.attach_usage("execution", manifest, id="usage-1")
    changed = artifact(tmp_path, codex_events(output_tokens=21))
    with pytest.raises(HowHardError, match="conflict"):
        engine.attach_usage("execution", changed, id="usage-1")
    assert len(engine.raw_rows) == 2


def test_wrong_owner_clear_allows_truthful_reattachment_and_preserves_raw_history(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    manifest = artifact(tmp_path, codex_events())
    usage = collect(manifest)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=usage)
    engine.observe("task", "fixture-model", "high", "clean", amends="execution", id="clear",
                   measurement_corrections={"execution_usage": None})
    assert engine.evidence("execution")["execution_usage"] is None
    assert engine.evidence("execution", raw=True)["execution_usage"] == usage
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="second")
    other = {**manifest, "execution_id": "second"}
    restored = Engine(directory=tmp_path)
    restored.attach_usage("second", other, id="second-usage")
    assert len(restored.raw_rows) == 4 and len(restored.rows) == 2
    assert restored.evidence("second")["execution_usage"]["execution_id"] == "second"
    assert restored.evidence("execution")["execution_usage"] is None
    assert restored.evidence("execution", raw=True)["execution_usage"] == usage


def test_partial_span_overlap_and_child_inclusion_are_not_double_counted(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    manifest = artifact(tmp_path, codex_events(), scope="inclusive", included_sessions=["child-session"])
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=collect(manifest))
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="child")
    child_events = [{"type": "thread.started", "thread_id": "child-session"}, *codex_events()[1:]]
    child = artifact(tmp_path, child_events, execution_id="child", session_id="child-session")
    with pytest.raises(HowHardError, match="overlap|belongs|claim|source"):
        engine.attach_usage("child", child, id="child-usage")
    assert len(engine.rows) == 2 and len(engine.raw_rows) == 2


def test_usage_correction_can_replace_envelope_without_altering_other_measurements(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    manifest = artifact(tmp_path, codex_events())
    original = collect(manifest)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution",
                   execution_usage=original, seconds=7, tokens=120)
    replacement = collect(artifact(tmp_path, codex_events(output_tokens=21)))
    engine.observe("task", "fixture-model", "high", "clean", amends="execution", id="replacement",
                   measurement_corrections={"execution_usage": replacement})
    current = engine.evidence("execution")
    assert current["execution_usage"] == replacement and current["seconds"] == 7 and current["tokens"] == 121
    assert engine.evidence("execution", raw=True)["execution_usage"] == original


def test_usage_cli_collect_attach_and_original_envelope(tmp_path, monkeypatch, capsys):
    from howhard import Engine
    from howhard.cli import main
    monkeypatch.chdir(tmp_path)
    manifest = artifact(tmp_path, codex_events())
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert main(["usage", "collect", "--manifest", str(path)]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope == collect(manifest)
    assert not (tmp_path / ".howhard").exists()
    usage_path = tmp_path / "usage.json"
    usage_path.write_text(json.dumps(envelope))
    assert main(["observe", "task", "fixture-model", "high", "clean", "--native", "--id", "execution",
                 "--execution-usage", str(usage_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["observed"]["execution_usage"] == envelope
    # Attach already-known evidence is idempotent and does not create a second run.
    assert main(["usage", "attach", "execution", "--manifest", str(path), "--id", "usage-1", "--json"]) == 0
    capsys.readouterr()
    assert len(Engine(directory=tmp_path).raw_rows) == 1


def decide_categories(engine, candidates, *, token_usage=None, scalar=120):
    prepared = engine.prepare("task", "Fixture category pricing", native_candidates=candidates)
    prepared = forecast_request(engine, prepared)
    usage = counts(input=60, output=20, cache_read=40) if token_usage is None else token_usage
    response = {"forecasts": [{"family": c["family"], "effort": c["effort"], "clean": .99,
                               "loud": .009, "silent": .001, "tokens": scalar, "seconds": 1,
                               "token_usage": usage} for c in prepared["baseline_request"]["cells"]],
                "memory_forecasts": [], "reason": "Synthetic fixture"}
    return engine.decide(prepared["request_id"], response, seed=7)


def test_category_forecast_pricing_and_explicit_cost_basis(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    decision = decide_categories(engine, [{"model": "fixture-model", "effort": "high", "rate_card": card()}])
    assert decision["cost_policy"]["worker_money_included"]
    assert decision["cells"][0]["C_run"] == pytest.approx((120 + 160 + 8) / 1e6)


@pytest.mark.parametrize("usage,scalar", [(counts(input=60, output=20, cache_read=40), 121),
    (counts(input=float("inf")), 120), (counts(input=-1), 120), (counts(input=None), 120)])
def test_invalid_category_forecasts_refused_before_decision(tmp_path, usage, scalar):
    from howhard import Engine
    with pytest.raises(HowHardError, match="token|forecast|nonnegative|finite"):
        decide_categories(Engine(directory=tmp_path), [{"model": "fixture-model", "effort": "high", "rate_card": card()}],
                          token_usage=usage, scalar=scalar)


def test_category_rate_card_requires_category_forecast(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    prepared = engine.prepare("task", native_candidates=[{"model": "fixture-model", "effort": "high", "rate_card": card()}])
    prepared = forecast_request(engine, prepared)
    cell = prepared["baseline_request"]["cells"][0]
    response = {"forecasts": [{"family": cell["family"], "effort": cell["effort"], "clean": .99,
                               "loud": .009, "silent": .001, "tokens": 120, "seconds": 1}],
                "memory_forecasts": [], "reason": "Synthetic fixture"}
    with pytest.raises(HowHardError, match="token_usage|category"):
        engine.decide(prepared["request_id"], response, seed=7)


@pytest.mark.parametrize("second", [
    {"model": "other-model", "effort": "high", "usd_per_mtok": 1},
    {"model": "other-model", "effort": "high", "rate_card": card(model="other-model", basis="charge")},
    {"model": "other-model", "effort": "high"},
])
def test_unknown_or_mixed_money_basis_excludes_worker_money_uniformly(tmp_path, second):
    from howhard import Engine
    decision = decide_categories(Engine(directory=tmp_path), [
        {"model": "fixture-model", "effort": "high", "rate_card": card()}, second])
    assert not decision["cost_policy"]["worker_money_included"]
    # Equal probabilities/time give equal objectives despite different/unknown prices.
    assert decision["cells"][0]["J"] == pytest.approx(decision["cells"][1]["J"])


def test_candidate_refuses_blended_and_category_prices_together(tmp_path):
    from howhard import Engine
    with pytest.raises(HowHardError, match="exclusive"):
        Engine(directory=tmp_path).prepare("task", native_candidates=[{
            "model": "fixture-model", "effort": "high", "rate_card": card(), "usd_per_mtok": 1}])


def test_unlisted_host_version_is_accepted_while_empty_or_denylisted_version_is_refused(tmp_path, monkeypatch):
    from howhard import accounting

    result = collect(artifact(tmp_path, codex_events(), host_version="0.999.0"))
    assert result["status"] == "complete" and result["provenance"]["host_version"] == "0.999.0"
    for bad in ("", "   ", None, " 0.166.0", "0.166.0 ", " 0.166.0 "):
        with pytest.raises(HowHardError, match="host_version"):
            collect(artifact(tmp_path, codex_events(), host_version=bad))
    padded = deepcopy(result)
    padded["provenance"]["host_version"] = " 0.999.0 "
    with pytest.raises(HowHardError, match="host_version"):
        validate(padded)
    monkeypatch.setitem(accounting.UNSUPPORTED_HOSTS, "codex-exec-v1", ("0.999.0",))
    with pytest.raises(HowHardError, match="unsupported host/schema"):
        collect(artifact(tmp_path, codex_events(), host_version="0.999.0"))
    with pytest.raises(HowHardError, match="unsupported host/schema"):
        validate(result)


def test_empty_or_only_unsupported_events_leave_usage_unavailable(tmp_path):
    result = collect(artifact(tmp_path, [{"type": "future.unsupported", "usage": codex_usage()}]))
    assert result["status"] == "unavailable" and result["segments"] == []


def test_missing_token_category_keeps_complete_boundary_partial(tmp_path):
    result = collect(artifact(tmp_path, codex_events(cached_input_tokens=None)))
    assert result["status"] == "partial"
    assert result["segments"][0]["estimated_cost"] is None


def test_codex_reasoning_null_stays_unknown_without_crashing(tmp_path):
    result = collect(artifact(tmp_path, codex_events(reasoning_output_tokens=None)))
    assert result["segments"][0]["tokens"]["output"] == 20


def test_cross_coordinate_claim_cannot_double_count_same_session(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    manifest = artifact(tmp_path, codex_events(), coordinate_id="owned-coordinate")
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=collect(manifest))
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="other")
    other = {**manifest, "execution_id": "other", "coordinate_id": "unrelated-coordinate"}
    with pytest.raises(HowHardError, match="coordinate|claim|source|overlap"):
        engine.attach_usage("other", other, id="other-usage")


def test_claude_exact_sidechain_binding_can_be_collected(tmp_path):
    event = claude_message()
    event.update(isSidechain=True, agentId="owned-agent")
    result = collect(artifact(tmp_path, [event], adapter="claude-session-v1", agent_id="owned-agent"))
    assert result["status"] == "complete"
    with pytest.raises(HowHardError, match="agent|scope|session"):
        collect(artifact(tmp_path, [event], adapter="claude-session-v1", agent_id="other-agent"))


def test_sdk_requires_result_uuid_and_refuses_multiple_cumulative_results(tmp_path):
    event = sdk_event()
    event.pop("uuid")
    with pytest.raises(HowHardError, match="uuid|identity|ID"):
        collect(sdk_manifest(tmp_path, event))
    manifest = sdk_manifest(tmp_path)
    path = tmp_path / "owned-events.jsonl"
    path.write_text(json.dumps(sdk_event()) + "\n" + json.dumps(sdk_event(uuid="result-2")) + "\n")
    manifest["end"] = path.stat().st_size
    with pytest.raises(HowHardError, match="one|result|cumulative"):
        collect(manifest)


def test_rate_card_calculation_tampering_and_unauthoritative_bill_refused(tmp_path):
    usage = collect(artifact(tmp_path, codex_events(), rate_card=card()))
    usage["segments"][0]["estimated_cost"]["usd"] += 1
    with pytest.raises(HowHardError, match="amount|price|rate|cost"):
        validate(usage)
    usage = collect(artifact(tmp_path, codex_events()))
    usage["segments"][0]["billed_cost"] = {"usd": 1, "source": "client", "version": "fixture"}
    with pytest.raises(HowHardError, match="authoritative|receipt|execution|billed|missing"):
        validate(usage)


def test_known_codex_aggregate_survives_unknown_cache_partition_but_not_incomplete_boundary(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    manifest = artifact(tmp_path, codex_events(cached_input_tokens=None))
    usage = collect(manifest)
    assert usage["status"] == "partial" and usage["segments"][0]["reported_tokens"] == 120
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=usage)
    assert engine.evidence("execution")["tokens"] == 120
    incomplete_events = [{"type": "thread.started", "thread_id": "other-session"}, *codex_events(cached_input_tokens=None)[1:]]
    other = artifact(tmp_path, incomplete_events, completed=False, execution_id="incomplete", session_id="other-session")
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="incomplete", execution_usage=collect(other))
    assert engine.evidence("incomplete")["tokens"] is None


def test_codex_session_null_cumulative_counts_remain_partial_without_comparison_crash(tmp_path):
    first = token_event(100)
    second = token_event(None, timestamp="2026-11-07T01:00:01Z")
    events = [first, second, {"type": "event_msg", "payload": {"type": "task_complete"}}]
    result = collect(artifact(tmp_path, events, adapter="codex-session-v1"))
    assert result["status"] == "partial"


def test_report_separates_estimate_bill_legacy_and_unknown_coverage(tmp_path):
    from howhard import Engine
    from howhard.report import report
    engine = Engine(directory=tmp_path)
    usage = collect(artifact(tmp_path, codex_events(), rate_card=card()))
    usage["segments"][0]["billed_cost"] = {"usd": .03, "source": "fixture://invoice", "version": "fixture-v1",
        "authoritative": True, "execution_id": "execution", "receipt_id": "fixture-receipt-1"}
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=usage, cost_usd=.5)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="unknown")
    stats = report(engine)
    accounting = stats["execution_accounting"]
    assert stats["runs"] == accounting["runs"] == 2
    assert accounting["statuses"] == {"complete": 1, "partial": 0, "unavailable": 0, "missing": 1}
    assert accounting["tokens"]["input"] == {"known": 60, "unknown_segments": 0, "unknown_runs": 1, "total": None}
    assert accounting["estimated_cost"]["known_usd"] == pytest.approx(.000288)
    assert accounting["billed_cost"]["known_usd"] == .03
    assert accounting["estimated_cost"]["unknown_runs"] == accounting["billed_cost"]["unknown_runs"] == 1
    assert accounting["estimated_cost"]["total_usd"] is None and accounting["billed_cost"]["total_usd"] is None
    assert stats["worker_cost"] == {"basis": "legacy-unspecified", "known_usd": .5, "unknown_runs": 1, "total_usd": None}


def test_billed_receipt_must_identify_same_execution(tmp_path):
    usage = collect(artifact(tmp_path, codex_events()))
    usage["segments"][0]["billed_cost"] = {"usd": .03, "source": "fixture://invoice", "version": "fixture-v1",
        "authoritative": True, "execution_id": "another-execution", "receipt_id": "fixture-receipt-1"}
    with pytest.raises(HowHardError, match="execution"):
        validate(usage)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO requires os.mkfifo")
def test_nonregular_source_is_refused_before_opening_fifo(tmp_path):
    manifest = artifact(tmp_path, codex_events())
    path = tmp_path / "owned-events.jsonl"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(HowHardError, match="regular|source|file"):
        collect(manifest)


def test_nonregular_directory_source_is_refused(tmp_path):
    manifest = artifact(tmp_path, codex_events())
    path = tmp_path / "owned-events.jsonl"
    path.unlink()
    path.mkdir()
    with pytest.raises(HowHardError, match="regular|source|file"):
        collect(manifest)


def test_codex_resumed_session_requires_starting_cumulative_baseline(tmp_path):
    baseline = codex_usage()
    event = token_event(200)
    event["payload"]["info"]["total_token_usage"] = codex_usage(input_tokens=200, cached_input_tokens=80, output_tokens=40,
                                                               reasoning_output_tokens=16)
    events = [{"type": "session_meta", "payload": {"id": "session"}}, event,
              {"type": "event_msg", "payload": {"type": "task_complete"}}]
    manifest = artifact(tmp_path, events, adapter="codex-session-v1")
    path = tmp_path / "owned-events.jsonl"
    prefix = b'{"type":"already-owned-history"}\n'
    path.write_bytes(prefix + path.read_bytes())
    manifest.update(start=len(prefix), end=path.stat().st_size)
    assert collect(manifest)["status"] == "partial"
    measured = collect({**manifest, "baseline": baseline})
    assert measured["status"] == "complete"
    assert measured["segments"][0]["tokens"] == counts(input=60, output=20, cache_read=40)
    assert len(measured["provenance"]["baseline_sha256"]) == 64


def test_codex_missing_usage_frame_stays_partial_despite_terminal_event(tmp_path):
    first, last = token_event(100), token_event(300, timestamp="2026-11-07T01:00:02Z")
    # The cumulative delta contains an omitted turn in addition to last_token_usage.
    last["payload"]["info"]["total_token_usage"] = codex_usage(input_tokens=300, cached_input_tokens=120, output_tokens=60)
    result = collect(artifact(tmp_path, [first, last, {"type": "event_msg", "payload": {"type": "task_complete"}}],
                              adapter="codex-session-v1"))
    assert result["status"] == "partial" and not result["provenance"]["completed"]


def test_multimodel_sdk_card_mismatch_can_retry_without_prices(tmp_path):
    event = sdk_event(total_cost_usd=.14, modelUsage={"fixture-model": sdk_model(), "other-model": sdk_model(costUSD=.02)})
    manifest = sdk_manifest(tmp_path, event, rate_card=card())
    with pytest.raises(HowHardError, match="mismatch"):
        collect(manifest)
    manifest.pop("rate_card")
    result = collect(manifest)
    assert result["status"] == "complete" and len(result["segments"]) == 2
    assert all(s["billed_cost"] is None for s in result["segments"])


def test_authoritative_invoice_line_cannot_be_reused_between_executions(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    usage = collect(artifact(tmp_path, codex_events()))
    receipt = {"usd": .03, "source": "fixture://invoice", "version": "fixture-v1", "authoritative": True,
               "execution_id": "execution", "receipt_id": "fixture-line-1"}
    usage["segments"][0]["billed_cost"] = receipt
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=usage)
    other_events = [{"type": "thread.started", "thread_id": "other-session"}, *codex_events()[1:]]
    other = collect(artifact(tmp_path, other_events, session_id="other-session", execution_id="other"))
    other["segments"][0]["billed_cost"] = {**receipt, "execution_id": "other"}
    with pytest.raises(HowHardError, match="receipt|authoritative|billing"):
        engine.observe("task", "fixture-model", "high", "clean", native=True, id="other", execution_usage=other)
    assert len(engine.rows) == len(engine.raw_rows) == 1


@pytest.mark.parametrize("subtype", ["error_max_turns", "error_max_budget_usd"])
def test_sdk_bounded_failure_has_complete_usage_and_estimate_independent_of_outcome(tmp_path, subtype):
    from howhard import Engine
    manifest = sdk_manifest(tmp_path, sdk_event(subtype=subtype, is_error=True))
    usage = collect(manifest)
    assert usage["status"] == "complete" and usage["provenance"]["completed"] is True
    assert usage["segments"][0]["estimated_cost"]["usd"] == .12
    assert usage["segments"][0]["billed_cost"] is None
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "loud", native=True, id="execution", execution_usage=usage)
    effective = engine.evidence("execution")
    assert effective["outcome"] == "loud" and effective["tokens"] == 190
    assert effective["execution_usage"]["status"] == "complete"


@pytest.mark.parametrize("subtype,is_error", [("success", True), ("error_max_turns", False),
    ("error_max_budget_usd", False), ("success", "false"), ("error_max_turns", 1)])
def test_sdk_contradictory_or_untyped_terminal_error_flag_refused(tmp_path, subtype, is_error):
    with pytest.raises(HowHardError, match="contradictory|is_error|boolean|failure"):
        collect(sdk_manifest(tmp_path, sdk_event(subtype=subtype, is_error=is_error)))


def test_sdk_uncertain_crash_result_stays_partial_without_complete_estimate(tmp_path):
    usage = collect(sdk_manifest(tmp_path, sdk_event(subtype="error_during_execution", is_error=True)))
    assert usage["status"] == "partial" and usage["provenance"]["completed"] is False
    assert usage["segments"][0]["estimated_cost"] is None
    assert usage["segments"][0]["billed_cost"] is None


def test_sdk_completed_boundary_preserves_client_estimate_with_unknown_token_category(tmp_path):
    from howhard import Engine
    from howhard.report import report
    event = sdk_event(modelUsage={"fixture-model": sdk_model(cacheReadInputTokens=None)})
    manifest = sdk_manifest(tmp_path, event, rate_card=card())
    usage = collect(manifest)
    assert usage["status"] == "partial" and usage["provenance"]["completed"] is True
    segment = usage["segments"][0]
    assert segment["tokens"]["cache_read"] is None and segment["tokens"]["input"] == 100
    assert segment["estimated_cost"] == {"usd": .12, "source": "claude-client", "version": "2.1.318"}
    assert segment["billed_cost"] is None
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=usage)
    accounting = report(engine)["execution_accounting"]
    assert accounting["estimated_cost"] == {"known_usd": .12, "unknown_runs": 0, "total_usd": .12}
    assert accounting["tokens"]["cache_read"] == {"known": 0, "unknown_segments": 1, "unknown_runs": 1, "total": None}
    assert accounting["tokens"]["input"] == {"known": 100, "unknown_segments": 0, "unknown_runs": 0, "total": 100}
    assert engine.evidence("execution")["tokens"] is None


@pytest.mark.parametrize("completed", [False, True])
def test_authoritative_billing_independent_of_partial_tokens_and_boundary(tmp_path, completed):
    from howhard import Engine
    from howhard.report import report
    usage = collect(artifact(tmp_path, codex_events(cached_input_tokens=None), completed=completed))
    assert usage["status"] == "partial"
    usage["segments"][0]["billed_cost"] = {"usd": .03, "source": "fixture://invoice", "version": "fixture-v1",
        "authoritative": True, "execution_id": "execution", "receipt_id": "fixture-line-1"}
    assert validate(usage) == usage
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "loud", native=True, id="execution", execution_usage=usage)
    accounting = report(engine)["execution_accounting"]
    assert accounting["statuses"]["partial"] == 1
    assert accounting["billed_cost"] == {"known_usd": .03, "unknown_runs": 0, "total_usd": .03}
    assert accounting["estimated_cost"] == {"known_usd": 0, "unknown_runs": 1, "total_usd": None}
    assert engine.evidence("execution")["outcome"] == "loud"


def test_envelope_primary_claim_and_completed_boundary_must_match_provenance(tmp_path):
    usage = collect(artifact(tmp_path, codex_events()))
    wrong_claim = deepcopy(usage)
    wrong_claim["claims"][0]["coordinate_id"] = "other-coordinate"
    with pytest.raises(HowHardError, match="claim|provenance"):
        validate(wrong_claim)
    incomplete = deepcopy(usage)
    incomplete["provenance"]["completed"] = False
    with pytest.raises(HowHardError, match="complete|boundary"):
        validate(incomplete)


@pytest.mark.parametrize("parent_first", [True, False])
def test_sdk_included_native_agent_prevents_separate_sidechain_execution(tmp_path, parent_first):
    from howhard import Engine
    parent_dir, child_dir = tmp_path / "parent-source", tmp_path / "child-source"
    parent_dir.mkdir()
    child_dir.mkdir()
    parent = sdk_manifest(parent_dir, included_agents=["owned-agent"])
    child_event = claude_message()
    child_event.update(isSidechain=True, agentId="owned-agent")
    child = artifact(child_dir, [child_event], adapter="claude-session-v1", agent_id="owned-agent", execution_id="child")
    parent_usage, child_usage = collect(parent), collect(child)
    included = parent_usage["claims"][1]
    assert included == {"session_id": "session:agent:owned-agent", "start": 0, "end": None, "coordinate_id": "*"}
    assert child_usage["claims"][0]["session_id"] == included["session_id"]
    engine = Engine(directory=tmp_path)
    first_id, first_usage, second_id, second_manifest = (
        ("execution", parent_usage, "child", child) if parent_first else ("child", child_usage, "execution", parent))
    engine.observe("task", "fixture-model", "high", "clean", native=True, id=first_id, execution_usage=first_usage)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id=second_id)
    with pytest.raises(HowHardError, match="overlap|claim|source"):
        Engine(directory=tmp_path).attach_usage(second_id, second_manifest, id=second_id + "-usage")
    restored = Engine(directory=tmp_path)
    assert len(restored.rows) == len(restored.raw_rows) == 2
    assert restored.evidence(second_id)["outcome"] == "clean"
    assert restored.evidence(second_id).get("execution_usage") is None


def test_flat_session_claim_never_guesses_native_agent_alias(tmp_path):
    from howhard import Engine
    parent_dir, child_dir = tmp_path / "parent-source", tmp_path / "child-source"
    parent_dir.mkdir()
    child_dir.mkdir()
    parent = sdk_manifest(parent_dir)
    parent["included_sessions"] = ["owned-agent"]  # A distinct host session, not an agent alias.
    parent_usage = collect(parent)
    assert parent_usage["claims"][1]["session_id"] == "owned-agent"
    child_event = claude_message()
    child_event.update(isSidechain=True, agentId="owned-agent")
    child = artifact(child_dir, [child_event], adapter="claude-session-v1", agent_id="owned-agent", execution_id="child")
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="execution", execution_usage=parent_usage)
    engine.observe("task", "fixture-model", "high", "clean", native=True, id="child", execution_usage=collect(child))
    assert len(engine.rows) == 2
    assert engine.evidence("child")["execution_usage"]["claims"][0]["session_id"] == "session:agent:owned-agent"


@pytest.mark.parametrize("agents", [["owned-agent", "owned-agent"], [""], "owned-agent", [False]])
def test_native_included_agents_require_distinct_exact_agent_ids(tmp_path, agents):
    with pytest.raises(HowHardError, match="included_agents|agent"):
        collect(sdk_manifest(tmp_path, included_agents=agents))


def test_self_scope_cannot_claim_included_native_agents(tmp_path):
    with pytest.raises(HowHardError, match="inclusive|scope|child"):
        collect(artifact(tmp_path, [claude_message()], adapter="claude-session-v1", included_agents=["owned-agent"]))


@pytest.mark.parametrize("aggregate", [.13, -1, True, float("inf")])
def test_sdk_contradictory_or_invalid_aggregate_client_cost_refused(tmp_path, aggregate):
    with pytest.raises(HowHardError, match="cost|aggregate|finite|nonnegative|number|bool"):
        collect(sdk_manifest(tmp_path, sdk_event(total_cost_usd=aggregate)))


def test_sdk_aggregate_cost_mismatch_cannot_lose_durable_outcome(tmp_path):
    from howhard import Engine
    engine = Engine(directory=tmp_path)
    engine.observe("task", "fixture-model", "high", "loud", native=True, id="execution")
    original = deepcopy(engine.evidence("execution", raw=True))
    manifest = sdk_manifest(tmp_path, sdk_event(total_cost_usd=.13))
    with pytest.raises(HowHardError, match="cost|aggregate|reconcile|scope"):
        engine.attach_usage("execution", manifest, id="cost-usage")
    restored = Engine(directory=tmp_path)
    assert restored.evidence("execution", raw=True) == original
    assert len(restored.raw_rows) == len(restored.rows) == 1


def test_sdk_model_client_cost_supported_without_aggregate_or_with_rounding(tmp_path):
    event = sdk_event()
    event.pop("total_cost_usd")
    usage = collect(sdk_manifest(tmp_path, event))
    assert usage["segments"][0]["estimated_cost"]["usd"] == .12
    event["total_cost_usd"] = .120000001
    rounded = collect(sdk_manifest(tmp_path, event))
    assert rounded["segments"][0]["estimated_cost"]["usd"] == .12


@pytest.mark.parametrize("host_version", ["2.1.318", "2.1.337", "2.9.0"])
def test_sdk_accepts_conforming_runtime_versions_and_records_provenance(tmp_path, host_version):
    usage = collect(sdk_manifest(tmp_path, host_version=host_version))
    assert usage["status"] == "complete"
    assert usage["provenance"]["host_version"] == host_version
    assert usage["segments"][0]["estimated_cost"] == {
        "usd": .12,
        "source": "claude-client",
        "version": host_version,
    }


CODEX_0_173 = Path(__file__).parent / "fixtures" / "codex-exec-0.173.0.jsonl"


def test_a_captured_codex_0_173_exec_stream_collects_complete_usage(tmp_path, monkeypatch, capsys):
    # Captured from `codex exec --json` of codex-cli 0.173.0 with a one-word prompt. Its
    # completed turn adds cache_write_input_tokens beside the fields 0.166.0 reported.
    from howhard.cli import main
    monkeypatch.chdir(tmp_path)
    session = json.loads(CODEX_0_173.read_text(encoding="utf-8").splitlines()[0])["thread_id"]
    manifest = {"format": "howhard-usage-manifest-v1", "execution_id": "execution", "host_version": "0.173.0",
                "adapter": "codex-exec-v1", "source": str(CODEX_0_173), "session_id": session, "scope": "self",
                "start": 0, "end": CODEX_0_173.stat().st_size, "completed": True, "provider": "openai",
                "model": "fixture-model", "service_tier": None}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["usage", "collect", "--manifest", str(path)]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "complete" and envelope["provenance"]["host_version"] == "0.173.0"
    assert [s["tokens"] for s in envelope["segments"]] == [counts(input=18629 - 13824, output=5, cache_read=13824)]
    assert envelope["segments"][0]["reported_tokens"] == 18629 + 5


def test_unknown_token_fields_and_incompatible_reasoning_flag_fail_loudly(tmp_path):
    # Codex exec: unknown token field fails loudly; unlisted version with valid fields succeeds.
    assert collect(artifact(tmp_path, codex_events(), host_version="0.199.0"))["status"] == "complete"
    with pytest.raises(HowHardError, match="unsupported token field"):
        collect(artifact(tmp_path, codex_events(audio_input_tokens=10), host_version="0.199.0"))

    # Codex session: unknown token field or last_usage_includes_reasoning=false fails loudly.
    session_base = [
        {"timestamp": "2026-12-06T00:00:00Z", "type": "session_meta", "payload": {"id": "session"}},
        {"timestamp": "2026-12-06T00:00:01Z", "type": "event_msg", "payload": {
            "type": "token_count",
            "info": {
                "total_token_usage": {**codex_usage(), "total_tokens": 120},
                "last_token_usage": {**codex_usage(), "total_tokens": 120},
                "last_usage_includes_reasoning": False,
            },
        }},
        {"timestamp": "2026-12-06T00:00:02Z", "type": "event_msg", "payload": {"type": "task_complete"}},
    ]
    with pytest.raises(HowHardError, match="last_usage_includes_reasoning"):
        collect(artifact(tmp_path, session_base, adapter="codex-session-v1", host_version="0.199.0"))

    session_unknown_tok = deepcopy(session_base)
    session_unknown_tok[1]["payload"]["info"]["last_usage_includes_reasoning"] = True
    session_unknown_tok[1]["payload"]["info"]["total_token_usage"]["audio_tokens"] = 5
    with pytest.raises(HowHardError, match="unsupported token field"):
        collect(artifact(tmp_path, session_unknown_tok, adapter="codex-session-v1", host_version="0.199.0"))

    # Claude SDK: non-token metadata & maxOutputTokens allowed; unknown token field refused.
    sdk_ok = sdk_event(modelUsage={"fixture-model": sdk_model(
        webSearchRequests=1, contextWindow=200000, maxOutputTokens=64000)})
    assert collect(sdk_manifest(tmp_path, sdk_ok, host_version="2.9.0"))["status"] == "complete"
    sdk_bad = sdk_event(modelUsage={"fixture-model": sdk_model(reasoningTokens=12)})
    with pytest.raises(HowHardError, match="unsupported token field"):
        collect(sdk_manifest(tmp_path, sdk_bad, host_version="2.9.0"))

    # Claude session: unknown token field, unknown output_tokens_details token key, or thinking > output refused.
    msg_bad_field = claude_message()
    msg_bad_field["message"]["usage"]["audio_tokens"] = 3
    with pytest.raises(HowHardError, match="unsupported token field"):
        collect(artifact(tmp_path, [msg_bad_field], adapter="claude-session-v1", host_version="2.9.0"))

    msg_bad_detail_key = claude_message()
    msg_bad_detail_key["message"]["usage"]["output_tokens_details"] = {"audio_tokens": 3}
    with pytest.raises(HowHardError, match="unsupported token field"):
        collect(artifact(tmp_path, [msg_bad_detail_key], adapter="claude-session-v1", host_version="2.9.0"))

    msg_bad_thinking = claude_message()
    msg_bad_thinking["message"]["usage"]["output_tokens_details"] = {"thinking_tokens": 25}
    with pytest.raises(HowHardError, match="thinking_tokens"):
        collect(artifact(tmp_path, [msg_bad_thinking], adapter="claude-session-v1", host_version="2.9.0"))


CODEX_0_174_EXEC = Path(__file__).parent / "fixtures" / "codex-exec-0.174.0.jsonl"
CODEX_0_174_SESSION = Path(__file__).parent / "fixtures" / "codex-session-0.174.0.jsonl"
CLAUDE_2_1_337_SESSION = Path(__file__).parent / "fixtures" / "claude-session-2.1.337.jsonl"


def test_a_captured_codex_0_174_exec_stream_collects_complete_usage(tmp_path, monkeypatch, capsys):
    from howhard.cli import main
    monkeypatch.chdir(tmp_path)
    session = json.loads(CODEX_0_174_EXEC.read_text(encoding="utf-8").splitlines()[0])["thread_id"]
    manifest = {"format": "howhard-usage-manifest-v1", "execution_id": "execution", "host_version": "0.174.0",
                "adapter": "codex-exec-v1", "source": str(CODEX_0_174_EXEC), "session_id": session, "scope": "self",
                "start": 0, "end": CODEX_0_174_EXEC.stat().st_size, "completed": True, "provider": "openai",
                "model": "fixture-model", "service_tier": None}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["usage", "collect", "--manifest", str(path)]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "complete" and envelope["provenance"]["host_version"] == "0.174.0"
    assert [s["tokens"] for s in envelope["segments"]] == [counts(input=14843 - 11392, output=5, cache_read=11392)]
    assert envelope["segments"][0]["reported_tokens"] == 14843 + 5


def test_a_captured_codex_0_174_session_transcript_collects_complete_usage():
    session = json.loads(CODEX_0_174_SESSION.read_text(encoding="utf-8").splitlines()[0])["payload"]["id"]
    envelope = collect({"format": "howhard-usage-manifest-v1", "execution_id": "execution", "host_version": "0.174.0",
                        "adapter": "codex-session-v1", "source": str(CODEX_0_174_SESSION), "session_id": session,
                        "scope": "self", "start": 0, "end": CODEX_0_174_SESSION.stat().st_size, "completed": True,
                        "provider": "openai", "model": "fixture-model", "service_tier": None})
    assert envelope["status"] == "complete" and envelope["provenance"]["host_version"] == "0.174.0"
    assert [s["tokens"] for s in envelope["segments"]] == [counts(input=14843 - 11392, output=5, cache_read=11392)]
    assert envelope["segments"][0]["reported_tokens"] == 14848


def test_a_captured_claude_2_1_337_session_transcript_collects_complete_usage(tmp_path):
    session = json.loads(CLAUDE_2_1_337_SESSION.read_text(encoding="utf-8").splitlines()[0])["sessionId"]
    envelope = collect({"format": "howhard-usage-manifest-v1", "execution_id": "execution", "host_version": "2.1.337",
                        "adapter": "claude-session-v1", "source": str(CLAUDE_2_1_337_SESSION), "session_id": session,
                        "scope": "self", "start": 0, "end": CLAUDE_2_1_337_SESSION.stat().st_size, "completed": True,
                        "provider": "anthropic", "model": "claude-sonnet-5-5", "service_tier": "standard"})
    assert envelope["status"] == "complete" and envelope["provenance"]["host_version"] == "2.1.337"
    assert [s["tokens"] for s in envelope["segments"]] == [
        counts(input=2, output=373, cache_read=15615, cache_write_1h=22656)
    ]
    assert envelope["segments"][0]["service_tier"] == "standard"
    # A valid 2.1.337 SDK stream collects cleanly; empty modelUsage or contradictory error metadata still fails.
    assert collect(sdk_manifest(tmp_path, host_version="2.1.337"))["status"] == "complete"
    with pytest.raises(HowHardError, match="modelUsage"):
        collect(sdk_manifest(tmp_path, sdk_event(is_error=True, modelUsage={}), host_version="2.1.337"))


def test_pluggable_usage_adapter_registry_supports_fourth_backend_end_to_end(tmp_path, monkeypatch):
    from howhard import Engine
    from howhard import accounting
    from howhard.accounting import (
        UsageAdapter,
        get_usage_adapter,
        register_usage_adapter,
        registered_usage_adapters,
        summary,
        unregister_usage_adapter,
    )

    class CustomCliAdapter(UsageAdapter):
        @property
        def name(self):
            return "custom-cli-v1"

        @property
        def cost_source(self):
            return "custom-client"

        def parse_events(self, events, manifest, baseline_state):
            records, terminal = [], False
            for idx, ev in enumerate(events):
                if ev.get("kind") == "turn":
                    if ev.get("sid") != manifest["session_id"]:
                        raise HowHardError("Custom source session identity mismatch")
                    u = ev["tokens"]
                    normalized = counts(input=u["in"], output=u["out"], cache_read=u.get("cached", 0))
                    records.append((
                        f"turn-{idx}",
                        manifest["model"],
                        manifest["service_tier"],
                        normalized,
                        ev.get("usd"),
                        sum(normalized.values()),
                    ))
                    terminal = bool(ev.get("done"))
            return records, terminal, False

    with pytest.raises(HowHardError, match="UsageAdapter"):
        register_usage_adapter(object())

    register_usage_adapter(CustomCliAdapter())
    try:
        assert "custom-cli-v1" in registered_usage_adapters()
        assert get_usage_adapter("custom-cli-v1").name == "custom-cli-v1"

        events = [{"kind": "turn", "sid": "custom-sess", "tokens": {"in": 50, "out": 25, "cached": 10}, "usd": 0.03, "done": True}]
        m = artifact(
            tmp_path,
            events,
            adapter="custom-cli-v1",
            host_version="3.0.0",
            session_id="custom-sess",
            execution_id="run-custom",
            provider="custom-provider",
            model="custom/model-a",
        )
        envelope = collect(m)
        assert envelope["status"] == "complete"
        assert envelope["provenance"]["adapter"] == "custom-cli-v1"
        assert envelope["provenance"]["host_version"] == "3.0.0"
        assert envelope["segments"][0]["tokens"] == counts(input=50, output=25, cache_read=10)
        assert envelope["segments"][0]["estimated_cost"] == {
            "usd": 0.03,
            "source": "custom-client",
            "version": "3.0.0",
        }
        validate(envelope)

        # Works through Engine.attach_usage and summary() without modifying accounting.py.
        engine = Engine(directory=tmp_path)
        engine.observe("task", "custom/model-a", "high", "clean", native=True, id="run-custom")
        engine.attach_usage("run-custom", m, id="run-custom-usage")
        agg = summary(engine.rows)
        assert agg["statuses"]["complete"] == 1
        assert agg["tokens"]["input"]["total"] == 50
        assert agg["estimated_cost"]["total_usd"] == pytest.approx(0.03)

        # Denylist works for dynamically registered adapters too.
        monkeypatch.setitem(accounting.UNSUPPORTED_HOSTS, "custom-cli-v1", ("3.0.0",))
        with pytest.raises(HowHardError, match="unsupported host/schema"):
            collect(m)
    finally:
        unregister_usage_adapter("custom-cli-v1")

    assert "custom-cli-v1" not in registered_usage_adapters()


def sdk_2_1_339_model(**changes):
    return {
        "inputTokens": 120,
        "outputTokens": 45,
        "thinkingTokens": 18,
        "cacheReadInputTokens": 600,
        "cacheCreationInputTokens": 300,
        "cacheCreationEphemeral5mInputTokens": 100,
        "cacheCreationEphemeral1hInputTokens": 200,
        "webSearchRequests": 0,
        "costUSD": 0.015,
        "contextWindow": 200000,
        "maxOutputTokens": 64000,
        "canonicalModel": "claude-sonnet-5-5-20261101",
        "provider": "anthropic",
        "costBasis": "list_price",
        **changes,
    }


def test_claude_sdk_2_1_339_thinking_and_ttl_fields_collect_and_price(tmp_path, monkeypatch, capsys):
    from howhard.cli import main

    model_usage = sdk_2_1_339_model()
    event = sdk_event(
        total_cost_usd=0.015,
        modelUsage={"fixture-model": model_usage},
        model_usage_since_last_result={"fixture-model": deepcopy(model_usage)},
    )
    manifest = sdk_manifest(tmp_path, event, host_version="2.1.339")
    usage = collect(manifest)
    assert usage["status"] == "complete"
    assert usage["provenance"]["host_version"] == "2.1.339"
    segment = usage["segments"][0]
    assert segment["tokens"] == counts(
        input=120,
        output=45,
        cache_read=600,
        cache_write=0,
        cache_write_5m=100,
        cache_write_1h=200,
    )
    assert segment["reported_tokens"] == 1065
    assert segment["estimated_cost"] == {
        "usd": 0.015,
        "source": "claude-client",
        "version": "2.1.339",
    }
    assert segment["billed_cost"] is None

    monkeypatch.chdir(tmp_path)
    manifest_path = tmp_path / "sdk-2.1.339-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assert main(["usage", "collect", "--manifest", str(manifest_path)]) == 0
    assert json.loads(capsys.readouterr().out) == usage

    ttl_card = card(
        rates=counts(
            input=2,
            output=8,
            cache_read=0.2,
            cache_write=None,
            cache_write_5m=2.5,
            cache_write_1h=4,
        )
    )
    priced = collect(sdk_manifest(tmp_path, event, host_version="2.1.339", rate_card=ttl_card))
    assert priced["segments"][0]["estimated_cost"]["usd"] == pytest.approx(
        (120 * 2 + 45 * 8 + 600 * 0.2 + 100 * 2.5 + 200 * 4) / 1e6
    )


def test_claude_sdk_partial_ttl_split_leaves_unpartitioned_remainder_in_cache_write(tmp_path):
    event = sdk_event(
        total_cost_usd=0.015,
        modelUsage={
            "fixture-model": sdk_2_1_339_model(
                cacheCreationInputTokens=300,
                cacheCreationEphemeral5mInputTokens=100,
                cacheCreationEphemeral1hInputTokens=150,
            )
        },
    )
    priced = collect(sdk_manifest(tmp_path, event, host_version="2.1.339", rate_card=card()))
    segment = priced["segments"][0]
    assert segment["tokens"] == counts(
        input=120,
        output=45,
        cache_read=600,
        cache_write=50,
        cache_write_5m=100,
        cache_write_1h=150,
    )
    assert segment["reported_tokens"] == 1065
    assert segment["estimated_cost"]["usd"] == pytest.approx(
        (120 * 2 + 45 * 8 + 600 * 0.2 + 50 * 3 + 100 * 2.5 + 150 * 4) / 1e6
    )


def test_claude_sdk_ttl_cumulative_baseline_subtraction_and_reset_rejection(tmp_path):
    current_model = sdk_2_1_339_model()
    event = sdk_event(total_cost_usd=0.015, modelUsage={"fixture-model": current_model})
    baseline_model = sdk_2_1_339_model(
        inputTokens=50,
        outputTokens=20,
        thinkingTokens=10,
        cacheReadInputTokens=200,
        cacheCreationInputTokens=120,
        cacheCreationEphemeral5mInputTokens=40,
        cacheCreationEphemeral1hInputTokens=80,
        costUSD=0.006,
    )
    manifest = {
        **sdk_manifest(tmp_path, event, host_version="2.1.339"),
        "baseline": {"session_id": "session", "modelUsage": {"fixture-model": baseline_model}},
    }
    usage = collect(manifest)
    segment = usage["segments"][0]
    assert segment["tokens"] == counts(
        input=70,
        output=25,
        cache_read=400,
        cache_write=0,
        cache_write_5m=60,
        cache_write_1h=120,
    )
    assert segment["reported_tokens"] == 675
    assert segment["estimated_cost"]["usd"] == pytest.approx(0.009)
    assert len(usage["provenance"]["baseline_sha256"]) == 64

    # Per-bucket TTL decrease fails as a cumulative reset even when total cacheCreationInputTokens grew.
    decreased_5m = sdk_2_1_339_model(
        inputTokens=50,
        outputTokens=20,
        thinkingTokens=10,
        cacheReadInputTokens=200,
        cacheCreationInputTokens=250,
        cacheCreationEphemeral5mInputTokens=150,
        cacheCreationEphemeral1hInputTokens=100,
        costUSD=0.006,
    )
    with pytest.raises(HowHardError, match="reset"):
        collect({**manifest, "baseline": {"session_id": "session", "modelUsage": {"fixture-model": decreased_5m}}})

    decreased_1h = sdk_2_1_339_model(
        inputTokens=50,
        outputTokens=20,
        thinkingTokens=10,
        cacheReadInputTokens=200,
        cacheCreationInputTokens=250,
        cacheCreationEphemeral5mInputTokens=40,
        cacheCreationEphemeral1hInputTokens=210,
        costUSD=0.006,
    )
    with pytest.raises(HowHardError, match="reset"):
        collect({**manifest, "baseline": {"session_id": "session", "modelUsage": {"fixture-model": decreased_1h}}})

    # Mixing an unpartitioned baseline with a TTL-partitioned current result produces a negative cache_write delta.
    unpartitioned_baseline = sdk_model(
        inputTokens=50,
        outputTokens=20,
        cacheReadInputTokens=200,
        cacheCreationInputTokens=120,
        costUSD=0.006,
    )
    with pytest.raises(HowHardError, match="reset"):
        collect(
            {
                **manifest,
                "baseline": {"session_id": "session", "modelUsage": {"fixture-model": unpartitioned_baseline}},
            }
        )

    # Mixing a TTL-partitioned baseline with an unpartitioned current result produces a negative TTL delta.
    unpartitioned_event = sdk_event(
        total_cost_usd=0.015,
        modelUsage={
            "fixture-model": sdk_model(
                inputTokens=120,
                outputTokens=45,
                cacheReadInputTokens=600,
                cacheCreationInputTokens=300,
                costUSD=0.015,
            )
        },
    )
    with pytest.raises(HowHardError, match="reset"):
        collect(
            {
                **sdk_manifest(tmp_path, unpartitioned_event, host_version="2.1.339"),
                "baseline": {"session_id": "session", "modelUsage": {"fixture-model": baseline_model}},
            }
        )


def test_claude_sdk_backward_compatibility_and_branch_separation(tmp_path):
    # Older SDK output without the three new fields keeps all cache creation in cache_write.
    legacy = collect(sdk_manifest(tmp_path, host_version="2.1.339"))
    assert legacy["status"] == "complete"
    assert legacy["segments"][0]["tokens"] == counts(input=100, output=20, cache_read=40, cache_write=30)
    assert legacy["segments"][0]["reported_tokens"] == 190

    # thinkingTokens alone (0, equal to outputTokens, or None) is inclusive and leaves TTL buckets zero.
    for thinking in (0, 20, None):
        only_thinking = sdk_event(modelUsage={"fixture-model": sdk_model(thinkingTokens=thinking)})
        result = collect(sdk_manifest(tmp_path, only_thinking, host_version="2.1.339"))
        assert result["segments"][0]["tokens"] == counts(input=100, output=20, cache_read=40, cache_write=30)
        assert result["segments"][0]["reported_tokens"] == 190

    # TTL keys alone without thinkingTokens work cleanly.
    only_ttl = sdk_event(
        modelUsage={
            "fixture-model": sdk_model(
                cacheCreationEphemeral5mInputTokens=12,
                cacheCreationEphemeral1hInputTokens=18,
            )
        }
    )
    ttl_result = collect(sdk_manifest(tmp_path, only_ttl, host_version="2.1.339"))
    assert ttl_result["segments"][0]["tokens"] == counts(
        input=100, output=20, cache_read=40, cache_write=0, cache_write_5m=12, cache_write_1h=18
    )

    # SDK branch does not fall through to snake_case session cache_creation.
    with_snake_ttl = sdk_event(
        modelUsage={
            "fixture-model": sdk_model(
                cache_creation={"ephemeral_5m_input_tokens": 10, "ephemeral_1h_input_tokens": 20}
            )
        }
    )
    no_fallthrough = collect(sdk_manifest(tmp_path, with_snake_ttl, host_version="2.1.339"))
    assert no_fallthrough["segments"][0]["tokens"] == counts(input=100, output=20, cache_read=40, cache_write=30)


def test_claude_sdk_invalid_thinking_and_ttl_fields_fail_closed(tmp_path):
    # thinkingTokens > outputTokens is refused.
    too_much_thinking = sdk_event(total_cost_usd=0.015, modelUsage={"fixture-model": sdk_2_1_339_model(thinkingTokens=46)})
    with pytest.raises(HowHardError, match="thinkingTokens exceed inclusive outputTokens"):
        collect(sdk_manifest(tmp_path, too_much_thinking, host_version="2.1.339"))

    # Negative, boolean, or non-integer thinkingTokens or TTL values are refused.
    for bad_field, bad_value in (
        ("thinkingTokens", -1),
        ("thinkingTokens", True),
        ("thinkingTokens", False),
        ("thinkingTokens", 1.5),
        ("cacheCreationEphemeral5mInputTokens", -1),
        ("cacheCreationEphemeral5mInputTokens", True),
        ("cacheCreationEphemeral1hInputTokens", -1),
        ("cacheCreationEphemeral1hInputTokens", False),
    ):
        bad_event = sdk_event(total_cost_usd=0.015, modelUsage={"fixture-model": sdk_2_1_339_model(**{bad_field: bad_value})})
        with pytest.raises(HowHardError, match="nonnegative integer"):
            collect(sdk_manifest(tmp_path, bad_event, host_version="2.1.339"))

    # Overflowing, incomplete, null, or totalless TTL partitions fail closed.
    bad_ttl_models = [
        sdk_2_1_339_model(cacheCreationInputTokens=300, cacheCreationEphemeral5mInputTokens=101, cacheCreationEphemeral1hInputTokens=200),
        {k: v for k, v in sdk_2_1_339_model(cacheCreationEphemeral5mInputTokens=0, cacheCreationEphemeral1hInputTokens=0).items() if k != "cacheCreationInputTokens"},
        sdk_2_1_339_model(cacheCreationInputTokens=None, cacheCreationEphemeral5mInputTokens=0, cacheCreationEphemeral1hInputTokens=0),
        {k: v for k, v in sdk_2_1_339_model().items() if k != "cacheCreationEphemeral1hInputTokens"},
        {k: v for k, v in sdk_2_1_339_model().items() if k != "cacheCreationEphemeral5mInputTokens"},
        sdk_2_1_339_model(cacheCreationEphemeral5mInputTokens=None),
        sdk_2_1_339_model(cacheCreationEphemeral1hInputTokens=None),
        sdk_2_1_339_model(cacheCreationEphemeral5mInputTokens=None, cacheCreationEphemeral1hInputTokens=None),
    ]
    for bad_model in bad_ttl_models:
        bad_event = sdk_event(total_cost_usd=0.015, modelUsage={"fixture-model": bad_model})
        with pytest.raises(HowHardError, match="Claude cache TTL counts exceed or lack total"):
            collect(sdk_manifest(tmp_path, bad_event, host_version="2.1.339"))
        # Malformed baseline modelUsage fails closed identically.
        valid_event = sdk_event(total_cost_usd=0.015, modelUsage={"fixture-model": sdk_2_1_339_model()})
        with pytest.raises(HowHardError, match="Claude cache TTL counts exceed or lack total"):
            collect(
                {
                    **sdk_manifest(tmp_path, valid_event, host_version="2.1.339"),
                    "baseline": {"session_id": "session", "modelUsage": {"fixture-model": bad_model}},
                }
            )

    # Unknown token keys remain fail-closed.
    for unknown_key in ("reasoningTokens", "cacheCreationEphemeral10mInputTokens", "output_tokens_details"):
        unknown_event = sdk_event(
            total_cost_usd=0.015,
            modelUsage={"fixture-model": sdk_2_1_339_model(**{unknown_key: 5})},
        )
        with pytest.raises(HowHardError, match="unsupported token field"):
            collect(sdk_manifest(tmp_path, unknown_event, host_version="2.1.339"))
