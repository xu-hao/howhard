"""Versioned, offline execution usage collection from explicitly owned artifacts."""
import abc
from copy import deepcopy
from datetime import datetime
import heapq
import hashlib
import json
import os
import stat
from pathlib import Path

from .validation import HowHardError, keys, number, text

CATEGORIES = ('input', 'output', 'cache_read', 'cache_write', 'cache_write_5m', 'cache_write_1h')
USAGE_FORMAT = 'howhard-execution-usage-v1'
RATE_FORMAT = 'howhard-rate-card-v1'
ADAPTERS = ('codex-exec-v1', 'codex-session-v1', 'claude-sdk-v1', 'claude-session-v1', 'agy-print-v1', 'agy-transcript-v1')
# Denylist for (adapter, host_version) pairs known to have incompatible usage semantics.
UNSUPPORTED_HOSTS = {adapter: () for adapter in ADAPTERS}
CODEX_TOKEN_KEYS = frozenset({'input_tokens', 'cached_input_tokens', 'cache_write_input_tokens', 'output_tokens', 'reasoning_output_tokens', 'total_tokens'})
CLAUDE_SESSION_TOKEN_KEYS = frozenset({'input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens', 'output_tokens_details'})
CLAUDE_SDK_TOKEN_KEYS = frozenset({
    'inputTokens',
    'outputTokens',
    'thinkingTokens',
    'cacheReadInputTokens',
    'cacheCreationInputTokens',
    'cacheCreationEphemeral5mInputTokens',
    'cacheCreationEphemeral1hInputTokens',
    'maxOutputTokens',
})
AGY_TOKEN_KEYS = frozenset({'input_tokens', 'output_tokens', 'cache_read_tokens', 'thinking_tokens', 'total_tokens'})
MAX_SOURCE = 32 * 1024 * 1024
MAX_SPAN = 16 * 1024 * 1024


def tokens(value, *, forecast=False):
    keys(value, CATEGORIES, where='token_usage')
    for key, count in value.items():
        if count is None and not forecast:
            continue
        if type(count) is int and count > 2**63 - 1:
            raise HowHardError('token_usage: token count exceeds supported integer range')
        number(count, 'token_usage.' + key, nonnegative=True)
        if not forecast and type(count) is not int:
            raise HowHardError('token_usage: measured tokens must be integers or null')
    return value


def total(value):
    return sum(value.values()) if all(v is not None for v in value.values()) else None


def validate_duration_breakdown(seconds, active_seconds, queue_wait_seconds, where):
    if seconds is not None:
        seconds = number(seconds, f"{where}.seconds", nonnegative=True)
    if active_seconds is not None:
        active_seconds = number(active_seconds, f"{where}.active_seconds", nonnegative=True)
    if queue_wait_seconds is not None:
        queue_wait_seconds = number(queue_wait_seconds, f"{where}.queue_wait_seconds", nonnegative=True)
    if active_seconds is not None and queue_wait_seconds is not None:
        combined = active_seconds + queue_wait_seconds
        if seconds is None:
            seconds = combined
        elif abs(combined - seconds) > 1e-6:
            raise HowHardError(f"{where}: active_seconds + queue_wait_seconds must match seconds within 1e-6")
    elif seconds is not None:
        if active_seconds is not None and active_seconds - seconds > 1e-6:
            raise HowHardError(f"{where}.active_seconds: cannot exceed seconds")
        if queue_wait_seconds is not None and queue_wait_seconds - seconds > 1e-6:
            raise HowHardError(f"{where}.queue_wait_seconds: cannot exceed seconds")
    return seconds, active_seconds, queue_wait_seconds


def rate_card(value):
    keys(value, ['format', 'source', 'version', 'effective_at', 'provider', 'model', 'service_tier', 'basis', 'rates'], where='rate_card')
    if value['format'] != RATE_FORMAT or value['basis'] not in ('estimate', 'charge'):
        raise HowHardError('rate_card: unsupported format or basis')
    for key in ('source', 'version', 'provider', 'model'):
        text(value[key], 'rate_card.' + key)
    if value['service_tier'] is not None:
        text(value['service_tier'], 'rate_card.service_tier')
    try:
        if datetime.fromisoformat(value['effective_at']).utcoffset() is None:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise HowHardError('rate_card.effective_at: expected timezone-aware ISO timestamp') from exc
    keys(value['rates'], CATEGORIES, where='rate_card.rates')
    for key, amount in value['rates'].items():
        if amount is not None:
            number(amount, 'rate_card.rates.' + key, nonnegative=True)
    return value


def price(counts, card, *, by_kind=False):
    """Price token counts at a rate card; ``by_kind`` returns each kind's amount, not their sum."""
    rate_card(card)
    if any(counts[k] is None or (counts[k] != 0 and card['rates'][k] is None) for k in CATEGORIES):
        return None
    if by_kind:
        return {k: counts[k] * (card['rates'][k] or 0) / 1e6 for k in CATEGORIES}
    return sum(counts[k] * (card['rates'][k] or 0) for k in CATEGORIES) / 1e6


def usage_by_kind(usage):
    """Token counts by kind over a complete execution usage envelope; ``None`` otherwise."""
    if usage is None or usage['status'] != 'complete':
        return None
    return {k: sum(segment['tokens'][k] for segment in usage['segments']) for k in CATEGORIES}


def money(value, *, billed=False):
    if value is None:
        return
    keys(value, ['usd', 'source', 'version'], ['rate_card', 'authoritative', 'execution_id', 'receipt_id'], where='usage money')
    number(value['usd'], 'usage money.usd', nonnegative=True)
    text(value['source'], 'usage money.source')
    text(value['version'], 'usage money.version')
    if billed and (value.get('authoritative') is not True or not value.get('receipt_id') or not value.get('execution_id')):
        raise HowHardError('billed_cost: explicit authoritative execution receipt required')
    if not billed and any(k in value for k in ('authoritative', 'execution_id', 'receipt_id')):
        raise HowHardError('estimated_cost: billed receipt fields are not estimates')
    if billed:
        for k in ('receipt_id', 'execution_id'):
            text(value[k], 'billed_cost.' + k)
    if 'rate_card' in value:
        if billed:
            raise HowHardError('billed_cost: a rate card is an estimate, not a billed receipt')
        rate_card(value['rate_card'])


def validate(value):
    keys(value, ['format', 'execution_id', 'status', 'provenance', 'claims', 'segments'],
         ['seconds', 'active_seconds', 'queue_wait_seconds'], where='execution_usage')
    if any(k in value for k in ('seconds', 'active_seconds', 'queue_wait_seconds')):
        validate_duration_breakdown(
            value.get('seconds'), value.get('active_seconds'), value.get('queue_wait_seconds'), 'execution_usage'
        )
    if value['format'] != USAGE_FORMAT or value['status'] not in ('complete', 'partial', 'unavailable'):
        raise HowHardError('execution_usage: unsupported format or status')
    text(value['execution_id'], 'execution_usage.execution_id')
    p = value['provenance']
    keys(p, ['adapter', 'host_version', 'artifact_sha256', 'session_id', 'start', 'end', 'scope', 'coordinate_id'], ['baseline_sha256', 'agent_id', 'completed'], where='usage provenance')
    if p['adapter'] not in _USAGE_ADAPTERS or p['scope'] not in ('self', 'inclusive'):
        raise HowHardError('usage provenance: unsupported adapter or scope')
    _host_version(p['adapter'], p['host_version'], 'usage provenance.host_version')
    if 'agent_id' in p:
        text(p['agent_id'], 'usage provenance.agent_id')
    if 'baseline_sha256' in p and (not isinstance(p['baseline_sha256'], str) or len(p['baseline_sha256']) != 64 or any(c not in '0123456789abcdef' for c in p['baseline_sha256'])):
        raise HowHardError('usage provenance.baseline_sha256: invalid SHA-256')
    if 'completed' in p and type(p['completed']) is not bool:
        raise HowHardError('usage provenance.completed: expected explicit boolean')
    if value['status'] == 'complete' and p.get('completed') is not True:
        raise HowHardError('execution_usage: complete requires a completed source boundary')
    for key in ('session_id', 'coordinate_id'):
        text(p[key], 'usage provenance.' + key)
    if not isinstance(p['artifact_sha256'], str) or len(p['artifact_sha256']) != 64 or any(c not in '0123456789abcdef' for c in p['artifact_sha256']):
        raise HowHardError('usage provenance: invalid artifact hash')
    if any(type(p[k]) is not int or p[k] < 0 for k in ('start', 'end')) or p['end'] < p['start']:
        raise HowHardError('usage provenance: invalid byte span')
    if not isinstance(value['claims'], list) or not value['claims']:
        raise HowHardError('execution_usage.claims: explicit source claims required')
    for c in value['claims']:
        keys(c, ['session_id', 'start', 'end', 'coordinate_id'], where='usage claim')
        text(c['session_id'], 'usage claim.session_id')
        text(c['coordinate_id'], 'usage claim.coordinate_id')
        if type(c['start']) is not int or c['start'] < 0 or (c['end'] is not None and (type(c['end']) is not int or c['end'] <= c['start'])):
            raise HowHardError('usage claim: invalid exclusive span')
    expected_session = p['session_id'] + ':agent:' + p['agent_id'] if 'agent_id' in p else p['session_id']
    expected = dict(session_id=expected_session, start=p['start'], end=p['end'], coordinate_id=p['coordinate_id'])
    if value['claims'][0] != expected:
        raise HowHardError('execution_usage.claims: primary claim must match source provenance')
    if p['scope'] == 'self' and len(value['claims']) != 1:
        raise HowHardError('execution_usage.claims: self scope cannot claim child sessions')
    for claim in value['claims'][1:]:
        if claim['start'] != 0 or claim['end'] is not None or claim['coordinate_id'] != '*':
            raise HowHardError('execution_usage.claims: included child requires a whole-session claim')
    if not isinstance(value['segments'], list):
        raise HowHardError('execution_usage.segments: expected array')
    if value['status'] == 'complete' and not value['segments']:
        raise HowHardError('execution_usage: complete requires measured segments')
    seen, receipts = set(), set()
    for segment in value['segments']:
        keys(segment, ['source_id', 'provider', 'model', 'service_tier', 'tokens', 'estimated_cost', 'billed_cost'], ['reported_tokens'], where='usage segment')
        for key in ('source_id', 'provider', 'model'):
            text(segment[key], 'usage segment.' + key)
        if segment['source_id'] in seen:
            raise HowHardError('usage segment: duplicate source identity')
        seen.add(segment['source_id'])
        if segment['service_tier'] is not None:
            text(segment['service_tier'], 'usage segment.service_tier')
        tokens(segment['tokens'])
        if segment.get('reported_tokens') is not None and (type(segment['reported_tokens']) is not int or segment['reported_tokens'] < 0):
            raise HowHardError('usage segment.reported_tokens: expected nonnegative integer or null')
        if segment.get('reported_tokens') is not None and total(segment['tokens']) is not None and segment['reported_tokens'] != total(segment['tokens']):
            raise HowHardError('usage segment.reported_tokens: does not match token categories')
        if value['status'] == 'complete' and total(segment['tokens']) is None:
            raise HowHardError('execution_usage: complete requires every measured category')
        money(segment['estimated_cost'])
        money(segment['billed_cost'], billed=True)
        if segment['billed_cost'] is not None:
            receipt = segment['billed_cost']['source'], segment['billed_cost']['receipt_id']
            if receipt in receipts:
                raise HowHardError('billed_cost: duplicate authoritative receipt line identity')
            receipts.add(receipt)
        if segment['billed_cost'] is not None and segment['billed_cost']['execution_id'] != value['execution_id']:
            raise HowHardError('billed_cost.execution_id: receipt does not match execution')
        estimate = segment['estimated_cost']
        if estimate is not None and 'rate_card' in estimate:
            card = estimate['rate_card']
            if (card['provider'], card['model'], card['service_tier']) != (segment['provider'], segment['model'], segment['service_tier']) or estimate['source'] != card['source'] or estimate['version'] != card['version']:
                raise HowHardError('estimated_cost: rate-card identity/provenance mismatch')
            amount = price(segment['tokens'], card)
            if amount is None or abs(amount - estimate['usd']) > 1e-9:
                raise HowHardError('estimated_cost: rate-card amount does not match measured categories')
        if not p.get('completed') and segment['estimated_cost'] is not None:
            raise HowHardError('execution_usage: incomplete source boundary cannot claim complete estimate')
    return value


def duplicates(rows):
    """Check effective executions, so replacing an execution's own claims is permitted."""
    usages = []
    invalid = None
    for position, row in enumerate(rows):
        usage = row.get('execution_usage')
        if usage is None:
            continue
        try:
            validate(usage)
            if usage['execution_id'] != row['id']:
                raise HowHardError('execution_usage.execution_id: must identify the original observation')
        except HowHardError as exc:
            invalid = exc
            break
        usages.append((position, usage))

    # A duplicate in the valid prefix precedes an invalid later row. Keep the
    # earliest (new row, old owner, check kind), matching the old nested loops.
    errors = ('billed_cost: authoritative receipt already belongs to another execution',
              'execution_usage: source identity already belongs to another execution',
              'execution_usage: source span overlaps another execution')
    first = None

    def record(new, old, kind):
        nonlocal first
        candidate = (new, old, kind)
        if first is None or candidate < first:
            first = candidate

    bills, sources = {}, {}
    claims = {}
    for position, usage in usages:
        owner = usage['execution_id']
        bill_keys = {(segment['billed_cost']['source'], segment['billed_cost']['receipt_id'])
                     for segment in usage['segments'] if segment['billed_cost'] is not None}
        source_keys = {segment['source_id'] for segment in usage['segments']}
        for keys, index, kind in ((bill_keys, bills, 0), (source_keys, sources, 1)):
            for key in keys:
                previous = _other_owner(index.get(key, ()), owner)
                if previous is not None:
                    record(position, previous[0], kind)
            for key in keys:
                index[key] = _first_two_owners(index.get(key, ()), ((position, owner),))
        for claim in usage['claims']:
            claims.setdefault(claim['session_id'], {}).setdefault(claim['coordinate_id'], []).append(
                (position, owner, claim['start'], claim['end']))

    for coordinates in claims.values():
        names = sorted(coordinates)
        coordinate_index = _OwnerIndex(len(names))
        all_claims = sorted((position, owner, coordinate)
                            for coordinate, spans in coordinates.items()
                            for position, owner, _, _ in spans)
        name_to_index = {name: index for index, name in enumerate(names)}
        for position, owner, coordinate in all_claims:
            index = name_to_index[coordinate]
            candidates = _first_two_owners(coordinate_index.query(0, index),
                                           coordinate_index.query(index + 1, len(names)))
            previous = _other_owner(candidates, owner)
            if previous is not None:
                record(position, previous[0], 2)
            coordinate_index.set(index, _first_two_owners(coordinate_index.query(index, index + 1),
                                                          ((position, owner),)))

        for spans in coordinates.values():
            spans.sort(key=lambda span: span[2])
            positions = sorted({span[0] for span in spans})
            position_index = {position: index for index, position in enumerate(positions)}
            owner_index = _OwnerIndex(len(positions))
            active = {position: 0 for position in positions}
            ends = []
            for serial, (position, owner, start, end) in enumerate(spans):
                while ends and ends[0][0] <= start:
                    _, _, expired = heapq.heappop(ends)
                    active[expired] -= 1
                    if not active[expired]:
                        owner_index.set(position_index[expired], ())
                previous = _other_owner(owner_index.all(), owner)
                if previous is not None:
                    record(max(position, previous[0]), min(position, previous[0]), 2)
                active[position] += 1
                owner_index.set(position_index[position], ((position, owner),))
                if end is not None:
                    heapq.heappush(ends, (end, serial, position))

    if first is not None:
        raise HowHardError(errors[first[2]])
    if invalid is not None:
        raise invalid


def _first_two_owners(*groups):
    """Keep the first two distinct execution IDs in row order."""
    candidates = sorted((item for group in groups for item in group), key=lambda item: item[0])
    result = []
    for item in candidates:
        if all(item[1] != earlier[1] for earlier in result):
            result.append(item)
            if len(result) == 2:
                break
    return tuple(result)


def _other_owner(candidates, owner):
    return next((item for item in candidates if item[1] != owner), None)


class _OwnerIndex:
    """Segment tree of the first two distinct owners over index ranges."""

    def __init__(self, length):
        self.length = length
        self.width = 1 << (length - 1).bit_length()
        self.nodes = [()] * (2 * self.width)

    def set(self, index, value):
        node = self.width + index
        self.nodes[node] = value
        while node > 1:
            node //= 2
            self.nodes[node] = _first_two_owners(self.nodes[2 * node], self.nodes[2 * node + 1])

    def query(self, start, stop):
        start += self.width
        stop += self.width
        found = ()
        while start < stop:
            if start & 1:
                found = _first_two_owners(found, self.nodes[start])
                start += 1
            if stop & 1:
                stop -= 1
                found = _first_two_owners(found, self.nodes[stop])
            start //= 2
            stop //= 2
        return found

    def all(self):
        return self.nodes[1]


def _host_version(adapter, value, where):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise HowHardError(where + ': expected a non-empty trimmed string')
    if value in UNSUPPORTED_HOSTS.get(adapter, ()):
        raise HowHardError(where + ': unsupported host/schema combination')
    return value


def _check_token_keys(u, allowed, where):
    if not isinstance(u, dict):
        raise HowHardError(where + ': expected usage object')
    unknown = sorted(k for k in u if 'token' in k.lower() and k not in allowed)
    if unknown:
        raise HowHardError(f"{where}: unsupported token field(s) {', '.join(unknown)}")


def _count(value, key, default=None):
    if not isinstance(value, dict):
        raise HowHardError('source usage: expected object')
    count = value.get(key, default)
    if count is not None and (type(count) is not int or count < 0 or count > 2**63 - 1):
        raise HowHardError('source usage.' + key + ': expected nonnegative integer')
    return count


def _codex(u):
    _check_token_keys(u, CODEX_TOKEN_KEYS, 'Codex usage')
    inp, cached, out = (_count(u, k) for k in ('input_tokens', 'cached_input_tokens', 'output_tokens'))
    writes = _count(u, 'cache_write_input_tokens', 0)
    if inp is not None and cached is not None and ((cached + writes if writes is not None else cached) > inp):
        raise HowHardError('Codex cached input exceeds inclusive input')
    reasoning = _count(u, 'reasoning_output_tokens', 0)
    if out is not None and reasoning is not None and reasoning > out:
        raise HowHardError('Codex reasoning exceeds inclusive output')
    return dict(input=None if inp is None or cached is None or writes is None else inp - cached - writes,
                output=out, cache_read=cached, cache_write=writes, cache_write_5m=0, cache_write_1h=0)


def _codex_total(u):
    inp, out = _count(u, 'input_tokens'), _count(u, 'output_tokens')
    count = _count(u, 'total_tokens')
    if count is not None and inp is not None and out is not None and count != inp + out:
        raise HowHardError('Codex total_tokens: does not match inclusive input/output')
    return count if count is not None else inp + out if inp is not None and out is not None else None


def _claude(u, *, sdk=False):
    if sdk:
        _check_token_keys(u, CLAUDE_SDK_TOKEN_KEYS, 'Claude usage')
        inp, out, read, write = (_count(u, k) for k in ('inputTokens', 'outputTokens', 'cacheReadInputTokens', 'cacheCreationInputTokens'))
        thinking = _count(u, 'thinkingTokens')
        if out is not None and thinking is not None and thinking > out:
            raise HowHardError('Claude thinkingTokens exceed inclusive outputTokens')
        ttl_keys = ('cacheCreationEphemeral5mInputTokens', 'cacheCreationEphemeral1hInputTokens')
        if any(k in u for k in ttl_keys):
            five, hour = (_count(u, k) for k in ttl_keys)
            if write is None or five is None or hour is None or five + hour > write:
                raise HowHardError('Claude cache TTL counts exceed or lack total')
            write -= five + hour
        else:
            five, hour = 0, 0
    else:
        _check_token_keys(u, CLAUDE_SESSION_TOKEN_KEYS, 'Claude usage')
        inp, out, read, write = (_count(u, k) for k in ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
        if u.get('output_tokens_details') is not None:
            details = u['output_tokens_details']
            _check_token_keys(details, frozenset({'thinking_tokens'}), 'Claude output_tokens_details')
            thinking = _count(details, 'thinking_tokens')
            if out is not None and thinking is not None and thinking > out:
                raise HowHardError('Claude thinking_tokens exceed inclusive output_tokens')
        ttl = u.get('cache_creation')
        if ttl is not None:
            keys(ttl, ['ephemeral_5m_input_tokens', 'ephemeral_1h_input_tokens'], where='Claude cache creation')
            five, hour = (_count(ttl, k) for k in ('ephemeral_5m_input_tokens', 'ephemeral_1h_input_tokens'))
            if write is None or five is None or hour is None or five + hour > write:
                raise HowHardError('Claude cache TTL counts exceed or lack total')
            write -= five + hour
        else:
            five, hour = 0, 0
    return dict(input=inp, output=out, cache_read=read, cache_write=write, cache_write_5m=five, cache_write_1h=hour)


def _agy_int(value, key, where, *, optional=False):
    count = value.get(key)
    if count is None and optional:
        return None
    if type(count) is not int or count < 0 or count > 2**63 - 1:
        raise HowHardError(where + '.' + key + ': expected nonnegative integer')
    return count


def _agy(u, where):
    """Antigravity counts: input excludes cache reads; output includes thinking."""
    _check_token_keys(u, AGY_TOKEN_KEYS, where)
    inp, out, read = (_agy_int(u, k, where) for k in ('input_tokens', 'output_tokens', 'cache_read_tokens'))
    thinking = _agy_int(u, 'thinking_tokens', where, optional=True) or 0
    if thinking > out:
        raise HowHardError(where + ': thinking_tokens exceed inclusive output_tokens')
    reported = _agy_int(u, 'total_tokens', where, optional=True)
    if reported is not None and reported != inp + out:
        raise HowHardError(where + ': total_tokens does not match input_tokens + output_tokens')
    return dict(input=inp, output=out, cache_read=read, cache_write=0, cache_write_5m=0, cache_write_1h=0)


def _agy_model(reported, model, where):
    """Accept the bare Antigravity slug for a manifest model optionally namespaced ``agy/`` or ``agy:``."""
    names = {model} | {model[len(prefix):] for prefix in ('agy/', 'agy:') if model.startswith(prefix)}
    if reported not in names:
        raise HowHardError(where + ': model does not match manifest model')


class UsageAdapter(abc.ABC):
    """Pluggable execution-usage parser for a backend artifact format."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Canonical adapter identifier recorded in manifests and envelopes."""

    @property
    def cost_source(self) -> str | None:
        """Client cost-estimate provenance label; defaults to ``self.name``."""
        return None

    @property
    def supports_shared_parent_agents(self) -> bool:
        """Whether manifests may declare ``included_agents`` for shared-parent sidechains."""
        return False

    def validate_manifest(self, manifest) -> None:
        """Validate adapter-specific manifest invariants before parsing events."""

    def parse_baseline(self, baseline, session):
        """Validate and normalize an optional starting cumulative baseline.

        Return ``None`` when the adapter ignores baselines; otherwise return
        adapter-specific state passed to :meth:`parse_events` (which also
        records ``provenance.baseline_sha256``).
        """
        return None

    @abc.abstractmethod
    def parse_events(self, events, manifest, baseline_state):
        """Parse bounded JSONL event dicts into ``(records, terminal, has_gap)``.

        Each record is a 6-tuple
        ``(ident, model, service_tier, counts, client_estimate_usd, reported_tokens)``.
        """


class CodexExecAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'codex-exec-v1'

    def parse_events(self, events, manifest, baseline_state):
        session, start = manifest['session_id'], manifest['start']
        records, terminal = [], False
        for event in events:
            if event.get('type') == 'thread.started' and event.get('thread_id') != session:
                raise HowHardError('Codex source session identity mismatch')
            if event.get('type') == 'turn.completed':
                u = event.get('usage')
                if not isinstance(u, dict):
                    raise HowHardError('Codex completed turn lacks usage')
                records.append((str(start) + ':' + str(len(records)), manifest['model'], manifest['service_tier'], _codex(u), None, _codex_total(u)))
                terminal = True
            elif event.get('type') in ('turn.started', 'turn.failed', 'error'):
                terminal = False
        return records, terminal, False


class CodexSessionAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'codex-session-v1'

    def parse_baseline(self, baseline, session):
        if not isinstance(baseline, dict):
            raise HowHardError('Codex baseline: expected measured cumulative starting usage')
        _codex(baseline)
        return baseline

    def parse_events(self, events, manifest, baseline_state):
        session, start = manifest['session_id'], manifest['start']
        records, terminal, seen, previous, seen_gap = [], False, {}, baseline_state, False
        for event in events:
            p = event.get('payload', {})
            if not isinstance(p, dict):
                raise HowHardError('Codex transcript: invalid payload object')
            if event.get('type') == 'session_meta' and p.get('id') != session:
                raise HowHardError('Codex source session identity mismatch')
            if event.get('type') == 'event_msg' and p.get('type') == 'token_count':
                info = p.get('info')
                if info is None:
                    seen_gap = True
                    continue
                if not isinstance(info, dict) or not isinstance(info.get('total_token_usage'), dict) or not isinstance(info.get('last_token_usage'), dict):
                    raise HowHardError('Codex transcript: unsupported token_count schema')
                if info.get('last_usage_includes_reasoning') is False:
                    raise HowHardError('Codex transcript: last_usage_includes_reasoning=false is unsupported')
                current = info['total_token_usage']
                _check_token_keys(current, CODEX_TOKEN_KEYS, 'Codex usage')
                identity = json.dumps(current, sort_keys=True)
                if identity in seen:
                    continue
                if previous is not None and any(_count(current, k, 0) is not None and _count(previous, k, 0) is not None and current.get(k, 0) < previous.get(k, 0) for k in ('input_tokens', 'output_tokens')):
                    raise HowHardError('Codex cumulative usage reset; split at reset with explicit ownership')
                if previous is not None or start == 0:
                    for k in ('input_tokens', 'cached_input_tokens', 'cache_write_input_tokens', 'output_tokens'):
                        now, before, last = (_count(d, k, 0) for d in (current, previous if previous is not None else {}, info['last_token_usage']))
                        if None in (now, before, last) or now - before != last:
                            seen_gap = True
                else:
                    seen_gap = True  # A resumed span needs its measured cumulative starting point.
                previous = current
                seen[identity] = True
                stamp = text(event.get('timestamp'), 'Codex token_count timestamp')
                records.append((stamp + ':' + hashlib.sha256(identity.encode()).hexdigest(), manifest['model'], manifest['service_tier'], _codex(info['last_token_usage']), None, _codex_total(info['last_token_usage'])))
                terminal = False
            if event.get('type') == 'event_msg' and p.get('type') == 'task_complete':
                terminal = True
            elif event.get('type') == 'event_msg' and p.get('type') in ('task_started', 'turn_aborted'):
                terminal = False
        return records, terminal, seen_gap


class ClaudeSdkAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'claude-sdk-v1'

    @property
    def cost_source(self) -> str:
        return 'claude-client'

    @property
    def supports_shared_parent_agents(self) -> bool:
        return True

    def validate_manifest(self, manifest) -> None:
        if manifest['scope'] != 'inclusive':
            raise HowHardError('Claude SDK result modelUsage is child-inclusive; declare inclusive scope')
        if 'included_sessions' not in manifest:
            raise HowHardError('Claude inclusive result requires explicit included_sessions (empty only when no children ran)')

    def parse_baseline(self, baseline, session):
        keys(baseline, ['session_id', 'modelUsage'], where='Claude baseline')
        if baseline['session_id'] != session or not isinstance(baseline['modelUsage'], dict):
            raise HowHardError('Claude baseline: same-session measured starting totals required')
        return baseline

    def parse_events(self, events, manifest, baseline_state):
        session, baseline = manifest['session_id'], baseline_state
        records, terminal = [], False
        for event in events:
            if event.get('type') != 'result':
                continue
            if event.get('session_id') != session:
                raise HowHardError('Claude result session identity mismatch')
            if records:
                raise HowHardError('Claude result: one bounded invocation result required; do not sum resume totals')
            models = event.get('modelUsage')
            if not isinstance(models, dict) or not models:
                raise HowHardError('Claude result: modelUsage required')
            aggregate = event.get('total_cost_usd')
            if aggregate is not None:
                aggregate = number(aggregate, 'Claude result.total_cost_usd', nonnegative=True)
                costs = []
                for u in models.values():
                    if not isinstance(u, dict):
                        raise HowHardError('Claude result: invalid model usage')
                    if u.get('costUSD') is not None:
                        costs.append(number(u['costUSD'], 'Claude model estimated cost', nonnegative=True))
                if len(costs) == len(models) and abs(sum(costs) - aggregate) > max(1e-8, aggregate * 1e-9):
                    raise HowHardError('Claude result: aggregate client cost contradicts model breakdown; unsupported fee/cost scope')
            if baseline is None:
                terminal = False
                continue  # Cumulative totals with unknown starting point are not invocation usage.
            if set(baseline['modelUsage']) - set(models):
                raise HowHardError('Claude cumulative usage reset: baseline model missing')
            for model, u in models.items():
                if not isinstance(u, dict):
                    raise HowHardError('Claude result: invalid model usage')
                estimate = u.get('costUSD')
                if estimate is not None:
                    number(estimate, 'Claude result estimated cost', nonnegative=True)
                counts = _claude(u, sdk=True)
                prior = baseline['modelUsage'].get(model)
                if prior is not None:
                    before = _claude(prior, sdk=True)
                    for key in CATEGORIES:
                        if counts[key] is None or before[key] is None:
                            counts[key] = None
                        else:
                            counts[key] -= before[key]
                            if counts[key] < 0:
                                raise HowHardError('Claude cumulative usage reset; split execution at reset')
                    if estimate is not None:
                        if prior.get('costUSD') is None:
                            estimate = None
                        else:
                            number(prior['costUSD'], 'Claude baseline estimated cost', nonnegative=True)
                            estimate -= prior['costUSD']
                            if estimate < 0:
                                raise HowHardError('Claude cumulative cost reset; split execution at reset')
                result_id = text(event.get('uuid'), 'Claude result UUID')
                records.append((result_id + ':' + model, model, manifest['service_tier'], counts, estimate, total(counts)))
            # Never replay cumulative restored spend as a fresh invocation's estimate.
            if event.get('num_turns') is not None and type(event['num_turns']) is not int:
                raise HowHardError('Claude result: invalid turn count')
            if type(event.get('is_error')) is not bool:
                raise HowHardError('Claude result.is_error: explicit boolean required')
            subtype = event.get('subtype')
            terminal = subtype in ('success', 'error_max_turns', 'error_max_budget_usd')
            if terminal and event.get('is_error', False) != (subtype != 'success'):
                raise HowHardError('Claude result: contradictory terminal failure metadata')
        return records, terminal, False


class ClaudeSessionAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'claude-session-v1'

    def parse_events(self, events, manifest, baseline_state):
        session = manifest['session_id']
        records, terminal, seen = [], False, {}
        for event in events:
            if event.get('type') != 'assistant':
                continue
            if event.get('sessionId') != session or event.get('isSidechain', False) != ('agent_id' in manifest) or ('agent_id' in manifest and event.get('agentId') != manifest['agent_id']):
                raise HowHardError('Claude transcript: session/child scope mismatch')
            msg = event.get('message')
            if not isinstance(msg, dict) or not isinstance(msg.get('usage'), dict):
                raise HowHardError('Claude transcript: unsupported assistant usage schema')
            ident = text(msg.get('id'), 'Claude message ID')
            counts = _claude(msg['usage'])
            normalized = (ident, text(msg.get('model'), 'Claude message model'), msg['usage'].get('service_tier', manifest['service_tier']), counts, None, total(counts))
            if ident in seen:
                # Streaming records can revise usage for the same assistant message.
                records[seen[ident]] = normalized
            else:
                seen[ident] = len(records)
                records.append(normalized)
            terminal = msg.get('stop_reason') == 'end_turn'
        return records, terminal, False


class AgyPrintAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'agy-print-v1'

    def parse_baseline(self, baseline, session):
        keys(baseline, ['conversation_id', 'usage'], where='Antigravity baseline')
        if baseline['conversation_id'] != session or not isinstance(baseline['usage'], dict):
            raise HowHardError('Antigravity baseline: same-conversation measured starting usage required')
        return _agy(baseline['usage'], 'Antigravity baseline.usage') if baseline['usage'] else dict.fromkeys(CATEGORIES, 0)

    def parse_events(self, events, manifest, baseline_state):
        session, start, prior = manifest['session_id'], manifest['start'], baseline_state
        records, terminal, agy_init, agy_results = [], False, False, 0
        for event in events:
            kind = event.get('event')
            if not isinstance(kind, str):
                raise HowHardError('Antigravity stream: event type required')
            if kind == 'init':
                if event.get('conversation_id') != session or not isinstance(event.get('init'), dict):
                    raise HowHardError('Antigravity init: conversation identity mismatch')
                reported_model = event['init'].get('model')
                if reported_model is not None:
                    _agy_model(text(reported_model, 'Antigravity init.model'), manifest['model'], 'Antigravity init')
                agy_init = True
            elif kind == 'step_update':
                update = event.get('step_update')
                if not isinstance(update, dict) or (update.get('conversation_id') is not None and update['conversation_id'] != session):
                    raise HowHardError('Antigravity step_update: conversation identity mismatch')
                terminal = False
            elif kind == 'result':
                res = event.get('result')
                if not isinstance(res, dict) or res.get('conversation_id') != session:
                    raise HowHardError('Antigravity result: conversation identity mismatch')
                agy_results += 1
                if agy_results > 1:
                    raise HowHardError('Antigravity result: one bounded invocation result required; do not sum cumulative session totals')
                turns = res.get('num_turns')
                if turns is not None and (type(turns) is not int or turns < 0):
                    raise HowHardError('Antigravity result.num_turns: expected nonnegative integer')
                current = _agy(res.get('usage'), 'Antigravity result.usage')
                if prior is None:
                    if start != 0 or not agy_init or turns != 1:
                        terminal = False
                        continue  # Cumulative totals from an unverified starting point are not invocation usage.
                else:
                    current = {k: current[k] - prior[k] for k in CATEGORIES}
                    if any(v < 0 for v in current.values()):
                        raise HowHardError('Antigravity cumulative usage reset; split execution at reset')
                records.append((str(start) + ':result', manifest['model'], manifest['service_tier'], current, None, total(current)))
                terminal = res.get('status') == 'SUCCESS'
        return records, terminal, False


class AgyTranscriptAdapter(UsageAdapter):
    @property
    def name(self) -> str:
        return 'agy-transcript-v1'

    def parse_events(self, events, manifest, baseline_state):
        records, terminal, seen, agy_steps, agy_indices = [], False, {}, {}, set()
        for event in events:
            kind, index = event.get('type'), event.get('step_index')
            if not isinstance(kind, str) or type(index) is not int or index < 0:
                raise HowHardError('Antigravity transcript: step type and nonnegative step_index required')
            if agy_indices and index < max(agy_indices) and index not in agy_indices:
                raise HowHardError('Antigravity transcript: step_index out of order')
            agy_indices.add(index)
            if kind != 'PLANNER_RESPONSE':
                continue
            _agy_model(text(event.get('model'), 'Antigravity step model'), manifest['model'], 'Antigravity step')
            step_status = text(event.get('status'), 'Antigravity step status')
            current = _agy(event, 'Antigravity step')
            ident = 'step-' + str(index)
            normalized = (ident, manifest['model'], manifest['service_tier'], current, None, total(current))
            if ident in seen:
                # A step can be rewritten as it progresses; keep its latest record.
                records[seen[ident]] = normalized
            else:
                seen[ident] = len(records)
                records.append(normalized)
            agy_steps[index] = step_status
            terminal = bool(records) and all(v == 'DONE' for v in agy_steps.values())
        return records, terminal, False


_USAGE_ADAPTERS: dict[str, UsageAdapter] = {}


def register_usage_adapter(adapter: UsageAdapter) -> None:
    """Register or replace a :class:`UsageAdapter` by its canonical name."""
    if not isinstance(adapter, UsageAdapter):
        raise HowHardError('usage adapter: expected a UsageAdapter instance')
    name = text(adapter.name, 'usage adapter.name')
    _USAGE_ADAPTERS[name] = adapter


def unregister_usage_adapter(name: str) -> None:
    """Remove a registered :class:`UsageAdapter` if present."""
    _USAGE_ADAPTERS.pop(name, None)


def get_usage_adapter(name: str) -> UsageAdapter:
    """Look up a registered :class:`UsageAdapter` by canonical name."""
    if name not in _USAGE_ADAPTERS:
        raise HowHardError(f'usage adapter: unsupported adapter {name!r}')
    return _USAGE_ADAPTERS[name]


def registered_usage_adapters() -> tuple[str, ...]:
    """Return canonical names of all currently registered usage adapters."""
    return tuple(_USAGE_ADAPTERS)


for _builtin_adapter in (
    CodexExecAdapter(),
    CodexSessionAdapter(),
    ClaudeSdkAdapter(),
    ClaudeSessionAdapter(),
    AgyPrintAdapter(),
    AgyTranscriptAdapter(),
):
    register_usage_adapter(_builtin_adapter)


def collect(manifest):
    keys(manifest, ['format', 'execution_id', 'host_version', 'adapter', 'source', 'session_id', 'scope', 'start', 'end', 'completed', 'provider', 'model', 'service_tier'],
         ['included_sessions', 'included_agents', 'rate_card', 'baseline', 'coordinate_id', 'agent_id', 'seconds', 'active_seconds', 'queue_wait_seconds'], where='usage manifest')
    duration_fields = any(k in manifest for k in ('seconds', 'active_seconds', 'queue_wait_seconds'))
    if duration_fields:
        derived_seconds, derived_active, derived_queue = validate_duration_breakdown(
            manifest.get('seconds'), manifest.get('active_seconds'), manifest.get('queue_wait_seconds'), 'usage manifest'
        )
    if manifest['format'] != 'howhard-usage-manifest-v1' or manifest['adapter'] not in _USAGE_ADAPTERS:
        raise HowHardError('usage manifest: unsupported format/adapter')
    _host_version(manifest['adapter'], manifest['host_version'], 'usage manifest.host_version')
    if type(manifest['completed']) is not bool or manifest['scope'] not in ('self', 'inclusive'):
        raise HowHardError('usage manifest: explicit completion and scope required')
    for key in ('execution_id', 'provider', 'model', 'session_id'):
        text(manifest[key], 'usage manifest.' + key)
    for key in ('agent_id', 'coordinate_id', 'service_tier'):
        if key in manifest and manifest[key] is not None:
            text(manifest[key], 'usage manifest.' + key)
    if ('agent_id' in manifest and manifest['agent_id'] is None) or ('coordinate_id' in manifest and manifest['coordinate_id'] is None):
        raise HowHardError('usage manifest: agent_id/coordinate_id must be explicit nonempty identities')
    start, end = manifest['start'], manifest['end']
    if type(start) is not int or type(end) is not int or start < 0 or end <= start or end - start > MAX_SPAN:
        raise HowHardError('usage manifest: invalid or oversized byte span')
    path = Path(text(manifest['source'], 'usage manifest.source'))
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise HowHardError('usage source: bounded regular file required')
        # Nonblocking open plus fstat also closes a regular-file-to-FIFO replacement race.
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise HowHardError('usage source: bounded regular file required')
            if not path.is_file() or handle.seek(0, 2) > MAX_SOURCE or handle.tell() < end:
                raise HowHardError('usage source: unavailable span or oversized artifact')
            if start:
                handle.seek(start - 1)
                if handle.read(1) != b'\n':
                    raise HowHardError('usage span: start must be a complete record boundary')
            handle.seek(start)
            blob = handle.read(end - start)
            if len(blob) != end - start:
                raise HowHardError('usage source: source changed during bounded read')
    except OSError as exc:
        raise HowHardError('usage source: read failed; outcome remains independently durable') from exc
    if not blob.endswith(b'\n'):
        raise HowHardError('usage span: end must be a complete record boundary')
    try:
        events = [json.loads(line) for line in blob.splitlines()]
    except (ValueError, UnicodeError) as exc:
        raise HowHardError('usage source: invalid JSON records') from exc
    if any(not isinstance(e, dict) for e in events):
        raise HowHardError('usage source: expected event objects')
    adapter, session = manifest['adapter'], manifest['session_id']
    impl = _USAGE_ADAPTERS[adapter]
    text(session, 'usage session_id')
    impl.validate_manifest(manifest)
    children = manifest.get('included_sessions', [])
    if not isinstance(children, list) or any(not isinstance(s, str) or not s or s == session for s in children) or len(set(children)) != len(children):
        raise HowHardError('usage manifest.included_sessions: distinct child session IDs required')
    agents = manifest.get('included_agents', [])
    if not isinstance(agents, list) or any(not isinstance(a, str) or not a for a in agents) or len(set(agents)) != len(agents):
        raise HowHardError('usage manifest.included_agents: distinct actual Claude agent IDs required')
    if agents and not impl.supports_shared_parent_agents:
        raise HowHardError('usage manifest.included_agents: only Claude SDK inclusive results support shared-parent agents')
    if (children or agents) and manifest['scope'] != 'inclusive':
        raise HowHardError('usage manifest: child claims require inclusive scope')
    # Coordinates must identify a single append-only artifact across captures. Without
    # host binding, cross-source same-session claims are conservatively incompatible.
    coordinate = manifest.get('coordinate_id', str(path.resolve()) + ':' + adapter)
    source_session = session + ':agent:' + manifest['agent_id'] if 'agent_id' in manifest else session
    claims = [{'session_id': source_session, 'start': start, 'end': end, 'coordinate_id': coordinate}] + [{'session_id': s, 'start': 0, 'end': None, 'coordinate_id': '*'} for s in children] + [{'session_id': session + ':agent:' + a, 'start': 0, 'end': None, 'coordinate_id': '*'} for a in agents]
    result = dict(format=USAGE_FORMAT, execution_id=manifest['execution_id'], status='unavailable',
                  provenance={k: manifest[k] for k in ('adapter', 'host_version', 'session_id', 'start', 'end', 'scope')}, claims=claims, segments=[])
    if duration_fields:
        if derived_seconds is not None or 'seconds' in manifest:
            result['seconds'] = derived_seconds
        if 'active_seconds' in manifest:
            result['active_seconds'] = derived_active
        if 'queue_wait_seconds' in manifest:
            result['queue_wait_seconds'] = derived_queue
    result['provenance']['coordinate_id'] = coordinate
    if 'agent_id' in manifest:
        result['provenance']['agent_id'] = manifest['agent_id']
    result['provenance']['artifact_sha256'] = hashlib.sha256(blob).hexdigest()
    baseline = manifest.get('baseline')
    baseline_state = None
    if baseline is not None:
        baseline_state = impl.parse_baseline(baseline, session)
        if baseline_state is not None:
            result['provenance']['baseline_sha256'] = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
    records, terminal, has_gap = impl.parse_events(events, manifest, baseline_state)
    result['provenance']['completed'] = bool(records) and terminal and manifest['completed'] and not has_gap
    complete = bool(records) and terminal and manifest['completed'] and not has_gap and all(total(r[3]) is not None for r in records)
    result['status'] = 'complete' if complete else 'partial' if records else 'unavailable'
    for ident, model, tier, counts, estimate, reported in records:
        segment = dict(source_id=source_session + ':' + adapter + ':' + ident, provider=manifest['provider'], model=model,
                       service_tier=tier, tokens=counts, reported_tokens=reported, estimated_cost=None, billed_cost=None)
        if result['provenance']['completed'] and estimate is not None:
            segment['estimated_cost'] = dict(usd=estimate, source=impl.cost_source or adapter, version=manifest['host_version'])
        card = manifest.get('rate_card')
        if card is not None:
            rate_card(card)
            if (card['provider'], card['model'], card['service_tier']) != (segment['provider'], model, tier):
                raise HowHardError('rate_card: source provider/model/tier mismatch')
            amount = price(counts, card)
            if result['provenance']['completed'] and amount is not None:
                segment['estimated_cost'] = dict(usd=amount, source=card['source'], version=card['version'], rate_card=deepcopy(card))
        result['segments'].append(segment)
    return validate(result)


def summary(rows):
    """Separate money bases and coverage without turning missing measurements into zero."""
    result = {"runs": len(rows), "statuses": {s: 0 for s in ("complete", "partial", "unavailable", "missing")},
              "tokens": {k: {"known": 0, "unknown_segments": 0, "unknown_runs": 0} for k in CATEGORIES}}
    for field in ("estimated_cost", "billed_cost"):
        known, unknown = 0.0, 0
        for row in rows:
            usage = row.get('execution_usage')
            if not usage or not usage['segments']:
                unknown += 1
                continue
            amounts = [s[field] for s in usage['segments']]
            known += sum(v['usd'] for v in amounts if v is not None)
            unknown += int(any(v is None for v in amounts) or (field == 'estimated_cost' and not usage['provenance'].get('completed')))
        result[field] = dict(known_usd=known, unknown_runs=unknown, total_usd=known if not unknown else None)
    for row in rows:
        usage = row.get('execution_usage')
        result['statuses'][usage['status'] if usage else 'missing'] += 1
        for key in CATEGORIES:
            if not usage or not usage['segments'] or not usage['provenance'].get('completed') or any(s['tokens'][key] is None for s in usage['segments']):
                result['tokens'][key]['unknown_runs'] += 1
        for segment in usage['segments'] if usage else []:
            for key, count in segment['tokens'].items():
                if count is None:
                    result['tokens'][key]['unknown_segments'] += 1
                else:
                    result['tokens'][key]['known'] += count
    for category in result['tokens'].values():
        category['total'] = category['known'] if not category['unknown_runs'] else None
    result['duration'] = {}
    for field in ('seconds', 'active_seconds', 'queue_wait_seconds'):
        known = sum(float(u[field]) for r in rows if (u := r.get('execution_usage')) and u.get(field) is not None)
        unknown = sum(1 for r in rows if not (u := r.get('execution_usage')) or u.get(field) is None)
        result['duration'][field] = dict(known_seconds=known, unknown_runs=unknown, total_seconds=known if not unknown else None)
    return result
