"""Equivalence and counted work at the public duplicate-usage boundary."""

from copy import deepcopy
import random

from howhard.accounting import CATEGORIES, duplicates, validate
from howhard.validation import HowHardError


def usage(owner, *, source=None, bill=None, session=None, coordinate="file", start=0,
          end=10, extra_claims=()):
    session = session or owner
    segment = {"source_id": source or owner, "provider": "test", "model": "test",
               "service_tier": None, "tokens": {key: 0 for key in CATEGORIES},
               "estimated_cost": None, "billed_cost": None}
    if bill is not None:
        segment["billed_cost"] = {"usd": 0, "source": "invoice", "version": "1",
                                   "authoritative": True, "execution_id": owner,
                                   "receipt_id": bill}
    claim = {"session_id": session, "coordinate_id": coordinate,
             "start": start, "end": end}
    return {"format": "howhard-execution-usage-v1", "execution_id": owner,
            "status": "complete", "provenance": {
                "adapter": "codex-exec-v1", "host_version": "test",
                "artifact_sha256": "0" * 64, "session_id": session,
                "start": start, "end": end if end is not None else start,
                "scope": "inclusive" if extra_claims else "self",
                "coordinate_id": coordinate, "completed": True},
            "claims": [claim, *extra_claims], "segments": [segment]}


def old_duplicates(rows):
    """The pre-index check, retained as a test oracle for order and error text."""
    owners = []
    for row in rows:
        current = row.get("execution_usage")
        if current is None:
            continue
        validate(current)
        if current["execution_id"] != row["id"]:
            raise HowHardError("execution_usage.execution_id: must identify the original observation")
        for old, _ in owners:
            if current["execution_id"] == old["execution_id"]:
                continue
            bills = {(s["billed_cost"]["source"], s["billed_cost"]["receipt_id"])
                     for s in current["segments"] if s["billed_cost"] is not None}
            old_bills = {(s["billed_cost"]["source"], s["billed_cost"]["receipt_id"])
                         for s in old["segments"] if s["billed_cost"] is not None}
            if bills & old_bills:
                raise HowHardError("billed_cost: authoritative receipt already belongs to another execution")
            if any(a["source_id"] == b["source_id"] for a in current["segments"] for b in old["segments"]):
                raise HowHardError("execution_usage: source identity already belongs to another execution")
            for a in current["claims"]:
                for b in old["claims"]:
                    if a["session_id"] == b["session_id"] and (a["coordinate_id"] != b["coordinate_id"] or
                            ((a["end"] is None or b["start"] < a["end"]) and
                             (b["end"] is None or a["start"] < b["end"]))):
                        raise HowHardError("execution_usage: source span overlaps another execution")
        owners.append((current, row["id"]))


def verdict(check, rows):
    try:
        check(rows)
    except HowHardError as exc:
        return str(exc)
    return None


def test_duplicate_index_matches_old_errors_on_seeded_and_boundary_histories():
    cases = []
    for seed in range(80):
        rng = random.Random(seed)
        rows = []
        for index in range(rng.randrange(2, 28)):
            owner = rng.choice([f"execution-{n}" for n in range(5)])
            current = usage(owner, source=f"source-{rng.randrange(13)}",
                            bill=rng.choice([None, None, "receipt-0", "receipt-1"]),
                            session=f"session-{rng.randrange(5)}",
                            coordinate=rng.choice(["file-a", "file-b"]),
                            start=rng.randrange(0, 8) * 10,
                            end=100)
            rows.append({"id": owner, "execution_usage": current})
        cases.append(rows)
    for seed in range(80):
        rng = random.Random(seed + 1000)
        rows = []
        for index in range(rng.randrange(4, 26)):
            owner = f"execution-{index}"
            child = ({"session_id": f"child-{index}", "coordinate_id": "*",
                      "start": 0, "end": None},) if index % 4 == 0 else ()
            current = usage(owner, source=f"source-{index}-0", bill=f"receipt-{index}-0",
                            session="shared", coordinate="file", start=index * 10,
                            end=index * 10 + 10, extra_claims=child)
            for part in range(1, rng.randrange(2, 6)):
                segment = deepcopy(current["segments"][0])
                segment["source_id"] = f"source-{index}-{part}"
                segment["billed_cost"]["receipt_id"] = f"receipt-{index}-{part}"
                current["segments"].append(segment)
            rows.append({"id": owner, "execution_usage": current})
        target = rng.randrange(len(rows))
        final = usage("last", source="last", session="last")
        mode = seed % 4
        if mode == 0:
            final["segments"][0]["source_id"] = rows[target]["execution_usage"]["segments"][-1]["source_id"]
        elif mode == 1:
            final["segments"][0]["billed_cost"] = deepcopy(rows[target]["execution_usage"]["segments"][-1]["billed_cost"])
            final["segments"][0]["billed_cost"]["execution_id"] = "last"
        elif mode == 2:
            final["provenance"]["session_id"] = "shared"
            final["provenance"]["coordinate_id"] = "file"
            final["provenance"]["start"] = target * 10 + 5
            final["provenance"]["end"] = target * 10 + 15
            final["claims"][0] = {"session_id": "shared", "coordinate_id": "file",
                                   "start": target * 10 + 5, "end": target * 10 + 15}
        rows.append({"id": "last", "execution_usage": final})
        cases.append(rows)
    base = [usage("first", source="s1", session="shared", start=0, end=10),
            usage("second", source="s2", session="shared", start=10, end=20)]
    cases.extend([
        [{"id": u["execution_id"], "execution_usage": u} for u in base],
        [{"id": "first", "execution_usage": base[0]},
         {"id": "second", "execution_usage": usage("second", source="s1", bill="receipt",
                                                   session="shared", start=10, end=20)}],
        [{"id": "first", "execution_usage": base[0]},
         {"id": "second", "execution_usage": usage("second", source="s2", session="shared",
                                                   coordinate="different", start=10, end=20)}],
        [{"id": "first", "execution_usage": base[0]},
         {"id": "first", "execution_usage": deepcopy(base[0])},
         {"id": "second", "execution_usage": usage("second", source="s2", session="shared",
                                                   start=5, end=15)}],
    ])
    open_end = usage("first", source="s1", session="parent",
                     extra_claims=({"session_id": "shared", "coordinate_id": "*",
                                    "start": 0, "end": None},))
    cases.append([{"id": "first", "execution_usage": open_end},
                  {"id": "second", "execution_usage": usage("second", source="s2",
                                                        session="shared", coordinate="*",
                                                        start=100, end=110)}])
    later_invalid = usage("third")
    later_invalid["status"] = "invalid"
    cases.append([{"id": "first", "execution_usage": base[0]},
                  {"id": "second", "execution_usage": usage("second", source="s2",
                                                        session="shared", start=5, end=15)},
                  {"id": "third", "execution_usage": later_invalid}])
    cases.append([{"id": "first", "execution_usage": usage("first", source="reused", bill="shared")},
                  {"id": "second", "execution_usage": usage("second", source="reused", bill="shared")}])
    cases.append([{"id": "first", "execution_usage": usage("first", source="reused")},
                  {"id": "second", "execution_usage": usage("second", source="fresh", bill="shared")},
                  {"id": "third", "execution_usage": usage("third", source="reused", bill="shared")}])
    assert verdict(old_duplicates, cases[-1]) == "execution_usage: source identity already belongs to another execution"
    assert verdict(old_duplicates, cases[-2]) == "billed_cost: authoritative receipt already belongs to another execution"
    assert verdict(old_duplicates, cases[-3]) == "execution_usage: source span overlaps another execution"
    for rows in cases:
        assert verdict(duplicates, rows) == verdict(old_duplicates, rows)


def test_duplicate_index_segment_comparisons_grow_linearly():
    class CountedId(str):
        comparisons = 0

        def __eq__(self, other):
            type(self).comparisons += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    class CountedBill(str):
        hashes = 0

        def __hash__(self):
            type(self).hashes += 1
            return str.__hash__(self)

    counts = []
    for size in (80, 160):
        CountedId.comparisons = 0
        CountedBill.hashes = 0
        rows = []
        for index in range(size):
            owner = f"execution-{index}"
            current = usage(owner, bill=CountedBill(f"receipt-{index}"))
            current["segments"][0]["source_id"] = CountedId(f"source-{index}")
            rows.append({"id": owner, "execution_usage": current})
        old_duplicates(rows)
        assert CountedId.comparisons == size * (size - 1) // 2
        assert CountedBill.hashes >= size * (size - 1)
        CountedId.comparisons = 0
        CountedBill.hashes = 0
        duplicates(rows)
        counts.append((CountedId.comparisons, CountedBill.hashes))
    assert counts[1][0] <= 2 * counts[0][0] + 160
    assert counts[1][1] <= 2 * counts[0][1] + 160


def test_three_execution_pair_count_in_report():
    class CountedId(str):
        comparisons = 0

        def __eq__(self, other):
            type(self).comparisons += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    rows = []
    for index, size in enumerate((2, 3, 4)):
        owner = f"execution-{index}"
        current = usage(owner)
        current["segments"] = []
        for part in range(size):
            segment = deepcopy(usage(owner)["segments"][0])
            segment["source_id"] = CountedId(f"source-{index}-{part}")
            current["segments"].append(segment)
        rows.append({"id": owner, "execution_usage": current})
    old_duplicates(rows)
    assert CountedId.comparisons == 26
    assert verdict(duplicates, rows) is None
