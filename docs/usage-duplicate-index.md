# Duplicate execution usage index

## Objective, cost, and assumptions

The duplicate check minimizes the number of segment identity and billing comparisons
needed to decide whether effective executions claim the same usage. Its output is
binary: accept the history or raise the same first error as the original ordered
check. It trades temporary memory for lookup and sorting work. A validation with
{math}`S` segments and {math}`C` source claims uses {math}`O(S+C)` index memory and
{math}`O(S+C\log C)` work, instead of comparing segment pairs across executions.
The check still validates every envelope and does not change when the engine invokes
it.

The assumptions are:

1. `storage.effective_rows()` supplies the executions and applied corrections in
   their existing order. Two rows with the same `execution_id` are the same owner.
2. `validate()` establishes the schema and span invariants before a claim is indexed.
   A claim's start is nonnegative, its finite end is strictly greater than its
   start, and its primary claim matches the source provenance.
3. Source IDs and billing `(source, receipt_id)` keys have ordinary string equality.
   No probabilistic hash match is used as a verdict: dictionary keys still compare
   equal strings exactly.

Here a **segment** is one measured usage item with a `source_id`; a **bill key** is
the authoritative receipt source and receipt ID together; a **claim** is an
exclusive byte span in a session and coordinate. For example, `[0, 10)` contains
offsets 0 through 9, so `[10, 20)` is adjacent and disjoint. An `end` of `null`
means the span is open ended. A coordinate identifies the offset system, not an
independent session: two claims on the same session but different coordinates
conflict even when their numbers look disjoint.

## Derivation from two executions

Suppose execution A has two segments and B has three. The old check compares
each of A's two source IDs against each of B's three: {math}`2\times3=6` equality
checks. A third execution with four segments adds {math}`4\times(2+3)=20` checks,
for 26 total. In general, with {math}`s_i` segments in execution {math}`i`, the pair count
is {math}`((\sum_i s_i)^2-\sum_i s_i^2)/2`. This counts only source comparisons;
rebuilding bill sets for each owner pair adds more work. The regression test
recomputes 3,160 source comparisons for 80 one-segment owners and 12,720 for
160; doubling the history quadruples that count.

An index records the first two *distinct owners* for each source ID and bill key.
For a new execution, the first indexed owner with a different `execution_id`
is the earliest owner that could conflict. Two are enough: if the earliest is
the current execution, the second is the earliest different one. For example,
owner A may have two corrected rows claiming `source-1`; a later A row is allowed,
while a B row claiming `source-1` is refused against the first A row. Indexing
the key once per segment needs work proportional to the segment count.

Claims are grouped by session. For different coordinates, an ordered coordinate
index supplies the earliest different owner outside the current coordinate.
Within one coordinate, claims are sorted by start offset. A sweep removes spans
whose finite end is at or before the next start, then checks the earliest active
different owner. A min-owner tree maintains that owner as spans enter and leave.
The sort and tree updates account for the {math}`C\log C` term. For `[0, 10)` and
`[10, 20)`, removal at 10 prevents a false overlap. For `[0, null)` and
`[100, 110)`, the first remains active and the second is refused.

## Error order and worked cases

The historical check visits new rows in order, then older owners in order, then
checks bill, source, and span conflicts in that order. The index records each
conflict as `(new row, old row, check kind)` and reports the lexicographically
earliest tuple. This ordering preserves a source conflict against an earlier
owner even if a later owner has a bill conflict. An invalid envelope is still
reported when no earlier duplicate exists; a duplicate in an earlier row wins
over a validation error in a later row.

| History | Intermediate check | Result |
| --- | --- | --- |
| A `[0, 10)` then B `[10, 20)` on one session and coordinate | A has expired at B's start | Accepted, so the duplicate check must not trigger |
| A `[0, 10)` then B `[5, 15)` on one session and coordinate | A remains active at offset 5 | `execution_usage: source span overlaps another execution` |
| A `[0, 10)` then B `[10, 20)` on the same session with another coordinate | Coordinate identities differ | Source span overlap error |
| A's whole-child claim `[0, null)` then B's claim `[100, 110)` for that child | A has no finite end | Source span overlap error |
| A and B both claim receipt `(invoice, r1)` and source `s1` | Bill is checked first for A | `billed_cost: authoritative receipt already belongs to another execution` |
| Two rows of A claim the same key and span | Both rows have owner A | Accepted across those rows; validation still rejects a repeated source ID *within one envelope* |

The examples and the old-versus-new error order are exercised by
`tests/test_usage_duplicate_index.py` with seeded, multi-segment histories and
explicit boundary cases. Run that test through the repository's coordinated
check workflow to recompute them.

## Limits

This is an exact ownership check, not a statistical detector. It cannot establish
that a provider's measurement is truthful or that two different source IDs
describe different real work. The collector and explicit ownership contract
remain the safeguards for those inputs. A hash collision may slow a dictionary
lookup, but does not by itself accept conflicting equal keys. Adversarial keys
can still increase lookup cost; there is no separate worst-case cap on hash
collisions. Very large claim sets still require sorting and temporary memory,
and the engine continues to validate on every existing refresh and write path.
The faster duplicate check may shorten a write turn, but this change does not
reduce the number of validations or remove write admission contention.
