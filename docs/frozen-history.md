# Frozen history for requests and receipts

The storage objective is to reduce the compressed bytes added by each prepared
request while reproducing every input it read. Keep the ordered identities and
digests in the request, then recover their content from storage. The tradeoff is
one lookup and content check per referenced entry at replay. Receipts have a
different durability requirement because they also serve as historical evidence.
Their audit entries are shared inside the receipt database, so a receipt can load
or export from that archive alone.

1. Run IDs identify immutable JSONL rows. A correction has a new ID and points
   to an earlier row. For example, one execution and two corrections occupy
   three rows and yield one effective execution.
2. Authored memory versions keep their original text. An edit makes version 2
   while version 1 remains available. Removal can change the active flag
   without advancing the version, so the reference stores both values.
3. The content digest is a SHA-256 fingerprint of canonical JSON, a representation
   with sorted object keys and fixed separators. It is stored as 64 hexadecimal
   characters. Identical JSON values produce the same fingerprint across
   whitespace changes. The captured list order is part of that value.
4. Howhard's write admission protects the run logs, journal and memory database
   from concurrent mutation during capture and replay. File edits from outside
   that protocol can invalidate any request that refers to the edited content.

## How a request replays

Consider an initial log holding `z-first`, a secondary log holding
`a-secondary`, and the pending journal holding `m-pending`. Capture records
the ordered references `[z-first, a-secondary, m-pending]`. Flushing moves
`m-pending` into the initial log. A fresh read now orders them
`[z-first, m-pending, a-secondary]`. Replay builds a lookup by ID from both
logs and the journal, checks the digest of each row against its reference, and
emits the original sequence. A fourth row added elsewhere stays out of that
sequence.

Order matters when replaying corrections. In the CLI test, a secondary
correction makes `z-first` loud and a journal correction makes it clean again.
Moving the journal places the secondary correction last in the current log
order. The frozen reader still sees clean. When checking stale evidence, howhard
evaluates the captured rows in their original order and applies any newly
appended corrections afterward. Repositioning existing rows during a flush
therefore leaves the captured outcome intact. A new correction that changes
what the reader used still triggers the ordinary stale-request response.

To replay an authored memory, fetch its exact version and restore the captured
active flag. To replay execution memories, apply the captured corrections in
order and derive one memory from each effective execution. The request includes
a digest of that reconstructed semantic snapshot. The request ID hashes the
whole manifest, snapshot digest, reader payloads and scored inputs. A matching
ID verifies the manifest, and matching individual digests verify the content
used to satisfy it.

The *dependency manifest* is a separate question about freshness. It binds the
configuration and the surfaced memories and effective runs. A captured but
unsurfaced memory can move from version 1 to 2 while the decision continues
using version 1. Editing a surfaced memory to version 2 returns its old and
new versions, along with a fresh request and the usual `baseline_unchanged`
comparison. Deleting version 1 on disk is an integrity failure and names that
memory and version, even if the memory was unsurfaced.

| Scenario | Captured data | Replay or maintenance result |
| --- | --- | --- |
| Empty history | Zero run and memory references | Both reader stages can proceed with the prior. |
| Unrelated writes | A fixed history, then an extra run and an unsurfaced memory edit | The original answers and seed give the same choice and selection state. |
| Flush across two logs | Three effective run IDs, in the order shown above, and two corrections to the first | The first run still reads as clean in the request. |
| Changed dependency | A surfaced memory moves from version 1 to 2 | The request is stale and returns a refresh. |
| Lost or edited reference | A referenced version is absent or a row's digest differs | The request refuses replay and names the affected value. |
| Explicit cleanup | A canonical v8 request, older request data, and v11 receipts | Repeated history can be shared while preserving their exact original JSON bytes and IDs. |
| Cleanup must stay quiet | Ordinary routing, a dry run, or insufficient free space | Old payloads are rewritten only after an explicit successful cleanup. |

## Bytes written and reclaimed

Let {math}`N` be the count of raw runs and {math}`M` the count of authored
memory entries. The old layout copied {math}`N` full rows into each request and
copied the authored and execution memory snapshots alongside them. With a single
4,096-byte run note encoded in hexadecimal, the note takes 8,192 characters in
the raw row and appears again in the derived execution memory. The v9 request
adds an ID and a 64-character digest for that raw row. Its already scored
evidence, expert bookkeeping and surfaced reader inputs are kept with the
request, so some of those fields can still grow with history. Compression
makes total bytes depend on content and overlap.

In the synthetic CLI regression, each run has its own seeded 4,096-byte random
note. The test reads the stored BLOB length, prints the measured sizes and
caps the difference at 2,048 bytes for the reference layout with those inputs.

| Request layout | Python | One run | 12 runs | Added bytes |
| --- | --- | ---: | ---: | ---: |
| v8 with history copies | 3.12 | 8,463 | 60,737 | 52,274 |
| v9 with references | 3.11 | 3,351 | 4,141 | 790 |
| v9 with references | 3.12 | 3,350 | 4,139 | 789 |

A receipt copies the full memory snapshot for audit. Its forecasts, evidence
used for scoring, selection math and other original content remain logically
complete. In the cleanup fixture, four original runs yield four execution
memories. Adding one authored memory gives five receipt archive entries.
Compacting the older requests adds the four raw rows for nine distinct entries
across all the packed documents. An archive key is a digest of the shared entry,
so equivalent entries reuse one compressed archive value. Older requests can
contain historical data missing from the live logs. Their archived copies
stay self-contained, and even noncanonical whitespace variants retain their
exact byte sequences.

In the cleanup plan, let {math}`C_{\mathrm{old}}` be the number of compressed
bytes in the payloads selected for replacement, {math}`C_{\mathrm{new}}` the
number in their packed replacements, and {math}`A` the number in newly archived
entries. The logical BLOB saving is computed exactly by encoding the same data
in the dry run.

```{math}
S = C_{\mathrm{old}} - C_{\mathrm{new}} - A
```

Packing is worthwhile when {math}`S>0`. SQLite uses fixed-size *pages* for the
on-disk file. Free pages already on its freelist can be reused by later writes.
The estimated file saving adds those page bytes to positive {math}`S`. SQLite
page packing and index overhead make this an estimate. In one Python 3.12
run of the fixture, the archive gained four new entries, the plan saved
90,664 compressed payload bytes, and `VACUUM` reclaimed 86,016 file bytes.
The command required 1,205,026 free bytes before applying the plan. It budgets two copies of the
current database plus potential page and BLOB growth, using the
[SQLite VACUUM space rule](https://sqlite.org/lang_vacuum.html).

Run the numeric examples from a checkout with the test dependencies. The
tests use synthetic stores and fixed notes. Actual cleanup sizes also depend
on generated IDs and timestamps.

```sh
python -m pytest -q -s tests/test_frozen_references.py
```

## Operational limits

- Replay still reads and validates the run logs, verifies referenced rows and
  loads the captured memory versions. Its work grows with the material read.
  A shared reference can affect every request that points to it. Recover a
  missing original from a backup or prepare a new request after repairing the
  store.
- The receipt archive stores one copy per distinct audit entry, including
  historical execution snapshots and memory active states. A history with
  frequent corrections or edits has more distinct entries. The archive keeps
  them for as long as their receipts and requests need them.
- Cleanup scans one payload at a time and remembers their archive keys and
  database row identities. A single very large payload still takes memory to
  decompress and encode. A multi-gigabyte store may take a long time to scan.
  The real command occupies the write turn until SQLite finishes. Other
  clients use their existing admission deadlines while they wait.
- The disk estimate is deliberate headroom for the transaction and SQLite's
  rebuild. Separate temporary volumes and external disk use can still cause
  SQLite to fail. The packing transaction either commits together with its
  archive values or rolls back. If a later vacuum fails, the rewritten data
  stays readable and a retry can reclaim the unused pages.
