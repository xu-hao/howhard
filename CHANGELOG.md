# Changelog

## 7.5.0 — 2026-12-31

Upgrade all clients sharing a store to 7.5.0 before any of them writes with the
new version. Older clients require the previous storage layout and cannot read
new v9 requests or receipts stored with shared history. 7.5.0 reads existing
receipts and complete v8 requests: a complete v8 request can finish from its
original ID and retains its logical shape in subsequent stages. An incomplete
request must be prepared again.

- **Share frozen history across routing requests and decisions (#255).** Prepared
  requests store verified references to the exact run order and memory versions they
  read. They survive unrelated writes and `flush`, and report invalid references by ID.
  Receipts share immutable memory data while preserving their JSON, IDs and outcome
  workflow. Use `howhard cleanup-payloads --dry-run` to see reclaimed space and required
  disk space before explicitly compacting existing copies.
- **Index duplicate execution usage (#257).** Validate effective usage with owner
  indexes for segment source IDs and authoritative receipt keys, and sorted
  per-session span checks. Large histories avoid pairwise segment scans while
  retaining the same accepted histories and first error, including corrections,
  whole-session child claims, open ends, adjacent spans, and cross-coordinate
  claims. Stored formats and validation call sites are unchanged.

## 7.4.0 — 2026-12-31

This is the first release with native Windows support. You can route tasks and record
outcomes from PowerShell without WSL. Share a store only on a local filesystem on one
machine. If Windows denies Job Object assignment, a timeout stops only the direct child.
A provider that stops reading a large input on Windows can delay the timeout.

On Linux, 7.3.3 and 7.4.0 can read and write the same store concurrently without
migration, and requests, receipts and inference caches remain compatible. On Linux and
macOS, both versions match the same task text against stored forecasts and compute the
same project fingerprint from the same files. CRLF line endings in project files are left
alone, exactly as in 7.3.3; only Windows converts them to LF. When you upgrade or use both
versions, note the following:

- 7.3.3 and 7.4.0 each rebuild the receipt facts after the other one ran (6 to 10 seconds
  for 3,000 receipts when measured on Linux).
- On all platforms, a leading UTF-8 byte order mark is now dropped from configuration
  files, `--text-file` inputs and the `--body-file` of `memory add`, `edit` and `merge`.
  7.3.3 refused such a configuration file and kept the mark in the other two. Only Windows
  drops it from `.howhard-description`.
- On Linux and macOS, a checkout whose directory name ends in whitespace is now read from
  the right directory. Prepare a new request after upgrading it.
- For a custom store, pass the same `--state-dir` to both versions, because 7.3.3 ignores
  the new `HOWHARD_STATE_DIR` variable.

- **Validate the installed routing and learning workflow on native Windows (#244).**
  Audit and harden repository scripts, runtime subprocess decoding, and tests for native
  Windows portability without weakening POSIX checks: `scripts/verify-wheel.py` resolves
  virtual environment executables portably (`Scripts\python.exe` / `Scripts\howhard.exe`
  on `win32`; `bin/python` / `bin/howhard` on POSIX), isolates Windows and POSIX user/temp
  environments (`USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `TEMP`, `TMP`, `PIP_*`, and
  Hugging Face / FastEmbed model caches across venv creation, wheel installation, and CLI
  execution while preserving `SYSTEMROOT`/`WINDIR`/`COMSPEC`/`PATHEXT`), inspects raw
  `ZipInfo.orig_filename` (rejecting backslashes, null bytes, drive-qualified paths,
  duplicate members, and case-insensitive collisions), handles Windows NTFS mode and
  exact-byte `CLAUDE.md` plain-file checkouts honestly while keeping POSIX archive
  enforcement strict, and exercises the complete installed synthetic CLI workflow (import,
  `paths`, `context`, `retrieve`, `decide`, `observe`, `evidence`, `usage collect`/`attach`,
  warm routing, `memory learn-context`/`learn`/`list`, `names import`, and `report`).
  `scripts/check-plugins.py` adds `--manifests-only` portable static validation of manifests,
  marketplaces, shared skills (with strict YAML frontmatter validation), `AGENTS.snippet.md`,
  exact-byte `CLAUDE.md`, and the disposable Antigravity payload alongside `shutil.which` +
  UTF-8 resolution for host-specific `claude`/`agy` CLI checks. `howhard._os_compat.is_link_or_junction`
  adds a Windows Python 3.11 `os.lstat` reparse-tag fallback alongside Python 3.12+
  `Path.is_junction`, `scripts/migrate-payloads.py` refuses junctions on both Python 3.11
  and 3.12+, and `scripts/check-skills.py` verifies installed Claude skill targets/contents
  inside the disposable project and rejects dangling aliases after removal; `src/howhard/writes.py`
  serializes Windows ticket teardown (`unlock` -> `close` -> `unlink`) under a bounded
  `write-queue.lock` guard and tolerates transient Windows `STATUS_DELETE_PENDING`
  races in `_live()` and `status()` while still reporting persistent permission errors;
  `src/howhard/llm.py` uses binary pipes in `run_json`, so it decodes UTF-8 responses
  independently of the locale and reports invalid UTF-8 as `LLMError`;
  `tests/test_evidence_similarity.py` uses `howhard._os_compat.get_locker()` in place of
  top-level `fcntl`; and remaining tests use explicit UTF-8 I/O, Windows directory
  junctions, and honest POSIX-only guards. Expand `.github/workflows/test.yml` to run the
  full applicable test suite, real native locking/process-tree/path tests, build + clean
  installed wheel E2E CLI smoke, static plugin validation, and Sphinx `-W` on
  `windows-latest` while keeping Ubuntu 3.11/3.12 unchanged. Document native Windows
  PowerShell installation, environment variables, and host-specific check boundaries in
  `README.md`, `docs/quickstart.md`, `docs/skills.md`, `docs/contributing.md`, and
  `docs/locking.md`.
- **Retry Windows state publication and removal (#254).** Temporary access and sharing
  refusals receive up to one second of retry delays for replacement and 38 ms for queue
  ticket removal. A pinned, unlocked queue ticket
  can be reaped later after its writer commits.
- **Resolve project state, normalize scratch paths, and harden Windows runtime I/O (#243).**
  Extend `src/howhard/_os_compat.py` and `src/howhard/state.py` to normalize Windows drive
  letters, `/` and `\` separators, `%VAR%` environment placeholders (`%LOCALAPPDATA%`,
  `%TEMP%`, `%USERPROFILE%`), `\\?\` extended-length prefixes, UTF-8 Git common-directory
  discovery, `HOWHARD_STATE_DIR` overrides, `state.user_state_root()` /
  `state.scratch_roots()`, and directory-junction capture/retrieval exclusion while keeping
  ordinary POSIX roots unchanged. Update `prototypes.canonical_task_text` to strip Windows temporary
  and scratch paths (including spaces, Unicode, 8.3/long `%TEMP%` roots, and `\\?\` prefixes)
  alongside `/var/tmp` and `/tmp` on Windows. POSIX retains its previous scratch matching
  and preserves the original project text, fingerprint and replay inputs. POSIX checkouts
  whose names end in whitespace (including space, tab and nonbreaking space) now use their correct root. Prepare a new request after
  upgrading such a checkout. Windows expands configured paths at intake and treats
  discovered names, project roots and retrieval paths literally. Guard `writes._store_key()`
  against `os.path.realpath` `OSError` and wrap pre-lock
  `Path.resolve()`, `current()`, and `Path.exists()` `OSError` failures across
  `writes.admit()`, `writes.status()`, `storage.reading()`, `storage.locked()`, and
  `state.check()` in `WriteDependencyError`. Harden Windows runtime I/O for missing
  `os.O_NONBLOCK` / binary `os.O_BINARY` usage spans, SQLite read-only extended/UNC URIs,
  drive-relative `project.read` guards, explicit UTF-8 audit reads, UTF-8 BOM + CRLF inputs,
  and non-UTF-8 (`cp1252`) console streams, and run native Windows path and state tests in CI.
- **Terminate timed-out provider and skill-check process trees on native Windows (#242).**
  Extend `src/howhard/_os_compat.py` with `run_process_tree` / `make_process_tree_runner`
  and wire `src/howhard/llm.py` (`run_json`) and `scripts/check-skills.py` through it. POSIX
  continues to use `start_new_session=True` and `os.killpg`; Windows uses stdlib `ctypes`
  Win32 Job Objects (`CreateJobObjectW`, `SetInformationJobObject` with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `AssignProcessToJobObject`, `TerminateJobObject`,
  `CloseHandle`) with `CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP` creation-time
  assignment and `CreateToolhelp32Snapshot`/`OpenThread`/`ResumeThread` resumption so
  immediate descendant spawning has no orphan window, bounded pipe-drain timeouts prevent
  EOF hangs, nested-job `ERROR_ACCESS_DENIED` (`5`) falls back cleanly, and handles close on
  every exit path. Add `tests/test_os_compat_process_tree.py` (including real native
  Windows child + grandchild timeout tests in `.github/workflows/test.yml`) and document the
  design and limits in `docs/process-trees.md`.
- **Support native Windows write admission locking via a stdlib OS-compatibility seam (#241).**
  Add `src/howhard/_os_compat.py` moving `fcntl` out of module top-level imports so `howhard`
  and `howhard.writes` import cleanly on `sys.platform == "win32"`. POSIX continues to use
  `fcntl.flock`; Windows uses `ctypes.WinDLL("kernel32", use_last_error=True)` with
  `LockFileEx`/`UnlockFileEx` on a non-overlapping sentinel byte (`0x7FFFFFFF`, length `1`)
  so live ticket metadata remains readable under mandatory byte-range locking, closes ticket
  handles before unlinking, identifies stores for reentrancy by `(st_dev, st_ino)` with
  Win32 extended-length prefix normalization, and preserves FIFO admission, bounded waiting,
  cancellation, reentrancy, and crash release. Ticket removal retries `ERROR_ACCESS_DENIED`
  (`5`) and `ERROR_SHARING_VIOLATION` (`32`) for up to 38 ms and then leaves the unlocked
  ticket for a later writer to remove. After a successful write on Windows, an ordinary
  cleanup error does not fail the call. Closing the handle releases a lock that could not
  be unlocked, a refused ticket removal is left to a later writer, and other ticket cleanup
  errors are reported on standard error. An interrupt during cleanup still reaches the
  caller, and the write stays stored. A failed write raises its own error. On Linux and
  macOS, a cleanup error after a successful write still raises `WriteDependencyError`,
  although the write is already stored. Run locking tests on `windows-latest` in
  `.github/workflows/test.yml` and document the design and limits in `docs/locking.md`.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.4.0` (#249).

## 7.3.3 — 2026-12-23

A patch release: howhard is now licensed under MIT, and both distributions store the same
file modes wherever they are built. It is fully compatible with 7.1.0–7.3.2 stores,
receipts, and inference caches.

- **License howhard under MIT (#236).** Add `LICENSE`, declare MIT in the package metadata and
  in the portable, Claude Code and Antigravity plugin manifests, and make the release check
  refuse archives that lack the license text or the declaration.
- **Declare AGCoord overflow toolchain image (#234).** Add `.agcoord/overflow.json` and
  `.agcoord/Dockerfile` with Python 3.12, `howhard` runtime/test/docs dependencies, and
  pre-warmed embedding and reranker model caches, and allow overflow by default for
  `[run]` in `agcoord.toml` while keeping `[gate]` `no_overflow = true`. When the project
  store has no embedding or reranker model yet, howhard now reuses a copy already present
  under `FASTEMBED_CACHE_PATH`, `HF_HUB_CACHE` or `HF_HOME` before downloading one.
- **Normalize permissions in the source distribution and wheel (#232).** Both archives
  are built with `flit_core`. Regular files have mode `0644`, or `0755` for an
  executable script, regardless of umask. The release check refuses unexpected
  permission bits, mismatches with Git's executable bits or symlink targets, and
  untracked files in the source distribution or the wheel's Python package. The source
  distribution omits
  `MANIFEST.in`, `setup.cfg` and the egg-info directory, and the wheel omits
  `top_level.txt`.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.3.3` (#238).

## 7.3.2 — 2026-12-15

A patch release: memory-phase reader requests and historical evidence rows now receive
the short project description instead of captured project files while remaining fully
compatible with 7.1.0–7.3.1 stores, receipts, and inference caches.

- **The memory reader gets the project description, not the project's files (#224).** The
  `request` that `context`, `retrieve` and `decide` return, and that a configured provider's
  memory reader is called with, held the whole project snapshot (README, manifest and source
  text, and a fingerprint) for the task and for every earlier run it listed or read through
  `evidence.search` and `evidence.read`. Each `project_context` there is now
  `{parameters, revision, description}`, as in the independent reader's `baseline_request` and
  in retrieval, and `null` for a run recorded without a project. A run shows the description of
  its own stored snapshot. Receipts, observed runs and the `memory learn-context` request keep
  the whole snapshot, the versions of `execution:` experts do not change, and `project.read`
  still reads a file and is still refused when the project has changed since the request. A
  calling agent that read project text from `request.context.project_context.text` should
  call `project.read` for the file it needs. Stored receipts and inference caches keep working.
- Update `project_description` and `reader_context` docstrings in `src/howhard/context.py`
  to cover memory-phase requests and historical evidence rows (#226).
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.3.2` (#228).

## 7.3.1 — 2026-12-10

A patch release: `claude-sdk-v1` usage accounting now accepts Claude Code `2.1.339`
`thinkingTokens` and `cacheCreationEphemeral5mInputTokens` /
`cacheCreationEphemeral1hInputTokens` cache-creation TTL partitioning while remaining
fully compatible with 7.1.0–7.3.0 stores and receipts.

- **Support Claude Code `2.1.339` `thinkingTokens` and ephemeral cache TTL fields in `claude-sdk-v1` (#218).**
  `howhard.accounting` now accepts `thinkingTokens`, `cacheCreationEphemeral5mInputTokens`,
  and `cacheCreationEphemeral1hInputTokens` on `claude-sdk-v1` `modelUsage` entries alongside
  existing fields. `thinkingTokens` is validated as an inclusive nonnegative integer subset of
  `outputTokens`, and `cacheCreationEphemeral5mInputTokens` plus
  `cacheCreationEphemeral1hInputTokens` partition `cacheCreationInputTokens` into
  `cache_write_5m`, `cache_write_1h`, and any unpartitioned `cache_write` remainder while
  preserving backward compatibility when absent and failing closed on incomplete, null,
  overflowing, or non-monotonic cumulative TTL counts.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.3.1` (#220).

## 7.3.0 — 2026-12-07

A minor release: candidate inventories, model catalogs, decision receipts, prototype cells,
forecast schemas, and observations now accept `effort = null` (`None`) natively for
fixed-effort models instead of requiring a placeholder effort string. Fully compatible with
7.1.0–7.2.1 stores and receipts.

- **Accept `null` effort for fixed-effort models (#211).** Native candidate cells, configured
  TOML inventories (by omitting `effort`), configured `[models.<id>]` entries (by omitting
  `efforts`), `native-models.json`, decision receipts, receipt-facts extraction, prototype SQLite
  cells, structured LLM forecast schemas, and JSONL observations now accept `effort = null`
  (`None`) natively alongside string effort levels instead of requiring callers to fabricate a
  placeholder effort string. `howhard observe` accepts the 3-argument form
  `howhard observe TASK_TYPE MODEL OUTCOME` for `null`-effort observations, and human-readable
  CLI tables render `null` effort as `—`.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.3.0` (#213).

## 7.2.1 — 2026-12-06

A patch release: `scripts/verify-wheel.py` now reads the expected package version directly
from `src/howhard/__init__.py` in the gated checkout instead of `importlib.metadata`,
making release gates immune to stale editable environment metadata. Fully compatible with
7.1.0–7.2.0 stores and receipts.

- **Read checkout version in `scripts/verify-wheel.py` (#207).** Replaced
  `importlib.metadata.version("howhard")` with AST parsing of `src/howhard/__init__.py`
  and added regression coverage in `tests/test_packaging.py`.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.2.1` (#209).

## 7.2.0 — 2026-12-06

A minor release: execution usage accounting now exposes a pluggable `UsageAdapter` ABC and
dynamic registry so additional coding-agent backends can register usage adapters without
modifying `howhard.accounting`, and `host_version` validation rejects leading/trailing
whitespace cleanly. Fully compatible with 7.1.0–7.1.3 stores and receipts.

- **Pluggable `UsageAdapter` registry for execution usage accounting (#203).** Replaced the
  hardcoded per-adapter `if/elif` dispatch in `howhard.accounting` with a `UsageAdapter`
  abstract base class and dynamic registry (`register_usage_adapter`,
  `unregister_usage_adapter`, `get_usage_adapter`, `registered_usage_adapters`). Built-in
  adapters (`codex-exec-v1`, `codex-session-v1`, `claude-sdk-v1`, `claude-session-v1`,
  `agy-print-v1`, `agy-transcript-v1`) are registered by default, and custom backends work
  through `collect()`, `validate()`, `duplicates()`, `Engine.attach_usage()`, `summary()`,
  and `UNSUPPORTED_HOSTS` without modifying `howhard.accounting`.
- **Reject padded `host_version` strings in usage manifests and envelopes (#201).**
  `howhard.accounting._host_version()` now rejects leading or trailing whitespace consistently
  with `text()` so whitespace-padded versions cannot bypass `UNSUPPORTED_HOSTS` denylist checks.
- Bump the package, native plugin manifests, and quickstart installation pointers to `7.2.0` (#205).

## 7.1.3 — 2026-12-06

A patch release: usage adapters now validate artifacts by schema instead of pinning an
exact host-version allowlist, rejecting unknown token-bearing fields and incompatible
flags loudly while recording `host_version` in provenance. Fully compatible with 7.1.0–7.1.2
stores and receipts.

- **Usage adapters validate by schema instead of pinning exact host versions (#197).**
  Replaced the exact `SUPPORTED_HOSTS` allowlist in `howhard.accounting` with schema-driven
  validation plus an `UNSUPPORTED_HOSTS` denylist for known-incompatible versions. Routine
  Codex, Claude Code, and Antigravity upgrades with unchanged usage schemas now collect
  without requiring a `howhard` release while still recording `host_version` in provenance,
  and adapters now refuse unknown token-bearing fields (`*token*`), invalid Claude
  `output_tokens_details` (`thinking_tokens > output_tokens` or unknown token keys), and
  `codex-session-v1` `last_usage_includes_reasoning: false` loudly.

## 7.1.2 — 2026-12-06

A patch release: usage collection allows verified current host versions (`codex` `0.174.0`,
`claude-session-v1` `2.1.337`, `agy` `1.5.25`), and `Engine.observe` / `Engine.flush` keep
prototype members and cell tallies up to date immediately. Fully compatible with 7.1.0 and
7.1.1 stores and receipts.

- **Usage collection allows verified current host versions (#191).** Verified live captured
  artifacts and added `codex-exec-v1` `0.174.0`, `codex-session-v1` `0.174.0`,
  `claude-session-v1` `2.1.337`, `agy-print-v1` `1.5.25`, and `agy-transcript-v1` `1.5.25`
  to `SUPPORTED_HOSTS` with regression fixtures. `claude-sdk-v1` stays at `2.1.318` until a
  successful `2.1.337` stream with populated `modelUsage` is captured and verified.
- **Prototype members and cell tallies now update on `observe` (#174).** `Engine.observe`
  (including outcome amendments, `measurement_corrections`, and `attach_usage`) and
  `Engine.flush` now synchronize `prototype_members` and `prototype_cells` immediately
  instead of waiting until the next `Engine.prepare`. Transient synchronization errors
  during `observe` or `flush` leave the observation durable and `prepare` catches up
  before the next decision.

## 7.1.1 — 2026-12-05

A patch release: routing and refinement cache compact per-receipt facts in
`payloads.sqlite3` instead of re-parsing every stored receipt on every call. Fully
compatible with 7.1.0 stores and receipts.

- **A routing call no longer parses every stored receipt (#183).** Routing and refinement
  read a small extract of every finished run's decision receipt, but loaded the whole
  receipt each time: decompressed, parsed, re-hashed and validated several megabytes, up to
  three times per call. Each receipt's facts are now taken once and kept beside it, in a new
  `receipt_facts` table of `payloads.sqlite3`, and later calls read those small rows.
  Project, project-identity, risk-class and chosen-cell registry checks still run on every
  read; full content-hash and candidate-inventory validation runs when facts are extracted.
  On one 8.8 GB state with about 1,000 routed runs, a warm `context --auto-decide` call went
  from 115 seconds to 17 seconds, with reader results identical to loading receipts
  directly. Warm peak memory stayed at 597–603 MB (634 MB on 7.1.0), and the kept facts take
  3.05 MB. The first call on an already-embedded store after upgrading takes every receipt's
  facts once (66 seconds, 644 MB peak RSS on that store). Recording an outcome gains too,
  because its refinement check also read every routed receipt once the store reaches the
  refinement threshold.

## 7.1.0 — 2026-12-04

A minor release: a routing call uses a fraction of the memory, and retrieval and the
independent reader see a short project description instead of the project's files.

### Upgrade notes

- **Upgrade every host that shares a store together.** A snapshot captured with a
  `.howhard-description` file has a `description` key that 7.0.0 refuses, so a 7.0.0 host
  reading a store that 7.1.0 wrote such a run into fails. Stores and receipts written by
  7.0.0 keep loading in 7.1.0.
- **The first routing call is slower once.** It embeds every stored run again under the new
  retrieval text: on one 111 MB store, 1.0 GB and 20 seconds.
- **Prepare requests again if one is refused as changed.** New snapshots mark file
  boundaries in their project text, so every project's fingerprint changes once; a request
  prepared before the upgrade and finished after it may be refused once. Run
  `howhard context` again.
- **Optionally describe the project.** Write a few factual sentences into
  `.howhard-description` and commit it; without the file, the description is derived from
  the README.

### Changes

- **A routing call needs a fraction of the memory (#184).** The reranker was tokenizing
  pairs of the new task's text and each stored run's text at full length, and each text
  carried up to 16 KiB of README, manifest and source text. The tokenizer builds every
  overflowing piece of such a pair: on one 111 MB store with a 73-cell inventory a
  `context --auto-decide` call peaked at 4.4 GB and took 9.4 seconds. It now peaks at 363 MB
  and takes 4.6 seconds on the same store and inventory. The first call after upgrading
  embeds every stored run again: 1.0 GB and 20 seconds on that store.
- **The default reranker scores one pair at a time (#184).** ONNX Runtime keeps the working
  memory of its largest batch until the process ends; batches of 16 held about 1 GB, and on
  the reranker's two threads they scored no faster. `[retrieval] batch_size` still sets it.
- **Retrieval text is the task, its category, the project's characteristics and a project
  description (#184).** The project's files are no longer part of it, so the characteristics
  and description now reach the models instead of being cut off after the README. The
  default reranker also cuts each text of a pair to its 512-token window before pairing.
  **Retrieval rankings change for existing stores**, and the first routing call after
  upgrading embeds every stored run again.
- **Project description (#184).** Write a few factual sentences on what the project is into
  `.howhard-description` at the repository's top level (at most 1,000 characters; longer is
  refused). Each decision captures it, so stored runs keep their own wording. Without the
  file the description is derived from the README's opening prose (passing over badges,
  comments, and install, usage and license sections), or else from the manifest's
  `description`, for new and stored runs alike. New snapshots put the top-level README first
  in their project text and mark where each README and manifest starts, so the description
  is read from that README alone. The marks change the text, and with it the fingerprint, of
  every project once after upgrading. The independent reader now gets
  the description, the project's parameters and its revision in place of a README excerpt.
  `context` output reports the description's source in `project_description`, and names the
  commits when the README changed after the description file last did. The howhard skill
  tells the calling agent to write and revise the file. A snapshot captured with a
  description file cannot be read by earlier howhard versions.

## 7.0.0 — 2026-12-03

A major release: the capability filter's answer and the prepared request change.

### Upgrade notes

- **Prepare requests again.** Prepared requests are `howhard-agent-request-v8`. A
  request prepared by 6.0.x (`howhard-agent-request-v7`) is refused with "run
  `howhard context` again".
- **Answer the filter with probabilities.** The independent filter and each memory
  adjustment answer `{P_clear: {cell key: probability}}` instead of an order with two
  cut points. Upgrade the native plugin, whose `howhard` skill describes the new answer,
  together with the backend: a 6.0.x backend refuses the new answer, and 7.0.0 refuses
  the old one.
- **Stored receipts keep loading.** New decisions carry `howhard-capability-v7` blocks
  under `howhard-decision-v11`. v11 receipts with `howhard-capability-v6` blocks keep
  loading, validating and accepting outcomes; they are now recomputed on load, and one
  whose probabilities do not follow from its own inputs is refused.
- **Warm prototypes ask once more.** Prototype values stored by 6.0.x came from list
  position and are not reused, so the next filter for those cells is asked again.

### Changes

- **The capability filter states probabilities instead of an order (#175).** The
  independent filter and each memory adjustment now answer `{P_clear: {cell key:
  probability}}`: for every cell, the chance it finishes this task cleanly, a real
  estimate rather than a rank. These values are the prior, and the fit band is cut from
  them with the same edges as before. Earlier builds took an order with two cut points
  and made every number from a cell's position (in a 55-cell inventory the weakest cell
  started at about 4e-10, whatever the task), so neither the prior nor the band carried a judgment that
  outcomes could check.
  - Effort order is a heuristic, not a rule: a higher effort rated below a lower one
    (overthinking) is accepted, kept where its value puts it and marked
    `reversal: true` on the receipt's cell. Equal values for one model put the lower
    effort first; equal values across models keep inventory order.
  - A band longer than `max_forecast_cells` keeps its strongest cells instead of asking
    for one re-filter and then refusing, and an inventory whose best cell stays below
    `min_clear_probability` gets a clearing interval of that cell instead of being
    refused; the timely interval still applies.
  - Prototypes store each cell's stated value with `source: "stated"`. Values stored by
    earlier builds came from list position; they are not reused, and the next filter for
    that cell replaces them, so a warm prototype asks for one more filter call. A cell
    with recorded runs but no stored value is asked about too; its runs count once, as
    evidence, instead of also setting its prior.
  - New decisions carry `howhard-capability-v7` blocks, still under
    `howhard-decision-v11`; each cell adds `prior` and `reversal`. v11 receipts with
    `howhard-capability-v6` blocks keep loading, validating and accepting outcomes. On
    load, a v7 block's order and probabilities are recomputed from its stated values and
    observations and must match.
    Prepared requests are `howhard-agent-request-v8`; prepare a new request after
    upgrading. The filter answer shape is described in the
    [capability contract](https://github.com/xu-hao/howhard/blob/main/docs/capability.md)
    and the installed `howhard` skill.

- **Codex 0.173.0 exec streams collect (#178).** `howhard usage collect` accepts
  `host_version: 0.173.0` with the `codex-exec-v1` adapter: a stream that codex-cli
  0.173.0 wrote reports the same completed-turn usage fields, including
  `cache_write_input_tokens`, and collects as a complete usage envelope. Session
  transcripts (`codex-session-v1`) still accept only 0.166.0.
- **A v6 capability block is checked against its own inputs on load (#177).** Its
  learned order and both posteriors are recomputed from its ordinal filters and its
  observations, as the builds that wrote it computed them, and must match; the band and
  the reserved cells are cut from the recomputed probabilities. A v6 receipt whose
  probabilities differ from every replay of its inputs by more than the probability
  tolerance, 1e-10, no longer loads, even when the band is unchanged. The ranks and the
  prior are summed as Python 3.11 and as Python 3.12 and later round them, and a receipt
  loads when its order, posteriors, band and reserved cells all follow from one of the
  two, so a receipt stored on either version loads. v5 and older blocks are not
  recomputed.

## 6.0.1 — 2026-12-01

- Declare repository integrations with Gardenia’s unified `tools` list and refresh
  the generated contributor guardrails (#170).

- Ship the project instructions for both skills as one short block in the root
  `AGENTS.snippet.md` (#164). It replaces the two longer blocks in the
  [installation guide](https://github.com/xu-hao/howhard/blob/main/docs/skills.md),
  which now includes the file itself, and it ships in the source distribution. The block
  states when `howhard` and `attribute-failure` apply and the rules that hold whenever
  they do; command syntax, flags and execution-attribution cases stay in the installed
  skills. A project that copied either earlier block can replace its copy with this one:
  each rule in the earlier blocks is in the new block or in the installed skills.
- State in the skill what a baseline request describes (#165). Step 4 of
  `skills/howhard/SKILL.md` now says that a non-null `baseline_request.context` is the
  matched prototype's synthesized representative task and project context, so its text and
  revision can differ from the submitted task, which is expected and not stale; that the
  submitted task is in `request.context.task_text`; and that the baseline is evaluated as
  given, never as a reason to report routing unavailable. The behavior is unchanged and
  was already documented in the workflow reference, capability, semantic-memory and
  reference pages.

## 6.0.0 — 2026-11-27

A major release: the prepared request, the forecast contract and the decision receipt
all change, and v11 is frozen.

### Upgrade notes

- **Formats.** New decisions are `howhard-decision-v11` with `howhard-semantic-v8`
  (reader prompt `semantic-reader-v8`, interval kind `log-odds-grid`) and
  `howhard-capability-v6`; prepared requests are `howhard-agent-request-v7`. These
  labels are frozen: a later change to a stored shape takes a new label. Stored `v7`
  to `v10` receipts keep loading, accepting outcomes, replaying their forecasts and
  appearing in `report`; `v1` to `v6` stay refused on load and skipped when scoring.
- **Prepare requests again.** A request prepared by 5.0.0 (`howhard-agent-request-v6`)
  is refused, so prepare a new one. A v11 receipt or request stored by a build from
  `main` between 5.0.0 and 6.0.0 is refused as well: those intermediate shapes were
  never kept readable, and such builds were not for routing real work.
- **Name the host and the agents.** Pass `--host NAME` (Python `host=`) for the agent
  that asks for the route, and give each candidate an `agent` label. Both are stored and
  never verified. Without them every run belongs to one unnamed host and one unnamed
  agent, which still works. Runs of older decisions can be named once with the optional
  `howhard names import --file NAMES.json`.
- **Selection changes.** Every belief now starts from a forecast corrected by the same
  host's record on other tasks; outcome beliefs live on the log-odds scale; the fit
  band's edges follow the share of failures the host catches; a cell is trusted, on
  trial or excluded; the credit check reads the 80% point; and the cost is averaged over
  the beliefs. The same inputs and seed therefore give different numbers and choices
  than 5.0.0. `cap_met` now means that the chosen cell is trusted, and `needs_review`
  is its opposite; the flag is advice to the caller.
- **Stored forecasts are per host.** A request reuses only the stored forecasts made
  under its own host name. Forecasts stored before 6.0.0 belong to the unnamed host, so
  only requests with no host name reuse them; a named host asks the forecaster once per
  cell. Inference answers cached before 6.0.0 are not read.
- **Retired settings.** `on_cap_unmet`, `sampling.outcome_recency`,
  `sampling.prior_strength`, `sampling.min_concentration` and
  `sampling.max_concentration` are accepted and ignored; a command that loads a file
  setting any of them prints one notice on standard error naming them. No configuration
  is needed: the ordinary workflow works without a file, without an import and without
  tuning.
- **Hosts should record usage by kind and active time apart from waiting.** Both sharpen
  the time and token beliefs.

### Changes

- Freeze v11 and prepare the release (#138). The frozen format labels are listed in the
  reference with the constant that holds each, and a test keeps the two equal; every
  other format label in the package is unchanged since 5.0.0 and keeps its label. A new
  optional command, `howhard names import --file NAMES.json` (Python
  `Engine.import_names(value)`), reads `{"hosts": {DECISION_ID: HOST}, "agents":
  {FAMILY_OR_MODEL: AGENT}}`: `hosts` names the host of a stored decision older than
  v11, so its runs belong to that host in the caught share and the corrected prediction;
  `agents` names the agent of a family (a registered model id stands for its family) for
  every run whose receipt stores no agent label, so the relatedness discounts and the
  agent rung read it. The names live in two tables of `payloads.sqlite3`; no receipt is
  rewritten. A v11 decision, an identifier that names no stored decision and an
  unregistered family or model are skipped and reported, and any other key or an
  invalid name refuses the whole file. The result counts the names `stored`,
  `unchanged`, `replaced` and `skipped` per table; the same file twice writes nothing,
  and a later file replaces earlier names. `report` shows the names under `routing`.
  Forecasts stored on prototypes before 6.0.0 stay with the unnamed host, import or not.
  The retired settings now give one notice naming every one a file sets, in place of
  one notice per key. A stored `P_clear` or `P_timely` up to `1 + 1e-10` above 1 is
  accepted in every receipt format, so a receipt that an earlier build stored with a
  probability rounded a few units past 1 loads, accepts outcomes, replays and reports;
  anything larger is still refused. `report` gains `receipts`: the count of stored
  receipts by format, and `rounded_probabilities`, the number that hold a probability
  in that band, which makes `howhard report --json` the sweep of a store's receipts. A
  prepared request and a v11 receipt are readable only in their frozen shape: a request
  that lacks a part (the agent labels on its scored candidates, the failed runs behind
  the host's caught share, the record on other tasks, its read snapshot or its
  dependency manifest) is refused with a message that names the part and says to run
  `howhard context` again, and a v11 receipt without its `request_snapshot` is refused.
  **Removed:** the readers that completed such a request, by reading candidates with no
  agent label as unnamed, by reading the failed runs or scoring the candidates when the
  request was used, or by checking a request with no dependency manifest against the
  whole store.
  The compatibility tests start from an authentic v10 receipt that a 5.0.0 build stored
  for a synthetic task.

- Forecast contract and `howhard-decision-v11` (#128). `pick`, `summary` and `context`
  accept an optional `--host NAME` (Python `host=`) for the agent that asks for the
  route, and each candidate or configured inventory entry accepts an optional `agent`
  label for the agent product that would run the cell. Both are stored in the receipt
  unverified and listed by `report` under `routing`; no name means one unnamed host or
  agent. Forecast rows accept optional 95% ranges `seconds_ci: [lo, hi]` and
  `token_usage_ci: {kind: [lo, hi]}` beside `loud_ci` and `silent_ci`; a range that
  misses its value or is malformed is refused by field name. Stored prototype forecasts
  keep every range and the host that made them
  (`howhard.prototypes.stored_forecasts`). Selection is unchanged: the new inputs are
  validated, stored and reported, not read by the selection math. New receipts use
  `howhard-decision-v11` (`howhard-semantic-v8`, `semantic-reader-v8`,
  `howhard-capability-v6`, `howhard-agent-request-v7`); `v10`, `v9`, `v8` and `v7`
  receipts keep loading, observing, replaying and reporting, and read as unnamed.
  Requests prepared under `howhard-agent-request-v6` must be prepared again. This
  release freezes the v11 shape (#138).

- Evidence by direct similarity (#129). The outcome counts, the active-time calibration
  and the capability threshold now read one set of candidate runs per decision: the
  recorded `clean`, `loud` and `silent` runs that belong to a prototype the new task
  matches. Prototypes only choose the candidates; a task that matches no prototype
  counts nothing, and there is no fallback search. Each candidate is compared with the
  new task once, when the request is prepared and outside the storage lock, and weighs
  `weight * similarity * 0.5^(days / half_life_days)`, where `similarity` is
  `1 / (1 + exp(-score))` of the run's own task text (a negative score still counts, at
  a small weight) and `days` runs from the run's `observed_at` to the prepare time. All
  runs of one `ticket` together count for at most one run; a run with no ticket is not
  limited. A cell's outcome counts and active-time weights come from that cell's own
  runs; the capability threshold keeps its outcome and cause strengths. New optional
  `[sampling]` settings `half_life_days = 14` and `comparison_cap = 256` (the most
  recent candidates scored per decision) replace count-based ageing and the per-cell
  bounds of 8 and 24 counted runs. `sampling.outcome_recency` is accepted and ignored: a
  file that sets it loads with one notice on standard error. A v11 receipt stores
  `semantic.evidence_candidates` (prepare time, both constants, the number of
  candidates before the cap and each scored candidate once), each outcome observation's
  `discount`, `ticket_share` and `weight`, and each capability observation's `strength`,
  `ticket_share` and `weight`; loading it recomputes every similarity, age factor,
  ticket share, weight and count and refuses a mismatch or more than `comparison_cap`
  candidates. Every scored candidate is a dependency of the prepared request. `v10`,
  `v9`, `v8` and `v7` receipts keep loading, observing, replaying and reporting with
  their own evidence shapes and limits. An `Engine(retrieval=...)` object must provide
  `reranker.score(query, documents)`, as `RetrievalPipeline` does.

- Tiered admission (#130). Every forecast cell reports `pi`, the posterior chance that
  its accepted-defect share is within the risk class's epsilon, and a `tier`: `trusted`
  when `pi >= admission_quantile` (0.80), `on-trial` when
  `trial_probability <= pi < admission_quantile` (0.20), `excluded` below that.
  `admissible` is true exactly when the tier is trusted, which is the cell the earlier
  cap admitted. Trusted and on-trial cells with enough credit compete together on one
  drawn sample; when there is none, the cells with enough credit whose `pi` is at least
  `all_excluded_factor` (0.5) times the best `pi` compete instead, so a sample is drawn
  for every decision and `exploration.pool` records `trusted-and-on-trial` or
  `all-excluded`. **Changed meaning:** `cap_met` is now true when the chosen cell is
  trusted, and `needs_review` is its opposite; the flag is advice to the caller and
  nothing is enforced or recorded for it. Widening runs while every forecast cell is
  excluded (round trigger `all-excluded`) and stops at the first trusted or on-trial
  cell (`widening_stop` `pickable`). `[sampling]` gains `trial_probability`, from 0 to
  `admission_quantile`, and `all_excluded_factor`, from 0 to 1; a value outside its
  range is refused by key name. **Retired:** `on_cap_unmet`. An explicit configuration
  file no longer has to state it, the packaged default drops it, and a file that still
  sets it loads with the value ignored and one notice on standard error. Receipts no
  longer record it, `exploration.reason` no longer takes `disabled-cap-unmet`, and
  `why` no longer takes `lowest-bound`; `silent-cap` now marks a cell outside the pool
  and quotes its `pi`. Loading a v11 decision recomputes `pi` and refuses a changed
  `pi`, `tier`, `admissible`, pool, chosen cell or flag. `v10`, `v9`, `v8` and `v7`
  receipts keep their recorded cap, policy and widening labels, and keep loading,
  observing, replaying and reporting.

- Beliefs for active time and each token kind, and a credit check on the 80% point
  (#132). A `howhard-decision-v11` cell holds one log-normal belief for active time and
  one per token kind (or one for total `tokens` when its forecasts do not state usage by
  kind). The experts' forecasts of a value are merged on the log scale, and their
  disagreement and the stated ranges `seconds_ci` and `token_usage_ci` set the belief's
  spread, never below the minimum (1.007 by default). Runs of the same cell update the
  beliefs, each at the weight the outcome counts give it: active time from every scored
  evidence candidate of the cell that recorded a time, a token kind from those with a
  `complete` `execution_usage`, and the total from those that recorded `tokens`. Each
  scored candidate and each row of `semantic.duration_observations` carries the run's
  `tokens` and `token_usage`. `T`,
  `needed_credit_usd` and `session_cost_usd` are the beliefs' averages; this replaces the
  per-expert active-time calibration for v11 decisions. Each cell reports `active_time`,
  `token_beliefs`, `credit_variance` and `credit_p80_usd`, and `credit_ok` now requires
  `max(needed_credit_usd, credit_p80_usd) <= available_credit_usd`, so a run must fit the
  remaining credit four times out of five and not only on average. A cell that passed
  the credit check on its average alone can now be refused; the `insufficient-credit`
  explanation and the no-schedulable-candidate error name the amount that was checked.
  The plain output of `pick` and `summary` adds a `credit_p80_usd` column. Optional
  `[sampling]` keys `model_worth` (5), `task_worth_amount` (1), `duration_miss` (1.3) and
  `scatter_share` (0.5) are stored in the receipt's policy. Loading a v11 receipt
  recomputes its beliefs, `T`, the credit numbers and `credit_ok`; `v10`, `v9`, `v8` and
  `v7` receipts keep their own active-time calibration and credit check and load,
  observe, replay and report as before. Hosts are asked to record usage by token kind and
  active time apart from waiting.

- Outcome beliefs on the log-odds scale (#133). A cell now holds two independent
  beliefs in place of each expert's Dirichlet posterior: one for its loud rate and one
  for its accepted-defect share (silent results / accepted results). The experts'
  forecasts for a cell are first merged by their weights on the log-odds scale into one
  forecast per rate, so experts that disagree make it less certain. Each belief starts
  as a bell curve on one fixed grid of 2,501 log-odds points whose average equals that
  forecast and whose width is that of a record worth `N_start` runs (4.32 runs for the
  accepted-defect share, 3.81 for the loud rate); a stated `loud_ci` or `silent_ci` can
  widen the start, up to the flat belief, and never narrows it. The cell's counted runs
  then reshape it. **Changed behaviour:** the forecast no longer fades out after two
  counted runs and there is no unit base of `(0.88, 0.08, 0.04)`; the forecast keeps
  the weight of `N_start` runs however many are counted, so `pi`, tiers, `J`, `cost_sd`
  and sampled costs differ from earlier builds for the same inputs. `pi` and
  `admission_risk` are read from the accepted-defect belief. `P_loud` and
  `P_silent_accepted` keep `{mean, lower, upper}`; **`P_clean` and `P_silent` now carry
  `mean` only**, because neither has a belief of its own, and the rendered table prints
  no range for them. Until the cost is averaged over the beliefs, `J` is the same
  formula at `P_loud = E[theta_l]` and `P_silent = (1 - E[theta_l]) * E[S]`, and the
  draw takes one uniform number per rate and cell, read at the first grid point whose
  running total reaches it. Every value of a cell is now one belief merged over the
  experts, so `cost_sd` adds the variances of the two rates to the active-time term and
  has no separate between-expert term, and its sampling cell no longer depends on the
  sampled expert. New optional `[sampling]` settings, each positive:
  `task_worth_silent = 32` and `task_worth_loud = 16`, beside the shared
  `model_worth = 5`. **Retired:**
  `sampling.prior_strength`, `sampling.min_concentration` and
  `sampling.max_concentration`; a file that still sets one loads with the value ignored
  and one notice per key on standard error, and decisions are the same as without it.
  A v11 receipt has `semantic.interval_kind` `log-odds-grid`, stores
  `outcome_beliefs.loud` and `outcome_beliefs.silent` (`prediction`, `stated_spread`,
  `n_start`, `spread`, `centre`, `counts`, `mean`, `lower`, `upper`, plus `pi` on
  `silent` and `attempts` and `odds` on `loud`) in each `semantic.sampling.cells` entry
  in place of `outcome_posterior` and `concentration`, and stores the three worths, not
  the retired keys, in its sampling policy. Loading a v11 decision recomputes both
  beliefs, the `P_*` fields, `pi` and `J`, and refuses a receipt with a changed number.
  v11 decisions stored by earlier unreleased builds no longer load. `v10`, `v9`, `v8`
  and `v7` receipts keep their recorded posteriors and policy and keep loading,
  observing, replaying and reporting.

- Host-aware forecast band and reserved forecast slots (#131). Both edges of the fit
  band's clearing interval now follow the share of its failures that the asking host
  catches before acceptance. From the failed routed runs on record (finished `loud` or
  `silent` runs whose decision receipt holds a forecast for the cell that ran, each
  weighing `0.5^(days / half_life_days)`, with one ticket's failed runs counting as one
  run at most) the filter computes `d_0 = (1 - 2 * epsilon) / (1 - epsilon)`,
  `d(all) = (C_all + 12 * d_0) / (F_all + 12)` and
  `d(host) = (C_host + 12 * d(all)) / (F_host + 12)`, where `F` sums the failed runs
  and `C` the `loud` ones, for all hosts and for the host named with `--host`. A
  receipt with no host name, or older than v11, counts under the one unnamed host. The
  band starts at the first cell with
  `P_clear >= e = max(min_clear_probability, 1 - epsilon / (1 - d + epsilon * d))` and
  ends at the first reliable cell within
  `g = min(overpowered_gain_margin, overpowered_gain_margin * epsilon / ((1 - epsilon) * (1 - d)))`
  of the strongest cell. At `d >= d_0`, and so with no failed run on record, `e` and
  `g` are the configured 0.5 and 0.05 and the band is unchanged; at `epsilon = 0.10` a
  host that catches half of its failures gets 0.818 and 0.0111. When no cell reaches
  `e`, the band starts at the first cell with the highest `P_clear` if that reaches
  `min_clear_probability`. The timely interval keeps the configured values.
  Two of the `max_forecast_cells` slots are reserved: the core is the band's first
  `max_forecast_cells - 2` cells, and up to two further cells are forecast, first for
  model families with no run among the evidence candidates (at `P_clear >= 0.2`), then
  for agents with no core cell (at `P_clear >= e`): a proven family whose `agent` is
  missing takes at most one slot for that agent, and an agent whose unproven family
  already took a slot counts as served. Each slot goes to the nearest qualifying cell.
  A slot that no family takes goes back to the band, so with no family to reserve for
  the forecast cells are the band as before. A
  forecast request can therefore include a cell classified `underpowered` or
  `overpowered`. Widening takes the next stronger cell with no forecast: band cells
  beyond the core, then overpowered cells, skipping reserved cells. New optional
  `[capability]` settings: `caught_share_worth = 12`, `reserved_forecast_cells = 2`
  (an integer below `max_forecast_cells`; 0 turns the rule off) and
  `unproven_clear_probability = 0.2`. A v11 receipt's capability block stores
  `caught_share` (`host`, `F_all`, `C_all`, `F_host`, `C_host`, `d_0`, `d_all`,
  `d_host`, `e`, `g`), `core`, `proven_families` and `reserved` (each cell's `key`,
  `reason` and `bar`); loading recomputes them and refuses a receipt whose band, core,
  reserved cells or widening do not follow from its stored numbers. `report` lists
  them per decision under `filter_quality.bands`. `v7` to `v10` receipts load, observe,
  replay and report as before.

- Fix: a capability probability can no longer round above 1 (#146). When many clean
  runs at the strongest cell left almost no posterior mass above it, the running sum
  behind `P_clear` and `P_timely` could come out a few units in the last place above 1
  (for example `1.0000000000000004`). The receipt was saved, then refused on load with
  `probabilities must be monotone along this task's order`, which also stopped
  `observe --decision` and `report` on that store. Because run weights depend on each
  run's age in seconds, the same scenario failed only some of the time. Both
  probabilities are now held within [0, 1] when they are computed; the receipt check
  is unchanged, so a receipt with a probability above 1 is still refused, including one
  stored by an earlier build.

- Stored forecasts are reused per host and merged on each value's own scale (#136). A
  prototype now keeps one stored Stage 2 forecast per cell and host, and a request
  reuses only the forecasts made under its own `--host` name; a request with no name
  reuses only forecasts stored with no name, which includes every forecast stored
  before hosts were named. A new forecast replaces the same host's forecast whole and
  leaves the other hosts' forecasts stored. When several matched prototypes store a
  usable forecast, the loud rate and the accepted-defect share are merged on the
  log-odds scale and active time and each token kind on the log scale, at each
  prototype's share of the match weight; the merged row always states ranges, which
  hold each forecast's own spread plus the distance between the forecasts, so forecasts
  that disagree widen them. One usable forecast is reused unchanged. A token kind that
  every usable forecast states as exactly zero stays exactly zero, and a stored forecast
  without the six token kinds is not reused for a cell priced by kind. Stage 2 no longer
  builds a forecast from prototype statistics or from the `(0.88, 0.08, 0.04)` base: a
  cell with recorded runs and no stored forecast under the request's host goes to the
  forecaster, once per cell and host, so a warm store answers its first request of each
  host with a non-null Stage 2 `baseline_request`. Stage 1 and prototype matching are
  unchanged, and a split copies every host's stored forecast to each child. A calling
  agent that returns the full forecast panel must repeat each reused row unchanged. A
  v11 receipt lists every reused cell in `semantic.stored_forecasts` (each source's
  prototype, match weight, share, host and stored row, and each value's merged centre
  and spread); loading it recomputes the shares, the merge and the row, and refuses an
  altered one or a source stored under another host. `howhard.prototypes.stored_forecasts`
  returns one entry per prototype, cell and host. The inference cache of an explicit
  backend is keyed by the host's name too, the unnamed host being a key of its own: an
  answer cached for one host is never returned or stored for another, a second host's
  identical request calls the backend again, and answers cached by earlier builds are
  not read. No configuration key is added and an existing store loads unchanged. v11 decisions stored by earlier unreleased builds no
  longer load; `v7` to `v10` receipts keep loading, observing, replaying and reporting.

- Corrected prediction (#139). Every belief now starts from a prediction, not from the
  merged forecast itself:
  `phi(prediction) = phi(level) + gamma * (phi(guess) - phi(usual))`, on the log-odds
  scale for the loud rate and the accepted-defect share and on the log scale for active
  time, total tokens and each token kind. `level` (what happened) and `usual` (what had
  been forecast) come down a ladder of five rungs: all hosts, this host, this agent
  under it, this family under it and this cell under it. Each rung is the weighted
  average of its runs and the rung above, which is worth `model_worth = 5` runs at the
  family rung and the new optional `[sampling]` setting `rung_worth = 40` (positive)
  elsewhere; above all hosts both equal the guess. The runs are the finished routed
  runs on other tasks: outcome `clean`, `loud` or `silent`, with a decision that stored
  a forecast for the cell that ran, under the host and agent that decision stores. The
  decision's evidence candidates, runs with no decision and `interrupted` runs enter no
  ladder. A run weighs its age factor, and all runs of one ticket together count for at
  most one run. `gamma`, the weight on the forecaster's judgment, is measured once per
  kind of value from all hosts' runs: the gap that happened between the runs forecast
  above usual and the rest, divided by the gap that was forecast, held in `[0, 1]` and
  leaning on 1 at the worth of `rung_worth` runs. The family's own runs set how firmly
  a prediction is held (`worth = n_family + model_worth`), and for an amount the ladder
  of squared misses gives `D`, the typical miss left after the correction, in place of
  the fixed `duration_miss`. **Changed behaviour:** with finished routed runs on
  record, predictions, `pi`, tiers, `T`, credit, `J`, `cost_sd` and sampled costs differ
  from earlier builds for the same inputs; with an empty record every prediction is the
  merged forecast, `gamma` is 1, `worth` is 5 and `D` is 1.3, as before. A v11 receipt
  stores `semantic.prediction`: per kind of value `n`, both groups' sums, `gamma_hat`
  and `gamma`; per forecast cell and value the `guess`, each rung's sums, `level`,
  `usual`, `prediction`, `worth`, `N_start`, `s_stated`, `s` and, for an amount, `D`.
  Each amount belief also reports `prediction_seconds` or `prediction_tokens` beside
  its forecast. Loading a v11 decision merges every guess again from the frozen
  forecasts, recomputes every derived number from the stored sums, and refuses a
  receipt whose numbers do not follow. v11 decisions stored by earlier unreleased
  builds no longer load. Runs with receipts older than v11 sit under the unnamed host
  and the unnamed agent; `v10`, `v9`, `v8` and `v7` receipts keep loading, observing,
  replaying and reporting unchanged.

- Relatedness discounts (#134). A recorded run now counts as outcome evidence for cells
  other than the one that ran it, at a discount set by how related the two cells are:
  1 for the same cell, `effort_discount` (0.5) for the same family at another effort,
  `model_discount` (0.25) for another family of the same agent and `agent_discount`
  (0.25) for another agent; the first that fits is used. A run's weight for a judged
  cell is `weight * similarity * age factor * discount`, and the per-ticket limit is
  applied after the discount, per judged cell, so one ticket still counts for at most
  one run. **Changed behaviour:** a cell's two outcome beliefs, and so `pi`, tiers, `J`
  and sampled costs, now move with the runs of related cells; a cell with no run of its
  own no longer always keeps its start. Only the outcome counts change: active time and
  tokens still count runs of the same cell alone, now limited per ticket over that
  cell's own runs, and the capability threshold keeps its own strength factors. A
  cell's family comes from the model registry and its agent from the optional `agent`
  label of its candidate. A run's agent is the label stored for the chosen cell in the
  receipt its `decision_id` names; a run with no decision, a receipt older than v11 or
  an unlabeled candidate belongs to the one unnamed agent, as does an unlabeled cell of
  the request. New optional `[sampling]` settings `effort_discount = 0.5`,
  `model_discount = 0.25` and `agent_discount = 0.25`, each in `[0, 1]` and refused by
  key outside it; with all three at 0 only a cell's own runs count. A v11 receipt
  freezes the three discounts in its sampling policy, stores each scored candidate's
  `agent`, and stores every candidate run once in `semantic.outcome_observations` with
  the run's own `family`, `effort`, `agent` (null when unnamed), `outcome`, `ticket` and
  its `weight` before the discount, in place of one row per counted cell with
  `discount` and `ticket_share`. Each forecast cell in `selection.cells` gains
  `outcome_counts`: the sums `n_clean`, `n_loud` and `n_silent` and `runs`, the number
  of runs behind them. No row per run and cell is stored, because each run's relation,
  discount, ticket share and weight follow from the stored labels and the frozen
  discounts; `howhard.decisions.counted_observations(receipt, cell)` computes them on
  demand (`id`, `relation` of `cell`, `family`, `agent` or `other`, `discount` and
  `weight` after the limit). Loading a v11 decision recomputes them from the stored
  labels and policy and refuses a receipt whose sums or run count differ; an
  observation's own cell need not be a forecast cell.
  v11 decisions stored by earlier unreleased builds no longer load. `v10`, `v9`, `v8`
  and `v7` receipts keep their own evidence shapes and keep loading, observing,
  replaying and reporting.

- Cost averaged over the beliefs, its exact spread and a draw of every uncertain value
  (#135). **Changed behaviour:** `J` is now the cost to an accepted result averaged
  over the cell's beliefs, `(C_run + lambda_per_hour * E[T]) * E[R] + C_loud * (E[R] - 1)
  + C_silent * E[S]`, where `R = 1 / (1 - loud rate)` is the attempts until a run is not
  loud and `S` the accepted-defect share; it replaces the cost at the posterior means.
  `expected_attempts` is `E[R]`, which is above `1 / (1 - P_loud)` because the retry
  factor is curved: at the same average loud rate a wider loud belief now charges more
  attempts and a higher `J`. `cost_sd` is the exact spread of that cost from the means
  and variances of four independent beliefs (credit, active time, the loud rate and the
  accepted-defect share); it replaces the first-order estimate that treated run cost as
  exact, so a wider stated range on active time or on a token kind raises that cell's
  `cost_sd` and changes no other cell's numbers. Eligibility keeps its rule,
  `J(c) - J(c*) <= uncertainty_multiplier * (sd(c*) + sd(c))` with a class
  `explore_within` capping the gap, on the new `J` and `cost_sd`. The draw no longer
  samples one expert: every forecast cell draws one value of its accepted-defect share,
  its loud rate, its active time and its token counts, priced at the cell's rates, and
  the lowest sampled cost among the eligible cells wins. The numbers are
  `((r >> 12) + 0.5) / 2^52` from raw `numpy.random.PCG64` output seeded with the stored
  `seed`, four per forecast cell in the order of `semantic.sampling.cells`, so **a seed
  gives a different choice than in earlier builds** and a replay does not depend on a
  library's distribution methods. Each `semantic.sampling.cells` entry gains `sampled`
  (`S`, `u`, `seconds`, `credit`) and drops `expert`; `semantic.sampled_expert` is no
  longer written. The `sampled-cost` explanation in `why` compares the parts
  `run = q * K_s * R_s`, `time = lambda_per_hour * T_s * R_s`, `loud = C_loud * (R_s - 1)`
  and `silent = C_silent * S_s`. Loading a v11 receipt recomputes `J`,
  `expected_attempts` and `cost_sd` from its beliefs and replays the draw from its seed:
  a receipt whose `J`, `expected_attempts`, `cost_sd`, sampled value, `sampled_J`,
  `exploration.eligible_cells` or chosen cell differs is refused with a message that
  names the field. No configuration key is added. The token beliefs now also count a
  same-cell run that records a `complete` `execution_usage` and no active time, at the
  weight a run of its own cell carries: such a run has a row in
  `semantic.duration_observations` with `active_seconds` null, moves the token beliefs
  and leaves the active-time belief unchanged. A same-cell run that records only a total
  `tokens` count, with neither an active time nor complete usage, has a row as well and
  moves the total-`tokens` belief alone. v11 decisions stored by earlier
  unreleased builds no longer load. `v10`, `v9`, `v8` and `v7` receipts keep the cost at
  the posterior means and their recorded draw, are not replayed, and keep loading,
  observing, replaying and reporting.

- Refined constants (#137). Eleven estimated constants (`half_life_days`, the three
  discounts, `rung_worth`, `task_worth_silent`, `task_worth_loud`, `duration_miss`,
  `scatter_share`, `task_worth_amount` and `capability.caught_share_worth`) are now
  re-estimated from the store's own record, with no setting and no tuning. A scored run
  is a finished routed run with a `howhard-decision-v11` receipt; its beliefs are
  rebuilt with each value tried, only from the rows and amendments observed before its
  decision, and scored by the log probability they gave to its outcome, its active time
  or, for a failed run, whether its host caught it. Only the candidates a receipt stores
  are left out of its rebuilt ladders, so a decision whose prototypes matched more than
  `comparison_cap` runs is rescored with the extra matched runs as history. The
  constants are tried one at a time in a fixed order, and one leaves its default only
  when at least 200 runs are scored and the mean gain exceeds twice its standard error;
  `duration_miss` and `scatter_share` also try the values the record measures. **Changed
  behaviour:** once 200 scored runs exist, `observe` (and `usage attach`) and `flush`
  may publish `refined-constants.json` in the state root, and the engine applies it at
  refresh, in the order default, refined, configured; a key set in the configuration
  file is never tried, so setting a key pins it. Decisions never start a refinement, and
  with fewer than 200 scored runs every constant keeps its default. A refined value is
  stored in the receipt's existing sampling and capability policies; no receipt field is
  added, and a refinement that moves a constant makes requests prepared before it stale.
  `observe --json`, `usage attach --json` and `flush --json` add `refinement` beside
  `memory_update` (Python `Engine.last_refinement`); a failed refinement is reported
  there and never fails the observation or the flush. `v10`, `v9`, `v8` and `v7`
  receipts keep loading, observing, replaying and reporting; their runs, under any host
  and agent names imported for them, are history for the rebuilt predictions and are
  never scored.

- Antigravity usage collectors (#156). `usage collect` and `usage attach` accept
  `agy-print-v1` for `agy --output-format stream-json` output and `agy-transcript-v1` for
  a conversation's `transcript.jsonl`, both at Antigravity `1.5.18`. Input excludes cache
  reads and output already includes thinking. The stream's cumulative `result.usage` is
  collected directly only for a fresh single-turn span; a resumed span needs an explicit
  `baseline` and is otherwise unavailable. Transcript `PLANNER_RESPONSE` steps count once
  per `step_index` and are complete only when all are `DONE`. Both check the conversation
  and model identity and keep the manifest's `agy/<slug>` model on segments, so a rate
  card for that name prices them.

- Memory reads wait for an admitted write (#154). A memory read, including the first
  read of a new store while another client creates its memory schema, now takes the
  same shared data locks as evidence reads. One that meets an admitted mutation's
  SQLite commit waits for it within the store's bounded admission, or ends with
  `WriteTimeout` (`write_timeout`) at its deadline, instead of failing at once with
  `write_dependency_failed: ... database is locked`. Two concurrent request
  preparations on a new store no longer fail this way. An out-of-protocol SQLite
  writer still causes an immediate dependency failure.

## 5.0.0 — 2026-11-24

- Dynamic synthesized `(task, context)` prototypes with materialized per-cell priors and
  sufficient statistics in `payloads.sqlite3` (`prototypes`, `prototype_members`,
  `prototype_cells`, `prototype_meta`): strip one-off worker wrappers, issue IDs, commit
  hashes, and temporary scratch paths when synthesizing representative tasks, match
  incoming tasks on task-only text (`score > 0`) without shared project boilerplate
  inflating similarity, maintain cell statistics incrementally on `observe`, replay
  affected prototypes reversibly across `amends` and `measurement_corrections` while
  excluding `interrupted` runs, backfill pre-existing `outcomes.jsonl` histories online,
  and split heterogeneous prototypes (`member_count >= 12`) into sharper child prototypes
  (#123).

- Cold-start-only `baseline_request` and provider-free warm routing: evaluate stateless
  Stage 1 (`filter`) and Stage 2 (`forecast`) priors once per unseen `(prototype, model,
  effort)` cell on the prototype's representative `(task, context)`, emit
  `baseline_request = null` when matched prototypes already cover all cells (or request
  Stage 2 forecasts only for newly added unseen cells), complete warm `pick`/`summary`
  and `howhard context --auto-decide` locally without an LLM provider when no active
  editable semantic memories exist, and retain bounded multi-corpus `BM25Index` (16 FTS5
  snapshots) and `HNSWIndex` (64 graphs) caches with query-vector memoization (#123).

- Continuous cold-start prior decay and `howhard-decision-v10`: decay cold-start forecast
  prior concentration linearly over empirical cell weight (`tau_emp = 2.0`) into an
  empirical base floor (`kappa_floor = 1.0`, `b_0 = (0.88, 0.08, 0.04)`) so zero-shot
  guesses carry exact zero weight once `W_emp >= 2.0`, retrieve per-cell capability,
  duration, and outcome precedents (`score > 0`) without global top-8 truncation, and
  emit `howhard-decision-v10` (`howhard-semantic-v7`, `howhard-capability-v5`,
  `howhard-agent-request-v6`) while preserving full `v9`, `v8`, and `v7` frozen receipt
  loading, observation, belief replay, and reporting (#123).

## 4.0.0 — 2026-11-21

- Breaking storage change: `payloads.sqlite3` replaces `<state_root>/requests/*.json`
  and `<state_root>/decisions/*.json`, storing complete request and decision JSON
  losslessly as zstd-compressed SQLite payloads and exposing indexed decision summaries
  without decompressing semantic evidence. Runtime commands and APIs have no legacy
  loose-JSON fallbacks and never perform automatic migration; pre-4.0 stores migrate
  offline via standalone `scripts/migrate-payloads.py` (included in the source
  repository and `.tar.gz` source distribution), which migrates and removes verified
  loose `requests/*.json` and `decisions/*.json` under store write admission
  (#109, #116).

- Concentrate the capability prior near the lower cut and keep separate clearing and
  timely-clearing intervals when their combined span exceeds `max_forecast_cells`.
  The complete inventory and both posteriors stay in the receipt. New receipts emit
  `howhard-capability-v4` blocks recording the exact forecast set, while frozen
  decision v9, v8, and v7 receipts in `payloads.sqlite3` continue to load, accept
  observations, replay, and report (#110).

## 3.4.0 — 2026-11-20

- Replace point outcome forecasts with per-cell Dirichlet–multinomial posteriors: each
  expert forecast is a bounded prior (`kappa_0 <= prior_strength`) updated only by that
  `(family, effort)` cell's own recency-weighted `outcome_observations` (up to
  `outcome_evidence_limit = 24` task-similar non-`interrupted` executions retrieved
  independently per forecasted cell, aged in chronological journal order with
  `sampling.outcome_recency = 0.95`), so global expert evidence counts no longer shrink
  unseen cells' uncertainty and heavy history on one cell cannot crowd out another.
  Forecast rows accept optional `silent_ci`/`loud_ci` 95% credible intervals that can
  only widen the prior (down to `min_concentration`, now 2.0 by default). `P_clean`,
  `P_loud`, `P_silent` and `P_silent_accepted` report real Beta mixture credible
  intervals even for `llm`-only forecasts; admission uses the 80% posterior quantile of
  accepted silent risk (`sampling.admission_quantile`, reported as `admission_risk`);
  Thompson eligibility uses posterior cost overlap, with `explore_within` honored only
  when set on a risk class. The global `sampling.explore_within` setting is rejected
  with a pointer to the risk-class setting. New receipts use `howhard-decision-v9`
  (`howhard-semantic-v6`, `semantic-reader-v7`) while frozen v8 and v7 receipts still
  load, validate and replay (#103).

- Add `interrupted` as an operational observation `outcome` alongside `clean`, `loud`, and
  `silent`, with structured causes (`usage_limit`, `provider_error`, `host_error`,
  `cancelled`, and `unrecorded`) so usage-limit and operational aborts are not misclassified
  as `loud` model failures. Keep LLM forecasts and `J` ternary while excluding `interrupted`
  runs from predictive belief replay, capability threshold learning, active-duration
  calibration, forecast error metrics, and `filter_quality` failure/disagreement resolution,
  preserving durable usage/cost/time accounting, amendment reversibility, and separate
  `outcomes.interrupted` / `interrupted_causes` report counts (#104).

## 3.3.0 — 2026-11-16

- Separate active execution duration from passive queue wait with optional
  `active_seconds` and `queue_wait_seconds` across `observe`, `--measurement-corrections`,
  `howhard-usage-manifest-v1` / `howhard-execution-usage-v1`, `evidence`, and `report`,
  scoring forecasted active `seconds` against `effective_active_seconds`, calibrating
  empirical active duration and log-normal right-tail variance (`exp(mu + sigma^2 / 2)`)
  in `J`, `cost_sd`, and Thompson `sample()`, preventing slow `clean` runs with severe
  active-duration overruns from prematurely capping capability `upper` (`P_timely`), and
  versioning new receipts as `howhard-decision-v8` (`howhard-semantic-v5`,
  `howhard-capability-v3`) while preserving frozen `howhard-decision-v7` validation and
  replay (#99).

## 3.2.0 — 2026-11-14

- Separate actual session money cost from list-price quota credit with optional
  `cost_per_credit`, explicit `session_cost_usd` and `needed_credit_usd` cell fields,
  credit-named budget fields, cost-based selection, and `howhard-decision-v7` receipt
  normalization while retaining v1–v6 receipts as historical store evidence (#95).

- Reduce the spiral project mark's uniform line weight from 20 to 17 units while
  retaining its 4.5 turns and solid black-and-white palette (#93).

- Increase the abstract geometric spiral project mark from 2.5 to 4.5 turns and
  thicken its uniform stroke from 14 to 20 units, preserving its solid
  black-and-white palette (#91).

- Replace the raster project mark with a geometric SVG spiral using only solid
  black and white, with uniform lines and no shading or texture (#89).

- Publish the clean monochrome spiral project mark in the README and documentation
  homepage, with image provenance recorded under `docs/assets/` (#87).

- Reorganize Read the Docs into Getting started, Technical deep dive, Reference and
  Project. Add a technical report explaining the credit-saving objective, independent
  LLM priors, Bayesian capability updates, predictive memory weights, risk envelopes,
  retrospective defect attribution and field evaluation. Remove historical upgrade
  pages from the live docs while retaining links to their release-tag archives (#85).

## 3.1.0 — 2026-11-13

- Version newly aggregated capability filter blocks as `howhard-capability-v2` with
  strict geometric overpowered-tail validation while accepting stored
  `howhard-capability-v1` decision v6 receipts whose expert priors uniformly match
  either the pre-#77 linear overpowered tail or the geometric overpowered tail, keeping
  receipt loading, belief replay, `observe`, and `report` working across the #74/#77
  prior change (#78).
- Concentrate the prior's overpowered tail geometrically near the upper cut so
  conditioning on weak-cell failures does not stretch the learned band in proportion to
  inventory size (#74).
- Support optional candidate `credit_budget` constraints (`available_usd` and optional
  `session_5h_remaining_usd`, `weekly_7d_remaining_usd`) in candidate lists and named
  inventories. Require uniform pricing across the inventory whenever any candidate
  declares `credit_budget`, report `needed_credit_usd`, `credit_budget`,
  `available_credit_usd` and `credit_ok` on evaluated cells while keeping `admissible`
  for accepted-result silent-risk admissibility, filter selection strictly to schedulable
  cells (`credit_ok == true`) including under `on_cap_unmet`, refuse selection when no
  evaluated cell has sufficient credit, and label cheaper unschedulable alternatives with
  `insufficient-credit` (#75).

## 3.0.2 — 2026-11-11

- Bound the learned capability band when no inventory cell reaches
  `reliability_probability`. Treat that as an explicit case: anchor the gain-margin cut
  at the lower cut and measure it against the best attained clearing probability,
  instead of running the band to the strongest cell. Easy tasks with low lower bounds
  are no longer refused with `max_forecast_cells exceeded after re-filter` merely
  because the inventory is large. Stronger cells are classified overpowered and remain
  reachable through stronger-only widening. A band that is genuinely wider than the
  budget still gets one re-filter and then the refusal. Receipt formats are unchanged
  (#72).

## 3.0.1 — 2026-11-10

- Keep concurrent routing requests valid across unrelated observations and memory
  writes. Capture one consistent read snapshot, freeze belief/capability weights, and
  validate only surfaced memory/evidence dependencies plus bound configuration (#69).
- Return typed `StaleRequest` conflicts with changed IDs/versions or evidence digests
  and a refreshed request. Preserve dependency tracking through extra retrieval,
  filtering, forecasting and widening; retain FIFO admission and strict writer revisions
  (#69).
- Preserve the original dependency conflict if refresh or failure-audit admission times
  out; return bounded recovery diagnostics without masking the changed inputs (#69).
- Record the snapshot policy and dependency manifest in new immutable receipts while
  retaining existing v6 receipt and conservative legacy v5 request compatibility (#69).

## 3.0.0 — 2026-11-09

- Accept any nonempty distinct candidate inventory and learn a task-specific capability
  order and fit band from similarity-weighted actual execution outcomes. Share the
  observation store and tempered expert-score replay with calibrated forecasts; expose
  prior-only placements, threshold evidence and filter-quality diagnostics (#66).
- Add filter → forecast requests, a default 12-cell fine-forecast budget with one explicit
  re-filter, and bounded stronger-only widening before cap-unmet fallback. Never truncate
  inventories or fabricate forecasts/outcomes for excluded cells (#66).
- Minimize expected cost to an accepted result with same-cell retries after loud failure.
  Apply epsilon to accepted-result silent defect risk, calibrate bounded sampling from
  forecast spread and predictive evidence, and restrict exploration by mean cost and
  supported uncertainty. Cap-unmet selection is deterministic and requires review (#67).
- Break the calling-agent/provider contract: decision v6 receipts include both readers
  and frozen accepted-result selection, agent requests use v5, and semantic state uses v4.
  Old receipts cannot supply new receipt-bound feedback or predictive scoring; raw
  historical evidence remains intact. Update adapters and skills; reprepare pending
  requests. C_loud and epsilon have new retry/accepted-result meanings. See the 3.0
  [archived upgrade guide](https://github.com/xu-hao/howhard/blob/v3.0.0/docs/upgrading-3.0.md)
  (#66, #67).

## 2.2.0 — 2026-11-08

- Coordinate concurrent writes inside howhard with per-store FIFO admission, finite
  waits, cancellation, automatic crash release and `writes --json` queue inspection.
  CLI `--write-timeout` and Python cancellation/error types expose contention without
  requiring agent-channel writer windows or a separate coordinator.
- Admit requests, receipts, evidence, usage amendments, memory and cache publication
  through the same store queue. Keep model calls and embedding outside write turns,
  let readers bypass waiting writers, and preserve independent store concurrency.
- Recheck evidence, memory revisions and learning events after admission. Preserve
  append-only evidence and matching stable-ID retries; refuse stale forecasts and
  conflicting patches. Unrelated historical model admission leaves disjoint inventories
  usable. Document concurrency boundaries and update native skill guidance.

## 2.1.0 — 2026-11-08

- Accept explicitly named `[inventories]` in `howhard.toml`, selected through Python
  `inventory="NAME"` or CLI `--inventory NAME`. Saved lists never override the native
  agent's supplied inventory automatically. Document external-router integration,
  distinct provider route identities and shared project learning across providers
  while retaining observed model/control attribution.

- Update the quickstart to install the published PyPI backend and explain the current
  plugin, real-task, feedback and memory workflow without release-history setup notes.

## 2.0.0 — 2026-11-07

This source version prepares the 2.0.0 release. Until the corresponding GitHub release
is published, it remains a release candidate. A GitHub tag, release and attached
distributions are separate from PyPI publication; this entry asserts neither.

- Add portable, bounded, offline usage collection for explicitly owned Codex exec/session
  and Claude SDK/session artifacts. Append usage to an existing execution through
  idempotent measurement amendments; preserve the original outcome on collection failure.
- Normalize nonoverlapping token categories, retain unknown coverage and provenance,
  refuse duplicate source claims including exact native parent-session/agent mappings, and keep client cost estimates separate from billed
  charges and historical costs with an unspecified basis. Keep task outcome, token
  coverage, bounded client estimates and authoritative billing independently recorded.
- Accept explicit category rate cards and prospective token-category forecasts. Omit
  worker money uniformly for unknown or mixed price bases; never infer host charges.
- Require decision v5, agent request v4 and semantic state v3. Older receipts cannot
  be replayed, while historical raw observations remain retained. Synchronize backend
  and native plugin versions at 2.0.0; see the [archived upgrade guide](https://github.com/xu-hao/howhard/blob/v2.0.0/docs/upgrading-2.0.md).
- Extend the host skill with owned artifact capture, rate-card provenance, honest
  partial usage, attachment retries and explicit child-session binding limits.

## 1.0.0 — 2026-10-31

### Compatibility

This is a breaking release of the LLM-only routing workflow, not a compatible patch
to the 0.6 maintenance series. See the
[upgrade guide](https://github.com/xu-hao/howhard/blob/v1.0.0/docs/upgrading-1.0.md).

- Remove statistical routing, its CLI/API/configuration surfaces and generic prior
  transfer. Native routing requires explicit host model/effort candidates and an
  independent LLM forecast; unavailable inference stops selection.
- Require `howhard-decision-v4`, `howhard-agent-request-v3` and
  `howhard-semantic-v2`. Older requests and receipts cannot be reused; no automatic
  state migration or deletion occurs. Preserve historical evidence and reprepare
  current requests; unsupported persisted inputs are refused explicitly.
- Local retrieval adds FastEmbed, ONNX Runtime and USearch dependencies and lazily
  downloads pinned models for larger searches. Qwen remains an optional extra.
- Synchronize Python and all native plugin manifests at 1.0.0. Upgrade the backend
  and installed skills separately; old GitHub releases remain available.

### Changes

- Add the portable `attribute-failure` skill for bug-fixing agents to investigate
  escaped defects through reproductions, Git history/blame and optional bisection,
  connect supported findings to original executions, and amend outcomes with explicit
  memory learning. Retain commit/PR provenance in existing artifacts and observation
  notes; uncertain attribution remains unscored. Native plugins discover both skills.

- Fix a native-runtime import-order crash in hybrid retrieval by initializing ONNX
  Runtime before USearch at the lazy dense-search boundary. Fresh and cached HNSW
  searches work without caller pre-imports; small corpora still load neither runtime.

- Add optional fixed `[retrieval]` settings for the fast ONNX or Qwen reranker,
  pinned model/artifact overrides and runtime controls. Apply the policy to routing,
  memory and evidence search; reject invalid combinations before creating state.
  Agent retrieval tools cannot change the tier, model or configuration, and no
  automatic upgrade/fallback is introduced. Policy changes invalidate pending requests.

- Use a pinned MiniLM-L4 INT8 ONNX cross-encoder as the default CPU reranker. A
  two-thread check of 200 pairs took 0.32–0.41 seconds for short inputs and 8.34–8.55
  seconds for full 512-token windows. Keep the 200-to-eight pipeline and calling-agent
  forecasts; retain instruction-aware Qwen through the optional `qwen` install extra.
  The compact default has a 512-token combined window and no instruction tuning.

- Retrieve transferable execution experience with local BM25 and HNSW, RRF fusion
  to 200 candidates and pretrained instruction-aware Qwen3-Reranker-0.6B selection
  of up to eight precedents. Keep observed model/effort/outcome/cost attached, include
  relevant failures and broader/narrower tasks, and retain the calling agent for final
  forecasts. Make every retrieval/reranking stage independently replaceable in Python.
- Expose observed runs as read-only memory experts with prospective predictive credit.
  Normalize decision support over participating experts so unrelated history cannot
  dilute retrieved experience. Rebuild derived indexes on edits/amendments without
  changing canonical evidence. Larger searches lazily download local pretrained models.

- Add an opt-in pytest-probability diagnostic benchmark comparing whole-rule versus
  applicability-condition embeddings, with and without cross-encoder reranking.
  Forty authored tasks cover paraphrases, misleading action words, exceptions,
  missing prerequisites and conjunctions. Retain labels separately, report candidate
  recall/ranking metrics and latency, and keep real-model runs outside the ordinary gate.

- Remove statistical-only routing, the internal statistical expert/risk floor, lexical
  features, outcome/resource fitting, posterior caches and generic prior transfer.
  Routing now requires independent LLM forecasts and semantic memory; missing or failed
  inference stops explicitly. Remove `--llm`, `HOWHARD_LLM`, `--cache`, prior commands,
  statistical Python APIs and configuration. State/protocol commands require no provider.
- Use LLM-reference predictive memory weights and a labeled weighted forecast envelope
  for risk checks. New receipts/requests use v4/v3 and semantic state v2; old artifacts
  remain untouched and old forecasts are unscored. Fresh-engine observations leave
  writer work pending for explicit provider/calling-agent learning.

- Clarify portable skill feedback attribution when native host APIs accept explicit
  model/effort overrides: completed execution can match the requested decision receipt
  without provider attestation; known mismatches use raw feedback and unknown cells
  remain unscored.
- Allow append-only measured-usage corrections with a validated amendment-only
  `measurement_corrections` map and CLI JSON input. Explicit replacements or null clears
  update effective regressions, worker costs and learning once while preserving raw history.
- Document a copyable coordinating-agent instruction requiring howhard before authorized
  worker delegation, with actual feedback, an independent-baseline recursion exception
  and an explicit distinction between agent instructions and host enforcement.
- Remove registry-only routing and the Python family/effort candidate filter. Every
  routing request now requires the host's native inventory; prices come only from that
  inventory. Remove packaged API prices, token mixes, family activation flags and
  unresolved default-effort handling.
- Remove checkout-local Git store discovery and old SQLite adoption inspection. Git
  worktrees use the common Git directory's store; explicit configuration/store selection
  and plain-folder state remain supported. Existing checkout data is left untouched.
- Require timestamped contextual original records, identity/inventory/cost-bound v3
  decision receipts and worktree-bound v2 agent requests. Only contextual v2 priors are
  imported/exported, including empty-store exports. Superseded records, receipts,
  requests and priors are refused rather than upgraded or read through compatibility paths.
- Explain automatic task-based Codex skill activation and optional explicit invocation.
  The coordinating agent selects a worker before spawning; subagent startup does not
  itself guarantee skill activation. Remove retired installation guidance.

## 0.6.1 — 2026-10-30

- Allow append-only measured-usage corrections with a validated amendment-only
  `measurement_corrections` map and `observe --measurement-corrections FILE`. Explicit
  replacements or null clears update effective regressions, worker costs and learning
  once while preserving the raw original, context and receipt identity.
- Preserve existing 0.6 persistence/API behavior. This additive row-semantics expansion
  leaves existing data readable; older readers refuse rows containing the new field.
- Link the live Read the Docs site from the README and release guide.

## 0.6.0 — 2026-10-30

- Accept actual native model/control inventories before forecasts, with distinct neutral
  families for new identities, persistent historical metadata and exact categorical efforts.
  The portable skill calls native CLI/API primitives without project bridges or tuning.
- Label unknown worker pricing explicitly and omit worker money uniformly when any native
  candidate is unpriced; preserve known costs and null unknowns without API-price assumptions.
- Separate current project capture from durable state, share fresh Git worktree state,
  retain valid legacy/explicit stores and refuse cross-project store reuse. Expose paths
  and intentional state selection; preserve identity on project moves, exclude resolved
  state from source capture/retrieval, and bind prepared requests to their originating worktree.
- Add direct evidence lookup, matching stable-ID feedback retries and validated raw native
  execution admission without retrospective forecasts. Include all correction notes in
  writer context while retaining amendment scoring and learning-event idempotence.
- Existing logs, receipts and prior formats remain readable. Native metadata/efforts and
  new receipts with project identity/native cost-policy fields require 0.6.0 or later;
  old unbound pending requests must be prepared again. No old state is migrated
  or deleted automatically, and generic prior exports exclude native identity-specific terms.

## 0.5.0 — 2026-10-30

- Move the canonical skill to standard `skills/howhard` discovery, with thin portable,
  Codex marketplace, Claude Code and Antigravity manifests for first-party installation.
- Retire the bespoke 0.4 `howhard skills install` command and `howhard.skill_install`
  API before 1.0. The source distribution retains the skill; the Python wheel supplies
  the backend without another skill copy. Preserve edited old copies before migration.
- Complete the existing Quickstart with source backend installation, native plugin
  setup/invocation, backend executable visibility, actual feedback and memory learning.
- Add explicit native validation and an optional third-party `skills` CLI smoke;
  keep native installations and npm downloads out of the ordinary Python gate.

## 0.4.0 — 2026-10-30

- Package one reusable howhard skill with progressive references for actual task/context
  reasoning, host-compatible delegation, outcome corrections and writable memory.
- Add offline `skills install` for Codex, Claude Code and Antigravity, with explicit
  project/user scopes, deduplicated discovery paths, identical-install reuse and
  preflight conflict refusal. Installation leaves model/provider settings unchanged.
- Document source and pinned Git installation, host capability gaps and optional
  project adapters; verify skill installation from a clean wheel.

## 0.3.1 — 2026-10-30

- Allow append-only outcome amendments to clean, loud or silent, retaining the original
  run's context and measurements and replacing Bayesian and semantic evidence once.
  Row keys and cache/prior formats are unchanged; earlier versions cannot read clean
  or loud amendments.
- Give every correction its own idempotent memory-learning event, including corrections
  back to an earlier result, and reject writer responses prepared before a correction.

## 0.3.0 — 2026-10-30

- Add LLM reasoning over original task/project text, persistent semantic memory and
  bounded evidence retrieval, with an isolated stateless forecast baseline.
- Support add, edit, remove, restore, merge and split memory operations through the
  CLI, Python API and LLM writer, with transactional edits and preserved history.
- Update approximate predictive weights from actual selected-action forecasts and
  effective outcomes, including resource evidence, amendments and fresh edit versions.
- Reuse an authenticated Claude CLI with tools disabled, accept custom adapters and
  expose a calling-agent protocol. Explicit LLM errors remain explicit; automatic
  statistical fallback is labeled.
- Preserve semantic forecasts and memory versions in receipts, audit inference and
  writer usage, and report observed-action forecast metrics and unknown costs honestly.
- Add a real-project evaluation protocol. Keep correctness fixtures separate from
  routing-quality evidence; defer Read the Docs publishing.

## 0.2.0 — 2026-10-29

- Condition predictions on task descriptions and project snapshots that are captured
  afresh for every decision, including working-tree changes and optional measured coverage.
- Learn shared, family-specific and effort-specific contextual outcome effects, plus
  contextual token and time effects, using a deterministic local lexical encoder.
- Save decision receipts so later observations keep the original task and project
  context. Add task-text/file inputs and `observe DECISION_ID OUTCOME` to the CLI.
- Preserve missing context in legacy rows, retain original context on amendments,
  and version caches and prior transfers without exporting raw text or snapshots.
- Marginalize inactive coefficients exactly to keep fitting practical on small logs.

## 0.1.0 — 2026-10-29

- Start without configuration: packaged registry, prices, risk policies and priors,
  automatic local learning, and a standard policy for new task names.
- Choose model and effort with Bayesian clean/loud/silent outcomes, exact log-normal
  cost/time regressions, Thompson sampling, a silent-failure cap and explanations.
- Record outcomes in a strict append-only journal, amend escaped failures and flush
  into the outcome log. Cache posteriors and refit from all evidence with warm starts.
- Transfer shared learning between projects without exporting run records or project effects.
- Add the Python API, six CLI commands, acceptance tests, wheel checks, canonical
  documentation, contributor guardrails and release versioning.
