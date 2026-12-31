# Task text and changing project context

The independent LLM receives the original task text, the project's observable attributes and
a short {ref}`project description <project-description>`, not the project's files. It uses no
lexical feature hashing or contextual regression. Retrieval represents earlier tasks the same
way, and the coarse threshold reader uses its relevance scores; it does not replace the
original task text. Historical observations preserve
the task and snapshot captured for the actual execution. The memory reader's `request`
carries the same short description, for the task and for each earlier run it shows, in place
of the project's files.

## Capturing project state

The current working directory (or the explicit config's directory) is inspected for
each `pick` and `summary`, including repeated calls on the same `Engine`. Git-backed
scans respect tracked files and untracked files allowed by Git's ignore rules. Other
directories use a bounded filesystem scan. Generated state such as `.howhard`, virtual
environments, dependency trees, symlinks, Windows directory junctions, and build output
is excluded. On Windows, captured README, manifest, source-head, `.howhard-description`, and
`project.read` text normalize Windows CRLF (`\r\n`) line endings to `\n` and strip an
optional leading UTF-8 BOM from `.howhard-description`. POSIX retains the original line endings in captured and retrieved text and the original UTF-8 decoding of the description file.

The snapshot records parameters, bounded project text, the current Git revision when
available, a fingerprint, whether the file limit was reached and, when the project has one,
its description file. The project text holds the README and manifest files, the top-level
README first, then the heads of source files. A line of a form feed and the file's path starts
each README or manifest, and a form feed alone ends them, followed by `…` when a capture limit
cut the last one; text stored before 7.1.0 has no such marks. The fingerprint also
tracks file sizes and modification times; revision alone would miss working-tree edits.
Parameters are observable proxies, such as source suffix diversity for language count
and file naming for test presence. A bounded working-tree scan is not a semantic model
of the entire repository or an atomic filesystem transaction.

Callers may supply parameter overrides or a complete saved snapshot through the API's
`project_context` argument, or a JSON file via `--project-context PATH`. Parameter keys
are `files`, `source_bytes`, `languages`, `test_files`, `manifests`, `changed_files`,
`has_ci`, `has_lockfile`, `has_typing`, and `coverage`. Counts are nonnegative integers,
flags are booleans, and coverage is null or a fraction in `[0, 1]`. Missing overrides
are gathered automatically. No coverage value is guessed from the existence of tests.

(project-description)=
## The project description

Retrieval, the independent reader and the memory reader are told what the project is in a few
sentences, not through its files. Write those sentences into `.howhard-description` at the top
of the repository and commit it with the project:

```text
howhard chooses the model and reasoning effort for a task an AI agent delegates. It reads
the task, the project and a writable memory, learns which models clear tasks like it, and
forecasts outcomes, tokens and time to pick the cheapest accepted result. It is a Python
library and command line with an SQLite store.
```

- **Content.** A factual account: what the project is for, its domain, main languages and
  constraints. No opinion on difficulty or on models. About 600 characters, at most 1,000:
  a longer file is refused with a message saying to shorten it. An empty file counts as none.
- **Captured per decision.** The snapshot keeps the file's text as `description`, so a
  stored run keeps the description it was made with; later edits do not change it.
- **Fallback.** Without the file, the description is derived from the snapshot's project
  text. It is the opening prose of the top-level README (`README.md`, then `README.rst`,
  `README.txt` and `README` before translations such as `README.cn.md`), read to that file's
  end and no further: titles, badges, images, HTML and its comments, reStructuredText
  directives with their bodies, code blocks and lines of only links are skipped, list items
  are kept, and sections about installing, usage, building, testing, contributing or the
  license are passed over (the document's own title, a first heading of level one or an underlined one, is never treated as such a section). It
  is cut on a sentence boundary at about 600 characters, and a sentence a capture limit broke
  off is dropped. Without such prose it is the manifest's `description` (for example in
  `pyproject.toml` or `package.json`); comments and docstrings at the head of source files are
  never used. Runs stored before the file existed, or by earlier versions, get their
  description the same way from their own stored text; nothing stored is rewritten. Text
  stored before 7.1.0 has no file marks, so its README is read from the start of the text up
  to the first line of source code. A matched prototype keeps the description of the run it
  represents.
- **Keeping it current.** The description is an ordinary repository file: revise it when a
  change alters the project's purpose, scope or main languages. `context` reports where the
  request's description came from in `project_description`: `source` is `file`, `derived` or
  `none`, with the `text` used. When Git shows the top-level README changed in a commit after
  the description file last changed, and the file has no uncommitted revision,
  `project_description.stale` names both commits. It is a prompt to check, never a refusal:
  many README edits (a quickstart, badges) do not change what the project is.

The full capture (READMEs, manifests, source file heads) stays in the snapshot and its
fingerprint; only what retrieval and the readers see changes.

In the memory reader's `request`, the task's `context.project_context` and the
`project_context` of each earlier run it shows (in `evidence`, and in the rows that
`evidence.search` and `evidence.read` return) hold only `parameters`, `revision` and
`description`, or `null` for a run recorded without a project. Each run shows the description of
its own stored snapshot. Only the request shown to the reader is shortened: the receipt, the
observed run and the `memory learn-context` request for the memory writer keep the whole
snapshot. A reader that needs a file asks for it with `project.read`, which is refused once the
project no longer matches the snapshot the request was made for.

## Record the decision-time context

```sh
howhard pick specified-implementation --candidates /tmp/host-candidates.json --text "Make transaction rollback safe" --json
# Copy decision_id from the result, then execute the task using its chosen cell.
howhard observe DECISION_ID clean --tokens 12000 --seconds 45
```

Every pick saves a content-addressed receipt in `payloads.sqlite3` in the backend state
root reported by `howhard paths` (local `.howhard` for plain folders). Its ID is
printed in text and JSON output. The receipt includes the chosen cell, task description,
project snapshot, seed and risk class. New receipts also retain `request_snapshot`:
the snapshot weight policy and exact surfaced dependencies used by the staged request.
Unrelated concurrent writes leave those prospective inputs unchanged; a changed
dependency returns a [structured conflict and refresh](concurrency.md).
A later observation resolves the receipt by its 64-character SHA-256 ID from
`payloads.sqlite3` and copies that original context into the append-only row. It does
not rescan the newer project or read loose JSON directories in the state root.
`--save-decision PATH` exports the receipt to an explicit file for another process; the
short observe form also accepts that file path. Explicit four-argument observe supports
`--decision ID` or `--decision PATH` and refuses conflicting task/cell/context arguments.

```python
import json
from pathlib import Path
from howhard import Engine

inventory = json.loads(Path("/tmp/host-candidates.json").read_text())
engine = Engine()
choice = engine.pick("specified-implementation", "Make transaction rollback safe", native_candidates=inventory, seed=42)
# The repository can change while the delegated task runs.
engine.observe_decision(choice["decision_id"], "clean", tokens=12000, seconds=45)
```

`--text-file PATH` reads a task description as UTF-8 (accepting an optional UTF-8 BOM and
CRLF newlines). Prototype synthesis (`prototypes.canonical_task_text`) strips one-off
worker wrappers, issue numbers, commit hashes, POSIX `/var/tmp/...` and `/tmp/...` scratch
paths (including the suffix of `./tmp/index.md` on POSIX), and on Windows, temporary paths (`%TEMP%`, `%TMP%`, `$env:TEMP`, `%LOCALAPPDATA%\Temp`,
`C:\Users\<user>\AppData\Local\Temp\...`, `C:\Windows\Temp\...`, `C:\Temp\...`, configured
Windows `TEMP`/`TMP` roots, mixed `/` and `\` separators, drive-letter casing, Unicode,
quoted scratch paths with spaces, and `\\?\` extended-length prefixes) while keeping
ordinary project and application-data paths intact and preserving the caller's exact
`task_text` in the decision receipt and recorded row. The longer observe form remains
available and accepts `--text` or `--text-file`; without a receipt it captures context
at observation time. Use a receipt when the task changed project state. A receipt can
also be passed to `Engine.observe(..., decision=...)`. Amendments always retain the
original run's text, project snapshot and usage measurements.


## Two reader stages in a frozen request

`context` first returns a capability-filter baseline and memory request over the full
inventory. The filter states each cell's probability of clearing the task, and the
task-specific order is recomputed from those values for each decision. Submitting the
filter to `decide` returns a new request ID for calibrated forecasts over the fit band.
Both stages keep the original task and project snapshot and independently reject stale
evidence or memory. The stored request refers to its ordered raw runs and exact memory
versions, so it can replay the same snapshot after new runs, unrelated edits or a
journal flush. Retrieval and each stronger-only widening round also return bound
request IDs. Follow the returned `stage` until a `decision_id`
is produced. Neither clean baseline includes earlier execution evidence or memories.

The receipt freezes full inventory coverage, capability positions/classes, prior-only
placement labels, learned threshold probabilities, widening, cross-reader disagreements,
and stage-2 forecasts/selection. Stage 2 records same-cell retry cost, accepted-result
silent-risk bounds, calibrated uncertainty and exploration status. One later observation
uses this original receipt to update both readers. See [capability filtering](capability.md)
and the {ref}`selection contract <accepted-result-selection>`.
