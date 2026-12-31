# Quickstart

You need Python 3.11+, Git, a POSIX shell or Windows PowerShell (native Windows without
WSL is supported), and a current Codex, Claude Code or Antigravity client with native
plugin support.

## Install the backend

Run these commands from the project where you want to use howhard.

Linux / macOS (POSIX shell):

```sh
python3 -m venv .venv-howhard
. .venv-howhard/bin/activate
python -m pip install "howhard @ git+https://github.com/xu-hao/howhard.git@v7.3.3"
howhard --version
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv-howhard
.\.venv-howhard\Scripts\Activate.ps1
python -m pip install "howhard @ git+https://github.com/xu-hao/howhard.git@main"
howhard --version
```

On POSIX, expect `howhard 7.3.3` from the tagged source release (`@v7.3.3`). Native
Windows support landed on `main` after `v7.3.3` (`@v7.3.3` still imports POSIX `fcntl`),
so Windows installs should track `@main` (or a later tagged release once published) rather
than `@v7.3.3`. Installing from Git does not require a PyPI publication, and earlier PyPI
distributions use an older protocol. An existing store keeps working after the upgrade:
read the [7.1.0 upgrade notes](changelog.md) first.

Keep this environment active and start your coding agent from the same shell so it
can find `howhard`. If an existing GUI session cannot find it, configure the absolute
path to your project's `.venv-howhard/bin/howhard` (Linux/macOS) or
`.venv-howhard\Scripts\howhard.exe` (Windows); reopening a GUI does not activate
the shell's environment. On Windows, PowerShell script execution policy may require
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` before sourcing `Activate.ps1`,
or you can invoke `.\.venv-howhard\Scripts\howhard.exe` directly without activation.

## Install the native plugin

The Python package supplies the backend. The native plugin supplies the `howhard`
routing and learning skill and the `attribute-failure` investigation skill. Install
the plugin through your agent's own plugin manager.

Codex:

```sh
codex plugin marketplace add xu-hao/howhard
codex plugin add howhard@howhard
```

Claude Code:

```sh
claude plugin marketplace add xu-hao/howhard
claude plugin install howhard@howhard
```

Antigravity:

```sh
agy plugin install https://github.com/xu-hao/howhard
agy plugin list
```

These commands use the user's plugin environment. Claude Code also supports explicit
`--scope project` or `--scope local` for both marketplace addition and installation.
Reopen the agent if the skill is not visible. Backend and plugin updates are separate;
see [native installation and lifecycle](skills.md) for update and scope commands.

## Use howhard on a real task

Give the coordinating agent an authorized task and ask it to use howhard before
starting a worker. For example:

> Use howhard for this task: repair transaction rollback and verify its failure
> boundary. Read the project context, obtain an independent baseline, consult memory,
> and choose a model and reasoning effort supported by this host. Execute the work,
> record the actual outcome and measured usage under a stable execution ID, then
> update memory. Report unavailable routing or unsupported controls.

Explicit skill invocation is `$howhard` or `/skills` in Codex, `/howhard:howhard` in
Claude Code, and `/howhard` in Antigravity. Codex can also activate the skill when the
task matches its description. Installing the plugin does not make every worker start
run it automatically. For persistent use, copy the
{ref}`coordinating-agent instruction <require-howhard-before-delegation>` into
your host's project instructions.

The agent discovers the full host inventory, obtains a task-specific capability prior
in a fresh context, and learns a fit band from related executions. It obtains fine
forecasts only for that band in another independent context and consults retrieved
experience before selecting a worker. Widening requests preserve the inventory; no
cells are silently dropped. It creates temporary protocol inputs and calls
the backend directly. You do not need to configure model-family mappings or tune
parameters. If an independent forecast or required execution control is unavailable,
the agent reports the limitation instead of inventing a selection.

The agent can name itself with `--host NAME` and label each candidate with the `agent`
product that would run it; both names are optional, stored unverified in the decision
and listed by `report`. The fit band tightens for a host that catches a smaller share
of its failures before accepting a result, and up to two forecasts are reserved for
model families and agents the band would leave out
({ref}`the host's caught share <host-aware-band>`). Its forecasts can state 95% ranges on the failure rates, on
active time (`seconds_ci`) and on each token kind (`token_usage_ci`). See the
{ref}`forecast contract <forecast-contract>`.

The decision includes `chosen.model`, `chosen.effort`, `decision_id`, `cap_met`,
`needs_review` and `cost_policy`. `needs_review` is true when the chosen cell is not
trusted to keep silently wrong accepted results within the risk class's limit: the cell
is on trial, or every cell was excluded and the nearest one was drawn. It is advice to
have the result reviewed independently; nothing enforces or records it. `cap_met` is
its opposite. See the {ref}`admission tiers <admission-tiers>`. The host executes the task;
a recommendation alone is not execution. Unknown worker prices stay unknown. If any
candidate is unpriced, the comparison excludes worker money for every candidate and
labels that limit.

## Record the outcome and learn

The skill records feedback only after actual execution. When inspecting the workflow,
replace `DECISION_ID` with the returned receipt, `EXECUTION_ID` with a stable ID for
that invocation, and `OUTCOME` with `clean`, `loud`, `silent` or `interrupted`:

```sh
howhard observe DECISION_ID OUTCOME --id EXECUTION_ID --json
howhard evidence EXECUTION_ID --raw --json
howhard memory learn-context EXECUTION_ID --json
```

`clean` means no observed defect, `loud` means a gate or review caught a model failure,
`silent` means a failure escaped and was discovered later, and `interrupted` means an
operational interruption (with `--cause usage_limit`, `provider_error`, `host_error`,
`cancelled` or `unrecorded`) rather than a model failure. Record real work and actual
outcomes; setup examples and mechanical checks do not establish routing quality.

Accepted explicit native model/effort overrides plus completed execution establish a
match to the selected receipt unless the host reports a launch failure, ignored control,
substitution or contradictory metadata. Record that as host-API provenance when no
separate resolved identity is returned. A known different executed cell uses raw native
feedback; an unknown identity stays unscored. See {ref}`feedback attribution <skill-capability-boundaries>`
for the full protocol.

The agent uses the learning context to prepare a writer response containing `operations`
and `reason`. Apply it with the exact revision and event key returned by
`memory learn-context`:

```sh
howhard memory learn EXECUTION_ID --file WRITER_RESPONSE.json --expected-revision N --event-key EVENT_KEY --json
```

An empty operations list is valid. Retry learning for the same event; amend changed
feedback with `--amends` instead of recording the execution twice. See the
[semantic-memory guide](semantic-memory.md) for writer schemas and memory operations.

Supply usage only when measured. `--tokens`, `--seconds` and `--cost-usd` accept known
measurements; unsupported or missing measurements remain unknown. For supported host
artifacts, `usage collect` and `usage attach` add bounded execution accounting to an
existing outcome. Exact invocation ownership is required, including child-session
binding when applicable. Follow the {ref}`portable accounting contract <portable-execution-accounting>`
for capture, token categories, rate cards and estimated versus billed cost.

## Inspect project state

```sh
howhard paths --json
howhard memory list --json
howhard report --json
```

Runs recorded before the agent named itself belong to one unnamed host and one unnamed
agent. To name them, an operator can import one optional file of hosts by decision ID
and agents by model family with `howhard names import --file NAMES.json`
({ref}`names for older decisions <imported-names>`); nothing requires it.

Git worktrees share repository state while each task captures its current checkout.
Plain folders use local `.howhard`. On native Windows, `%LOCALAPPDATA%` and `%TEMP%`
(or `%TMP%`) expand inside `HOWHARD_STATE_DIR` and configured path settings, and
On Windows, temporary scratch paths are normalized alongside POSIX `/var/tmp` and `/tmp`.
`paths` shows the resolved locations; the
[context contract](context.md) explains task snapshots and explicit store selection.
`report` summarizes observed actions, not unrun alternatives or proven routing
superiority. Use the [real-project evaluation guide](evaluation.md) to assess learning
from genuine work.

Calling-agent commands use your host's LLM reasoning and need no provider configuration.
Standalone `pick` can use an authenticated Claude CLI or `HOWHARD_LLM_COMMAND`; see
[provider options](semantic-memory.md).
