# howhard

<img src="docs/assets/spiral.svg" alt="howhard spiral mark" width="160" height="160">

*How hard should the agent think?*

[Read the documentation](https://howhard.readthedocs.io/en/latest/).

Start with the [quickstart](docs/quickstart.md), or read the
[technical report](docs/technical-report.md) for the credit-saving objective,
learning equations, statistical assumptions and retrospective defect attribution.

`howhard` chooses the model and reasoning effort for a task delegated to an AI
agent. An LLM reads the actual task, current project and writable semantic memory,
learning a task-specific capability-fit band over the full supplied inventory, then
forecasting clean/caught/escaped outcomes, tokens and time only for that band. One
recorded outcome updates both the threshold reader and predictive support for memories.

Selection minimizes expected cost to an accepted result, including same-cell retries
after loud failures. Its risk cap applies to defects among accepted results; these estimates are not a calibrated
failure guarantee. Without a usable LLM forecast, routing stops explicitly.

## Quickstart

You need Python 3.11+, Git, a POSIX shell or Windows PowerShell (no WSL required), and a
current Codex, Claude Code or Antigravity client with native plugin support.

From your project directory, install the howhard 7.4.0 backend from the Git tag.

Linux / macOS (POSIX shell):

```sh
python3 -m venv .venv-howhard
. .venv-howhard/bin/activate
python -m pip install "howhard @ git+https://github.com/xu-hao/howhard.git@v7.4.0"
howhard --version
```

Windows (PowerShell):

```powershell
py -3 -m venv .venv-howhard
.\.venv-howhard\Scripts\Activate.ps1
python -m pip install "howhard @ git+https://github.com/xu-hao/howhard.git@v7.4.0"
howhard --version
```

`py -3` runs the newest Python 3 that the launcher finds, and it must be 3.11 or later.
`py --list` shows the installed versions; `py -3.12`, for example, picks one.

On both platforms, `howhard --version` should print `howhard 7.4.0`. This is the first
release with native Windows support.

Keep the environment active and start your agent from the same shell so it can find
`howhard`. An existing GUI session may need the absolute path to
`.venv-howhard/bin/howhard` (POSIX) or `.venv-howhard\Scripts\howhard.exe` (Windows) in
your project. Run `howhard paths --json` to see where howhard stores project data.
On Windows, howhard expands `%LOCALAPPDATA%` in `HOWHARD_STATE_DIR` and recognizes
`%TEMP%` and `%TMP%` as scratch directories.

Install the native plugin for your host:

```sh
# Codex
codex plugin marketplace add xu-hao/howhard
codex plugin add howhard@howhard
```

```sh
# Claude Code
claude plugin marketplace add xu-hao/howhard
claude plugin install howhard@howhard
```

```sh
# Antigravity
agy plugin install https://github.com/xu-hao/howhard
agy plugin list
```

The plugin supplies the `howhard` routing and learning skill and the `attribute-failure`
investigation skill. Backend and plugin updates are separate; the
[native installation guide](docs/skills.md) covers scopes and lifecycle commands.

Ask your coordinating agent to use howhard on a real, authorized task before starting
a worker:

> Use howhard to choose the model and reasoning effort for this task. Obtain an
> independent baseline, consult memory, execute with supported host controls, then
> record the actual outcome and measured usage and update memory.

Invoke the skill explicitly with `$howhard` or `/skills` in Codex,
`/howhard:howhard` in Claude Code, or `/howhard` in Antigravity. To require it before
delegation, add the [coordinating-agent instruction](docs/skills.md#require-howhard-before-delegation)
to your project instructions. Plugin installation alone does not enforce worker launches.

The [complete quickstart](docs/quickstart.md) walks through decision fields, feedback,
usage and memory learning. The host must support the chosen controls and a fresh context
for the independent baseline; otherwise routing is unavailable. Unknown usage and prices
stay unknown. Record actual executions rather than invented outcomes.

Inspect local state and observed-action summaries with:

```sh
howhard paths --json
howhard memory list --json
howhard report --json
```

The [model and storage contracts](docs/reference.md), [semantic-memory guide](docs/semantic-memory.md)
and [context contract](docs/context.md) describe the CLI/API and evidence boundaries.
Evaluate routing quality with [genuine project work](docs/evaluation.md).
External routing applications can [configure explicitly selected inventories](docs/configuration.md#inventories-for-external-routers)
and use the Python or calling-agent interfaces to select models and share learning
across providers in the same project store.
Contributors use [isolated worktrees and the documentation-only exemption](docs/contributing.md).

Licensed under the [MIT License](LICENSE).
