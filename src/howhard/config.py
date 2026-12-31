"""Packaged defaults and optional, strictly validated project overrides."""

from copy import deepcopy
from dataclasses import dataclass, field
from importlib.resources import files
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tomllib

from . import _os_compat
from .validation import HowHardError, keys, number, table, text
from .writes import WritePolicy


# Settings that are accepted and ignored, in the order the notice names them. The last three
# are the Dirichlet posterior's constants, which only v7 to v10 receipts store.
RETIRED_TOP = ("on_cap_unmet",)
RETIRED_SAMPLING = ("outcome_recency", "prior_strength", "min_concentration", "max_concentration")


def merge(base, changes):
    result = deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def packaged(name):
    return files("howhard").joinpath("data", name).read_bytes()


def notice(message):
    """One line on standard error about an accepted setting that is no longer read."""
    _os_compat.emit_line(f"howhard: notice: {message}", sys.stderr)


def parse_toml(data, where):
    try:
        return tomllib.loads(data.decode("utf-8-sig"))
    except (UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise HowHardError(f"{where}: {exc}") from exc


def validate_retrieval(spec):
    keys(spec, ["reranker"], ["model", "revision", "threads", "batch_size", "model_file", "instruction", "max_length", "device"], "retrieval")
    if spec["reranker"] not in ("fast", "qwen"):
        raise HowHardError("retrieval.reranker: expected fast or qwen")
    specific = {"fast": ("model_file",), "qwen": ("instruction", "max_length", "device")}
    for field in specific["qwen" if spec["reranker"] == "fast" else "fast"]:
        if field in spec:
            raise HowHardError(f"retrieval.{field}: not supported by {spec['reranker']}")
    if ("model" in spec) != ("revision" in spec):
        raise HowHardError("retrieval: provide model and matching revision together")
    if "model" in spec:
        text(spec["model"], "retrieval.model")
        if not isinstance(spec["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            raise HowHardError("retrieval.revision: expected a full immutable commit SHA")
    for field, cap in (("threads", 256), ("batch_size", 1024), ("max_length", 32768)):
        if field in spec and (type(spec[field]) is not int or not 1 <= spec[field] <= cap):
            raise HowHardError(f"retrieval.{field}: expected integer in [1, {cap}]")
    for field in ("model_file", "instruction", "device"):
        if field in spec:
            text(spec[field], f"retrieval.{field}")
    if "model_file" in spec:
        path = PurePosixPath(spec["model_file"])
        if path.is_absolute() or ".." in path.parts or not spec["model_file"].endswith(".onnx"):
            raise HowHardError("retrieval.model_file: expected a relative ONNX artifact path")


@dataclass
class Config:
    data: dict
    base: Path
    explicit: bool
    project_root: Path | None = None
    state_root: Path | None = None
    identity_path: Path | None = None
    project_identity: str = ""
    native_models: dict = field(default_factory=dict)
    write_policy: WritePolicy = field(default_factory=WritePolicy)
    # The ``(table, key)`` pairs the configuration file sets: a refined constant never replaces one.
    file_keys: frozenset = frozenset()
    # Each refinable constant's value before any refinement: the default or the configured value.
    unrefined: dict = field(default_factory=dict)

    journal_override: Path | None = None

    @property
    def journal_path(self):
        setting = self.data["journal"]
        if self.journal_override is not None and setting == str(self.journal_override):
            return self.journal_override
        return self.path(setting)

    def path(self, value):
        raw = text(value, "path")
        return _os_compat.join_config_path(self.base, raw, state_root=self.state_root)

    @property
    def task_types(self):
        return self.data.get("task_types", {})

    def validate_paths(self):
        win32 = _os_compat.is_win32_platform()
        names = [log["path"] for log in self.data["logs"]]
        paths = [_os_compat.resolve_path(self.path(name), is_win32=win32) for name in names]
        journal = self.journal_path
        paths.extend(_os_compat.resolve_path(p, is_win32=win32) for p in (journal, journal.with_suffix(".lock")))
        keys_ = [PureWindowsPath(os.fspath(p)) if win32 else p for p in paths]
        if len(set(keys_)) != len(keys_):
            raise HowHardError("config paths: logs, journal and lock files must be distinct")
        reserved = {self.state_root / "storage.lock", self.state_root / "write-queue.lock"}
        if any(
            any(_os_compat.same_path_text(p, r, is_win32=win32) for r in reserved)
            or _os_compat.is_same_or_subpath(p, self.state_root / "write-queue", is_win32=win32)
            for p in paths
        ):
            raise HowHardError("config paths: logs and journal must not overlap backend write coordination")


def load_config(path=None, *, directory=None, state_directory=None):
    win32 = _os_compat.is_win32_platform()
    base = _os_compat.resolve_path(directory or Path.cwd(), is_win32=win32)
    explicit_path = path is not None
    if path is None and (base / "howhard.toml").is_file():
        path = base / "howhard.toml"
    default = parse_toml(packaged("default_config.toml"), "default config")
    raw = b""
    file_keys = frozenset()
    if path is not None:
        path = _os_compat.resolve_path(path, is_win32=win32, expand_user=win32 and explicit_path, expand_vars=explicit_path)
        base = path.parent
        raw = path.read_bytes()
        overrides = parse_toml(raw, str(path))
        file_keys = frozenset((name, key) for name, value in overrides.items() if isinstance(value, dict) for key in value)
        data = merge(default, overrides)
    else:
        data = default
    keys(data, ["project", "journal", "logs", "classes", "models"],
         ["task_types", "retrieval", "inventories", "capability", "sampling", *RETIRED_TOP],
         "config")
    from .success import DEFAULTS as SAMPLING, validate_policy as validate_sampling
    sampling = dict(table(data.get("sampling", {}), "config.sampling"))
    # Retired settings are still accepted so that older files load, but nothing reads them:
    # tiered admission always draws a cell (on_cap_unmet), evidence ages by time
    # (outcome_recency) and outcome beliefs have no Dirichlet concentration to bound. One
    # notice on standard error names every one found; standard output is untouched.
    found = [key for key in RETIRED_TOP if data.pop(key, None) is not None]
    found += [f"sampling.{key}" for key in RETIRED_SAMPLING if sampling.pop(key, None) is not None]
    if found:
        notice("these settings are retired and ignored: " + ", ".join(found))
    data["sampling"] = validate_sampling(merge(SAMPLING, sampling))
    from .capability import DEFAULTS, validate_policy
    table(data.get("capability", {}), "config.capability")
    data["capability"] = validate_policy(merge(DEFAULTS, data.get("capability", {})))
    validate_retrieval(data.get("retrieval", {"reranker": "fast"}))
    for key in ("classes", "models", "task_types"):
        table(data.get(key, {}), f"config.{key}")
    text(data["project"], "config.project", label=True)
    text(data["journal"], "config.journal")
    if not isinstance(data["logs"], list) or not data["logs"]:
        raise HowHardError("config.logs: at least one log is required")
    paths = []
    for log in data["logs"]:
        keys(log, ["path", "project"], where="config.logs")
        text(log["path"], "logs.path")
        text(log["project"], "logs.project", label=True)
        resolved_log = _os_compat.resolve_path(
            _os_compat.join_config_path(base, log["path"], is_win32=win32), is_win32=win32
        )
        paths.append(PureWindowsPath(os.fspath(resolved_log)) if win32 else resolved_log)
    if data["logs"][0]["project"] != data["project"]:
        raise HowHardError("logs[0].project must match config.project (flush destination)")
    resolved_journal = _os_compat.resolve_path(
        _os_compat.join_config_path(base, data["journal"], is_win32=win32), is_win32=win32
    )
    paths.append(PureWindowsPath(os.fspath(resolved_journal)) if win32 else resolved_journal)
    if len(set(paths)) != len(paths):
        raise HowHardError("config paths: logs and journal must be distinct")
    for cls, spec in data["classes"].items():
        text(cls, "risk class", label=True)
        keys(spec, ["C_loud", "C_silent", "lambda_per_hour", "epsilon"], ["explore_within"], f"classes.{cls}")
        for key, value in spec.items():
            number(value, f"classes.{cls}.{key}", nonnegative=True)
        if not 0 < spec["epsilon"] < 1:
            raise HowHardError(f"classes.{cls}.epsilon: expected probability in (0, 1)")
    for model, spec in data["models"].items():
        text(model, "model id")
        keys(spec, ["family"], ["efforts", "weight"], f"models.{model}")
        text(spec["family"], f"models.{model}.family")
        efforts = spec.get("efforts", [None])
        if (not isinstance(efforts, list) or not efforts
                or any(e is not None and (not isinstance(e, str) or not e or e == "model_default") for e in efforts)
                or len(set(efforts)) != len(efforts)):
            raise HowHardError(f"models.{model}.efforts: unknown, duplicate or missing effort")
        spec["efforts"] = efforts
        number(spec.get("weight", 1.0), f"models.{model}.weight", positive=True)
    for task, cls in data.get("task_types", {}).items():
        text(task, "task_type", label=True)
        text(cls, f"task_types.{task}")
        if cls not in data["classes"]:
            raise HowHardError(f"task_types.{task}: unknown class {cls!r}")
    config = Config(data, base, path is not None, file_keys=file_keys)
    from .refine import KEYS
    config.unrefined = {(name, key): data[name][key] for name, key in KEYS}
    if "inventories" in data:
        from .native import preflight
        table(data["inventories"], "config.inventories")
        for name, candidates in data["inventories"].items():
            text(name, "inventory name", label=True)
            data["inventories"][name] = preflight(config, candidates)
    from .state import env_state_directory, roots
    project = _os_compat.resolve_path(directory, is_win32=win32) if directory is not None else base
    env_store = env_state_directory() if state_directory is None else None
    # Explicit configuration owns its relative data paths and supplemental store unless overridden.
    selected_state = (
        state_directory
        if state_directory is not None
        else env_store
        if env_store is not None
        else base / ".howhard"
        if path is not None
        else None
    )
    config.project_root, config.state_root, config.identity_path, config.project_identity = roots(
        project, explicit=path is not None, state_directory=selected_state,
        expand_state_vars=state_directory is not None or env_store is not None,
    )
    config.validate_paths()
    return config
