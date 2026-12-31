"""Project capture and durable project state have independent roots."""

from contextlib import contextmanager
import json
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import subprocess

from . import _os_compat
from .validation import HowHardError


def env_state_directory(environ=None):
    env = os.environ if environ is None else environ
    if "HOWHARD_STATE_DIR" not in env:
        return None
    raw = env["HOWHARD_STATE_DIR"]
    if not isinstance(raw, str) or not raw.strip():
        raise HowHardError("HOWHARD_STATE_DIR: expected a non-empty directory path")
    return raw


def user_state_root(*, is_win32=None, environ=None, home=None):
    """Per-user local application state directory (%LOCALAPPDATA%\\howhard on Windows)."""
    win32 = _os_compat.is_win32_platform(is_win32)
    env = os.environ if environ is None else environ
    if win32:
        lookup = {str(k).upper(): str(v) for k, v in env.items()}
        local = lookup.get("LOCALAPPDATA", "").strip()
        if local:
            base = _os_compat.resolve_path(local, is_win32=True, environ=env)
        else:
            profile = lookup.get("USERPROFILE", "").strip()
            home_dir = (
                _os_compat.resolve_path(profile, is_win32=True, environ=env)
                if profile
                else _os_compat.resolve_path(home or Path.home(), is_win32=True, environ=env)
            )
            base = home_dir / "AppData" / "Local"
        return _os_compat.resolve_path(base / "howhard", is_win32=True, environ=env)
    xdg = env.get("XDG_STATE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser().resolve() / "howhard"
    base_home = Path(home).expanduser().resolve() if home is not None else Path.home().resolve()
    return base_home / ".local" / "state" / "howhard"


def scratch_roots(*, is_win32=None, environ=None, home=None):
    """Canonical temporary/scratch roots for the active or injected platform."""
    win32 = _os_compat.is_win32_platform(is_win32)
    if not win32:
        return (Path("/var/tmp"), Path("/tmp"))
    env = os.environ if environ is None else environ
    lookup = {str(k).upper(): str(v) for k, v in env.items()}
    candidates = []
    for key in ("TEMP", "TMP"):
        val = lookup.get(key, "").strip()
        if val:
            candidates.append(val)
    local = lookup.get("LOCALAPPDATA", "").strip()
    if local:
        try:
            candidates.append(str(_os_compat.expand_path(local, is_win32=True, environ=env, expand_vars=False, expand_user=False) / "Temp"))
        except HowHardError:
            pass
    profile = lookup.get("USERPROFILE", "").strip()
    if profile:
        try:
            candidates.append(
                str(_os_compat.expand_path(profile, is_win32=True, environ=env, expand_vars=False, expand_user=False) / "AppData" / "Local" / "Temp")
            )
        except HowHardError:
            pass
    elif home is not None:
        candidates.append(str(Path(home) / "AppData" / "Local" / "Temp"))
    seen, result = set(), []
    for raw in candidates:
        variants = []
        try:
            variants.append(_os_compat.expand_path(raw, is_win32=True, environ=env, expand_vars=False, expand_user=False))
        except HowHardError:
            continue
        try:
            variants.append(_os_compat.resolve_path(raw, is_win32=True, environ=env))
        except (OSError, HowHardError):
            pass
        for item in variants:
            key = PureWindowsPath(os.fspath(item)) if os.name == "nt" else os.fspath(item).casefold()
            if key not in seen:
                seen.add(key)
                result.append(item)
    return tuple(result)


def git_path(root, option, *, is_win32=None):
    win32 = _os_compat.is_win32_platform(is_win32)
    git_root = _os_compat.strip_win32_extended_prefix(os.fspath(root), is_win32=win32)
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", git_root, "rev-parse", option],
            capture_output=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None
        raw = result.stdout.decode("utf-8", errors="surrogateescape").rstrip("\r\n")
        if not raw.strip():
            return None
        base = Path(git_root) if win32 else Path(root)
        return _os_compat.resolve_path(base / raw, is_win32=win32)
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None


def validate_store(path):
    if not path.exists():
        return
    if not path.is_dir():
        raise HowHardError(f"state: expected a directory at {path}")
    names = {entry.name for entry in path.iterdir()}
    known = {"pending.jsonl", "pending.lock", "outcomes.jsonl", "posterior.npz", "memory.sqlite3",
             "llm-cache", "inference.jsonl", "decision-events.jsonl",
             "imported-prior.json", "native-models.json", "store.json", "project.json", "project.lock",
             "refined-constants.json"}
    known.update({"write-queue", "write-queue.lock", "storage.lock", "retrieval.sqlite3", "payloads.sqlite3", "models"})
    if names and not names & known:
        raise HowHardError(f"state: refusing unrelated existing directory {path}")
    if "memory.sqlite3" in names and "store.json" not in names:
        raise HowHardError(f"state: refusing unclaimed memory database at {path}")
    if "payloads.sqlite3" in names and "store.json" not in names:
        raise HowHardError(f"state: refusing unclaimed payload database at {path}")


def read_identity(path):
    if not path.exists():
        return ""
    try:
        value = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise HowHardError(f"state: invalid project identity at {path}") from exc
    if not isinstance(value, dict) or set(value) != {"format", "id"} or value["format"] != "howhard-project-v1" or not isinstance(value["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", value["id"]):
        raise HowHardError(f"state: invalid project identity at {path}")
    return value["id"]


def roots(project, *, explicit=False, state_directory=None, is_win32=None, environ=None, expand_state_vars=True):
    win32 = _os_compat.is_win32_platform(is_win32)
    if state_directory is None and not explicit:
        state_directory = env_state_directory(environ)
    project = _os_compat.resolve_path(project, is_win32=win32, environ=environ)
    common = git_path(project, "--git-common-dir", is_win32=win32)
    if not explicit:
        checkout = git_path(project, "--show-toplevel", is_win32=win32)
        if checkout:
            project = checkout
    identity_path = common / "howhard-project.json" if common else project / ".howhard/project.json"
    if state_directory is not None:
        store = _os_compat.resolve_path(state_directory, is_win32=win32, environ=environ, expand_user=True, expand_vars=expand_state_vars)
    elif explicit:
        store = project / ".howhard"
    else:
        store = common / "howhard" if common else project / ".howhard"
    store = _os_compat.resolve_path(store, is_win32=win32, environ=environ)
    if _os_compat.is_same_or_subpath(project, store, is_win32=win32):
        raise HowHardError("state: directory must not equal or contain the project capture root")
    if (not explicit or state_directory is not None) and store.exists():
        validate_store(store)
    return project, store, identity_path, read_identity(identity_path)


def check(config):
    from .writes import WriteDependencyError

    try:
        identity = read_identity(config.identity_path)
        if config.project_identity and config.project_identity != identity:
            raise HowHardError("state: this project's identity changed or is missing")
        config.project_identity = identity
        path = config.state_root / "store.json"
        if path.exists():
            try:
                existing = json.loads(path.read_bytes())
            except (ValueError, UnicodeError) as exc:
                raise HowHardError(f"state: invalid store identity at {path}") from exc
            if not identity or existing != {"format": "howhard-store-v2", "project": identity}:
                raise HowHardError(
                    f"state: store belongs to another project or lacks this project's identity: {config.state_root}"
                )
    except OSError as exc:
        raise WriteDependencyError(config.state_root, "state check", str(exc)) from exc


@contextmanager
def identity_locked(config):
    # A project anchor is independent of custom stores. The shared identity lock
    # serializes first use even when callers choose different new state directories.
    check(config)
    from .writes import Wait, WriteDependencyError, current, file_lock

    try:
        wait = current(config.state_root) or Wait(config.state_root, config.write_policy, "project identity")
        path = config.identity_path.with_suffix(".lock")
        with file_lock(path, wait):
            check(config)
            yield
    except OSError as exc:
        raise WriteDependencyError(config.state_root, "project identity", str(exc)) from exc


def claim(config):
    """Called after data validation under store admission; anchor only during claim."""
    from .files import atomic_write
    with identity_locked(config):
        if not config.project_identity:
            config.project_identity = secrets.token_hex(16)
            atomic_write(config.identity_path, (json.dumps({"format": "howhard-project-v1", "id": config.project_identity}, sort_keys=True) + "\n").encode())
        path = config.state_root / "store.json"
        if not path.exists():
            atomic_write(path, (json.dumps({"format": "howhard-store-v2", "project": config.project_identity}, sort_keys=True) + "\n").encode())
