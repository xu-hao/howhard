"""Shared strict validation. Booleans are never accepted as numbers."""

import math
import re


class HowHardError(ValueError):
    """Invalid input or an unsuccessful operation, suitable for a CLI diagnostic."""


class FrozenReferenceError(HowHardError):
    """An immutable value recorded by a request or receipt cannot be recovered."""

    def __init__(self, kind, identifier, problem, *, version=None):
        self.kind = kind
        self.identifier = identifier
        self.problem = problem
        self.version = version
        label = f"{kind} {identifier!r}"
        if version is not None:
            label += f" version {version}"
        super().__init__(f"frozen reference: {label} is {problem}")

    def as_dict(self):
        result = {"code": "frozen_reference", "message": str(self), "kind": self.kind,
                  "id": self.identifier, "problem": self.problem}
        if self.version is not None:
            result["version"] = self.version
        return result


def table(value, where):
    if not isinstance(value, dict):
        raise HowHardError(f"{where}: expected a table/object")
    return value


def keys(value, required, optional=(), where="value"):
    if not isinstance(value, dict):
        raise HowHardError(f"{where}: expected a table/object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise HowHardError(f"{where}: missing keys {sorted(missing)}; unknown keys {sorted(unknown)}")


def finite(value):
    """Whether ``value`` is an int or float that a float can hold, and not infinite or NaN."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # An int beyond the float range.
        return False


def number(value, where, *, positive=False, nonnegative=False):
    if not finite(value):
        raise HowHardError(f"{where}: expected a finite number")
    if positive and value <= 0 or nonnegative and value < 0:
        raise HowHardError(f"{where}: expected a {'positive' if positive else 'non-negative'} number")
    return float(value)


def text(value, where, *, label=False):
    if not isinstance(value, str) or not value:
        raise HowHardError(f"{where}: expected a non-empty string")
    if label and not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise HowHardError(f"{where}: names must contain only letters, digits, '_' or '-'")
    return value


def name(value, where, *, limit=64):
    """A short caller-supplied label such as a host or agent name; never verified."""
    text(value, where, label=True)
    if len(value) > limit:
        raise HowHardError(f"{where}: names must be at most {limit} characters")
    return value


def effort(value, where="effort", *, label=False):
    """Validate an optional reasoning-effort identifier (``None`` for fixed-effort models)."""
    if value is None:
        return None
    return text(value, where, label=label)


def effort_sort_key(value):
    """Deterministic sort key ordering ``None`` before string effort labels."""
    return (value is not None, "" if value is None else value)
