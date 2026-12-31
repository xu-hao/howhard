"""Atomic writes for backend-owned durable state."""

import os
from pathlib import Path
import tempfile

from ._os_compat import retry_file_operation


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            name = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        retry_file_operation(lambda: os.replace(name, path))
    finally:
        if name and os.path.exists(name):
            retry_file_operation(lambda: os.unlink(name))


