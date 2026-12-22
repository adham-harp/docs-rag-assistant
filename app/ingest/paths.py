"""Guard and normalise the file paths that API clients send to ``/ingest``."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath


class PathError(ValueError):
    """A rejected path. The message is safe to return: it holds only the path as given."""


def resolve_request_path(data_dir: Path, path: str) -> str:
    """Return ``path`` as a POSIX path relative to ``data_dir``, or raise :class:`PathError`."""

    def reject(reason: str) -> PathError:
        return PathError(f"invalid path ({reason}): {path}")

    if not path.strip():
        raise reject("empty")
    if "\0" in path:
        raise reject("NUL character")
    drive = PureWindowsPath(path).drive
    if path.startswith("/") or drive:
        raise reject("absolute path, drive letter or UNC prefix")
    if "\\" in path:
        raise reject("backslash; use forward slashes")
    try:
        root = Path(data_dir).resolve()
        target = (root / path).resolve()
    except (OSError, RuntimeError, ValueError):
        raise reject("cannot be resolved") from None
    if not target.is_relative_to(root):
        raise reject("outside the data directory")
    rel = PurePosixPath(path)
    if ".." in rel.parts:
        rel = PurePosixPath(target.relative_to(root).as_posix())
    return rel.as_posix()


def is_listed(data_dir: Path, rel: str) -> bool:
    """True if ``rel`` exists under ``data_dir`` with exactly this spelling (case included)."""
    current = Path(data_dir)
    for part in PurePosixPath(rel).parts:
        try:
            if part not in os.listdir(current):
                return False
        except OSError:
            return False
        current = current / part
    return True


def is_gone(data_dir: Path, rel: str) -> bool:
    """True only if ``rel`` is certainly no longer a file inside ``data_dir``.

    An error that may be temporary (e.g. no permission) counts as still there.
    """
    current = Path(data_dir)
    try:
        for part in PurePosixPath(rel).parts:
            if part not in os.listdir(current):
                return True
            current = current / part
        target = current.resolve()
        if not target.is_relative_to(Path(data_dir).resolve()):
            return True
        return not stat.S_ISREG(os.stat(target).st_mode)
    except (FileNotFoundError, NotADirectoryError, RuntimeError):
        return True
    except OSError as exc:
        return exc.errno == errno.ELOOP


def on_disk_spelling(data_dir: Path, rel: str) -> str:
    """Return ``rel`` as spelled on disk, for case-insensitive filesystems.

    On Windows ``A.md`` and ``a.md`` open the same file; both must map to one ``doc_id``. Where
    the given spelling does not open anything, ``rel`` is returned unchanged.
    """
    current = Path(data_dir)
    parts: list[str] = []
    for part in PurePosixPath(rel).parts:
        try:
            names = os.listdir(current)
        except OSError:
            return rel
        if part not in names:
            matches = [n for n in names if n.casefold() == part.casefold()]
            if len(matches) != 1 or not os.path.exists(current / part):
                return rel
            part = matches[0]
        parts.append(part)
        current = current / part
    return "/".join(parts) or rel
