"""Linear-time markdown helpers shared by the loader and the chunker.

Only ATX headings (``# Title``) are detected. Setext headings (underlined with ``===`` or
``---``) are not supported on purpose. No regular expressions are used, so no input can trigger
catastrophic backtracking.
"""

from __future__ import annotations

_MAX_INDENT = 3
_FENCE_CHARS = ("`", "~")


def _indent(line: str) -> int:
    """Number of leading spaces (tabs do not count)."""
    return len(line) - len(line.lstrip(" "))


def _strip_anchor(text: str) -> str:
    """Remove a trailing ``{ #anchor }`` suffix."""
    if text.endswith("}"):
        i = text.rfind("{")
        if i >= 0:
            inner = text[i + 1 : -1]
            if inner.lstrip().startswith("#") and "}" not in inner:
                return text[:i].rstrip()
    return text


def heading(line: str) -> tuple[int, str] | None:
    """Return ``(level, title)`` if ``line`` is an ATX heading, else ``None``.

    Allows 0-3 leading spaces, 1-6 ``#``, then a space/tab or end of line. A closing run of ``#``
    (preceded by a space/tab) and a ``{ #anchor }`` suffix are removed from the title.
    """
    indent = _indent(line)
    if indent > _MAX_INDENT:
        return None
    pos = indent
    n = len(line)
    while pos < n and line[pos] == "#":
        pos += 1
    level = pos - indent
    if level < 1 or level > 6:
        return None
    if pos < n and line[pos] not in " \t":
        return None
    rest = _strip_anchor(line[pos:].strip())
    if rest.endswith("#"):
        body = rest.rstrip("#")
        if not body:
            rest = ""
        elif body[-1] in " \t":
            rest = body.rstrip()
    return level, _strip_anchor(rest).strip()


def _fence_run(line: str) -> tuple[str, int, str] | None:
    """Return ``(char, run_length, rest_of_line)`` for a possible fence line."""
    indent = _indent(line)
    if indent > _MAX_INDENT or indent >= len(line):
        return None
    ch = line[indent]
    if ch not in _FENCE_CHARS:
        return None
    end = indent
    n = len(line)
    while end < n and line[end] == ch:
        end += 1
    if end - indent < 3:
        return None
    return ch, end - indent, line[end:]


def _fence_open(line: str) -> tuple[str, int] | None:
    run = _fence_run(line)
    if run is None:
        return None
    ch, length, rest = run
    if ch == "`" and "`" in rest:
        return None  # backtick info strings cannot contain a backtick
    return ch, length


def _fence_closer(line: str) -> tuple[str, int] | None:
    run = _fence_run(line)
    if run is None or run[2].strip():
        return None
    return run[0], run[1]


def code_fence_flags(lines: list[str]) -> list[bool]:
    """For each line, ``True`` if it is part of a fenced code block (fences included).

    Opening: up to 3 spaces plus at least 3 of the same char (backtick or tilde). Closing: the same
    char, at least as long, nothing else on the line. A fence that is never closed is treated as
    plain text, so it does not hide the rest of the document. Runs in linear time.
    """
    n = len(lines)
    # later[i] = longest closing run of each char on lines i..n-1
    later: list[dict[str, int]] = [{} for _ in range(n + 1)]
    best = {"`": 0, "~": 0}
    for i in range(n - 1, -1, -1):
        closer = _fence_closer(lines[i])
        if closer is not None and closer[1] > best[closer[0]]:
            best = {**best, closer[0]: closer[1]}
        later[i] = best
    flags = [False] * n
    state: tuple[str, int] | None = None
    for i, line in enumerate(lines):
        if state is None:
            opened = _fence_open(line)
            if opened is not None and later[i + 1].get(opened[0], 0) >= opened[1]:
                state = opened
                flags[i] = True
        else:
            flags[i] = True
            closer = _fence_closer(line)
            if closer is not None and closer[0] == state[0] and closer[1] >= state[1]:
                state = None
    return flags


def first_h1(text: str) -> str | None:
    """Return the first non-empty level-1 heading title outside fenced code blocks."""
    lines = text.split("\n")
    flags = code_fence_flags(lines)
    for line, in_code in zip(lines, flags, strict=True):
        if in_code:
            continue
        h = heading(line)
        if h is not None and h[0] == 1 and h[1]:
            return h[1]
    return None
