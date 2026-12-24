"""Small file helpers shared by rcqg steps."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, row)`` for each non-blank line of a JSONL file.

    Line numbers are 1-based and count blank lines, so they match what an editor
    shows; callers use them to name the exact line in their own errors. Raises
    ``ValueError`` naming the file (and line, where there is one) for a file that
    cannot be read, invalid UTF-8 or JSON, or a line that is not a JSON object.
    """
    try:
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {e}") from e
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: not a JSON object")
                yield line_number, row
    except UnicodeDecodeError as e:
        # A UnicodeDecodeError's own message does not name the file.
        raise ValueError(f"{path}: not valid UTF-8: {e}") from e
    except OSError as e:
        raise ValueError(f"Cannot read {path}: {e}") from e
