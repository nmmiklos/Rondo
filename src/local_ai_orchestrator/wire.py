"""JSON in UTF-8, whatever is put in.

Names of files and messages of other programs can hold what neither of them can express.
One such character must not keep a job from being saved, or the journal from being written.
"""

from __future__ import annotations

import json
from typing import Any


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, default=str, skipkeys=True).encode("utf-8", "replace")


def plain(value: Any) -> Any:
    """What is left of ``value`` on the other side."""
    return json.loads(encode(value))
