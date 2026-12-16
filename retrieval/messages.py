"""The message log: one JSON object per line, one line per message."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

DIRECTIONS = ("in", "out")
SENDERS = ("human", "app", "template")
KINDS = ("text", "media", "reaction")


@dataclass(frozen=True)
class Message:
    """One message. `direction` is "in" for the customer and "out" for the shop. For a media message,
    `text` holds a short description of the media. `ts` is seconds since the epoch (UTC)."""

    conv: str
    id: str
    direction: str
    sent_by: str
    kind: str
    text: str
    ts: float


def parse_time(value: str | float | int) -> float:
    """An ISO 8601 string (with or without a zone, read as UTC) or a number of seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def format_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def message_from_row(row: dict) -> Message:
    """Check one decoded row and build the message. Raises ValueError on anything unexpected."""
    try:
        msg = Message(conv=str(row["conv"]), id=str(row["id"]), direction=row["direction"],
                      sent_by=row["sent_by"], kind=row["kind"], text=str(row.get("text", "")),
                      ts=parse_time(row["ts"]))
    except (KeyError, TypeError) as e:
        raise ValueError(f"bad message row: {e!r}") from e
    if msg.direction not in DIRECTIONS or msg.sent_by not in SENDERS or msg.kind not in KINDS:
        raise ValueError(f"bad direction, sender or kind in message {msg.id}")
    return msg


def read_log(path: str | Path, max_bytes: int = 64_000_000) -> list[Message]:
    """Read a JSONL log, sorted by time. A file over `max_bytes` or a bad line is refused."""
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"{path} is larger than {max_bytes} bytes")
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(message_from_row(json.loads(line)))
        except ValueError as e:
            raise ValueError(f"{path}:{n}: {e}") from e
    out.sort(key=lambda m: (m.ts, m.id))
    return out


def write_log(path: str | Path, messages: list[Message]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for m in messages:
            row = asdict(m)
            row["ts"] = format_time(m.ts)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def by_conversation(messages: list[Message]) -> dict[str, list[Message]]:
    """Messages grouped by conversation, each group in time order."""
    groups: dict[str, list[Message]] = {}
    for m in sorted(messages, key=lambda m: (m.ts, m.id)):
        groups.setdefault(m.conv, []).append(m)
    return groups
