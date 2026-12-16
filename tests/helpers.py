"""Builders shared by the tests."""

from __future__ import annotations

from retrieval.messages import Message

T0 = 1_780_000_000.0   # an arbitrary start time


class Log:
    """Builds a message list one line at a time, with ids m1, m2, ... and times in seconds from T0."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    def add(self, conv: str, direction: str, text: str, at: float, sent_by: str = "human",
            kind: str = "text", id: str | None = None) -> "Log":
        self.messages.append(Message(conv, id or f"m{len(self.messages) + 1}", direction, sent_by, kind, text,
                                     T0 + at))
        return self

    def them(self, conv: str, text: str, at: float, **kw) -> "Log":
        return self.add(conv, "in", text, at, **kw)

    def us(self, conv: str, text: str, at: float, **kw) -> "Log":
        return self.add(conv, "out", text, at, **kw)
