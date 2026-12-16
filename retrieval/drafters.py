"""Drafters: one interface for writing a reply, with a deterministic stand-in and a Claude version."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Protocol

from .modelcall import Model, ModelError, ask_model


@dataclass(frozen=True)
class Draft:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    estimated: bool = True        # token counts are rough (four characters a token), not billed numbers


class Drafter(Protocol):
    name: str

    def draft(self, prompt: str, key: str) -> Draft:
        """Write a reply for `prompt`. `key` names the situation, so a stand-in can repeat itself."""
        ...


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


POOL = ("Thanks for your message. We are looking into it and will come back to you shortly.",
        "Thank you for getting in touch. Could you send us your order number so we can check?",
        "Sorry about the trouble! We will sort this out for you as soon as we can.",
        "Thanks for letting us know. A member of the team will follow up today.",
        "Happy to help. Can you tell us a little more about what happened?",
        "We have your message and are checking the details now.",
        "Thanks for waiting. We will update you as soon as we have news.",
        "Sorry for the delay. Let us look into this and reply with the next step.")
EXTRAS = ("", "", " Let us know if there is anything else.", " We appreciate your patience.")


class StandInDrafter:
    """Writes a reply from a small pool of generic lines, chosen at random from a seed, the situation key and
    the prompt text. It ignores any examples in the prompt, so no arm is favoured by construction. It stands
    in for a model so the harness runs; its drafts mean nothing."""

    def __init__(self, seed: int = 0) -> None:
        self.name = f"stand-in-drafter-{seed}"
        self.seed = seed

    def draft(self, prompt: str, key: str) -> Draft:
        rng = random.Random(f"{self.seed}|{key}|{prompt}")
        text = rng.choice(POOL) + rng.choice(EXTRAS)
        latency = 0.8 + rng.random() * 1.2
        return Draft(text, latency, estimate_tokens(prompt), estimate_tokens(text), 0.0)


class ClaudeDrafter:
    """Drafts through the Claude Code CLI. Prices per million tokens are yours to set for cost accounting."""

    def __init__(self, ask: Model = ask_model, price_in: float = 0.0, price_out: float = 0.0,
                 name: str = "claude-drafter") -> None:
        self.name, self.ask = name, ask
        self.price_in, self.price_out = price_in, price_out

    def draft(self, prompt: str, key: str) -> Draft:
        started = time.perf_counter()
        try:
            text = self.ask(prompt).strip()
        except ModelError:
            text = ""
        latency = time.perf_counter() - started
        tin, tout = estimate_tokens(prompt), estimate_tokens(text)
        return Draft(text, latency, tin, tout, (tin * self.price_in + tout * self.price_out) / 1e6)
