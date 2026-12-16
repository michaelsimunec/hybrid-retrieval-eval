"""Generate an invented message log for an invented small online shop, so everything runs end to end.

Conversations come from a handful of topic templates with variation: slots, wording, a follow-up, a photo, an
automatic acknowledgement, a template sent to many people, a reaction, a duplicate and a late reply. Nothing
here comes from a real conversation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .messages import Message, parse_time

SHOP_HOURS = "Our team is online Monday to Friday, 9 to 17. We will answer as soon as we are back."
ACK = "Thanks for getting in touch. We have your message."
PRODUCTS = ["stoneware planter", "linen apron", "olive wood board", "ceramic mug set", "glass carafe",
            "beeswax candle", "enamel colander", "woven basket"]
CODES = ["SPRING10", "WELCOME5", "FERN15", "HOME20"]
OPENERS = ["", "", "Hello, ", "Hi there. ", "Thanks for writing. ", "Good morning. ", "Hi, thanks for your patience. "]
CLOSERS = ["", "", " Just reply here if you need anything else.", " Have a good week.", " We are happy to help.",
           " Tell us if that does not work for you."]
FOLLOW_UPS = ["Thank you, that helps.", "Great, thanks.", "Perfect, I will wait for that.", "Ok, understood."]


@dataclass(frozen=True)
class Topic:
    name: str
    leads: tuple[str, ...]
    replies: tuple[tuple[str, ...], ...]   # each entry is one reply burst (one or two messages)
    media: str = ""                        # description of a photo the customer may attach


TOPICS = (
    Topic("order status",
          ("Hi, where is my order #{n}? I placed it {d} days ago.",
           "Has order #{n} shipped yet? Nothing has arrived.",
           "I have not had any update on #{n}. Can you check?"),
          (("Thanks for waiting. Order #{n} left our studio yesterday and the carrier expects it within {x} working days.",),
           ("I checked order #{n}. It is packed and goes out tomorrow morning.",
            "You will get a tracking email as soon as the carrier scans it."),
           ("Sorry for the wait on #{n}. The carrier shows it in transit, so it should reach you in about {x} days.",))),
    Topic("damaged item",
          ("My {p} arrived broken. What can I do?",
           "The {p} from order #{n} came cracked.",
           "Unfortunately the {p} was damaged in the post."),
          (("I am sorry about that. We will send a replacement, no need to return the broken one.",
            "Could you tell us if the outer box was also damaged? It helps us with the carrier."),
           ("That should not happen, sorry. A replacement {p} goes out in the next working day.",),
           ("Sorry to hear it. Please keep the packaging and we will arrange a replacement for order #{n}.",)),
          media="photo of a {p} with a visible crack and torn packaging"),
    Topic("return",
          ("How do I return the {p}? It is not what I expected.",
           "I would like to send back the {p} from order #{n}.",
           "What is your return policy for the {p}?"),
          (("You can return it within 30 days if it is unused. Send us your order number and we will email a return label.",),
           ("Of course. Reply with order #{n} and we will send a prepaid label.",
            "Your refund goes back to the original payment method once we receive the parcel."),
           ("Returns are free within 30 days. We just need the order number to prepare the label.",))),
    Topic("product question",
          ("Is the {p} dishwasher safe?",
           "What are the dimensions of the {p}?",
           "Can you tell me what the {p} is made from?"),
          (("Yes, the {p} is dishwasher safe, though handwashing keeps the finish looking new for longer.",),
           ("The {p} measures about {x} centimetres across. The exact size is on the product page under details.",),
           ("It is made in our own workshop from natural materials. Each piece varies slightly, which is part of the charm.",))),
    Topic("discount code",
          ("My code {c} does not work at checkout.",
           "I tried {c} but it says invalid.",
           "Can you help? The discount code {c} is rejected."),
          (("Thanks for letting us know. That code only applies to orders over 40 euros and cannot be combined with sale items.",),
           ("I see the problem: {c} expired last week. I have applied a similar discount to your cart.",),
           ("Sorry about that. Codes work once per customer, so {c} may have been used before. Tell us your email and we will check.",))),
    Topic("change address",
          ("I entered the wrong address on order #{n}. Can you change it?",
           "Please update the delivery address for #{n}, I moved last week.",
           "Is it too late to change the shipping address on #{n}?"),
          (("Not too late. Send us the new address and we will update order #{n} before it is packed.",),
           ("We can change it as long as the parcel has not left. Reply with the full address and we will confirm.",),
           ("Thanks for catching that. Please send the corrected address and we will hold the parcel until it is fixed.",))),
    Topic("cancel order",
          ("Can I cancel order #{n}? I ordered the wrong thing.",
           "Please cancel #{n}, I found it cheaper elsewhere.",
           "I need to cancel my order from yesterday."),
          (("Yes, order #{n} has not shipped, so we have cancelled it. The refund takes 3 to 5 working days.",),
           ("Done, #{n} is cancelled. You will get a confirmation email shortly.",
            "If you want to reorder later, just let us know."),
           ("We can cancel it if it has not gone out. Let me check and come straight back to you.",))),
    Topic("restock",
          ("When will the {p} be back in stock?",
           "Do you plan to restock the {p}?",
           "The {p} is sold out. Any idea when it returns?"),
          (("We expect the next batch of the {p} in about {x} weeks. You can sign up for the restock email on its page.",),
           ("It sells out quickly. The next batch is planned for the end of the month, but dates can shift.",),
           ("Good news: the {p} is due back soon. We cannot promise a day yet, sorry.",))),
)


def _slots(rng: random.Random) -> dict:
    return {"n": rng.randint(10000, 10999), "d": rng.randint(2, 9), "x": rng.randint(2, 8),
            "p": rng.choice(PRODUCTS), "c": rng.choice(CODES)}


def generate(seed: int = 11, conversations: int = 120, start: str = "2026-03-02T08:00:00Z",
             days: int = 120, max_delay_days: float = 5) -> list[Message]:
    """An invented log. The same seed gives the same log."""
    rng = random.Random(seed)
    t0 = parse_time(start)
    raw: list[tuple[float, str, str, str, str, str]] = []   # ts, conv, direction, sent_by, kind, text

    def add(ts: float, conv: str, direction: str, sent_by: str, kind: str, text: str) -> None:
        raw.append((float(round(ts)), conv, direction, sent_by, kind, text))

    for c in range(conversations):
        conv = f"c{c + 1:04d}"
        topic = rng.choice(TOPICS)
        slots = _slots(rng)
        ts = t0 + rng.uniform(0, days * 86400)
        add(ts, conv, "in", "human", "text", rng.choice(topic.leads).format(**slots))
        if topic.media and rng.random() < 0.5:
            add(ts + rng.uniform(5, 40), conv, "in", "human", "media", topic.media.format(**slots))
        if rng.random() < 0.25:
            add(ts + rng.uniform(10, 50), conv, "in", "human", "text", "Thanks in advance.")
        last = ts + 60
        if rng.random() < 0.2:
            add(last + rng.uniform(1, 5), conv, "out", "app", "text", ACK)
        if rng.random() < 0.12:
            add(last + rng.uniform(1, 5), conv, "out", "template", "text", SHOP_HOURS)
            last += 10
        delay = rng.uniform(120, 6 * 3600)
        if rng.random() < 0.05:
            delay = rng.uniform(max_delay_days + 1, max_delay_days + 3) * 86400
        reply_at = last + delay
        lines = [line.format(**slots) for line in rng.choice(topic.replies)]
        lines[0] = rng.choice(OPENERS) + lines[0]
        lines[-1] += rng.choice(CLOSERS)
        for k, line in enumerate(lines):
            sender = "human" if rng.random() > 0.04 else "app"
            add(reply_at + k * rng.uniform(15, 90), conv, "out", sender, "text", line)
        if rng.random() < 0.12:
            add(reply_at + rng.uniform(1, 3), conv, "in", "human", "reaction", "liked a message")
        if rng.random() < 0.5:
            ts2 = reply_at + rng.uniform(600, 7200)
            add(ts2, conv, "in", "human", "text", rng.choice(FOLLOW_UPS))
        if rng.random() < 0.04:
            raw.append((raw[-1][0] + 1.0, *raw[-1][1:]))     # the same message stored twice

    raw.sort(key=lambda r: (r[0], r[1]))
    return [Message(conv=conv, id=f"m{i + 1:06d}", direction=d, sent_by=s, kind=k, text=txt, ts=ts)
            for i, (ts, conv, d, s, k, txt) in enumerate(raw)]
