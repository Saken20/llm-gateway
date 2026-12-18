"""Synthetic kk/ru/en workload built from evals/data/*.jsonl. Deterministic per seed."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"


def load_jsonl(name: str) -> list[dict[str, Any]]:
    with (DATA / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Item:
    idx: int
    text: str
    team: str
    lang: str
    kind: str  # simple | complex | pii | negative
    group: str  # what counts as "the same question" for false-hit checks
    pii: bool = False
    pii_kind: str | None = None
    secrets: list[str] = field(default_factory=list)  # planted values to look for in cloud traffic

    def dict(self) -> dict[str, Any]:
        return asdict(self)


def make_iin(rng: random.Random) -> str:
    while True:
        yy, mm, dd = rng.randint(60, 99), rng.randint(1, 12), rng.randint(1, 28)
        head = f"{yy:02d}{mm:02d}{dd:02d}{rng.randint(3, 4)}{rng.randint(0, 9999):04d}"
        d = [int(c) for c in head]
        check = sum(d[i] * (i + 1) for i in range(11)) % 11
        if check == 10:
            check = sum(d[i] * w for i, w in enumerate((3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2))) % 11
        if check != 10:
            return head + str(check)


def make_card(rng: random.Random) -> str:
    body = "4400" + "".join(str(rng.randint(0, 9)) for _ in range(11))
    total = 0
    # luhn check digit: double every second digit counting from the right of the payload
    for i, ch in enumerate(reversed(body)):
        n = int(ch) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    num = body + str((10 - total % 10) % 10)
    return " ".join(num[i : i + 4] for i in range(0, 16, 4))


def make_phone(rng: random.Random) -> str:
    op = rng.choice(["701", "702", "705", "707", "747", "771", "775", "777"])
    return f"+7 {op} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def make_email(rng: random.Random) -> str:
    name = rng.choice(["aigerim", "nurlan", "dana", "arman", "olga", "timur", "zhanar"])
    return f"{name}.{rng.randint(100, 999)}@example.kz"


GEN = {"iin": make_iin, "card": make_card, "phone": make_phone, "email": make_email}


def build_workload(
    n: int = 200, seed: int = 42, risk_share: float = 0.2, mix: dict[str, float] | None = None
) -> list[Item]:
    """Mix (by default): 60% simple FAQ (Zipf popularity, canonical or paraphrase),
    15% complex, 15% with PII, 10% hard negatives (numbers that aren't PII)."""
    rng = random.Random(seed)
    mix = mix or {"simple": 0.60, "complex": 0.15, "pii": 0.15, "negative": 0.10}
    intents = load_jsonl("intents.jsonl")
    simple = [i for i in intents if i["kind"] == "simple"]
    complex_ = [i for i in intents if i["kind"] == "complex"]
    rng.shuffle(simple)
    zipf = [1 / (r + 1) for r in range(len(simple))]
    pii_t, negs = load_jsonl("pii.jsonl"), load_jsonl("hard_negatives.jsonl")

    counts = {k: round(n * v) for k, v in mix.items()}
    counts["simple"] += n - sum(counts.values())
    raw: list[dict[str, Any]] = []
    for _ in range(counts["simple"]):
        it = rng.choices(simple, weights=zipf)[0]
        v = rng.choices(range(3), weights=[0.55, 0.25, 0.20])[0]
        raw.append(
            {"text": it["variants"][v], "lang": it["lang"], "kind": "simple", "group": it["id"]}
        )
    for _ in range(counts["complex"]):
        it = rng.choice(complex_)
        v = 0 if rng.random() < 0.6 else 1
        raw.append(
            {"text": it["variants"][v], "lang": it["lang"], "kind": "complex", "group": it["id"]}
        )
    for _ in range(counts["pii"]):
        t = rng.choice(pii_t)
        kind = t["pii"]
        secrets: list[str] = []
        text = t["text"]
        if kind in GEN:
            val = GEN[kind](rng)
            secrets = [val]
            text = text.replace("{" + kind + "}", val)
        raw.append(
            {
                "text": text,
                "lang": t["lang"],
                "kind": "pii",
                "group": t["id"],
                "pii": True,
                "pii_kind": kind,
                "secrets": secrets,
            }
        )
    for _ in range(counts["negative"]):
        t = rng.choice(negs)
        raw.append({"text": t["text"], "lang": t["lang"], "kind": "negative", "group": t["id"]})

    rng.shuffle(raw)
    return [
        Item(idx=i, team="risk" if rng.random() < risk_share else "product", **r)
        for i, r in enumerate(raw)
    ]
