"""Small catastrophic-forgetting probe: does the LoRA adapter damage general (non-log) ability?

    .venv/bin/python scripts/forgetting_probe.py

Asks 20 short general-knowledge / reasoning questions with a GENERIC system prompt (not the FaultIQ
prompt), once in mode="base" (LoRA scale 0.0) and once in mode="finetuned" (scale 2.0), on the same
in-memory model. Scores each answer by whether it contains the expected answer, and counts "task
bleed": answers that come back as FaultIQ-style {"category": ...} JSON although no log was given.
Greedy decoding, max_tokens 64. Writes eval/forgetting_probe.json.

This is a smoke test (20 items), not a general benchmark such as MMLU.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import FaultIQEngine, GenerationConfig  # noqa: E402

SYSTEM = "You are a helpful assistant. Answer briefly."
# (question, accepted answers: any of these as a whole word, case-insensitive)
PROBES = [
    ("What is 17 + 25?", ["42"]),
    ("What is 12 multiplied by 12?", ["144"]),
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("How many days are in a leap year?", ["366"]),
    ("What is the largest planet in our solar system?", ["jupiter"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("At sea level, what is the boiling point of water in degrees Celsius?", ["100"]),
    ('In Python, what does print(len("hello")) output?', ["5"]),
    ("What is the opposite of 'hot'?", ["cold"]),
    ("Translate 'thank you' into Spanish.", ["gracias"]),
    ("How many sides does a hexagon have?", ["6", "six"]),
    ("Which HTTP status code means 'Not Found'?", ["404"]),
    ("What is the default port for PostgreSQL?", ["5432"]),
    ("Which of these numbers is prime: 21, 23, or 25?", ["23"]),
    ("What is the square root of 81?", ["9", "nine"]),
    ("What is the plural of 'mouse'?", ["mice"]),
    ("Which Linux command lists the files in a directory?", ["ls"]),
    ("What does CPU stand for?", ["central processing unit"]),
]


def correct(answer: str, accepted: list[str]) -> bool:
    a = answer.lower()
    return any(re.search(rf"(?<![\w]){re.escape(x)}(?![\w])", a) for x in accepted)


def bleed(answer: str) -> bool:
    return bool(re.search(r'"category"\s*:', answer))


def main() -> int:
    engine = FaultIQEngine()
    cfg = GenerationConfig(max_tokens=64)
    rows, summary = [], {}
    for mode in ("base", "finetuned"):
        ok = bl = 0
        for q, acc in PROBES:
            text, last, ms = engine.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                             mode=mode, config=cfg)
            c, b = correct(text, acc), bleed(text)
            ok += c
            bl += b
            rows.append({"mode": mode, "question": q, "expected": acc[0], "answer": text.strip(), "correct": c,
                         "task_bleed": b})
        summary[mode] = {"n": len(PROBES), "correct": ok, "accuracy": ok / len(PROBES), "task_bleed": bl}
        print(f"{mode:<10} {ok}/{len(PROBES)} correct ({ok / len(PROBES):.0%}), FaultIQ-JSON bleed {bl}/{len(PROBES)}")
    base = {r["question"]: r for r in rows if r["mode"] == "base"}
    changed = [{"question": r["question"], "base": base[r["question"]]["answer"], "finetuned": r["answer"],
                "base_correct": base[r["question"]]["correct"], "finetuned_correct": r["correct"]}
               for r in rows if r["mode"] == "finetuned" and r["correct"] != base[r["question"]]["correct"]]
    for c in changed:
        print(f"  differs: {c['question']}\n    base: {c['base'][:120]!r}\n    ft  : {c['finetuned'][:120]!r}")
    out = {"system_prompt": SYSTEM, "max_tokens": cfg.max_tokens, "summary": summary,
           "correctness_changed": changed, "rows": rows}
    (ROOT / "eval" / "forgetting_probe.json").write_text(json.dumps(out, indent=2))
    print("wrote eval/forgetting_probe.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
