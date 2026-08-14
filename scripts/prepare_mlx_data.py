from __future__ import annotations

import json
from pathlib import Path
import random

from twitter_ml.cleaning import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mlx_m2"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEM = (
    "You write one original, informative software-engineering post under 250 characters. "
    "Sound like a thoughtful engineer, not a marketer. Use only the supplied insight. "
    "Avoid generic motivation, unsupported claims, hashtags, and AI-sounding filler."
)


def main() -> None:
    random.seed(42)
    candidates_by_card: dict[str, list[dict]] = {}
    for candidate in read_jsonl(ROOT / "data" / "processed" / "candidate_posts.jsonl"):
        candidates_by_card.setdefault(candidate.get("card_id", ""), []).append(candidate)

    rows = []
    for record in read_jsonl(ROOT / "data" / "processed" / "insight_cards.jsonl"):
        claim = record.get("claim", "")
        mechanism = record.get("mechanism", "")
        consequence = record.get("consequence", "")
        caveat = record.get("caveat", "")
        for candidate in candidates_by_card.get(record.get("card_id", ""), [])[:3]:
            prompt = (
                f"Insight: {claim}\nMechanism: {mechanism}\n"
                f"Consequence: {consequence}\nCaveat: {caveat}\n"
                "Write the post now."
            )
            rows.append({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": candidate.get("text", "")},
                ],
                "card_id": record.get("card_id", ""),
                "source_url": record.get("source_url", ""),
                "synthetic": True,
                "review_status": "pending",
            })
    random.shuffle(rows)
    n = len(rows)
    train_end = int(n * 0.90)
    valid_end = int(n * 0.95)
    write_jsonl(OUT / "train.jsonl", rows[:train_end])
    write_jsonl(OUT / "valid.jsonl", rows[train_end:valid_end])
    write_jsonl(OUT / "test.jsonl", rows[valid_end:])
    summary = {"total": n, "train": train_end, "valid": valid_end - train_end, "test": n - valid_end}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
