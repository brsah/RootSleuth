"""Compare the judge with a person.

`python -m evals.labels export RESULTS.json labels.csv` writes a random sample of claims.
Fill in the `label` column with yes or no, then run `python -m evals.labels score labels.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from evals.judge import Claim
from evals.scoring import wilson

SAMPLE = 50
FIELDS = ["run", "claim", "evidence", "label", "judge"]
ANSWERS = {"yes": True, "y": True, "no": False, "n": False}


def export(claims: list[Claim], path: Path, size: int = SAMPLE) -> int:
    sample = random.Random(0).sample(claims, min(size, len(claims)))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for claim in sample:
            writer.writerow(
                {
                    "run": claim.run,
                    "claim": claim.text,
                    "evidence": "\n".join(claim.evidence),
                    "label": "",
                    "judge": "yes" if claim.supported else "no",
                }
            )
    return len(sample)


def agreement(path: Path) -> tuple[int, int]:
    """Return (claims where both agree, labelled claims)."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["label"].strip()]
    for row in rows:
        if row["label"].strip().lower() not in ANSWERS:
            raise ValueError(f"Label must be yes or no, not {row['label']!r}")
    same = sum(ANSWERS[r["label"].strip().lower()] == ANSWERS[r["judge"]] for r in rows)
    return same, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the judge with a person")
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("results", type=Path)
    export_parser.add_argument("labels", type=Path)
    commands.add_parser("score").add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        data = json.loads(args.results.read_text(encoding="utf-8"))
        count = export([Claim.model_validate(c) for c in data["claims"]], args.labels)
        print(f"Wrote {count} claims to {args.labels}")
        return
    same, total = agreement(args.labels)
    if not total:
        print("No labels yet. Fill in the label column with yes or no.")
        return
    low, high = wilson(same, total)
    print(f"The judge agrees on {same} of {total} claims ({low:.0%} to {high:.0%})")


if __name__ == "__main__":
    main()
