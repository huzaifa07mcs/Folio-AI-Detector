"""Evaluate labeled JSONL records without writing the text to disk."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml.features.signals import norm
from ml.models.public import score


def evaluate(records):
    summary = defaultdict(Counter)
    for row in records:
        text = norm(row["text"])
        if row["label"] not in (0, 1):
            raise ValueError("Expected a binary label")
        label = "ai" if row["label"] else "human"
        stats = summary[row["source"]]
        stats[label] += 1
        if len(text.split()) < 32 or len(text) > 50000:
            stats[label + "_skipped"] += 1
        elif score(text) >= 0.90:
            stats[label + "_flags"] += 1
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    with parser.parse_args().input.open(encoding="utf8") as handle:
        print(json.dumps(evaluate(map(json.loads, handle)), indent=2))
