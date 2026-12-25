"""Numeric-only English baseline for the public beta."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from ml.models.evidence import D, design

ROOT = Path(__file__).resolve().parents[2] / "model"


@lru_cache(maxsize=1)
def load():
    report = json.loads((ROOT / "report.json").read_text(encoding="utf8"))
    data = (ROOT / "english.f32").read_bytes()
    if len(data) != 4 * (D + 1) or hashlib.sha256(data).hexdigest() != report["sha256"]:
        raise ValueError("English model integrity check failed")
    return np.frombuffer(data, dtype="<f4"), report


def score(text):
    weights, _ = load()
    return float(expit((design([text]) @ weights[:-1])[0] + weights[-1]))
