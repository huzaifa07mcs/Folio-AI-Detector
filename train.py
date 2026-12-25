"""Build the public English model from the pinned parquet splits."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from ml.features.signals import norm
from ml.models.evidence import design

DIGESTS = {
    "train": "0c141d721f8b446f931430303f508a71d27952c74aaa0ea810d2f8ce6714bd9a",
    "validation": "48027a6640c36988ceadce8b917aa758b3937ccfeacf48abf53f1e64053e4d48",
    "test": "0f973c24206b1d55bffc6ae53435eaae2d3ba45b1b618cf170ff528df8573bd7",
}


def sample(root, split, limit, seen):
    path = root / (split + ".parquet")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != DIGESTS[split]:
            raise ValueError(f"Wrong dataset revision for {split}")
    groups = defaultdict(list)
    for batch in pq.ParquetFile(path).iter_batches(4096, columns=["dataset_id", "kind", "text"]):
        for source, label, text in zip(*(c.to_pylist() for c in batch.columns)):
            if label not in (0, 1) or len(groups[source, label]) >= limit:
                continue
            text = norm(text)[:6000]
            if len(text.split()) < 32:
                continue
            fingerprint = hashlib.sha256(text.lower().encode()).digest()
            if fingerprint not in seen:
                groups[source, label].append(text)
                seen.add(fingerprint)
    rows = []
    for source in sorted({s for s, _ in groups}):
        n = min(len(groups[source, k]) for k in (0, 1))
        for k in (0, 1):
            rows.extend((text, k, source) for text in groups[source, k][:n])
    print(split, len(rows), flush=True)
    return design([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def train(root):
    seen = set()
    x, y, _ = sample(root, "train", 1800, seen)
    clf = LinearSVC(C=4, dual=True, random_state=37).fit(x, y)
    report = {"training": len(y), "threshold": 0.90}
    del x
    x, y, _ = sample(root, "validation", 300, seen)
    calibrator = LogisticRegression().fit(clf.decision_function(x)[:, None], y)
    report["validation"] = len(y)
    scale = calibrator.coef_[0, 0]
    weights = np.r_[clf.coef_[0] * scale, clf.intercept_ * scale + calibrator.intercept_].astype("<f4")
    x, y, sources = sample(root, "test", 400, seen)
    flags = x @ weights[:-1] + weights[-1] >= np.log(9)
    report["test"] = {}
    for source in sorted(set(sources)):
        mask = sources == source
        report["test"][str(source)] = {
            "pairs": int(mask.sum() // 2),
            "detected": int((mask & flags & (y == 1)).sum()),
            "false_flags": int((mask & flags & (y == 0)).sum()),
        }
    report["sha256"] = hashlib.sha256(weights.tobytes()).hexdigest()
    Path("model/english.f32").write_bytes(weights.tobytes())
    Path("model/report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    with threadpool_limits(1):
        train(parser.parse_args().directory)
