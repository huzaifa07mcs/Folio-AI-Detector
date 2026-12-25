"""Import only matching numeric model arrays from a local Windows bundle."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

def main(filename):
    root = Path(__file__).resolve().parent / "artifacts"
    meta = json.loads((root / "languages/report.json").read_text())
    entries = {"unified/weights.f32": json.loads((root / "unified/report.json").read_text())}
    entries["cross/weights.f32"] = json.loads((root / "cross/report.json").read_text())
    entries["evidence/weights.f32"] = json.loads((root / "evidence/report.json").read_text())
    entries["paired/weights.f32"] = json.loads((root / "paired/report.json").read_text())
    entries.update({"languages/" + code + ".f32": profile
                    for code, profile in meta["languages"].items()})
    entries["languages/de_document.f32"] = meta["de_document"]
    arrays = {}
    with ZipFile(filename) as bundle:
        for name, info in entries.items():
            member = bundle.getinfo("Folio/artifacts/" + name)
            if member.file_size > 16777216:
                raise ValueError(name)
            data = bundle.read(member)
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError("Unexpected coefficients in " + name)
            arrays[name] = data
    for name, data in arrays.items():
        (root / name).write_bytes(data)
    print("Verified and imported", len(arrays), "model files")

if __name__ == "__main__":
    main(sys.argv[1])
