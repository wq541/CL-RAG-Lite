"""Restore the pinned lite-v5 training inputs, without starting any model."""
import os
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile

from clrag.core import ROOT, read
from clrag.lite_data import select, validate_selection

ARCHIVE = ROOT / "experiments/v5"


def check_file(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected file content: {path}")


def restore(target):
    audit = read(ROOT / "data/audit.json")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}. Choose a new LITE_RUN.")
    target.parent.mkdir(parents=True, exist_ok=True)
    cfg = read(ROOT / "design/lite.json")
    check_file(ARCHIVE / "selection.json", audit["selection"])
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "inputs"
        select(cfg, folder)
        if read(folder / "selection.json") != read(ARCHIVE / "selection.json"):
            raise ValueError("Sample does not match the v5 selection")
        files = ["selection.json", "review/evidence.jsonl", "review/facts.jsonl"]
        for split in ("train", "dev", "test"):
            files.extend(f"{split}/{name}.jsonl" for name in ("docs", "questions", "translations"))
        for rel in files:
            dest = folder / rel
            if (ARCHIVE / rel).is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ARCHIVE / rel, dest)
            else:
                # On Windows, the sampling CLI may emit CRLF. Preserve Linux fingerprints.
                dest.write_bytes(dest.read_bytes().replace(b"\r\n", b"\n"))
            check_file(dest, audit["archive_hashes"]["work/lite-v5/" + rel])
        validate_selection(folder, cfg)
        for rel, digest in audit["fit_inputs"].items():
            check_file(folder / rel, digest)
        folder.rename(target)


if __name__ == "__main__":
    output = Path(os.getenv("LITE_RUN", ROOT / "work/lite")).resolve()
    restore(output)
    print("lite-v5 inputs verified (300/50/60). No inference or training.", output)
