import csv
import os
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TASK05_ROOT", HERE.parent / "Task05_Prostate"))
PARTIAL = {"prostate_18", "prostate_32"}


def split(ids):
    patients = sorted(ids)
    if len(set(patients)) != 32 or len(patients) != 32 or not PARTIAL <= set(patients):
        raise ValueError("Expected 32 distinct annotated patients including 18 and 32")
    random.Random(42).shuffle(patients)
    return [sorted(patients[i::5]) for i in range(5)]


def manifest(root):
    meta = json.loads((root / "dataset.json").read_text(encoding="utf-8-sig"))
    if meta["modality"] != {"0": "T2", "1": "ADC"} or meta["labels"] != {
        "0": "background", "1": "PZ", "2": "TZ"
    }:
        raise ValueError("Unexpected modality or label mapping")
    cases = {}
    for pair in meta["training"]:
        x, y = (root / pair[k] for k in ("image", "label"))
        pid = x.name.removesuffix(".nii.gz")
        if pid in cases or x.name != y.name or not x.is_file() or not y.is_file():
            raise ValueError(f"Invalid pair {pid}")
        cases[pid] = (x, y)
    folds = split(cases)
    if folds != json.loads((HERE / "folds.json").read_text()):
        raise ValueError("Manifest differs from the frozen patient split")
    return cases, folds


if __name__ == "__main__":
    with (HERE.parent / "results/references.csv").open(encoding="utf-8-sig") as f:
        folds = split(row["cas"] for row in csv.DictReader(f, delimiter=";"))
    (HERE / "folds.json").write_text(json.dumps(folds, indent=2) + "\n")
