"""Revue locale sans entraînement, sans export et sans modification des volumes."""
import argparse
import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / "Desktop/Mini Project IRM/Mini Project IRM Prostate/Mini Project IRM Prostate/Task05_Prostate"


def review(root, patient="prostate_24", base=HERE):
    with (base / "bilan/comparaison_patients.csv").open(encoding="utf8") as f:
        scores = {row["patient"]: row for row in csv.DictReader(f)}
    if patient not in scores:
        raise ValueError("Identifiant absent du bilan")
    row = scores[patient]
    name = patient + ".nii.gz"
    paths = [root / folder / name for folder in ("imagesTr", "labelsTr")]
    paths += [base / run / row["fold"] / name for run in ("runs", "runs_v2")]
    image, *masks = map(nib.load, paths)
    if image.shape[-1] != 2 or any(
        m.shape != image.shape[:3] or not np.allclose(m.affine, image.affine)
        for m in masks
    ):
        raise ValueError("Grilles incompatibles")
    arrays = [np.asarray(m.dataobj) for m in masks]
    if any(not np.isin(m, [0, 1, 2]).all() for m in arrays):
        raise ValueError("Étiquette inattendue")
    zonal = bool(row["V2_PZ"])
    reference = arrays[0]
    for version, pred in zip(("V1", "V2"), arrays[1:]):
        for label, k in (("whole", 0), ("PZ", 1), ("TZ", 2)):
            if k and not zonal:
                continue
            a, b = [(v == k if k else v > 0) for v in (reference, pred)]
            score = 2 * (a & b).sum() / max(1, a.sum() + b.sum())
            if not np.isclose(score, float(row[version + "_" + label])):
                raise ValueError(f"{version} {label} incompatible avec le bilan")
    foreground = reference == 1 if zonal else reference > 0
    z = int(foreground.sum((0, 1)).argmax())
    t2 = np.asarray(image.dataobj[:, :, z, 0]).T
    lo, hi = np.percentile(t2, [1, 99.5])
    sx, sy = image.header.get_zooms()[:2]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), layout="constrained")
    for ax, title, mask in zip(axes, ("T2", "Référence", "U-Net V1", "U-Net V2"), [None]+arrays):
        ax.imshow(t2, cmap="gray", origin="lower", vmin=lo, vmax=hi, aspect=sy/sx)
        if mask is not None:
            plane = mask[:, :, z].T
            layers = [(plane == 1, "cyan"), (plane == 2, "orange")] if zonal else [(plane > 0, "cyan")]
            for layer, color in layers:
                if layer.any() and not layer.all():
                    ax.contour(layer, levels=[.5], colors=[color], linewidths=1.3)
        ax.set_title(title)
        ax.axis("off")
    legend = "PZ en cyan · TZ en orange" if zonal else "Glande entière en cyan"
    fig.suptitle(f"{patient} · pli {row['fold']} · coupe {z} (indice depuis 0) · {legend}")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(os.getenv("TASK05_ROOT", DEFAULT)))
    parser.add_argument("--patient", default="prostate_24")
    args = parser.parse_args()
    review(args.root, args.patient)
    plt.show()
