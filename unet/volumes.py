"""Mesurer la glande entière à partir des prédictions hors pli du U-Net V2."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.metriques import dice, hausdorff
from src.volumes import volume_ml
from .folds import HERE, PARTIAL, ROOT, manifest


def mesurer(reference, prediction, pas):
    """Comparer deux glandes binaires sur la même grille en millimètres."""
    ref = volume_ml(reference, pas)
    if ref == 0:
        raise ValueError("Masque expert vide")
    pred = volume_ml(prediction, pas)
    hd, hd95 = hausdorff(prediction, reference, pas)
    return dict(reference_ml=ref, unet_ml=pred, ecart_ml=pred-ref,
                erreur_pct=100*(pred-ref)/ref, dice=dice(prediction, reference),
                HD_mm=hd, HD95_mm=hd95)


def analyser(cas, plis, dossier, scores):
    """Vérifier les données avant de calculer une ligne par patient."""
    if not scores.index.is_unique or set(scores.index) != set(cas):
        raise ValueError("Liste de patients incompatible avec le bilan V2")
    lignes = []
    for pli, patients in enumerate(plis, 1):
        for patient in patients:
            ligne = scores.loc[patient]
            if ligne.fold != pli:
                raise ValueError(f"{patient} : pli incorrect")
            ref = nib.load(cas[patient][1])
            pred = nib.load(dossier / str(pli) / f"{patient}.nii.gz")
            if (len(ref.shape) != 3 or ref.shape != pred.shape or
                    not np.allclose(ref.affine, pred.affine)):
                raise ValueError(f"{patient} : grilles incompatibles")
            pas = np.asarray(ref.header.get_zooms(), dtype=float)
            if not np.isfinite(pas).all() or (pas <= 0).any():
                raise ValueError(f"{patient} : pas de voxel invalide")
            a, b = np.asarray(ref.dataobj), np.asarray(pred.dataobj)
            if not all(np.isin(m, [0, 1, 2]).all() for m in (a, b)):
                raise ValueError(f"{patient} : étiquette inconnue")
            mesures = mesurer(a > 0, b > 0, pas)
            # Les cas 18 et 32 restent évaluables pour la glande entière.
            controles = {"whole": mesures["dice"]}
            if patient not in PARTIAL:
                controles.update(PZ=dice(a == 1, b == 1), TZ=dice(a == 2, b == 2))
            for zone, valeur in controles.items():
                if not np.isclose(valeur, ligne[zone], rtol=0, atol=1e-7):
                    raise ValueError(f"{patient} : Dice {zone} différent du bilan V2")
            lignes.append(dict(cas=patient, pli=pli, **mesures))
    return pd.DataFrame(lignes)


def exporter(table, sortie):
    """Les limites de Bland-Altman décrivent la dispersion des écarts individuels."""
    ecarts = table.ecart_ml
    biais = ecarts.mean()
    marge = 1.96 * ecarts.std(ddof=1)
    resume = dict(n=len(table), biais_ml=biais, limite_basse_ml=biais-marge,
                  limite_haute_ml=biais+marge, erreur_absolue_ml=ecarts.abs().mean(),
                  erreur_absolue_pct=table.erreur_pct.abs().mean(),
                  dice_moyen=table.dice.mean(), n_distances=table.HD_mm.count(),
                  HD_moyen_mm=table.HD_mm.mean(), HD95_moyen_mm=table.HD95_mm.mean())
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    moyennes = (table.unet_ml + table.reference_ml) / 2
    ax.scatter(moyennes, ecarts, color="#116c83", zorder=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhline(biais, color="#162d49", label=f"Biais de {biais:.2f} mL")
    for limite in (biais-marge, biais+marge):
        ax.axhline(limite, ls="--", color="#b74a22", label=f"Limite de {limite:.2f} mL")
    ax.set(title=f"Bland-Altman · Glande entière · {len(table)} patients hors pli",
           xlabel="Moyenne des deux volumes (mL)", ylabel="U-Net V2 − expert (mL)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    sortie.mkdir(parents=True, exist_ok=True)
    for nom, donnees in [("patients", table), ("synthese", pd.DataFrame([resume]))]:
        donnees.to_csv(sortie / f"{nom}.csv", index=False, sep=";", decimal=",",
                       float_format="%.6f", na_rep="ND")
    fig.savefig(sortie / "bland_altman.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--predictions", type=Path, default=HERE / "runs_v2")
    args = parser.parse_args()
    sortie = HERE / "bilan/volumes_v2"
    if sortie.resolve().is_relative_to(args.root.resolve()):
        parser.error("Le dossier des résultats doit rester hors des données.")
    cas, plis = manifest(args.root)
    scores = pd.read_csv(HERE / "bilan/sources/patients.csv", index_col="patient")
    absents = [p for i, groupe in enumerate(plis, 1) for p in groupe
               if not (args.predictions / str(i) / f"{p}.nii.gz").is_file()]
    if absents:
        parser.error(f"{len(absents)} prédictions manquantes dans {args.predictions} "
                     f"({', '.join(absents)}). Aucun résultat actualisé.")
    table = analyser(cas, plis, args.predictions, scores)
    exporter(table, sortie)
    print(f"{len(table)} patients contrôlés. Résultats dans {sortie}")


if __name__ == "__main__":
    main()
