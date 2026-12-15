"""Comparer les deux versions sur les quatre cas de développement uniquement."""
import json
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import shutil

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from .cohorte import DEVELOPPEMENT
from .io import liste_cas, lire_paire
from .limites import DOSSIER, GERMES, lire_limites
from .metriques import hausdorff
from .phase2 import lire_germe, mesurer, exporter
from .pretraitement import normaliser, corriger_biais, filtrer, grille_locale, grille_initiale
from .segmentation import segmenter, X, Y, Z

V1 = Path("results/version_1")
V2 = DOSSIER.parent


def prevoir(irm, germe, bas, haut):
    """Limiter les deux méthodes sur la grille locale puis sur la grille native."""
    pas = np.array(irm.header.get_zooms()[:3], dtype=float)
    donnees = irm.get_fdata(dtype=np.float32)
    t2 = corriger_biais(donnees[..., 0], pas)
    adc = donnees[..., 1]

    def preparer(image):
        return filtrer(grille_locale(normaliser(image), pas, germe), "diffusion")

    locale = np.ones(X.shape, dtype=bool)
    for i, coord in enumerate((X, Y, Z)):
        # Tenir compte de la demi-épaisseur des voxels aux deux bords.
        indice = germe[i] + coord / pas[i]
        locale &= (indice >= bas[i] - .5) & (indice < haut[i] + .5)
    native = np.zeros(t2.shape, dtype=bool)
    native[tuple(slice(a, b+1) for a, b in zip(bas, haut))] = True
    regions = segmenter(preparer(t2), preparer(adc), locale)
    return {m: grille_initiale(r, t2.shape, pas, germe) & native for m, r in regions.items()}


def calculer(dossier):
    """Relire les masques enregistrés pour calculer toutes les métriques."""
    cas = liste_cas()
    lignes = []
    for nom in DEVELOPPEMENT:
        irm, zones, pas = lire_paire(*cas[nom])
        for methode in ("A", "B"):
            image = nib.load(dossier / "segmentations" / f"{nom}_{methode}.nii.gz")
            if image.shape != zones.shape or not np.allclose(irm.affine, image.affine, atol=.001):
                raise ValueError(f"Grille incompatible pour {nom}")
            pred = np.asarray(image.dataobj) > 0
            scores = mesurer(pred, zones > 0, pas)
            hd, hd95 = hausdorff(pred, zones > 0, pas)
            lignes.append(dict(cas=nom, methode=methode, **scores, HD_mm=hd, HD95_mm=hd95,
                               erreur_absolue_pct=abs(scores["erreur_pct"])))
    return pd.DataFrame(lignes)


def preparer_v1():
    table = calculer(V1)
    ancien = pd.read_csv(V1 / "phase2_developpement.csv", sep=";", decimal=",")
    for colonne in ("dice", "volume_ml", "erreur_pct"):
        if not np.allclose(table[colonne], ancien[colonne], atol=1e-6):
            raise ValueError("Écart avec la version 1 archivée")
    exporter(table, "version_1/mesures.csv")
    return table


def figer():
    """Archiver le code exact contenant tous les réglages et ses empreintes."""
    dossier = V2 / "parametres_figes"
    dossier.mkdir(exist_ok=False)
    fichiers = {}
    for chemin in Path("src").glob("*.py"):
        shutil.copy2(chemin, dossier)
        fichiers[chemin.name] = sha256(chemin.read_bytes()).hexdigest()
    paquets = ["numpy", "scipy", "SimpleITK", "scikit-image", "nibabel"]
    info = dict(developpement=DEVELOPPEMENT, pretraitement="diffusion + N4",
                versions={p: version(p) for p in paquets}, empreintes=fichiers)
    (dossier / "reglages.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def comparer():
    if (V2 / "parametres_figes").exists():
        raise SystemExit("Comparaison terminée et réglages déjà figés.")
    cas = liste_cas()
    entrees = {}
    for nom in DEVELOPPEMENT:
        irm = nib.load(cas[nom][0])
        germe, empreinte = lire_germe(nom, irm)
        if empreinte != sha256((GERMES / f"{nom}.json").read_bytes()).hexdigest():
            raise ValueError(f"Le germe de {nom} a changé")
        bas, haut = lire_limites(nom, germe, irm.shape[:3], empreinte)
        entrees[nom] = irm, germe, bas, haut
    np.random.seed(42)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    dossier = V2 / "segmentations"
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, (irm, germe, bas, haut) in entrees.items():
        print(nom, bas, haut, flush=True)
        for methode, region in prevoir(irm, germe, bas, haut).items():
            image = nib.Nifti1Image(region.astype(np.uint8), irm.affine)
            nib.save(image, dossier / f"{nom}_{methode}.nii.gz")
    a, b = preparer_v1(), calculer(V2)
    exporter(b, "version_2/mesures.csv")
    comparaison = a.merge(b, on=["cas", "methode"], suffixes=("_v1", "_v2"), validate="1:1")
    exporter(comparaison, "comparaison_versions.csv")
    figer()


if __name__ == "__main__":
    comparer()
