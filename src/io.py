"""Lecture des paires annotées, sans modifier les fichiers."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def liste_cas(dossier=Path("Task05_Prostate")):
    """Associer chaque identifiant aux chemins indiqués dans le manifeste."""
    info = json.loads((dossier / "dataset.json").read_text(encoding="utf-8"))
    cas = {}
    for entree in info["training"]:
        image = dossier / entree["image"]
        masque = dossier / entree["label"]
        if image.name.startswith("._") or masque.name.startswith("._"):
            continue
        nom = image.name.removesuffix(".nii.gz")
        if image.name != masque.name or nom in cas:
            raise ValueError(f"Paire incohérente ou doublon pour {nom}")
        cas[nom] = image, masque
    if len(cas) != info["numTraining"]:
        raise ValueError("Nombre de cas annotés incohérent")
    return dict(sorted(cas.items()))


def lire_paire(image, masque):
    """Vérifier la grille et les classes avant de superposer les données."""
    irm, ref = nib.load(image), nib.load(masque)
    if len(ref.shape) != 3 or irm.shape != ref.shape + (2,):
        raise ValueError(f"Dimensions incompatibles pour {image}")
    # Les arrondis des en-têtes peuvent décaler les origines de quelques micromètres.
    if not np.allclose(irm.affine, ref.affine, atol=0.001, rtol=0):
        raise ValueError(f"Grilles différentes pour {image}")
    for fichier in (irm, ref):
        if fichier.header.get_xyzt_units()[0] != "mm":
            raise ValueError(f"Unité inattendue pour {image}")
    pas = tuple(map(float, irm.header.get_zooms()[:3]))
    if not np.allclose(pas, ref.header.get_zooms()):
        raise ValueError(f"Espacements différents pour {image}")
    zones = np.asarray(ref.dataobj)
    if not np.isin(np.unique(zones), [0, 1, 2]).all() or not zones.any():
        raise ValueError(f"Classes inattendues pour {masque}")
    return irm, zones, pas

