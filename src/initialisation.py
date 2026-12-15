"""Initialisation sans masque. Seules les autres saisies servent d'exemples."""
import json
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from .experience import MANUEL, AUTO, groupes, lancer, charger, controle
from .io import liste_cas
from .pretraitement import normaliser


def intensites(irm):
    """Lisser à 2 mm pour limiter l'influence du bruit sur le choix du germe."""
    pas = np.array(irm.header.get_zooms()[:3], dtype=float)
    donnees = irm.get_fdata(dtype=np.float32)
    return np.stack([gaussian_filter(normaliser(donnees[..., k]), 2 / pas)
                     for k in (0, 1)], axis=-1)


def exemple(nom):
    irm, info = charger(nom, MANUEL)
    pas = np.array(irm.header.get_zooms()[:3], dtype=float)
    a, b = np.array(info["minimum_xyz"]), np.array(info["maximum_xyz"])
    centre = (a + b + 1) / (2 * np.array(irm.shape[:3]))
    taille_mm = (b - a + 1) * pas
    signal = intensites(irm)[tuple(info["voxel_xyz"])]
    return centre, taille_mm, signal


def initialiser(nom, exemples):
    """Transférer la géométrie médiane et chercher un point central de signal proche."""
    sources = [n for n in exemples if n != nom]
    centres, tailles, signaux = map(np.asarray, zip(*(exemples[n] for n in sources)))
    irm = nib.load(liste_cas()[nom][0])
    forme = np.array(irm.shape[:3])
    pas = np.asarray(irm.header.get_zooms()[:3], dtype=float)
    centre = np.median(centres, axis=0) * forme - .5
    demi = np.median(tailles, axis=0) / (2 * pas)
    a = np.maximum(0, np.ceil(centre - demi).astype(int))
    b = np.minimum(forme-1, np.floor(centre + demi).astype(int))
    # Chercher dans la moitié centrale de la boîte sur les trois axes.
    debut = np.maximum(a, np.ceil(centre - demi/2).astype(int))
    fin = np.minimum(b, np.floor(centre + demi/2).astype(int))
    fenetre = tuple(slice(i, j+1) for i, j in zip(debut, fin))
    signal = intensites(irm)[fenetre]
    cible = np.median(signaux, axis=0)
    echelle = np.maximum(np.std(signaux, axis=0), .05)
    cout = np.sum(((signal - cible) / echelle)**2, axis=-1)
    for axe, grille in enumerate(np.indices(cout.shape)):
        cout += ((grille + debut[axe] - centre[axe]) / (demi[axe]/2))**2
    point = debut + np.unravel_index(np.argmin(cout), cout.shape)
    return dict(cas=nom, dimensions_xyz=forme.tolist(), origine_indices=0, orientation="RAS",
                source="automatique", exemples=sources, minimum_xyz=a.tolist(),
                maximum_xyz=b.tolist(), voxel_xyz=point.tolist())


def executer():
    controle()
    sept, autres = groupes()
    AUTO.mkdir(parents=True, exist_ok=True)
    exemples = {n: exemple(n) for n in sept}
    for n in sept + autres:
        info = initialiser(n, exemples)
        chemin = AUTO / f"{n}.json"
        chemin.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(n, info["voxel_xyz"], flush=True)
    lancer(sept + autres, AUTO)


if __name__ == "__main__":
    executer()
