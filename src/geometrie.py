"""Mesures sur des masques binaires dont les axes sont orientés RAS."""
import numpy as np
from scipy import ndimage as ndi

from .volumes import volume_ml


def ellipsoide_ml(largeur, profondeur, hauteur):
    """Les trois diamètres sont en mm. Le résultat est en mL."""
    return largeur * profondeur * hauteur * np.pi / 6000


def mesurer_masque(masque, pas):
    """Utiliser les bords externes des voxels, y compris sur la première et la dernière coupe."""
    aires = np.count_nonzero(masque, axis=(0, 1))
    z = np.flatnonzero(aires)
    mesures = dict(voxels_ml=volume_ml(masque, pas), coupe_max=np.nan,
                   debut=np.nan, fin=np.nan, droite_gauche_mm=np.nan,
                   antero_posterieur_mm=np.nan, hauteur_mm=np.nan, ellipsoide_ml=np.nan)
    if not len(z):
        return mesures
    k = int(aires.argmax())
    x, y = np.where(masque[:, :, k])
    largeur = (np.ptp(x) + 1) * pas[0]
    profondeur = (np.ptp(y) + 1) * pas[1]
    hauteur = (z[-1] - z[0] + 1) * pas[2]
    mesures.update(coupe_max=k+1, debut=z[0]+1, fin=z[-1]+1, droite_gauche_mm=largeur,
                   antero_posterieur_mm=profondeur, hauteur_mm=hauteur,
                   ellipsoide_ml=ellipsoide_ml(largeur, profondeur, hauteur))
    return mesures


def isotrope(masque, pas):
    """Grille de 1 mm centrée sur le même champ. Le plus proche voisin préserve les classes."""
    forme = np.array(masque.shape)
    pas = np.array(pas)
    cible = np.ceil(np.round(forme * pas, 3)).astype(int)
    origine = (forme-1)/2 - (cible-1)/(2*pas)
    return ndi.affine_transform(masque, np.diag(1/pas), offset=origine,
                                output_shape=tuple(cible), order=0, mode="grid-constant")


def variantes(masque, pas):
    """Tester tous les décalages pour ne pas choisir une coupe de départ favorable."""
    yield "Isotrope 1 mm", 0, isotrope(masque, pas), (1., 1., 1.)
    for facteur in (2, 3):
        for depart in range(facteur):
            yield f"Pas Z × {facteur}", depart, masque[:, :, depart::facteur], (
                pas[0], pas[1], pas[2] * facteur)
