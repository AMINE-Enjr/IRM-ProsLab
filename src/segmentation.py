"""Deux méthodes 3D utilisant le clic manuel au centre de la grille locale."""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import morphological_geodesic_active_contour

from .pretraitement import CENTRE, PAS, TAILLE

CLIC = (CENTRE,) * 3
X, Y, Z = (np.indices(TAILLE, dtype=np.float32) - CENTRE) * PAS
DISTANCE = np.sqrt(X**2 + Y**2 + Z**2)
# Limite de propagation commune pour réduire les fuites vers les tissus voisins.
DOMAINE = (X / 34)**2 + (Y / 30)**2 + (Z / 32)**2 <= 1
BOULE = ndi.generate_binary_structure(3, 1)


def composante_germe(zone):
    """Ne garder que les voxels accessibles depuis le clic par les six faces."""
    depart = np.zeros_like(zone, dtype=bool)
    depart[CLIC] = True
    if not zone[CLIC]:
        return np.zeros_like(depart)
    return ndi.binary_propagation(depart, mask=zone)


def nettoyer(zone):
    """Fermer les petits trous, enlever les excroissances et garder la région du clic."""
    zone = ndi.binary_closing(zone, BOULE, iterations=2)
    zone = ndi.binary_opening(zone, BOULE)
    return composante_germe(ndi.binary_fill_holes(zone))


def segmenter(t2, adc, limites=None):
    """La version 2 ajoute uniquement les bornes manuelles à la version 1."""
    domaine = DOMAINE if limites is None else DOMAINE & limites
    voisinage = DISTANCE <= 4.5
    ref_t2 = np.median(t2[voisinage])
    ref_adc = np.median(adc[voisinage])
    # A : croissance depuis le seul voxel cliqué, sous contraintes T2 et ADC.
    proche = (abs(t2 - ref_t2) <= 0.21) & (abs(adc - ref_adc) <= 0.21)
    candidats = proche & domaine
    candidats[CLIC] = True
    region = composante_germe(candidats)

    # B : le front gonfle depuis une sphère de 6 mm. Les gradients le freinent.
    gradient = ndi.gaussian_gradient_magnitude(t2, 1) + ndi.gaussian_gradient_magnitude(adc, 1)
    vitesse = 1 / np.sqrt(1 + 80 * gradient**2)
    vitesse[~domaine | (abs(adc - ref_adc) > 0.25) | (abs(t2 - ref_t2) > 0.26)] = 0

    def restreindre(front):
        if limites is not None:
            front[~domaine] = 0

    contour = morphological_geodesic_active_contour(
        vitesse, num_iter=24, init_level_set=(DISTANCE <= 6) & domaine,
        smoothing=1, threshold=0.68, balloon=1, iter_callback=restreindre)
    sorties = {"A": nettoyer(region), "B": nettoyer(contour > 0)}
    if limites is not None:
        for masque in sorties.values():
            masque[~limites] = False
    return sorties
