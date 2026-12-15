"""Comparer deux masques binaires de même grille."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def hausdorff(prediction, reference, pas):
    """Distances symétriques en mm sur les centres des voxels de surface."""
    def surface(masque):
        bord = masque & ~ndi.binary_erosion(masque)
        return np.argwhere(bord) * np.asarray(pas)

    a, b = surface(prediction), surface(reference)
    if not len(a) or not len(b):
        # Une surface manquante empêche de mesurer les distances.
        return np.nan, np.nan
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    return max(ab.max(), ba.max()), max(np.percentile(ab, 95), np.percentile(ba, 95))


def dice(prediction, reference):
    """Deux masques vides sont considérés identiques."""
    n = np.count_nonzero(prediction) + np.count_nonzero(reference)
    if n == 0:
        return 1.0
    return 2 * np.count_nonzero(prediction & reference) / n


def pire_coupe(prediction, reference):
    """Ignorer les coupes vides des deux côtés. Départager par le nombre d'erreurs."""
    indices = np.flatnonzero((prediction | reference).any(axis=(0, 1)))

    def critere(z):
        p, r = prediction[:, :, z], reference[:, :, z]
        return dice(p, r), -np.count_nonzero(p ^ r)

    return int(min(indices, key=critere))
