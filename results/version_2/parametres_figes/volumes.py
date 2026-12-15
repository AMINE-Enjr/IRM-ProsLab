import numpy as np


def volume_ml(masque_binaire, pas_mm):
    """Un millilitre vaut 1 000 mm³. Chaque voxel compte une fois."""
    return np.count_nonzero(masque_binaire) * np.prod(pas_mm, dtype=float) / 1000
