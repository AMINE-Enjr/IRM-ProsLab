"""Préparer les deux canaux sans consulter le masque expert."""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

# Grille locale de 90 mm de côté. Le voxel central reste exactement le clic.
PAS = 1.5
CENTRE = 30
TAILLE = (2 * CENTRE + 1,) * 3


def normaliser(image):
    """Limiter l'effet des valeurs extrêmes et conserver le fond noir."""
    bas, haut = np.percentile(image, [1, 99])
    return np.clip((image - bas) / max(haut - bas, 1e-6), 0, 1).astype(np.float32)


def grille_locale(image, pas, germe):
    """Interpoler les intensités avec le même pas dans les trois directions."""
    facteur = PAS / np.array(pas)
    return ndi.affine_transform(image, np.diag(facteur), offset=germe - CENTRE * facteur,
                                output_shape=TAILLE, order=1)


def grille_initiale(region, dimensions, pas, germe):
    """Revenir à la grille de départ au plus proche voisin pour garder un masque binaire."""
    facteur = np.array(pas) / PAS
    return ndi.affine_transform(region, np.diag(facteur), offset=CENTRE - germe * facteur,
                                output_shape=dimensions, order=0)


def image_sitk(volume, pas):
    """SimpleITK lit les tableaux dans l'ordre Z, Y, X."""
    image = sitk.GetImageFromArray(volume.T.copy())
    image.SetSpacing(tuple(map(float, pas)))
    return image


def corriger_biais(t2, pas):
    """Estimer avec N4 la variation lente de luminosité de la T2."""
    image = image_sitk(t2, pas)
    reduite = sitk.Shrink(image, [3, 3, 1])
    # Ce masque de signal provient de l'intensité de l'IRM seule.
    signal = sitk.OtsuThreshold(reduite, 0, 1, 128)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([15, 10])
    n4.Execute(reduite, signal)
    champ = n4.GetLogBiasFieldAsImage(image)
    return t2 * np.exp(-sitk.GetArrayFromImage(champ).T)


def filtrer(volume, filtre):
    """Comparer un voisinage médian et une diffusion qui freine le lissage aux bords."""
    if filtre == "médian":
        return ndi.median_filter(volume, size=3)
    if filtre == "diffusion":
        image = image_sitk(volume, [PAS] * 3)
        sortie = sitk.CurvatureAnisotropicDiffusion(image, timeStep=0.05,
                                                   conductanceParameter=2.0,
                                                   numberOfIterations=5)
        return sitk.GetArrayFromImage(sortie).T
    raise ValueError(f"Filtre inconnu : {filtre}")
