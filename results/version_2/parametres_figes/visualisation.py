"""Coupes dans les trois plans de la grille d'acquisition."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from .io import lire_paire

COULEURS = ["#2edacb", "#ffad42"]


def vues(nom, chemins):
    """Choisir des coupes représentatives uniquement pour illustrer la référence."""
    irm, zones, pas = lire_paire(*chemins)
    if nib.aff2axcodes(irm.affine) != ("R", "A", "S"):
        raise ValueError("Cette figure suppose des axes RAS")
    donnees = irm.get_fdata(dtype=np.float32)
    # Pour chaque plan, montrer la coupe où la glande occupe le plus de pixels.
    plans = [("Axiale", 2), ("Coronale", 1), ("Sagittale", 0)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), facecolor="#101b29")
    for col, (titre, axe) in enumerate(plans):
        autres = tuple(i for i in range(3) if i != axe)
        indice = np.count_nonzero(zones, axis=autres).argmax()
        coupe = np.take(zones, indice, axis=axe).T
        # Après transposition, la verticale suit le second axe restant.
        aspect = pas[autres[1]] / pas[autres[0]]
        axes[0, col].set_title(f"{titre}  ·  {indice + 1}/{zones.shape[axe]}",
                               color="white", pad=9)
        for ligne, canal in enumerate(["T2", "ADC"]):
            ax = axes[ligne, col]
            image = np.take(donnees[..., ligne], indice, axis=axe).T
            bas, haut = np.percentile(image, [1, 99.5])
            ax.imshow(image, cmap="gray", origin="lower", aspect=aspect,
                      vmin=bas, vmax=haut, interpolation="nearest")
            for valeur, couleur in enumerate(COULEURS, start=1):
                region = coupe == valeur
                if region.any():
                    ax.contourf(region, levels=[0.5, 1.5], colors=[couleur], alpha=0.25)
                    ax.contour(region, levels=[0.5], colors=[couleur], linewidths=1)
            ax.text(0.02, 0.95, canal, transform=ax.transAxes, va="top",
                    color="white", weight="bold", backgroundcolor="#101b29")
            ax.set_axis_off()
            ax.set_anchor("N")
    fig.suptitle(f"{nom}   |   Annotations expertes", color="white", fontsize=17)
    fig.legend(handles=[Patch(color=c) for c in COULEURS],
               labels=["Zone périphérique (PZ)", "Zone transitionnelle (TZ)"],
               loc="lower center", ncol=2, frameon=False, labelcolor="white",
               fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.09,
                        wspace=0.04, hspace=0.1)
    return fig
