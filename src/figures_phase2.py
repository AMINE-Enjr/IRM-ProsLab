"""Comparer les contours après la segmentation, sur les coupes T2 natives."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np

from .cohorte import DEVELOPPEMENT
from .io import liste_cas, lire_paire
from .metriques import dice, pire_coupe

SORTIE = Path("results")
FOND = "#101c2b"
EXPERT = "#55ecda"
AUTO = "#ffab45"


def illustrer():
    """En haut, le niveau du clic. En bas, le plus faible Dice axial de chaque cas."""
    cas = liste_cas()
    dossier = SORTIE / "figures"
    dossier.mkdir(parents=True, exist_ok=True)
    for methode, titre in [("A", "Croissance de région"), ("B", "Contour actif géodésique")]:
        fig, axes = plt.subplots(2, 4, figsize=(13, 7.6), facecolor=FOND)
        fig.suptitle(f"{methode}   ·   {titre}   |   IRM T2 axiales", fontsize=17,
                     color="white", y=.976)
        for col, nom in enumerate(DEVELOPPEMENT):
            irm, zones, pas = lire_paire(*cas[nom])
            t2 = np.asarray(irm.dataobj)[..., 0]
            ref = zones > 0
            chemin = SORTIE / "segmentations" / f"{nom}_{methode}.nii.gz"
            pred = np.asarray(nib.load(chemin).dataobj) > 0
            fichier = SORTIE / "germes" / f"{nom}.json"
            x, y, z_clic = json.loads(fichier.read_text(encoding="utf-8"))["voxel_xyz"]
            # Inclure tous les contours, même si une région déborde largement.
            i, j = np.where((ref | pred).any(axis=2))
            cx, cy = (i.min()+i.max())/2, (j.min()+j.max())/2
            rayon = max(48, np.ptp(i)*pas[0]/2 + 8, np.ptp(j)*pas[1]/2 + 8)
            for ligne, z in enumerate([z_clic, pire_coupe(pred, ref)]):
                ax = axes[ligne, col]
                image = t2[:, :, z].T
                bas, haut = np.percentile(image, [1, 99.5])
                ax.imshow(image, origin="lower", cmap="gray", aspect=pas[1]/pas[0],
                          vmin=bas, vmax=haut, interpolation="nearest")
                r, p = ref[:, :, z], pred[:, :, z]
                for masque, couleur in [(r, EXPERT), (p, AUTO)]:
                    if masque.any():
                        ax.contour(masque.T, levels=[.5], colors=[couleur], linewidths=1.45)
                if z == z_clic:
                    ax.plot(x, y, "+", color="white", ms=11, mew=1.6)
                if not r.any() or not p.any():
                    texte = "Prédiction seule" if p.any() else "Référence seule"
                    ax.text(.5, .03, texte, transform=ax.transAxes, ha="center",
                            color="white", fontsize=9, backgroundcolor=FOND)
                ax.set_xlim(cx-rayon/pas[0], cx+rayon/pas[0])
                ax.set_ylim(cy-rayon/pas[1], cy+rayon/pas[1])
                ax.set_axis_off()
                score = f"{dice(p,r):.3f}".replace(".", ",")
                prefixe = f"{nom}  ·  " if ligne == 0 else ""
                ax.set_title(f"{prefixe}n° {z+1}  ·  Dice {score}", color="white", fontsize=10)
        fig.text(.019, .70, "Coupe du clic", rotation=90, va="center", color="white", fontsize=12)
        fig.text(.019, .285, "Dice minimal", rotation=90, va="center", color="white", fontsize=12)
        fig.legend(handles=[Line2D([], [], color=EXPERT), Line2D([], [], color=AUTO),
                            Line2D([], [], color="white", marker="+", linestyle="none", ms=10)],
                   labels=["Référence experte", "Segmentation", "Clic manuel"],
                   ncol=3, frameon=False, labelcolor="white", loc="lower center", fontsize=12)
        fig.subplots_adjust(left=.045, right=.99, top=.885, bottom=.08, wspace=.06, hspace=.17)
        fig.savefig(dossier / f"phase2_{methode}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    illustrer()
