"""Superposer les deux versions sur les mêmes coupes T2 de développement."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
import pandas as pd

from .cohorte import DEVELOPPEMENT
from .io import liste_cas, lire_paire
from .metriques import pire_coupe

RACINE = Path("results")
V1, V2 = RACINE / "version_1", RACINE / "version_2"
COULEURS = ["#53efca", "#ffab3c", "#f08bff"]
FOND = "#101e30"


def illustrer():
    cas = liste_cas()
    dossier = V2 / "figures"
    dossier.mkdir(exist_ok=True)
    lignes = []
    for m, titre in [("A", "Croissance de région"), ("B", "Contour actif géodésique")]:
        fig, axes = plt.subplots(2, 4, figsize=(13, 7.7), facecolor=FOND)
        fig.suptitle(f"{m}   ·   {titre}    |    Comparaison sur les mêmes coupes T2",
                     y=.98, fontsize=17, color="white")
        for col, nom in enumerate(DEVELOPPEMENT):
            irm, zones, pas = lire_paire(*cas[nom])
            t2 = np.asarray(irm.dataobj)[..., 0]
            ref = zones > 0
            p1, p2 = [np.asarray(nib.load(d / "segmentations" / f"{nom}_{m}.nii.gz").dataobj) > 0
                      for d in (V1, V2)]
            germe = json.loads((V1 / "germes" / f"{nom}.json").read_text(encoding="utf-8"))
            x, y, z0 = germe["voxel_xyz"]
            limites = json.loads((V2 / "limites" / f"{nom}.json").read_text(encoding="utf-8"))
            a, b, debut = limites["minimum_xyz"]
            u, v, fin = limites["maximum_xyz"]
            interieur = np.zeros_like(ref)
            interieur[a:u+1, b:v+1, debut:fin+1] = True
            assert not (p2 & ~interieur).any()
            assert p2[x, y, z0]
            # Évaluer après calcul la part de référence inaccessible à la version 2.
            if m == "A":
                lignes.append(dict(cas=nom, premiere=debut+1, derniere=fin+1,
                                   reference_hors_limites_pct=100*(ref & ~interieur).sum()/ref.sum()))
            i, j = np.where((ref | p1 | p2 | interieur).any(axis=2))
            cx, cy = (i.max()+i.min())/2, (j.max()+j.min())/2
            rayon = max(48, np.ptp(i)*pas[0]/2+7, np.ptp(j)*pas[1]/2+7)
            for ligne, z in enumerate([z0, pire_coupe(p2, ref)]):
                ax = axes[ligne, col]
                image = t2[:, :, z].T
                bas, haut = np.percentile(image, [1, 99.5])
                ax.imshow(image, origin="lower", aspect=pas[1]/pas[0], cmap="gray",
                          vmin=bas, vmax=haut, interpolation="nearest")
                if debut <= z <= fin:
                    ax.add_patch(Rectangle((a-.5, b-.5), u-a+1, v-b+1, fill=False,
                                           edgecolor="white", linestyle=":", linewidth=1))
                for masque, couleur, style in zip([ref, p1, p2], COULEURS, ["-", "--", "-"]):
                    coupe = masque[:, :, z].T
                    if coupe.any():
                        ax.contour(coupe, levels=[.5], colors=[couleur], linewidths=1.5,
                                   linestyles=style)
                if z == z0:
                    ax.plot(x, y, "+", color="white", ms=11)
                if not p2[:, :, z].any():
                    ax.text(.5, .035, "V2 vide sur cette coupe", transform=ax.transAxes,
                            color="white", ha="center", fontsize=9, backgroundcolor=FOND)
                ax.set_xlim(cx-rayon/pas[0], cx+rayon/pas[0])
                ax.set_ylim(cy-rayon/pas[1], cy+rayon/pas[1])
                ax.set_axis_off()
                ax.set_title(f"{nom}  ·  coupe {z+1}", color="white", fontsize=11)
        for y, texte in [(.695, "Coupe du germe"), (.28, "Dice minimal de V2")]:
            fig.text(.016, y, texte, rotation=90, va="center", color="white", fontsize=12)
        fig.legend(handles=[Line2D([], [], color=c, ls=s) for c, s in
                            zip(COULEURS + ["white"], ["-", "--", "-", ":"])],
                   labels=["Expert", "Version 1", "Version 2", "Rectangle actif"],
                   loc="lower center", ncol=4, frameon=False, labelcolor="white", fontsize=12)
        fig.subplots_adjust(left=.04, right=.995, top=.89, bottom=.08, wspace=.05, hspace=.18)
        fig.savefig(dossier / f"comparaison_{m}.png", dpi=115)
        plt.close(fig)
    pd.DataFrame(lignes).to_csv(V2 / "couverture.csv", sep=";", decimal=",", index=False)


if __name__ == "__main__":
    illustrer()
