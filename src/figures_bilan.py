"""Figures issues du CSV et des masques enregistrés de la version 2."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
import pandas as pd

from .bilan import R, FIG, lots, PAIRE, entrees
from .io import liste_cas, lire_paire

BLEU, ORANGE = "#006780", "#c24c17"
FOND = "#112134"
TITRES = ["Dév. · 4", "Manuelle · 7", "Auto. · mêmes 7", "Auto. · 21"]
MESURES = [("dice", "Dice 3D"), ("erreur_absolue_pct", "Erreur absolue (%)"),
           ("HD_mm", "Hausdorff (mm)"), ("HD95_mm", "HD95 (mm)")]


def synthese(t):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    for ax, (k, titre) in zip(axes.flat, MESURES):
        for i, (g, mode, _, _) in enumerate(lots()):
            for m, c, decalage in [("A", BLEU, -.18), ("B", ORANGE, .18)]:
                serie = t.loc[(t.groupe == g) & (t.initialisation == mode) & (t.methode == m), k]
                v = serie.mean()
                ax.bar(i+decalage, v, width=.33, color=c)
                etiquette = (f"{v:.3f}" if k=="dice" else f"{v:.1f}").replace(".", ",")
                if serie.isna().any():
                    etiquette += f"\n(n={serie.count()})"
                ax.text(i+decalage, v, etiquette, ha="center", va="bottom", fontsize=9)
        ax.set_title(titre, loc="left", weight="bold")
        ax.set_xticks(range(4), TITRES, fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1]*1.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Version 2   |   Moyennes par groupe et par initialisation", fontsize=16)
    fig.legend(handles=[Line2D([], [], color=c, lw=7) for c in (BLEU, ORANGE)],
               labels=["A · Croissance de région", "B · Contour actif"],
               loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, .95), h_pad=2)
    fig.savefig(FIG / "synthese.png", dpi=135)
    plt.close(fig)


def apparier(t):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3))
    for i, m in enumerate(["A", "B"]):
        donnees = t[(t.groupe == PAIRE) & (t.methode == m)]
        for ax, (k, titre) in zip(axes[i], MESURES[:2]):
            tableau = donnees.pivot(index="cas", columns="initialisation", values=k)
            for j, (_, ligne) in enumerate(tableau.iterrows()):
                ax.plot([ligne.manuelle, ligne.automatique], [j, j], color="#a4b4c4", lw=2)
            for mode, couleur, marque in [("manuelle", BLEU, "o"), ("automatique", ORANGE, "D")]:
                ax.scatter(tableau[mode], range(7), color=couleur, marker=marque, s=50, zorder=3)
            ax.set_yticks(range(7), tableau.index)
            ax.invert_yaxis()
            ax.margins(y=.12)
            ax.set_xlim(0, 1 if k=="dice" else t[t.groupe==PAIRE][k].max()*1.07)
            ax.grid(axis="x", alpha=.2)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_title(f"Méthode {m}   ·   {titre}", loc="left", weight="bold")
    fig.suptitle("Sept patients   |   Effet du choix de l’initialisation", fontsize=16)
    fig.legend(handles=[Line2D([], [], ls="", color=c, marker=s, ms=8)
                        for c, s in [(BLEU, "o"), (ORANGE, "D")]],
               labels=["Manuelle", "Automatique"], loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, .95), h_pad=2)
    fig.savefig(FIG / "sept_apparies.png", dpi=130)
    plt.close(fig)


def echecs(t, critere):
    """Afficher la coupe comptant le plus de pixels mal classés pour chaque échec."""
    cas = liste_cas()
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.7), facecolor=FOND)
    titre = "Dice 3D minimal" if critere == "dice" else "Erreur absolue de volume maximale"
    fig.suptitle(titre + "   |   Coupe T2 avec le plus de pixels mal classés",
                 y=.98, fontsize=16, color="white")
    for col, (g, mode, _, dossier) in enumerate(lots()):
        for i, m in enumerate(["A", "B"]):
            sous = t[(t.groupe == g) & (t.initialisation == mode) & (t.methode == m)]
            pire = sous.sort_values(critere, ascending=critere=="dice").iloc[0]
            nom = pire.cas
            irm, zones, pas = lire_paire(*cas[nom])
            ref = zones > 0
            p = dossier.parent / "segmentations" / f"{nom}_{m}.nii.gz"
            pred = np.asarray(nib.load(p).dataobj) > 0
            z = (pred ^ ref).sum(axis=(0, 1)).argmax()
            image = np.asarray(irm.dataobj)[:, :, z, 0].T
            ax = axes[i, col]
            bas, haut = np.percentile(image, [1, 99.5])
            ax.imshow(image, origin="lower", cmap="gray", vmin=bas, vmax=haut,
                      aspect=pas[1]/pas[0], interpolation="nearest")
            for region, couleur in [(ref, "#49efd2"), (pred, "#ffad44")]:
                coupe = region[:, :, z].T
                if coupe.any():
                    ax.contour(coupe, [.5], colors=[couleur], linewidths=1.5)
            x, y = np.where((ref | pred).any(axis=2))
            cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
            rayon = max(46, np.ptp(x)*pas[0]/2+7, np.ptp(y)*pas[1]/2+7)
            ax.set_xlim(cx-rayon/pas[0], cx+rayon/pas[0])
            ax.set_ylim(cy-rayon/pas[1], cy+rayon/pas[1])
            ax.set_axis_off()
            ax.set_title(f"{nom}   ·   coupe {z+1}", color="white", fontsize=10)
            valeur = f"Dice {pire.dice:.3f}   ·   {pire.erreur_pct:+.1f} %".replace(".", ",")
            ax.text(.5, -.075, valeur, transform=ax.transAxes, color="white", ha="center", fontsize=10)
            if not pred[:, :, z].any() or not ref[:, :, z].any():
                texte = "Référence seule" if ref[:, :, z].any() else "Prédiction seule"
                ax.text(.5,.04,texte,transform=ax.transAxes,ha="center",color="white",backgroundcolor=FOND)
        fig.text(.16 + .24*col, .915, TITRES[col], color="white", ha="center", weight="bold")
    for y, m in [(.69, "A"), (.28, "B")]:
        fig.text(.015, y, m, color="white", weight="bold", fontsize=15)
    fig.legend(handles=[Line2D([], [], color=c) for c in ("#49efd2", "#ffad44")],
               labels=["Expert", "V2     |     Scores sur le volume entier"],
               loc="lower center", ncol=2, frameon=False, labelcolor="white", fontsize=11)
    fig.subplots_adjust(left=.042, right=.997, top=.85, bottom=.1, wspace=.045, hspace=.28)
    fig.savefig(FIG / f"echecs_{critere}.png", dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    t = pd.read_csv(R / "bilan_v2.csv", sep=";", decimal=",", na_values="ND")
    synthese(t)
    apparier(t)
    echecs(t, "dice")
    echecs(t, "erreur_absolue_pct")
