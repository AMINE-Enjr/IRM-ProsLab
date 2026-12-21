"""Illustrer les effets de grille, les niveaux anatomiques et les erreurs extrêmes."""
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from matplotlib.lines import Line2D

from .accord import lire, FIG, LIGNES
from .phase3 import EXPERT
from .bilan import lots
from .io import lire_paire, liste_cas

BLEU, ORANGE = "#09627a", "#bf541f"


def sensibilite():
    t = lire("anisotropie_moyenne")
    t = t[t.groupe == EXPERT]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (m, nom, couleur) in enumerate([("voxels", "Comptage des voxels", BLEU),
                                           ("ellipsoide", "Ellipsoïde", ORANGE)]):
        y = t["variation_abs_pct_"+m]
        barres = ax.bar(np.arange(len(t))+(i-.5)*.34, y, width=.33, color=couleur, label=nom)
        ax.bar_label(barres, labels=[f"{v:.2f} %".replace(".", ",") for v in y], padding=4)
    ax.set_xticks(range(len(t)), t.condition)
    ax.set_ylabel("Variation absolue moyenne (%)")
    ax.set_title("Sensibilité à la grille de mesure  ·  32 masques experts", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_ylim(0, 1.18*t.variation_abs_pct_ellipsoide.max())
    fig.tight_layout()
    fig.savefig(FIG / "anisotropie.png", dpi=135)
    plt.close(fig)


def niveaux():
    t = lire("niveaux_moyens")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, (g, mode, titre) in zip(axes, LIGNES):
        for m, couleur in zip(["A","B"], [BLEU, ORANGE]):
            d = t[(t.groupe==g) & (t.initialisation==mode) & (t.methode==m)]
            ax.plot(d.niveau, d.dice, "o-", label=m, color=couleur)
        ax.set_title(titre, fontsize=11)
        ax.set_ylim(0, 1)
        ax.margins(x=.2)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Dice moyen")
    axes[0].legend(ncol=2, loc="lower center", frameon=False)
    fig.suptitle("Recouvrement selon le tiers du masque expert", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "niveaux.png", dpi=125)
    plt.close(fig)


def extremes():
    """Deux plus grands écarts absolus en mL pour l'ellipsoïde expert."""
    p = lire("paires")
    paires_seg = p[(p.comparaison=="Volume segmenté − volume expert") & (p.groupe==LIGNES[-1][0])]
    p = p[p.groupe==EXPERT]
    cas = liste_cas()
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.8), facecolor="#132238")
    for i, idx in enumerate(p.difference_ml.abs().nlargest(2).index):
        r = p.loc[idx]
        irm, zones, pas = lire_paire(*cas[r.cas])
        ref = zones > 0
        z = ref.sum(axis=(0, 1)).argmax()
        t2 = np.asarray(irm.dataobj)[:, :, z, 0].T
        x, y = np.where(ref[:, :, z])
        cx, cy = (x.min()+x.max())/2, (y.min()+y.max())/2
        rayon = max(52, np.ptp(x)*pas[0]/2+8, np.ptp(y)*pas[1]/2+8)
        for j, ax in enumerate(axes[i]):
            ax.imshow(t2, origin="lower", cmap="gray", aspect=pas[1]/pas[0],
                      vmin=np.percentile(t2, 1), vmax=np.percentile(t2, 99.5))
            ax.contour(ref[:, :, z].T, [.5], colors=["#42ebcd"], linewidths=1.5)
            if j==0:
                ax.plot([x.min()-.5, x.max()+.5], [cy,cy], "--", color="white")
                ax.plot([cx,cx], [y.min()-.5, y.max()+.5], "--", color="white")
                texte = f"{r.cas}  ·  coupe {z+1}"
                valeur = f"Ellipsoïde − expert  {r.difference_ml:+.1f} mL"
            else:
                m = "AB"[j-1]
                dossier = lots()[-1][-1].parent / "segmentations"
                pred = np.asarray(nib.load(dossier / f"{r.cas}_{m}.nii.gz").dataobj) > 0
                if pred[:, :, z].any():
                    ax.contour(pred[:, :, z].T, [.5], colors=["#ffae47"], linewidths=1.6)
                texte = f"Méthode {m}  ·  auto."
                ligne = paires_seg.loc[(paires_seg.cas==r.cas) & (paires_seg.methode==m)].iloc[0]
                valeur = f"Segmentation − expert  {ligne.difference_ml:+.1f} mL"
            ax.set_xlim(cx-rayon/pas[0], cx+rayon/pas[0])
            ax.set_ylim(cy-rayon/pas[1], cy+rayon/pas[1])
            ax.set_title(texte, color="white", fontsize=11)
            ax.set_axis_off()
            ax.text(.5, -.075, valeur.replace(".", ","), transform=ax.transAxes, ha="center",
                    color="white", fontsize=10)
    fig.suptitle("Plus grandes erreurs de l’ellipsoïde expert en mL", fontsize=15, color="white")
    fig.legend(handles=[Line2D([], [], color=c) for c in ["#42ebcd","#ffae47","white"]],
               labels=["Expert", "V2", "Étendues droite-gauche et antéro-postérieure"],
               frameon=False, labelcolor="white", loc="lower center", ncol=3)
    fig.subplots_adjust(left=.025, right=.975, top=.895, bottom=.1, hspace=.26, wspace=.08)
    fig.savefig(FIG / "extremes.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    sensibilite()
    niveaux()
    extremes()
