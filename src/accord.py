"""Accord des mesures et statistiques appariées par patient."""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .phase3 import SORTIE, CLES, EXPERT, sauvegarder
from .bilan import DEV, PAIRE, RESTE

FIG = SORTIE / "figures"
TITRES = {
    "expert": "Ellipsoïde expert − volume expert",
    "segmentation": "Volume segmenté − volume expert",
    "ellipsoide_seg": "Ellipsoïde du masque segmenté − volume segmenté",
    "ellipsoide_ref_seg": "Ellipsoïde expert − volume segmenté",
    "ellipsoide_seg_ref": "Ellipsoïde du masque segmenté − volume expert"}
LIGNES = [(DEV, "manuelle", "Développement · 4"), (PAIRE, "manuelle", "Manuelle · 7"),
          (PAIRE, "automatique", "Auto. · mêmes 7"), (RESTE, "automatique", "Auto. · 21")]


def lire(nom):
    return pd.read_csv(SORTIE / (nom+".csv"), sep=";", decimal=",", na_values="ND")


def paires(t):
    """Un seul passage par patient dans chaque comparaison."""
    expert = t[t.groupe == EXPERT].set_index("cas", verify_integrity=True)
    yield "expert", (EXPERT, "aucune", "expert"), expert.ellipsoide_ml, expert.voxels_ml
    for cle, sous in t[t.groupe != EXPERT].groupby(CLES, sort=False):
        seg = sous.set_index("cas", verify_integrity=True)
        ref = expert.loc[seg.index]
        yield "segmentation", cle, seg.voxels_ml, ref.voxels_ml
        yield "ellipsoide_seg", cle, seg.ellipsoide_ml, seg.voxels_ml
        yield "ellipsoide_ref_seg", cle, ref.ellipsoide_ml, seg.voxels_ml
        yield "ellipsoide_seg_ref", cle, seg.ellipsoide_ml, ref.voxels_ml


def statistiques(a, b):
    """La différence est toujours la première mesure moins la seconde."""
    valides = a.notna() & b.notna()
    d = (a-b)[valides]
    n, biais, ecart = len(d), d.mean(), d.std(ddof=1)
    marge = stats.t.ppf(.975, n-1)*ecart/np.sqrt(n)
    # Les différences observées sont non nulles et sans égalité de rang.
    assert not (d == 0).any() and d.abs().is_unique
    w = stats.wilcoxon(d, alternative="two-sided", method="exact")
    test = stats.ttest_rel(a[valides], b[valides])
    return dict(n=n, exclus=" ".join(a.index[~valides]), moyenne_1_ml=a[valides].mean(),
                moyenne_2_ml=b[valides].mean(), biais_ml=biais, ecart_type_ml=ecart,
                limite_basse_ml=biais-1.96*ecart, limite_haute_ml=biais+1.96*ecart,
                IC95_bas_ml=biais-marge, IC95_haut_ml=biais+marge,
                mediane_diff_ml=d.median(), erreur_absolue_ml=d.abs().mean(),
                t=test.statistic, p_t=test.pvalue, W=w.statistic, p_wilcoxon=w.pvalue)


def holm(p):
    """Correction des comparaisons multiples par la méthode de Holm."""
    p = p.sort_values()
    return (p*np.arange(len(p), 0, -1)).cummax().clip(upper=1)


def graphique(ax, a, b, s, titre, grand=False):
    moyenne, diff = (a+b)/2, a-b
    ax.axhline(0, color="#99a5b3", lw=.9)
    for y, couleur, style in [(s["biais_ml"], "#006c77", "-"),
                              (s["limite_basse_ml"], "#b04424", "--"),
                              (s["limite_haute_ml"], "#b04424", "--")]:
        ax.axhline(y, color=couleur, ls=style, lw=1.4)
        ax.text(1.012, y, f"{y:+.1f}".replace(".", ","), transform=ax.get_yaxis_transform(),
                color=couleur, va="center", fontsize=10)
    ax.scatter(moyenne, diff, color="#183965", s=42, edgecolors="white", linewidths=.65, zorder=3)
    ax.margins(x=.12, y=.19)
    for nom in diff.abs().nlargest(2 if grand else 1).index:
        ax.annotate(nom[-2:], (moyenne[nom], diff[nom]), xytext=(5, 5),
                    textcoords="offset points", color="#183965", weight="bold")
    ax.set_title(f"{titre}    ·    n = {s['n']}", loc="left", fontsize=11, weight="bold")
    ax.grid(alpha=.12)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines[["top", "right"]].set_visible(False)


def tracer(t):
    FIG.mkdir(exist_ok=True)
    lignes, points = [], []
    for code, libelle in TITRES.items():
        principal = code == "expert"
        fig, axes = plt.subplots(1 if principal else 4, 1 if principal else 2,
                                 figsize=(10, 5.7) if principal else (12, 12), squeeze=False)
        for type_paire, cle, a, b in paires(t):
            if type_paire != code:
                continue
            s = statistiques(a, b)
            labels = dict(comparaison=libelle, **dict(zip(CLES, cle)))
            lignes.append(dict(**labels, **s))
            for nom in a.index:
                points.append(dict(**labels, cas=nom, volume_1_ml=a[nom], volume_2_ml=b[nom],
                                   moyenne_ml=(a[nom]+b[nom])/2, difference_ml=a[nom]-b[nom]))
            if principal:
                ax, titre = axes[0, 0], "Masques experts"
            else:
                i = next(i for i, ligne in enumerate(LIGNES) if ligne[:2] == cle[:2])
                ax = axes[i, int(cle[2]=="B")]
                titre = f"{cle[2]}   ·   {LIGNES[i][2]}"
            graphique(ax, a, b, s, titre, principal)
        fig.suptitle(libelle, fontsize=16, weight="bold")
        fig.supylabel("Différence (mL)", fontsize=11)
        fig.supxlabel("Moyenne des deux volumes (mL)", y=.054 if principal else .032, fontsize=11)
        fig.text(.5, .012, "Trait vert : biais moyen     •     Tirets : limites d’accord à 95 %     •     Numéros : cas extrêmes",
                 ha="center", fontsize=10)
        fig.tight_layout(rect=(.015,.09 if principal else .05,.99,.98), h_pad=2, w_pad=3)
        fig.savefig(FIG / f"accord_{code}.png", dpi=125)
        plt.close(fig)
    table = pd.DataFrame(lignes)
    # L'hypothèse principale est traitée séparément des analyses secondaires.
    table["p_holm_secondaire"] = holm(table.loc[table.groupe != EXPERT, "p_wilcoxon"])
    sauvegarder(table, "statistiques")
    sauvegarder(pd.DataFrame(points), "paires")
    print(table.iloc[0].to_string())
    print(table[table.groupe == RESTE].round(4).to_string(index=False))


if __name__ == "__main__":
    tracer(lire("volumes"))
