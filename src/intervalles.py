"""Intervalles de confiance à 95 % et tests appariés sur les résultats existants.

Aucun réentraînement et aucune modification des CSV sources. Chaque moyenne est
recalculée sur 10 000 tirages avec remise des patients de la série. Les bornes
sont les percentiles 2,5 % et 97,5 % de la distribution des moyennes. Les gains
entre méthodes sont testés par un Wilcoxon signé exact, bilatéral, puis corrigé
par la méthode de Holm sur les cinq comparaisons.

Exécution : python -m src.intervalles
Sorties : results/incertitude/resume_ic.csv, comparaisons_appariees.csv,
          ic_dice.png et ecarts_apparies.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SORTIE = Path("results/incertitude")
UNET = Path("unet/bilan")
BILAN = Path("results/evaluation_28/bilan_v2.csv")
TIRAGES = 10_000
GRAINE = 42
COULEURS = {"U-Net V2": "#4aa3e0", "U-Net V1": "#9bb8cf", "Classique A": "#2edacb", "Classique B": "#ffad42"}
NAVY = "#183965"


def bootstrap_ic(valeurs, tirages=TIRAGES, graine=GRAINE):
    """Moyenne et intervalle percentile à 95 %. Les valeurs manquantes sont ignorées."""
    valeurs = np.asarray(valeurs, dtype=float)
    valeurs = valeurs[np.isfinite(valeurs)]
    n = len(valeurs)
    if n < 2:
        raise ValueError("Il faut au moins deux patients pour un intervalle")
    generateur = np.random.default_rng(graine)
    indices = generateur.integers(0, n, size=(tirages, n))
    moyennes = valeurs[indices].mean(axis=1)
    bas, haut = np.percentile(moyennes, [2.5, 97.5])
    return dict(n=n, moyenne=float(valeurs.mean()), ic_bas=float(bas),
                ic_haut=float(haut), ecart_type=float(valeurs.std(ddof=1)))


def holm(p):
    """Correction des comparaisons multiples par la méthode de Holm."""
    p = np.asarray(p, dtype=float)
    ordre = np.argsort(p)
    corriges = np.empty(len(p))
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, p[i] * (len(p) - rang))
        corriges[i] = min(1.0, courant)
    return corriges


def charger():
    """Vérifier les sources et retourner les tableaux utiles."""
    v2 = pd.read_csv(UNET / "sources/patients.csv")
    v1 = pd.read_csv(UNET / "sources/v1.csv")
    communs = pd.read_csv(UNET / "comparaison_patients.csv")
    bilan = pd.read_csv(BILAN, sep=";", decimal=",", na_values="ND")
    resume = pd.read_csv(UNET / "sources/summary.csv").set_index("region")
    # Contrôle : les moyennes publiées doivent être retrouvées avant le bootstrap.
    for region in ("whole", "PZ", "TZ"):
        valeur = v2[region].mean()
        if abs(valeur - resume.loc[region, "mean"]) > 1e-4:
            raise ValueError(f"Moyenne incohérente pour {region}")
    if len(v2) != 32 or len(v1) != 32 or len(communs) != 32:
        raise ValueError("Effectif U-Net inattendu")
    automatique = bilan[(bilan.initialisation == "automatique") & (bilan.groupe != "Développement (4)")]
    if len(automatique) != 56 or automatique.cas.nunique() != 28:
        raise ValueError("Sélection automatique inattendue")
    return v2, v1, communs, automatique


def lignes(v2, v1, communs, automatique):
    """Moyennes avec intervalle pour chaque métrique principale."""
    detail = []
    series = [
        ("U-Net V2", "Dice glande entière", v2["whole"] * 100),
        ("U-Net V2", "Dice zone périphérique (PZ)", v2["PZ"] * 100),
        ("U-Net V2", "Dice zone transitionnelle (TZ)", v2["TZ"] * 100),
        ("U-Net V1", "Dice glande entière", v1["whole"] * 100),
        ("Classique A", "Dice glande entière (28 patients communs)", communs["A"] * 100),
        ("Classique B", "Dice glande entière (28 patients communs)", communs["B"] * 100),
    ]
    for modele, metrique, valeurs in series:
        detail.append(dict(famille="Dice (%)", modele=modele, metrique=metrique,
                           **bootstrap_ic(valeurs)))
    for methode, nom in [("A", "Classique A"), ("B", "Classique B")]:
        sous = automatique[automatique.methode == methode]
        for colonne, libelle, unite in [
            ("erreur_absolue_pct", "Erreur absolue de volume (28 cas)", "Volume (%)"),
            ("erreur_pct", "Erreur signée de volume (28 cas)", "Volume (%)"),
            ("HD_mm", "Distance de Hausdorff", "Distance (mm)"),
            ("HD95_mm", "Distance HD95", "Distance (mm)"),
        ]:
            detail.append(dict(famille=unite, modele=nom, metrique=libelle,
                               **bootstrap_ic(sous[colonne])))
    return pd.DataFrame(detail)


def comparaison(nom, x, y):
    """Gain apparié y − x en points de Dice, IC bootstrap et Wilcoxon exact."""
    valeurs = pd.concat([x.rename("base"), y.rename("compare")], axis=1).dropna()
    difference = (valeurs["compare"] - valeurs["base"]) * 100
    ic = bootstrap_ic(difference)
    if (difference == 0).any():
        raise ValueError(f"Différence nulle dans {nom}")
    w = stats.wilcoxon(difference, alternative="two-sided", method="exact")
    return dict(comparaison=nom, n=len(difference),
                moyenne_base_pct=float(valeurs["base"].mean() * 100),
                moyenne_comparee_pct=float(valeurs["compare"].mean() * 100),
                gain_points=ic["moyenne"], ic_bas=ic["ic_bas"], ic_haut=ic["ic_haut"],
                hausses=int((difference > 0).sum()), baisses=int((difference < 0).sum()),
                W=float(w.statistic), p_wilcoxon=float(w.pvalue))


def comparaisons(v2, v1, communs):
    """Les cinq comparaisons appariées, contrôlées contre le bilan publié."""
    v2, v1, communs = (t.set_index("patient").sort_index() for t in (v2, v1, communs))
    if not set(v2.index) == set(v1.index) == set(communs.index) or not v2.index.equals(v1.index) or not v2.index.equals(communs.index):
        raise ValueError("Patients désalignés")
    detail = pd.DataFrame([
        comparaison("V2 − V1 · glande entière", v1["whole"], v2["whole"]),
        comparaison("V2 − V1 · PZ", v1["PZ"], v2["PZ"]),
        comparaison("V2 − V1 · TZ", v1["TZ"], v2["TZ"]),
        comparaison("V2 − A · glande entière (28 cas)", communs["A"], communs["V2_whole"]),
        comparaison("V2 − B · glande entière (28 cas)", communs["B"], communs["V2_whole"]),
    ])
    detail["p_holm"] = holm(detail["p_wilcoxon"])
    # Contrôle : les gains bruts doivent égaler ceux du bilan U-Net.
    publie = pd.read_csv(UNET / "comparaisons_points.csv")
    if len(publie) != len(detail) or not np.allclose(publie["gain"].values, detail["gain_points"].values, atol=1e-6):
        raise ValueError("Gain incohérent avec le bilan U-Net publié")
    return detail


def figure(detail, chemin):
    """Barres horizontales : moyenne et intervalle à 95 %."""
    gauche = detail[detail.famille == "Dice (%)"].iloc[:6]
    droite = detail[(detail.famille == "Volume (%)") & detail.metrique.str.startswith("Erreur absolue")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    for ax, table, titre, xlim in [
        (axes[0], gauche, "Dice (%) : moyenne et IC 95 %", (0, 100)),
        (axes[1], droite, "Erreur absolue de volume (%) : IC 95 %", (0, 150)),
    ]:
        table = table.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(table))
        couleurs = [COULEURS[m] for m in table.modele]
        ax.barh(y, table.moyenne, color=couleurs, height=0.6, alpha=0.9)
        ax.errorbar(table.moyenne, y, xerr=[table.moyenne - table.ic_bas, table.ic_haut - table.moyenne],
                    fmt="none", ecolor="#20303f", elinewidth=1.6, capsize=4)
        etiquettes = [f"{m}\n{n} patients" for m, n in zip(table.metrique, table.n)]
        ax.set_yticks(y, etiquettes, fontsize=9)
        decalage = 1.5 if xlim[1] == 100 else 4
        for i, ligne in table.iterrows():
            ax.text(ligne.ic_haut + decalage, i,
                    f"{ligne.moyenne:.1f} [{ligne.ic_bas:.1f} ; {ligne.ic_haut:.1f}]",
                    va="center", fontsize=8.5)
        ax.set_xlim(*xlim)
        if xlim[1] > 100:
            ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_title(titre, fontsize=11)
        ax.grid(axis="x", alpha=0.3)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
    fig.suptitle("Incertitude des résultats : bootstrap sur les patients (10 000 tirages)", fontsize=13)
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def figure_gains(apparies, chemin):
    """Graphe en forêt : gain moyen et intervalle à 95 % pour chaque comparaison."""
    table = apparies.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.2), layout="constrained")
    y = np.arange(len(table))
    couleurs = ["#4aa3e0" if "V1" in c else ("#2edacb" if "− A" in c else "#ffad42")
                for c in table.comparaison]
    ax.axvline(0, color="#99a5b3", lw=1)
    ax.errorbar(table.gain_points, y,
                xerr=[table.gain_points - table.ic_bas, table.ic_haut - table.gain_points],
                fmt="none", ecolor="#20303f", elinewidth=1.6, capsize=4, zorder=1)
    ax.scatter(table.gain_points, y, color=couleurs, s=90, zorder=3, edgecolors=NAVY, linewidths=0.8)
    for i, ligne in table.iterrows():
        p = ligne.p_holm
        texte_p = "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")
        ax.text(ligne.ic_haut + 2.5, i,
                f"+{ligne.gain_points:.1f} [{ligne.ic_bas:.1f} ; {ligne.ic_haut:.1f}] · {texte_p}",
                va="center", fontsize=9)
    ax.set_yticks(y, [f"{c}\nn = {n}" for c, n in zip(table.comparaison, table.n)], fontsize=9)
    ax.set_xlim(-5, 100)
    ax.set_xlabel("Gain de Dice (points de %) avec IC 95 %")
    ax.grid(axis="x", alpha=0.3)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Gains appariés en Dice : V2 face à V1 et aux méthodes classiques\n"
                 "Wilcoxon signé exact, p corrigé par Holm sur 5 tests", fontsize=12)
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def executer(sortie=SORTIE):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    sources = charger()
    detail = lignes(*sources)
    detail.to_csv(sortie / "resume_ic.csv", index=False, sep=";", decimal=",",
                  float_format="%.3f", encoding="utf-8-sig")
    figure(detail, sortie / "ic_dice.png")
    print(detail.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    apparies = comparaisons(*sources[:3])
    apparies.to_csv(sortie / "comparaisons_appariees.csv", index=False, sep=";", decimal=",",
                    float_format="%.4g", encoding="utf-8-sig")
    figure_gains(apparies, sortie / "ecarts_apparies.png")
    print(apparies.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return detail, apparies


if __name__ == "__main__":
    executer()
