"""Contrôle unique de cohérence des résultats publiés, sans ouvrir les IRM.

Vérifie les effectifs, les colonnes, les valeurs clés et les liens du README.
Le recalcul des intervalles se fait dans un dossier temporaire pour comparer
les sorties commitées au code actuel.

Exécution : python -m src.verifier
Code de sortie : 0 si tous les contrôles passent, 1 sinon.
"""
import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import intervalles

RACINE = Path(".")


def controle(fichier, attendus):
    if not fichier.is_file():
        raise AssertionError(f"fichier absent : {fichier}")


def verifier():
    echecs = []
    reussis = 0

    def essayer(libelle, fonction):
        nonlocal reussis
        try:
            fonction()
            reussis += 1
            print(f"OK   {libelle}")
        except AssertionError as erreur:
            echecs.append(f"{libelle} : {erreur}")
            print(f"ÉCHEC {libelle} : {erreur}")

    # 1. Fichiers principaux présents.
    for chemin in [
        "results/evaluation_28/bilan_v2.csv",
        "results/reconstruction_3d/mesures_3d.csv",
        "results/incertitude/resume_ic.csv",
        "results/incertitude/comparaisons_appariees.csv",
        "results/incertitude/ic_dice.png",
        "results/incertitude/ecarts_apparies.png",
        "unet/bilan/sources/patients.csv",
        "unet/bilan/sources/summary.csv",
        "unet/bilan/comparaisons_points.csv",
    ]:
        essayer(f"présence de {chemin}", lambda chemin=chemin: controle(Path(chemin), "fichier lu"))

    # 2. Bilan classique des 28 patients.
    def bilan():
        b = pd.read_csv("results/evaluation_28/bilan_v2.csv", sep=";", decimal=",", na_values="ND")
        attendus = {"groupe", "initialisation", "cas", "methode", "dice", "HD_mm", "HD95_mm", "prediction_vide"}
        if not attendus <= set(b.columns):
            raise AssertionError(f"colonnes manquantes : {sorted(attendus - set(b.columns))}")
        if len(b) != 78 or b.cas.nunique() != 32:
            raise AssertionError(f"78 lignes et 32 cas attendus, vu {len(b)} et {b.cas.nunique()}")
        vides = b[b.prediction_vide == "oui"]
        if vides[["cas", "methode"]].values.tolist() != [["prostate_42", "A"]]:
            raise AssertionError("seule la méthode A automatique de prostate_42 doit être vide")
        if b.HD_mm.isna().sum() != 1 or b.HD95_mm.isna().sum() != 1:
            raise AssertionError("une seule distance indéfinie attendue")
        if not b.dice.dropna().between(0, 1).all():
            raise AssertionError("Dice hors de [0, 1]")
    essayer("bilan_v2.csv : 78 évaluations et 32 patients cohérents", bilan)

    # 3. Reconstruction 3D : 32 cas, 30 à deux zones, 2 globaux, 32 figures.
    def trois_d():
        m = pd.read_csv("results/reconstruction_3d/mesures_3d.csv", sep=";", decimal=",")
        if len(m) != 32 or m.cas.nunique() != 32:
            raise AssertionError("32 cas attendus")
        if m.annotation.value_counts().to_dict() != {"deux zones": 30, "globale": 2}:
            raise AssertionError("30 annotations à deux zones et 2 globales attendues")
        if sorted(m.cas[m.annotation == "globale"]) != ["prostate_18", "prostate_32"]:
            raise AssertionError("cas globaux attendus : prostate_18 et prostate_32")
        if not m.ecart_maillage_pct.between(-5, 0).all():
            raise AssertionError("écart de maillage hors de [-5 %, 0]")
        if not m.aire_PZ_mm2.isna().equals(m.aire_PZ_mm2.isna()) or m.aire_PZ_mm2.isna().sum() != 2:
            raise AssertionError("deux aires PZ vides attendues")
        manquantes = [n for n in m.cas if not (Path("results/reconstruction_3d") / f"{n}.png").is_file()]
        if manquantes:
            raise AssertionError(f"figures absentes : {manquantes}")
    essayer("reconstruction_3d : 32 cas, 32 figures et écarts de maillage valides", trois_d)

    # 4. Intervalles et tests appariés : les sorties commitées égalent le recalcul.
    def recalcul():
        with tempfile.TemporaryDirectory() as dossier:
            with contextlib.redirect_stdout(io.StringIO()):
                detail, apparies = intervalles.executer(dossier)
            for nom, table in [("resume_ic.csv", detail), ("comparaisons_appariees.csv", apparies)]:
                publié = pd.read_csv(Path("results/incertitude") / nom, sep=";", decimal=",")
                if list(publié.columns) != list(table.columns) or len(publié) != len(table):
                    raise AssertionError(f"structure différente pour {nom}")
                for colonne in table.select_dtypes("number").columns:
                    if not np.allclose(publié[colonne], table[colonne], rtol=1e-3, atol=1e-3):
                        raise AssertionError(f"valeur différente dans {nom} : {colonne}")
    essayer("incertitude : sorties identiques au recalcul (bootstrap et Wilcoxon)", recalcul)

    # 5. Liens Markdown locaux du README.
    def liens():
        texte = Path("README.md").read_text(encoding="utf-8")
        cibles = re.findall(r"\]\(([^)]+)\)", texte)
        locaux = [c for c in cibles if not c.startswith(("http://", "https://", "#", "mailto:"))]
        casses = [c for c in locaux if not (Path(c.split("#")[0])).exists()]
        if casses:
            raise AssertionError(f"liens cassés : {casses}")
    essayer("README : tous les liens locaux existent", liens)

    print()
    if echecs:
        print(f"{len(echecs)} échec(s) sur {len(echecs) + reussis} contrôles.")
        return 1
    print(f"{reussis} contrôles réussis.")
    return 0


if __name__ == "__main__":
    sys.exit(verifier())
