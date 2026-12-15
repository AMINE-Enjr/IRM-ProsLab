"""Produire le tableau complet et les planches de démonstration."""
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import pandas as pd

from .io import lire_paire, liste_cas
from .visualisation import vues
from .volumes import volume_ml


def inventaire(cas):
    lignes = []
    for nom, chemins in cas.items():
        irm, zones, pas = lire_paire(*chemins)
        lignes.append({
            "cas": nom, "dimensions": "×".join(map(str, irm.shape)),
            "orientation": "".join(nib.aff2axcodes(irm.affine)),
            "pas_x_mm": pas[0], "pas_y_mm": pas[1], "pas_z_mm": pas[2],
            "anisotropie": max(pas) / min(pas),
            "annotation": "deux zones" if (zones == 2).any() else "TZ absente",
            "PZ_ml": volume_ml(zones == 1, pas),
            "TZ_ml": volume_ml(zones == 2, pas),
            "prostate_ml": volume_ml(zones > 0, pas),
        })
    return pd.DataFrame(lignes)


def produire():
    cas = liste_cas()
    sortie = Path("results")
    figures = sortie / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    tableau = inventaire(cas)
    tableau.to_csv(sortie / "references.csv", index=False, encoding="utf-8-sig",
                   float_format="%.6f", sep=";", decimal=",")
    for nom in ["prostate_42", "prostate_28"]:
        fig = vues(nom, cas[nom])
        fig.savefig(figures / f"{nom}.png", dpi=120)
        plt.close(fig)
    return tableau


if __name__ == "__main__":
    print(produire().round(3).to_string(index=False))

