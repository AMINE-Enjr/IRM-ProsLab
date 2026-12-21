"""Recalculer les ellipsoïdes manuels à partir des clics et des pas de la phase 3."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mesure_manuelle import calcul


def comparer():
    dossier = Path("results/phase3")
    mesures = pd.read_csv(dossier / "volumes.csv", sep=";", decimal=",", na_values="ND")
    refs = mesures[mesures.methode == "expert"].set_index("cas", verify_integrity=True)
    lignes = []
    for cas in ("prostate_01", "prostate_13", "prostate_29"):
        # La première saisie du cas 13 avait deux bornes identiques.
        sous_dossier = "reprise" if cas == "prostate_13" else ""
        source = dossier / "manuel" / sous_dossier / (cas + ".json")
        saisie = json.loads(source.read_text(encoding="utf-8-sig"))
        ref = refs.loc[cas]
        points = saisie["clics_xy_coupe"]
        debut, fin = saisie["coupes_incluses"]
        if (saisie["cas"] != cas or len(points) != 4 or
                not 1 <= debut <= points[0][2] <= fin or
                any(p[2] != points[0][2] for p in points)):
            raise ValueError(f"Saisie incohérente pour {cas}")
        pas = (ref.pas_x_mm, ref.pas_y_mm, ref.pas_z_mm)
        valeurs = calcul(points, [debut, fin], pas)
        for cle, valeur in valeurs.items():
            np.testing.assert_allclose(valeur, saisie[cle], rtol=1e-6)
        manuel = valeurs["ellipsoide_ml"]
        lignes.append(dict(cas=cas, source=source.as_posix(), coupe=points[0][2],
                           debut=debut, fin=fin, **valeurs, reference_ml=ref.voxels_ml,
                           ellipsoide_expert_ml=ref.ellipsoide_ml,
                           ecart_ml=manuel-ref.voxels_ml,
                           erreur_pct=100*(manuel/ref.voxels_ml-1),
                           ecart_ellipsoides_ml=manuel-ref.ellipsoide_ml))
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    tableau = comparer()
    tableau.to_csv("rapport/remise/mesures_manuelles.csv", sep=";", decimal=",",
                   index=False, float_format="%.6f")
    print(tableau.round(3).to_string(index=False))
    print("Erreur absolue moyenne (mL)", tableau.ecart_ml.abs().mean())
