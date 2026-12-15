"""Évaluer les prédictions déjà enregistrées, sans ajuster les méthodes."""
import nibabel as nib
import numpy as np
import pandas as pd

from .experience import R, MANUEL, AUTO, V2, lire, groupes, controle, charger
from .cohorte import DEVELOPPEMENT
from .io import liste_cas, lire_paire
from .metriques import hausdorff
from .phase2 import mesurer

DEV = "Développement (4)"
PAIRE = "Comparaison (7)"
RESTE = "Automatique (21)"
FIG = R / "figures"


def lots():
    sept, autres = groupes()
    return [(DEV, "manuelle", DEVELOPPEMENT, V2 / "limites"),
            (PAIRE, "manuelle", sept, MANUEL),
            (PAIRE, "automatique", sept, AUTO),
            (RESTE, "automatique", autres, AUTO)]


def entrees(nom, dossier):
    if dossier == V2 / "limites":
        info = lire(dossier / f"{nom}.json")
        info["voxel_xyz"] = lire(V2.parent / "version_1/germes" / f"{nom}.json")["voxel_xyz"]
    else:
        _, info = charger(nom, dossier)
    if dossier == AUTO and set(info["exemples"]) != set(groupes()[0]) - {nom}:
        raise ValueError("Exemples incorrects pour " + nom)
    return info


def evaluer():
    controle()
    cas = liste_cas()
    lignes = []
    for groupe, mode, noms, dossier in lots():
        for nom in noms:
            info = entrees(nom, dossier)
            irm, zones, pas = lire_paire(*cas[nom])
            reference = zones > 0
            boite = tuple(slice(a, b+1) for a, b in zip(info["minimum_xyz"], info["maximum_xyz"]))
            germe = tuple(info["voxel_xyz"])
            for m in ["A", "B"]:
                chemin = dossier.parent / "segmentations" / f"{nom}_{m}.nii.gz"
                fichier = nib.load(chemin)
                pred = np.asarray(fichier.dataobj) > 0
                if (pred.shape != reference.shape or not np.allclose(fichier.affine, irm.affine, atol=.001)
                        or pred[boite].sum() != pred.sum()):
                    raise ValueError(f"Grille ou limites incorrectes pour {chemin}")
                scores = mesurer(pred, reference, pas)
                hd, hd95 = hausdorff(pred, reference, pas)
                lignes.append(dict(groupe=groupe, initialisation=mode, cas=nom, methode=m,
                                   **scores, erreur_absolue_pct=abs(scores["erreur_pct"]),
                                   HD_mm=hd, HD95_mm=hd95, germe_dans_reference="oui" if reference[germe] else "non",
                                   prediction_vide="non" if pred.any() else "oui"))
    t = pd.DataFrame(lignes)
    assert len(t) == 78 and t.cas.nunique() == 32
    assert not t.duplicated(["cas", "initialisation", "methode"]).any()
    dev = pd.read_csv(V2 / "mesures.csv", sep=";", decimal=",")
    for k in ["dice", "volume_ml", "erreur_pct", "HD_mm", "HD95_mm"]:
        assert np.allclose(dev[k], t.loc[t.groupe == DEV, k], atol=1e-6)
    t.to_csv(R / "bilan_v2.csv", index=False, sep=";", decimal=",", float_format="%.6f",
             encoding="utf-8-sig", na_rep="ND")
    return t


if __name__ == "__main__":
    t = evaluer()
    print(t.groupby(["groupe", "initialisation", "methode"], sort=False)[
        ["dice", "erreur_pct", "erreur_absolue_pct", "HD_mm", "HD95_mm"]].mean().round(4).to_string())
    print(t[t.prediction_vide == "oui"].cas.tolist())
