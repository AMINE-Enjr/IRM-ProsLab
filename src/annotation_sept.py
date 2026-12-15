"""Tirage reproductible sans remise et saisie limitée aux sept IRM choisies."""
import json
import matplotlib.pyplot as plt
import numpy as np

from .annotations import Annotation, SORTIE, cohorte
from .cohorte import DEVELOPPEMENT


def selection():
    images = cohorte()
    noms = sorted(images)
    indices = np.random.default_rng(42).choice(len(noms), size=7, replace=False)
    manuels = sorted(noms[i] for i in indices)
    repartition = {
        "graine": 42,
        "tirage": "NumPy default_rng, indices sans remise sur les 28 identifiants triés",
        "développement": list(DEVELOPPEMENT),
        "manuel_avec_comparaison_automatique": manuels,
        "automatique_seul": sorted(set(noms) - set(manuels)),
    }
    SORTIE.mkdir(exist_ok=True, parents=True)
    fichier = SORTIE / "repartition_42.json"
    if fichier.exists():
        if json.loads(fichier.read_text(encoding="utf-8")) != repartition:
            raise ValueError("Le tirage diffère de la répartition sauvegardée.")
    else:
        fichier.write_text(json.dumps(repartition, ensure_ascii=False, indent=2), encoding="utf-8")
    return {nom: images[nom] for nom in manuels}


if __name__ == "__main__":
    outil = Annotation(SORTIE / "manuel_7", images=selection())
    plt.show()
