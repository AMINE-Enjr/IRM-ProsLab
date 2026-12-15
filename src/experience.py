"""Exécution de la V2 figée sur les groupes indépendants, sans charger les masques."""
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .comparaison import prevoir, V2
from .cohorte import DEVELOPPEMENT
from .io import liste_cas
from .limites import verifier

R = Path("results/evaluation_28")
MANUEL = R / "manuel_7/annotations"
AUTO = R / "automatique/initialisations"


def lire(fichier):
    return json.loads(fichier.read_text(encoding="utf-8"))


def empreinte(p):
    return sha256(p.read_bytes()).hexdigest()


def groupes():
    rep = lire(R / "repartition_42.json")
    sept = rep["manuel_avec_comparaison_automatique"]
    autres = rep["automatique_seul"]
    if (len(sept) != 7 or len(autres) != 21 or
            set(sept + autres) != set(liste_cas()) - set(DEVELOPPEMENT)):
        raise ValueError("Répartition incohérente")
    return sept, autres


def controle():
    dossier = V2 / "parametres_figes"
    gel = lire(dossier / "reglages.json")
    for nom, valeur in gel["empreintes"].items():
        if empreinte(Path("src") / nom) != valeur or empreinte(dossier / nom) != valeur:
            raise ValueError(f"Source modifiée : {nom}")
    for nom, valeur in gel["versions"].items():
        if version(nom) != valeur:
            raise ValueError(f"Version différente : {nom}")
    fichiers = [MANUEL / f"{n}.json" for n in groupes()[0]] + [R / "repartition_42.json"]
    fichiers += list((V2 / "limites").glob("*.json")) + list(Path("results/germes").glob("*.json"))
    traces = {str(p): empreinte(p) for p in fichiers}
    cible = R / "empreintes_entrees.json"
    if cible.exists():
        if lire(cible) != traces:
            raise ValueError("Les saisies ont changé")
    else:
        cible.write_text(json.dumps(traces, indent=2), encoding="utf-8")


def charger(nom, dossier):
    chemin = liste_cas()[nom][0]
    if chemin.parent.name != "imagesTr":
        raise ValueError(nom)
    irm = nib.load(chemin)
    info = lire(dossier / f"{nom}.json")
    if (info["cas"] != nom or info["dimensions_xyz"] != list(irm.shape[:3])
            or info["origine_indices"] != 0 or info["orientation"] != "".join(nib.aff2axcodes(irm.affine))
            or (dossier == MANUEL and (not info["valide"] or info["coin"] is not None))):
        raise ValueError(nom)
    verifier(info["minimum_xyz"], info["maximum_xyz"], info["voxel_xyz"], irm.shape[:3])
    return irm, info


def calcul(tache):
    nom, dossier = tache
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    np.random.seed(42)
    irm, info = charger(nom, dossier)
    regions = prevoir(irm, np.array(info["voxel_xyz"]), info["minimum_xyz"], info["maximum_xyz"])
    sortie = dossier.parent / "segmentations"
    sortie.mkdir(exist_ok=True)
    for m, region in regions.items():
        image = nib.Nifti1Image(region.astype(np.uint8), irm.affine)
        nib.save(image, sortie / f"{nom}_{m}.nii.gz")
    return nom


def lancer(noms, dossier):
    controle()
    for nom in noms:
        charger(nom, dossier)
    print("Entrées vérifiées", len(noms), flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for nom in pool.map(calcul, [(n, dossier) for n in noms]):
            print(nom, "A et B terminées", flush=True)
    controle()


if __name__ == "__main__":
    lancer(groupes()[0], MANUEL)
