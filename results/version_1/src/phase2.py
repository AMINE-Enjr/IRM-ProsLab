"""Expérience limitée aux quatre cas de développement."""
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from .cohorte import DEVELOPPEMENT
from .io import liste_cas, lire_paire
from .metriques import dice, pire_coupe
from .pretraitement import corriger_biais, filtrer, grille_locale, grille_initiale, normaliser
from .segmentation import segmenter
from .volumes import volume_ml

SORTIE = Path("results")
FILTRES = ("médian", "diffusion")


def lire_germe(nom, irm):
    """Vérifier le repère du clic et conserver l'empreinte du fichier d'origine."""
    fichier = SORTIE / "germes" / f"{nom}.json"
    contenu = fichier.read_bytes()
    info = json.loads(contenu)
    xyz = info["voxel_xyz"]
    if (info["cas"] != nom or info["origine_indices"] != 0 or len(xyz) != 3
            or info["dimensions_xyz"] != list(irm.shape[:3])
            or info["orientation"] != "".join(nib.aff2axcodes(irm.affine))
            or any(type(v) is not int or not 0 <= v < n for v, n in zip(xyz, irm.shape))):
        raise ValueError(f"Germe incompatible pour {nom}")
    return np.array(xyz), sha256(contenu).hexdigest()


def predire(irm, germe):
    """Les prédictions sont calculées avant de charger la référence."""
    donnees = irm.get_fdata(dtype=np.float32)
    pas = np.array(irm.header.get_zooms()[:3], dtype=float)
    t2 = donnees[..., 0]
    adc = grille_locale(normaliser(donnees[..., 1]), pas, germe)
    resultats = {}
    for n4 in (False, True):
        signal = corriger_biais(t2, pas) if n4 else t2
        locale = grille_locale(normaliser(signal), pas, germe)
        for filtre in FILTRES:
            regions = segmenter(filtrer(locale, filtre), filtrer(adc, filtre))
            nom_filtre = filtre + (" + N4" if n4 else "")
            for methode, region in regions.items():
                resultats[nom_filtre, methode] = grille_initiale(region, t2.shape, pas, germe)
    return resultats


def mesurer(prediction, reference, pas):
    vrai = volume_ml(reference, pas)
    estime = volume_ml(prediction, pas)
    z = pire_coupe(prediction, reference)
    return dict(dice=dice(prediction, reference), reference_ml=vrai, volume_ml=estime,
                erreur_pct=100 * (estime - vrai) / vrai, pire_coupe=z + 1,
                dice_coupe=dice(prediction[:, :, z], reference[:, :, z]))


def exporter(tableau, nom):
    tableau.to_csv(SORTIE / nom, index=False, encoding="utf-8-sig", sep=";",
                   decimal=",", float_format="%.6f")


def executer():
    np.random.seed(42)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cas = liste_cas()
    lignes, masques = [], {}
    for nom in DEVELOPPEMENT:
        irm = nib.load(cas[nom][0])
        germe, empreinte = lire_germe(nom, irm)
        print(nom, germe, flush=True)
        masques[nom] = predire(irm, germe)
        _, zones, pas = lire_paire(*cas[nom])
        for (filtre, methode), region in masques[nom].items():
            scores = mesurer(region, zones > 0, pas)
            lignes.append(dict(cas=nom, filtre=filtre, methode=methode,
                               **scores, sha256_germe=empreinte))
            print(filtre, methode, round(scores["dice"], 3), flush=True)
    tableau = pd.DataFrame(lignes)
    exporter(tableau, "comparaison_filtres.csv")
    # Le meilleur Dice moyen sur les huit couples patient-méthode fixe le filtre commun.
    moyennes = tableau.groupby("filtre", sort=False).dice.mean()
    choix = moyennes.idxmax()
    print(moyennes)
    retenus = tableau[tableau.filtre == choix]
    exporter(retenus, "phase2_developpement.csv")
    dossier = SORTIE / "segmentations"
    dossier.mkdir(exist_ok=True)
    for nom in DEVELOPPEMENT:
        irm = nib.load(cas[nom][0])
        for methode in ("A", "B"):
            region = masques[nom][choix, methode]
            nib.save(nib.Nifti1Image(region.astype(np.uint8), irm.affine),
                     dossier / f"{nom}_{methode}.nii.gz")
    from .figures_phase2 import illustrer
    illustrer()


if __name__ == "__main__":
    executer()
