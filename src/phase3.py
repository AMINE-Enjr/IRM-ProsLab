"""Calcul des volumes sans modifier ni relancer la segmentation V2."""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

from .bilan import R, lots
from .cohorte import DEVELOPPEMENT, SANS_TZ
from .experience import controle, empreinte
from .geometrie import mesurer_masque, variantes
from .io import lire_paire, liste_cas
from .metriques import dice
from .volumes import volume_ml

SORTIE = Path("results/phase3")
CLES = ["groupe", "initialisation", "methode"]
EXPERT = "Expert (32)"


def sauvegarder(table, nom):
    table.to_csv(SORTIE / f"{nom}.csv", index=False, sep=";", decimal=",",
                 float_format="%.9g", encoding="utf-8-sig", na_rep="ND")


def sources(cas):
    """Contrôler que les deux CSV et les fichiers de la V2 décrivent les mêmes sujets."""
    controle()
    cohorte = pd.read_csv(R / "cohorte.csv", sep=";")
    bilan = pd.read_csv(R / "bilan_v2.csv", sep=";", decimal=",", na_values="ND")
    assert len(cohorte) == 28 and set(cohorte.cas) == set(cas) - set(DEVELOPPEMENT)
    assert (cohorte["prostate_entière"] == "oui").all()
    assert set(cohorte.loc[cohorte["évaluation_par_zone"] == "non", "cas"]) == SANS_TZ
    chemins = {(n, g, mode, m): d.parent / "segmentations" / f"{n}_{m}.nii.gz"
               for g, mode, noms, d in lots() for n in noms for m in ("A", "B")}
    index = bilan.set_index(["cas"] + CLES, verify_integrity=True)
    assert set(index.index) == set(chemins) and len(chemins) == 78
    return index, chemins


def niveaux(pred, ref, pas, identite):
    """Trois tiers de l'étendue experte. Rattacher les débordements aux tiers extrêmes."""
    z = np.flatnonzero(ref.any(axis=(0, 1)))
    tiers = np.array_split(np.arange(z[0], z[-1]+1), 3)
    limites = [0, tiers[1][0], tiers[2][0], ref.shape[2]]
    for i, nom in enumerate(["Apex", "Milieu", "Base"]):
        s = slice(limites[i], limites[i+1])
        a, b = pred[:, :, s], ref[:, :, s]
        yield dict(**identite, niveau=nom, dice=dice(a, b),
                   faux_positifs_ml=volume_ml(a & ~b, pas), faux_negatifs_ml=volume_ml(b & ~a, pas))


def enregistrer(masque, pas, identite, mesures, simulations):
    native = mesurer_masque(masque, pas)
    mesures.append(dict(**identite, pas_x_mm=pas[0], pas_y_mm=pas[1], pas_z_mm=pas[2],
                        anisotropie=max(pas)/min(pas), **native))
    for condition, depart, image, espacement in variantes(masque, pas):
        nouveau = mesurer_masque(image, espacement)
        ligne = dict(**identite, condition=condition, decalage=depart, pas_z_mm=espacement[2])
        for cle in ["voxels_ml", "ellipsoide_ml"]:
            ligne[cle] = nouveau[cle]
            ligne["variation_" + cle] = nouveau[cle] - native[cle]
            ligne["variation_abs_pct_" + cle[:-3]] = (100 * abs(nouveau[cle] / native[cle]-1)
                                                      if native[cle] > 0 else np.nan)
        simulations.append(ligne)
    return native


def executer():
    SORTIE.mkdir(exist_ok=True)
    cas = liste_cas()
    bilan, chemins = sources(cas)
    mesures, simulations, erreurs = [], [], []
    for nom, paire in cas.items():
        irm, zones, pas = lire_paire(*paire)
        if nib.aff2axcodes(irm.affine) != ("R", "A", "S"):
            raise ValueError(nom)
        ref = zones > 0
        identite = dict(cas=nom, groupe=EXPERT, initialisation="aucune", methode="expert")
        vrai = enregistrer(ref, pas, identite, mesures, simulations)
        for cle, fichier in chemins.items():
            if cle[0] != nom:
                continue
            seg = nib.load(fichier)
            assert seg.shape == ref.shape and np.allclose(seg.affine, irm.affine, atol=.001)
            assert np.allclose(seg.header.get_zooms(), pas)
            pred = np.asarray(seg.dataobj) > 0
            identite = dict(zip(["cas"] + CLES, cle))
            resultat = enregistrer(pred, pas, identite, mesures, simulations)
            ancien = bilan.loc[cle]
            for valeur, cible in [(vrai["voxels_ml"], ancien.reference_ml),
                                  (resultat["voxels_ml"], ancien.volume_ml), (dice(pred, ref), ancien.dice)]:
                if abs(valeur - cible) > 1e-5:
                    raise ValueError(f"Écart avec la V2 pour {cle}")
            erreurs.extend(niveaux(pred, ref, pas, identite))
        print(nom, "vérifié", flush=True)

    t = pd.DataFrame(mesures)
    s = pd.DataFrame(simulations)
    e = pd.DataFrame(erreurs)
    sauvegarder(t, "volumes")
    sauvegarder(s, "anisotropie")
    sauvegarder(e, "niveaux")
    sauvegarder(e.groupby(CLES+["niveau"], sort=False, as_index=False).mean(numeric_only=True),
                "niveaux_moyens")
    # Les décalages ne sont pas des patients supplémentaires.
    variations = ["variation_abs_pct_voxels", "variation_abs_pct_ellipsoide"]
    patients = s.groupby(CLES+["condition", "cas"], sort=False)[variations].mean()
    resume = patients.groupby(CLES+["condition"], sort=False).mean()
    resume["n_voxels"], resume["n_ellipsoide"] = patients.groupby(
        CLES+["condition"], sort=False).count().values.T
    sauvegarder(resume.reset_index(), "anisotropie_moyenne")

    # Exemple pédagogique, sans mesure biologique ni interprétation clinique.
    bonus = t[t.groupe == EXPERT][["cas", "voxels_ml", "ellipsoide_ml"]].copy()
    bonus["PSA_FICTIF_ng_ml"] = 5.0
    for m in ["voxels", "ellipsoide"]:
        bonus[f"densite_FICTIVE_{m}_ng_ml_cm3"] = bonus.PSA_FICTIF_ng_ml / bonus[m+"_ml"]
    sauvegarder(bonus, "BONUS_PSA_FICTIF")
    print(resume.loc[EXPERT].to_string())
    print("Lignes", len(t), len(s), len(e))
    print("Sources V2", [empreinte(R / p) for p in ("cohorte.csv", "bilan_v2.csv")])


if __name__ == "__main__":
    executer()
