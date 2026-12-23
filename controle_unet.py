"""Vérifier les cinq modèles V2 et reproduire les prédictions hors pli sur CPU."""
import json
import os
from pathlib import Path
from time import perf_counter

RACINE = Path(__file__).resolve().parent
DONNEES = Path(os.getenv("TASK05_ROOT", RACINE / "Task05_Prostate"))
POIDS = Path(os.getenv("IRM_POIDS", RACINE / "data/runs_v2"))
SOURCES = RACINE / "unet/bilan/sources"

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from unet.folds import manifest, PARTIAL
from unet.pipeline import network, validate_state, dice

torch.set_num_threads(2)


def lire(fichier):
    return json.loads(fichier.read_text(encoding="utf-8-sig"))


def charger(pli, patients):
    dossier = POIDS / str(pli)
    etat = torch.load(dossier / "best.pt", weights_only=True, map_location="cpu")
    config = etat["config"]
    historique = lire(dossier / "history.json")
    if not (config == lire(dossier / "split.json") == lire(SOURCES / f"split_fold_{pli}.json")
            and config["held"] == patients and config["fold"] == pli
            and config["version"] == 2
            and not set(patients).intersection(config["train"] + config["val"])
            and historique == lire(SOURCES / f"history_fold_{pli}.json")
            and etat["epoch"] == max(historique, key=lambda e: e["score"])["epoch"]):
        raise ValueError(f"Configuration ou historique incohérent pour le pli {pli}")
    validate_state(etat["model"], "poids")
    modele = network()
    modele.load_state_dict(etat["model"], strict=True)
    return modele.eval(), etat["epoch"]


@torch.inference_mode()
def predire(modele, image):
    """Seules les deux séquences IRM entrent dans le réseau."""
    x = torch.from_numpy(image.get_fdata(dtype=np.float32)).permute(2, 3, 0, 1)
    ecart, moyenne = torch.std_mean(x, dim=(0, 2, 3), keepdim=True, correction=0)
    x = F.interpolate((x - moyenne) / ecart.clamp_min(1e-6), (256, 256),
                      mode="bilinear", align_corners=False)
    sorties = torch.cat([modele(lot) for lot in x.split(2)])
    scores = F.interpolate(sorties, image.shape[:2], mode="bilinear", align_corners=False)
    return scores.argmax(1).movedim(0, 2).numpy().astype(np.uint8)


def verifier():
    cas, plis = manifest(DONNEES)
    if plis != lire(POIDS / "folds.json"):
        raise ValueError("Répartition différente des plis figés")
    reference = pd.read_csv(SOURCES / "patients.csv").set_index("patient")
    lignes = []
    for pli, patients in enumerate(plis, 1):
        modele, epoque = charger(pli, patients)
        print("Pli", pli, "époque", epoque, flush=True)
        for nom in patients:
            debut = perf_counter()
            image = nib.load(cas[nom][0])
            pred = predire(modele, image)
            duree = perf_counter() - debut
            expert = nib.load(cas[nom][1])
            if not np.allclose(image.affine, expert.affine) or expert.shape != pred.shape or reference.loc[nom, "fold"] != pli:
                raise ValueError(nom)
            y = np.asarray(expert.dataobj)
            ligne = dict(cas=nom, pli=pli, epoque=epoque, secondes=duree)
            for k, zone in enumerate(["whole", "PZ", "TZ"]):
                if k and nom in PARTIAL:
                    continue
                score = dice(pred == k, y == k) if k else dice(pred > 0, y > 0)
                libelle = "prostate" if not k else zone
                ligne["dice_" + libelle] = score
                ligne["ecart_" + libelle] = score - reference.loc[nom, zone]
            lignes.append(ligne)
    table = pd.DataFrame(lignes)
    dossier = RACINE / "results/controle_unet"
    dossier.mkdir(exist_ok=True, parents=True)
    table.to_csv(dossier / "verification_cpu.csv", sep=";", decimal=",", index=False)
    print(table.describe().T.to_string())
    print(table.loc[table.filter(like="ecart").abs().max(axis=1) > 1e-10].to_string())


if __name__ == "__main__":
    verifier()
