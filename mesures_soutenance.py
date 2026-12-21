"""Trois mesures de démonstration sans afficher de masque ni de volume expert."""
from pathlib import Path
import random
import argparse
import matplotlib
matplotlib.use("TkAgg")
from src.io import liste_cas
from src.mesure_manuelle import ouvrir

def cas_a_mesurer():
    return random.Random(42).sample(sorted(liste_cas()), 3)

if __name__ == "__main__":
    dossier = Path("results/phase3/manuel")
    options = argparse.ArgumentParser()
    options.add_argument("--reprise", choices=cas_a_mesurer())
    reprise = options.parse_args().reprise
    if reprise:
        dossier = dossier / "reprise"
    for patient in [reprise] if reprise else cas_a_mesurer():
        if not (dossier / f"{patient}.json").exists():
            ouvrir(patient, dossier)

