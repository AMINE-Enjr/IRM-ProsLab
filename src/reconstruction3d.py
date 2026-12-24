"""Reconstruction 3D de la prostate : surface lisse par marching cubes.

Le masque expert (ou toute prédiction sur la même grille) est ramené à une
grille isotrope de 1 mm, lissé légèrement, puis transformé en maillage. Les
vertices sont en millimètres. Aucun fichier source n'est modifié. Pour
plusieurs cas, les patients sont traités en parallèle sur tous les cœurs.

Exécution : python -m src.reconstruction3d [--cas prostate_06] [--sortie DOSSIER]
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure

from .io import liste_cas, lire_paire
from .volumes import volume_ml

SORTIE = Path("results/reconstruction_3d")
COULEURS = {"prostate": "#4aa3e0", "PZ": "#2edacb", "TZ": "#ffad42"}
FOND = "#101b29"
SIGMA_MM = 0.8


def champ_isotrope(masque, pas):
    """Grille de 1 mm par interpolation trilinéaire, centrée sur le même champ."""
    forme = np.array(masque.shape, dtype=float)
    pas = np.array(pas, dtype=float)
    cible = np.ceil(np.round(forme * pas, 3)).astype(int)
    origine = (forme - 1) / 2 - (cible - 1) / (2 * pas)
    return ndi.affine_transform(masque.astype(np.float32), np.diag(1 / pas),
                                offset=origine, output_shape=tuple(cible),
                                order=1, mode="constant", cval=0)


def maillage(masque, pas, sigma=SIGMA_MM):
    """Surface iso 0,5 du masque lissé. Sommets et faces du maillage."""
    volume = champ_isotrope(masque, pas)
    if sigma:
        volume = ndi.gaussian_filter(volume, sigma)
    if not volume.any():
        return None
    verts, faces, _, _ = measure.marching_cubes(volume, level=0.5, spacing=(1., 1., 1.))
    return verts, faces


def volume_maillage(verts, faces):
    """Volume enfermé par le maillage (théorème de la divergence), en mL."""
    v0, v1, v2 = verts[faces].transpose(1, 0, 2)
    return abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6) / 1000


def aire_maillage(verts, faces):
    """Aire de la surface en mm² (grille à 1 mm)."""
    return float(measure.mesh_surface_area(verts, faces))


def _ajouter(ax, verts, faces, couleur, alpha=1.0):
    """Ajouter la surface avec un éclairage simple selon l'orientation des faces."""
    polygones = verts[faces]
    normales = np.cross(polygones[:, 1] - polygones[:, 0], polygones[:, 2] - polygones[:, 0])
    normales /= np.maximum(np.linalg.norm(normales, axis=1, keepdims=True), 1e-12)
    lumiere = np.array([-0.35, -0.5, 0.75])
    lumiere /= np.linalg.norm(lumiere)
    intensite = 0.35 + 0.65 * np.abs(normales @ lumiere)
    base = np.array(to_rgb(couleur))
    couleurs = np.c_[np.clip(base[None, :] * intensite[:, None], 0, 1),
                     np.full(len(faces), alpha)]
    surface = Poly3DCollection(polygones, facecolors=couleurs, edgecolors="none")
    ax.add_collection3d(surface)


def maillages(zones, pas):
    """Maillages des zones présentes : PZ et TZ, ou prostate seule."""
    regions = {}
    for nom, valeur in [("PZ", 1), ("TZ", 2)]:
        m = maillage(zones == valeur, pas)
        if m is not None and np.count_nonzero(zones == valeur):
            regions[nom] = m
    if len(regions) != 2:
        m = maillage(zones > 0, pas)
        if m is None:
            raise ValueError("Masque vide")
        regions = {"prostate": m}
    return regions


def figure(zones, pas, titre, regions=None):
    """Rendu 3D : PZ en turquoise, TZ en orange, ou prostate seule."""
    if regions is None:
        regions = maillages(zones, pas)
    deux_zones = len(regions) == 2

    fig = plt.figure(figsize=(7.2, 6.2), facecolor=FOND, layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.set_facecolor(FOND)
    tous = []
    for nom in ("prostate", "TZ", "PZ"):
        if nom not in regions:
            continue
        verts, faces = regions[nom]
        _ajouter(ax, verts, faces, COULEURS[nom], alpha=0.95 if nom != "TZ" else 1.0)
        tous.append(verts)
    tous = np.vstack(tous)
    bas, haut = tous.min(0), tous.max(0)
    centre = (bas + haut) / 2
    rayon = (haut - bas).max() / 2 * 1.08
    ax.set_xlim(centre[0] - rayon, centre[0] + rayon)
    ax.set_ylim(centre[1] - rayon, centre[1] + rayon)
    ax.set_zlim(centre[2] - rayon, centre[2] + rayon)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-72)
    ax.set_axis_off()
    fig.suptitle(titre, color="white", fontsize=15, y=0.98)
    if deux_zones:
        legende = [Patch(color=COULEURS["PZ"], label="Zone périphérique (PZ)"),
                   Patch(color=COULEURS["TZ"], label="Zone transitionnelle (TZ)")]
    else:
        legende = [Patch(color=COULEURS["prostate"], label="Prostate (annotation globale)")]
    fig.legend(handles=legende, loc="lower center", ncol=len(legende), frameon=False,
               labelcolor="white", fontsize=11)
    return fig, regions


def mesurer(zones, pas, regions=None):
    """Volumes (voxels et maillage) et aires de surface."""
    deux_zones = np.isin([1, 2], np.unique(zones)).all()
    mesures = dict(volume_voxels_ml=volume_ml(zones > 0, pas),
                   annotation="deux zones" if deux_zones else "globale")
    if regions is None:
        regions = maillages(zones, pas)
    glande = regions.get("prostate")
    if glande is None:
        glande = maillage(zones > 0, pas)
    if glande is None:
        raise ValueError("Masque vide")
    mesures["volume_maillage_ml"] = volume_maillage(*glande)
    mesures["aire_prostate_mm2"] = aire_maillage(*glande)
    mesures["ecart_maillage_pct"] = 100 * (mesures["volume_maillage_ml"] / mesures["volume_voxels_ml"] - 1)
    for nom, valeur in [("PZ", 1), ("TZ", 2)]:
        m = regions.get(nom) if deux_zones else None
        mesures[f"aire_{nom}_mm2"] = aire_maillage(*m) if m is not None else np.nan
    return mesures


def _traiter(tache):
    """Un patient : lire, mesurer, enregistrer la figure, retourner la ligne."""
    nom, image, masque, sortie, faire_png = tache
    irm, zones, pas = lire_paire(image, masque)
    if nib.aff2axcodes(irm.affine) != ("R", "A", "S"):
        raise ValueError(f"Orientation non RAS pour {nom}")
    regions = maillages(zones, pas)
    mesures = dict(cas=nom, pas_x_mm=pas[0], pas_y_mm=pas[1], pas_z_mm=pas[2],
                   **mesurer(zones, pas, regions))
    if faire_png:
        fig, _ = figure(zones, pas, f"{nom} · Reconstruction 3D", regions)
        fig.savefig(Path(sortie) / f"{nom}.png", dpi=150, facecolor=FOND)
        plt.close(fig)
    print(f"{nom}  {mesures['volume_voxels_ml']:.2f} mL  "
          f"maillage {mesures['volume_maillage_ml']:.2f} mL  "
          f"écart {mesures['ecart_maillage_pct']:+.2f} %  "
          f"aire {mesures['aire_prostate_mm2']:.0f} mm²", flush=True)
    return mesures


def executer(noms=None, sortie=SORTIE, aucun_png=False, travailleurs=None):
    """Reconstruire les cas demandés et écrire figures et tableau.

    travailleurs=None utilise tous les cœurs disponibles, plafonné par le
    nombre de cas. Les résultats gardent l'ordre alphabétique des patients.
    """
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    cas = liste_cas()
    if noms:
        inconnus = sorted(set(noms) - set(cas))
        if inconnus:
            raise SystemExit(f"Cas inconnus : {', '.join(inconnus)}")
        cas = {n: cas[n] for n in noms}
    taches = [(nom, paire[0], paire[1], str(sortie), not aucun_png)
              for nom, paire in cas.items()]
    nombre = min(len(taches), travailleurs or (os.cpu_count() or 1))
    if nombre > 1:
        with ProcessPoolExecutor(max_workers=nombre) as pool:
            lignes = list(pool.map(_traiter, taches))
    else:
        lignes = [_traiter(tache) for tache in taches]
    table = pd.DataFrame(lignes)
    table.to_csv(sortie / "mesures_3d.csv", index=False, sep=";", decimal=",",
                 float_format="%.6g", encoding="utf-8-sig")
    return table


def main():
    parseur = argparse.ArgumentParser(description="Reconstruction 3D des prostates annotées")
    parseur.add_argument("--cas", nargs="+", default=None, help="Identifiants, par exemple prostate_06")
    parseur.add_argument("--sortie", default=str(SORTIE), help="Dossier des figures et du CSV")
    parseur.add_argument("--travailleurs", type=int, default=None,
                         help="Nombre de processus (par défaut : tous les cœurs)")
    args = parseur.parse_args()
    table = executer(args.cas, args.sortie, travailleurs=args.travailleurs)
    print(f"{len(table)} cas écrits dans {args.sortie}")


if __name__ == "__main__":
    main()
