"""Mesure optionnelle sur la T2 seule. Aucune annotation de la V2 n'est modifiée."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import nibabel as nib
import numpy as np

from .geometrie import ellipsoide_ml
from .io import liste_cas


def calcul(points, bornes, pas):
    """Projeter la première paire de clics sur X et la seconde sur Y."""
    largeur = abs(points[1][0] - points[0][0])*pas[0]
    profondeur = abs(points[3][1] - points[2][1])*pas[1]
    hauteur = (bornes[1]-bornes[0]+1)*pas[2]
    if min(largeur, profondeur, hauteur) <= 0:
        raise ValueError("Vérifiez les quatre points et les deux coupes.")
    return dict(droite_gauche_mm=largeur, antero_posterieur_mm=profondeur,
                hauteur_mm=hauteur, ellipsoide_ml=ellipsoide_ml(largeur, profondeur, hauteur))


def ouvrir(nom, sortie=Path("results/phase3/manuel")):
    irm = nib.load(liste_cas()[nom][0])
    if nib.aff2axcodes(irm.affine) != ("R", "A", "S"):
        raise ValueError("Orientation RAS requise")
    pas = tuple(map(float, irm.header.get_zooms()[:3]))
    t2 = np.asarray(irm.dataobj)[..., 0]
    points, bornes = [], [None, None]
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_axes([.1, .26, .8, .63])
    curseur = Slider(fig.add_axes([.16,.2,.68,.03]), "Coupe", 1, t2.shape[2],
                     valinit=t2.shape[2]//2+1, valstep=1, valfmt="%d")
    note = fig.text(.5,.135,"",ha="center")
    boutons = []

    def afficher(_=None):
        k = int(curseur.val)
        ax.clear()
        ax.set_axis_off()
        ax.imshow(t2[:, :, k-1].T, origin="lower", aspect=pas[1]/pas[0], cmap="gray")
        for i, couleur in [(0, "#28e0c4"), (2, "#ffb239")]:
            paire = points[i:i+2]
            if paire and paire[0][2] == k:
                ax.plot([p[0] for p in paire], [p[1] for p in paire], "o--", color=couleur)
        limites = " à ".join(str(v or "?") for v in bornes)
        fig.suptitle(f"{nom}   ·   Coupe {k}   ·   Étendue {limites}")
        instructions = ["Sur la plus grande coupe, cliquez sur le bord gauche.",
                        "Cliquez sur le bord droit.", "Cliquez sur le bord antérieur.",
                        "Cliquez sur le bord postérieur.", "Sélectionnez les deux coupes limites puis enregistrez."]
        note.set_text(instructions[len(points)])
        fig.canvas.draw_idle()

    def clic(e):
        if e.inaxes != ax or e.button != 1 or len(points) == 4 or fig.canvas.widgetlock.locked():
            return
        k = int(curseur.val)
        if points and points[0][2] != k:
            note.set_text(f"Revenez à la coupe {points[0][2]} pour les diamètres.")
        else:
            points.append([float(e.xdata), float(e.ydata), k])
            afficher()
        fig.canvas.draw_idle()

    def borner(i):
        bornes[i] = int(curseur.val)
        afficher()

    def sauver(e):
        try:
            if len(points)!=4 or None in bornes or not bornes[0] <= points[0][2] <= bornes[1]:
                raise ValueError("Les deux coupes limites doivent encadrer la coupe mesurée.")
            valeurs = calcul(points, bornes, pas)
            sortie.mkdir(parents=True, exist_ok=True)
            fichier = sortie / f"{nom}.json"
            with fichier.open("x", encoding="utf-8") as f:
                json.dump(dict(cas=nom, clics_xy_coupe=points, coupes_incluses=bornes,
                               **valeurs), f, indent=2)
            note.set_text(f"Mesure enregistrée pour {nom}   ·   {valeurs['ellipsoide_ml']:.2f} mL")
        except FileExistsError:
            note.set_text("Mesure déjà enregistrée. Le fichier existant est conservé.")
        except ValueError as erreur:
            note.set_text(str(erreur))
        fig.canvas.draw_idle()

    def effacer(e):
        points.clear()
        afficher()

    for i, (nom_bouton, action) in enumerate([("Première coupe", lambda e: borner(0)),
            ("Dernière coupe", lambda e: borner(1)), ("Refaire les points", effacer), ("Enregistrer", sauver)]):
        bouton = Button(fig.add_axes([.025+.24*i,.035,.225,.06]), nom_bouton)
        bouton.on_clicked(action)
        boutons.append(bouton)
    curseur.on_changed(afficher)
    fig.canvas.mpl_connect("button_press_event", clic)
    afficher()
    plt.show()


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("cas", choices=liste_cas())
    ouvrir(options.parse_args().cas)
