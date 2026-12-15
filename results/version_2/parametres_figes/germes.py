"""Placement manuel d'un germe par IRM, sans accès aux annotations."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import nibabel as nib
import numpy as np

from .cohorte import DEVELOPPEMENT
from .io import liste_cas


def lire_image(chemin):
    """Charger seulement les deux canaux de l'IRM d'entraînement."""
    if chemin.parent.name != "imagesTr":
        raise ValueError("Sélectionner une IRM dans imagesTr")
    irm = nib.load(chemin)
    if irm.shape[3:] != (2,) or nib.aff2axcodes(irm.affine) != ("R", "A", "S"):
        raise ValueError("IRM à deux canaux en orientation RAS attendue")
    dx, dy = irm.header.get_zooms()[:2]
    return irm.get_fdata(dtype=np.float32), dy / dx


class Placement:
    """Un point reste provisoire jusqu'au clic sur Enregistrer."""

    def __init__(self, dossier=Path("results/germes"), cas=DEVELOPPEMENT):
        self.dossier = dossier
        self.cas = cas
        self.chemins = liste_cas()
        self.fig = plt.figure(figsize=(10, 6.6), facecolor="#102034")
        self.axes = [self.fig.add_axes([x, .26, .46, .59]) for x in (.03, .51)]
        self.titre = self.fig.text(.5, .94, "", ha="center", color="white", fontsize=15)
        self.message = self.fig.text(.5, .135, "", ha="center", color="#63e6d4")
        self.boutons = []
        for i, (texte, action) in enumerate([
            ("Précédent", lambda e: self.changer(-1)),
            ("Revenir au germe", self.revenir),
            ("Enregistrer", self.enregistrer),
            ("Suivant", lambda e: self.changer(1)),
        ]):
            bouton = Button(self.fig.add_axes([.04 + i * .235, .03, .215, .07]),
                            texte, color="#d4f5f1", hovercolor="#6fd8ce")
            bouton.on_clicked(action)
            self.boutons.append(bouton)
        self.fig.canvas.mpl_connect("button_press_event", self.clic)
        self.fig.canvas.mpl_connect("scroll_event", self.defiler)
        self.curseur = None
        debut = next((i for i, nom in enumerate(cas) if not self.fichier(nom).exists()), 0)
        self.ouvrir(debut)

    def fichier(self, nom):
        return self.dossier / f"{nom}.json"

    def ouvrir(self, i):
        self.i = i
        self.nom = self.cas[i]
        self.image, self.aspect = lire_image(self.chemins[self.nom][0])
        self.forme = self.image.shape[:3]
        self.point = None
        self.modifie = False
        fichier = self.fichier(self.nom)
        if fichier.exists():
            ancien = json.loads(fichier.read_text(encoding="utf-8"))
            self.point = ancien["voxel_xyz"]
            if (ancien["cas"] != self.nom or ancien["dimensions_xyz"] != list(self.forme)
                    or len(self.point) != 3 or not all(type(v) is int and 0 <= v < n
                        for v, n in zip(self.point, self.forme))):
                raise ValueError(f"Germe incompatible dans {fichier}")
        z = self.point[2] if self.point else self.forme[2] // 2
        if self.curseur is not None:
            self.curseur.disconnect_events()
            self.curseur.ax.remove()
        self.curseur = Slider(self.fig.add_axes([.14, .20, .72, .035]), "Coupe",
                              1, self.forme[2], valinit=z + 1, valstep=1, valfmt="%d")
        self.curseur.label.set_color("white")
        self.curseur.valtext.set_color("white")
        self.curseur.on_changed(self.afficher)
        self.afficher(z + 1)

    def afficher(self, numero):
        self.z = int(numero) - 1
        total = sum(self.fichier(nom).exists() for nom in self.cas)
        self.titre.set_text(f"{self.nom}    ·    Coupe {numero:.0f}/{self.forme[2]}"
                            f"    ·    Germes enregistrés : {total}/{len(self.cas)}")
        for k, ax in enumerate(self.axes):
            ax.clear()
            coupe = self.image[:, :, self.z, k].T
            bas, haut = np.percentile(coupe, [1, 99.5])
            ax.imshow(coupe, origin="lower", cmap="gray", interpolation="nearest",
                      aspect=self.aspect, vmin=bas, vmax=haut)
            ax.set_title(["T2", "ADC"][k], color="white")
            ax.set_axis_off()
            if self.point and self.point[2] == self.z:
                ax.plot(*self.point[:2], "+", color="#36ffbf", ms=17, mew=2, scalex=False, scaley=False)
        texte = "Choisissez une coupe, puis cliquez dans la prostate sur T2 ou ADC."
        if self.point:
            etat = "À enregistrer" if self.modifie else "Enregistré"
            texte = f"{etat}   ·   Coupe {self.point[2]+1}   ·   Voxel (x, y, z) = {self.point}"
        self.informer(texte)

    def informer(self, texte):
        self.message.set_text(texte)
        self.fig.canvas.draw_idle()

    def clic(self, event):
        if event.inaxes not in self.axes or event.button != 1 or self.fig.canvas.widgetlock.locked():
            return
        # La transposition à l'affichage met X à l'horizontale et Y à la verticale.
        x, y = int(event.xdata + .5), int(event.ydata + .5)
        if 0 <= x < self.forme[0] and 0 <= y < self.forme[1]:
            self.point = [x, y, self.z]
            self.modifie = True
            self.afficher(self.z + 1)

    def defiler(self, event):
        if event.inaxes in self.axes:
            numero = self.z + 1 + int(event.step)
            self.curseur.set_val(max(1, min(numero, self.forme[2])))

    def revenir(self, event):
        if self.point:
            self.curseur.set_val(self.point[2] + 1)

    def changer(self, sens):
        if self.modifie:
            self.informer("Enregistrez le point ou recliquez pour le corriger avant de changer de cas.")
            return
        self.ouvrir((self.i + sens) % len(self.cas))

    def enregistrer(self, event):
        if not self.modifie:
            self.informer("Cliquez sur une image pour définir un nouveau germe.")
            return
        if self.point[2] != self.z:
            self.informer("Revenez au germe pour vérifier le point avant de l’enregistrer.")
            return
        contenu = {"cas": self.nom, "voxel_xyz": self.point, "origine_indices": 0,
                   "dimensions_xyz": self.forme, "orientation": "RAS", "source": "clic manuel"}
        self.dossier.mkdir(parents=True, exist_ok=True)
        cible = self.fichier(self.nom)
        temporaire = cible.with_suffix(".tmp")
        temporaire.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
        temporaire.replace(cible)
        self.modifie = False
        self.afficher(self.z + 1)


if __name__ == "__main__":
    outil = Placement()
    plt.show()
