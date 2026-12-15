"""Délimitation manuelle sur T2 et ADC, sans masque et sans modification du germe."""
import json
from pathlib import Path
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from .germes import Placement
from .cohorte import DEVELOPPEMENT

DOSSIER = Path("results/version_2/limites")
GERMES = Path("results/version_1/germes")


def verifier(bas, haut, point, forme):
    """Les deux coins du volume sont inclus, avec des indices commençant à zéro."""
    if len(bas) != 3 or len(haut) != 3 or any(type(v) is not int for v in bas + haut):
        raise ValueError("Indiquez un rectangle et les deux coupes.")
    if not all(0 <= a <= p <= b < n for a, p, b, n in zip(bas, point, haut, forme)):
        raise ValueError("Les limites doivent contenir le germe et rester dans l’image.")
    if any(a >= b for a, b in zip(bas[:2], haut[:2])):
        raise ValueError("Le rectangle doit avoir une largeur et une hauteur.")


def lire_limites(nom, point, forme, empreinte, dossier=DOSSIER):
    info = json.loads((dossier / f"{nom}.json").read_text(encoding="utf-8"))
    if (info["cas"] != nom or info["sha256_germe"] != empreinte
            or info["dimensions_xyz"] != list(forme) or info["origine_indices"] != 0):
        raise ValueError(f"Limites incompatibles pour {nom}")
    bas, haut = info["minimum_xyz"], info["maximum_xyz"]
    verifier(bas, haut, point, forme)
    return bas, haut


class Limites(Placement):
    """Deux clics opposés sur une coupe, puis deux bornes en profondeur."""

    def __init__(self, dossier=DOSSIER, germes=GERMES, cas=DEVELOPPEMENT):
        self.sortie = dossier
        super().__init__(germes, cas)
        self.fig.canvas.manager.set_window_title("Phase 2 • Limites manuelles")
        self.fig.set_size_inches(11, 7.8)
        for x, ax in zip((.03, .51), self.axes):
            ax.set_position([x, .335, .46, .52])
        for i, (texte, action) in enumerate([
            ("Première coupe", lambda e: self.borner(0)),
            ("Dernière coupe", lambda e: self.borner(1)),
            ("Annuler les changements", lambda e: self.ouvrir(self.i)),
        ]):
            bouton = Button(self.fig.add_axes([.09 + i*.28, .255, .26, .05]), texte,
                            color="#ffe1ae", hovercolor="#ffc864")
            bouton.on_clicked(action)
            self.boutons.append(bouton)
        debut = next((i for i, nom in enumerate(cas) if not self.cible(nom).exists()), 0)
        if debut != self.i:
            self.ouvrir(debut)
        self.afficher(self.z + 1)

    def cible(self, nom):
        return self.sortie / f"{nom}.json"

    def ouvrir(self, i):
        self.coin = self.rectangle = None
        self.bornes = [None, None]
        super().ouvrir(i)
        if self.point is None:
            raise ValueError(f"Germe manquant pour {self.nom}")
        self.empreinte = sha256(self.fichier(self.nom).read_bytes()).hexdigest()
        if self.cible(self.nom).exists():
            bas, haut = lire_limites(self.nom, self.point, self.forme, self.empreinte, self.sortie)
            self.rectangle = bas[:2], haut[:2]
            self.bornes = [bas[2], haut[2]]
        self.afficher(self.z + 1)

    def afficher(self, numero):
        super().afficher(numero)
        total = sum(self.cible(n).exists() for n in self.cas)
        a, b = ["?" if v is None else str(v+1) for v in self.bornes]
        self.titre.set_text(f"{self.nom}    ·    Coupe {self.z+1}/{self.forme[2]}"
                            f"    ·    Limites {a} à {b}    ·    Fichiers {total}/{len(self.cas)}")
        for ax in self.axes:
            if self.rectangle:
                (x, y), (u, v) = self.rectangle
                ax.add_patch(Rectangle((x-.5, y-.5), u-x+1, v-y+1,
                                       fill=False, ec="#ffbd53", lw=1.6))
            if self.coin:
                ax.plot(*self.coin, "o", color="#ffbd53", scalex=False, scaley=False)
        if self.coin:
            texte = "Cliquez sur le coin opposé, sur la même coupe."
        elif not self.rectangle:
            texte = "Cliquez sur deux coins opposés du rectangle autour de la prostate. Le germe vert est fixe."
        elif self.modifie:
            texte = "Vérifiez les deux coupes limites, puis enregistrez. Deux nouveaux clics corrigent le rectangle."
        else:
            texte = "Limites enregistrées. Passez au cas suivant ou fermez si les quatre fichiers sont prêts."
        self.informer(texte)

    def clic(self, event):
        if event.inaxes not in self.axes or event.button != 1 or self.fig.canvas.widgetlock.locked():
            return
        xy = [int(event.xdata+.5), int(event.ydata+.5)]
        if self.coin is None:
            self.coin = xy
            self.niveau = self.z
        elif self.niveau != self.z:
            self.informer("Revenez à la coupe du premier coin ou annulez les changements.")
            return
        else:
            self.rectangle = ([min(p) for p in zip(self.coin, xy)],
                              [max(p) for p in zip(self.coin, xy)])
            self.coin = None
        self.modifie = True
        self.afficher(self.z+1)

    def borner(self, indice):
        self.bornes[indice] = self.z
        self.modifie = True
        self.afficher(self.z+1)

    def changer(self, sens):
        if self.modifie:
            self.informer("Enregistrez ou annulez les changements avant de changer de cas.")
            return
        super().changer(sens)

    def enregistrer(self, event):
        if self.coin or not self.rectangle or None in self.bornes:
            self.informer("Terminez le rectangle et choisissez les deux coupes.")
            return
        bas = self.rectangle[0] + [self.bornes[0]]
        haut = self.rectangle[1] + [self.bornes[1]]
        try:
            verifier(bas, haut, self.point, self.forme)
        except ValueError as erreur:
            self.informer(str(erreur))
            return
        info = dict(cas=self.nom, minimum_xyz=bas, maximum_xyz=haut, origine_indices=0,
                    dimensions_xyz=self.forme, sha256_germe=self.empreinte, source="tracé manuel")
        self.sortie.mkdir(parents=True, exist_ok=True)
        chemin = self.cible(self.nom)
        temporaire = chemin.with_suffix(".tmp")
        temporaire.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        temporaire.replace(chemin)
        self.modifie = False
        self.afficher(self.z+1)


if __name__ == "__main__":
    outil = Limites()
    plt.show()
