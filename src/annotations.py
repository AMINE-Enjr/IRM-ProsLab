"""Saisie indépendante des 28 cas sur les IRM seules. Les clics sont sauvegardés."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider
import numpy as np

from .cohorte import groupes, SANS_TZ
from .io import liste_cas
from .germes import lire_image
from .limites import verifier

SORTIE = Path("results/evaluation_28")


def cohorte():
    chemins = liste_cas()
    dev, autres = groupes(chemins)
    if len(dev) != 4 or len(autres) != 28 or not SANS_TZ.issubset(autres):
        raise ValueError("Vérifier la liste des cas de développement et d’évaluation.")
    return {nom: chemins[nom][0] for nom in autres}


def enregistrer_liste(images, dossier):
    """Liste fixe des cas réservés à l'évaluation, sans score de développement."""
    dossier.mkdir(parents=True, exist_ok=True)
    with (dossier / "cohorte.csv").open("w", newline="", encoding="utf-8-sig") as f:
        tableau = csv.writer(f, delimiter=";")
        tableau.writerow(["cas", "prostate_entière", "évaluation_par_zone"])
        for nom in images:
            tableau.writerow([nom, "oui", "non" if nom in SANS_TZ else "oui"])


class Annotation:
    def __init__(self, dossier=SORTIE, images=None):
        self.images = cohorte() if images is None else images
        self.cas = list(self.images)
        self.dossier = dossier / "annotations"
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.valides = {n for n in self.cas if self.lire(n).get("valide")}
        self.fig = plt.figure(figsize=(11, 7.6), facecolor="#102034")
        self.fig.canvas.manager.set_window_title(f"Évaluation • Annotations des {len(self.cas)} IRM")
        self.titre = self.fig.text(.5, .946, "", ha="center", color="white", fontsize=15)
        self.axes = [self.fig.add_axes([x, .35, .46, .51]) for x in (.03, .51)]
        self.etat = self.fig.text(.5, .255, "", ha="center", color="white", fontsize=11)
        self.message = self.fig.text(.5, .128, "", ha="center", color="#80f5dc", fontsize=11)
        self.boutons = []
        actions = [
            ("Germe", lambda e: self.choisir("germe")),
            ("Rectangle", lambda e: self.choisir("rectangle")),
            ("Première coupe", lambda e: self.borne(2, "minimum_xyz")),
            ("Dernière coupe", lambda e: self.borne(2, "maximum_xyz")),
            ("Précédent", lambda e: self.ouvrir(self.i-1)),
            ("Voir le germe", self.revenir),
            ("Valider et avancer", self.valider),
            ("Suivant", lambda e: self.ouvrir(self.i+1)),
        ]
        for i, (texte, action) in enumerate(actions):
            ax = self.fig.add_axes([.035 + (i%4)*.236, .173 if i < 4 else .035, .221, .06])
            bouton = Button(ax, texte, color="#97ebda" if i == 6 else "#dceaf4", hovercolor="#ffcf82")
            bouton.on_clicked(action)
            self.boutons.append(bouton)
        self.fig.canvas.mpl_connect("button_press_event", self.clic)
        self.fig.canvas.mpl_connect("scroll_event", self.defiler)
        self.curseur = None
        self.ouvrir(self.prochain(0))

    def prochain(self, debut):
        for k in range(len(self.cas)):
            i = (debut+k) % len(self.cas)
            if self.cas[i] not in self.valides:
                return i
        return 0

    def fichier(self, nom):
        return self.dossier / f"{nom}.json"

    def lire(self, nom):
        chemin = self.fichier(nom)
        return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}

    def ouvrir(self, i):
        self.i = i % len(self.cas)
        self.nom = self.cas[self.i]
        self.image, self.aspect = lire_image(self.images[self.nom])
        taille = list(self.image.shape[:3])
        self.info = self.lire(self.nom) or dict(
            cas=self.nom, dimensions_xyz=taille, origine_indices=0, orientation="RAS",
            source="saisie manuelle", voxel_xyz=None, minimum_xyz=[None]*3,
            maximum_xyz=[None]*3, coin=None, valide=False, coupe=taille[2]//2)
        if self.info["cas"] != self.nom or self.info["dimensions_xyz"] != taille:
            raise ValueError(f"Saisie incompatible pour {self.nom}")
        self.mode = self.etape()
        if self.curseur is not None:
            self.curseur.disconnect_events()
            self.curseur.ax.remove()
        self.curseur = Slider(self.fig.add_axes([.13, .298, .74, .027]), "Coupe",
                              1, taille[2], valinit=self.info["coupe"]+1, valstep=1, valfmt="%d")
        self.curseur.label.set_color("white")
        self.curseur.valtext.set_color("white")
        self.curseur.on_changed(self.afficher)
        self.afficher(self.info["coupe"]+1)

    def etape(self):
        if not self.info["voxel_xyz"]:
            return "germe"
        if self.info["coin"] or self.info["minimum_xyz"][0] is None:
            return "rectangle"
        return "lecture"

    def sauver(self, valide=False):
        self.info.update(valide=valide, coupe=self.z)
        cible = self.fichier(self.nom)
        tmp = cible.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.info, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cible)
        if valide:
            self.valides.add(self.nom)
        else:
            self.valides.discard(self.nom)
        self.mode = self.etape()
        self.afficher(self.z+1)

    def dire(self, texte):
        self.message.set_text(texte)
        self.fig.canvas.draw_idle()

    def afficher(self, numero):
        self.z = int(numero)-1
        p = self.info["voxel_xyz"]
        a, b = self.info["minimum_xyz"], self.info["maximum_xyz"]
        coin = self.info["coin"]
        self.titre.set_text(f"{self.nom}    ·    Coupe {self.z+1}/{self.image.shape[2]}"
                            f"    ·    Cas validés {len(self.valides)}/{len(self.cas)}")
        for k, ax in enumerate(self.axes):
            ax.clear()
            image = self.image[:, :, self.z, k].T
            bas, haut = np.percentile(image, [1, 99.5])
            ax.imshow(image, origin="lower", aspect=self.aspect, cmap="gray",
                      interpolation="nearest", vmin=bas, vmax=haut)
            ax.set_title(["T2", "ADC"][k], color="white")
            ax.set_axis_off()
            if p and p[2] == self.z:
                ax.plot(*p[:2], "+", color="#36ffbf", ms=17, mew=2, scalex=False, scaley=False)
            if a[0] is not None:
                ax.add_patch(Rectangle((a[0]-.5, a[1]-.5), b[0]-a[0]+1, b[1]-a[1]+1,
                                       fill=False, ec="#ffbd53", lw=1.6))
            if coin and coin[2] == self.z:
                ax.plot(*coin[:2], "o", color="#ffbd53")
        debut, fin = ["?" if v is None else v+1 for v in [a[2], b[2]]]
        statut = "Validé" if self.info["valide"] else (
            "Brouillon sauvegardé" if self.fichier(self.nom).exists() else "À saisir")
        self.etat.set_text(f"{statut}    ·    Germe : {p[2]+1 if p else '?'}"
                           f"    ·    Rectangle : {'oui' if a[0] is not None else '?'}"
                           f"    ·    Coupes : {debut} à {fin}")
        if self.mode == "germe":
            self.dire("Cliquez dans la prostate sur T2 ou ADC pour placer le germe.")
        elif self.mode == "rectangle":
            self.dire(f"Cliquez sur le coin opposé sur la coupe {coin[2]+1}." if coin else
                      "Cliquez sur deux coins opposés du rectangle sur une même coupe.")
        elif self.info["valide"]:
            self.dire("Série terminée. Vous pouvez fermer." if len(self.valides)==len(self.cas)
                      else "Cas validé. Pour corriger, choisissez le champ à modifier.")
        else:
            self.dire("Repérez chaque extrémité avec la molette et cliquez sur son bouton, puis validez.")

    def choisir(self, mode):
        if mode == "rectangle" and not self.info["voxel_xyz"]:
            self.dire("Placez d’abord le germe.")
            return
        if self.info["coin"]:
            self.info["coin"] = None
            self.sauver()
        self.mode = mode
        self.afficher(self.z+1)

    def clic(self, event):
        if event.inaxes not in self.axes or event.button != 1 or self.fig.canvas.widgetlock.locked():
            return
        if self.mode == "lecture":
            self.dire("Pour corriger un tracé, cliquez d’abord sur Germe ou Rectangle.")
            return
        point = [int(event.xdata+.5), int(event.ydata+.5), self.z]
        if not all(0 <= v < n for v, n in zip(point, self.image.shape)):
            return
        coin = self.info["coin"]
        if self.mode == "germe":
            self.info["voxel_xyz"] = point
        elif not coin:
            self.info["coin"] = point
        elif coin[2] != self.z:
            self.dire(f"Revenez à la coupe {coin[2]+1} ou cliquez sur Rectangle pour recommencer.")
            return
        else:
            for i in [0, 1]:
                self.info["minimum_xyz"][i], self.info["maximum_xyz"][i] = sorted([coin[i], point[i]])
            self.info["coin"] = None
        self.sauver()

    def borne(self, indice, cle):
        self.info[cle][indice] = self.z
        self.sauver()

    def revenir(self, event):
        if self.info["voxel_xyz"]:
            self.curseur.set_val(self.info["voxel_xyz"][2]+1)

    def defiler(self, event):
        if event.inaxes in self.axes:
            self.curseur.set_val(max(1, min(self.z+1+int(event.step), self.image.shape[2])))

    def valider(self, event):
        if self.etape() != "lecture":
            self.dire("Terminez le germe et le rectangle.")
            return
        try:
            verifier(self.info["minimum_xyz"], self.info["maximum_xyz"],
                     self.info["voxel_xyz"], self.info["dimensions_xyz"])
        except ValueError as erreur:
            self.dire(str(erreur))
            return
        self.sauver(True)
        if len(self.valides) < len(self.cas):
            self.ouvrir(self.prochain(self.i+1))


if __name__ == "__main__":
    outil = Annotation()
    plt.show()
