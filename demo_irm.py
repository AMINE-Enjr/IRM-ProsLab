"""Démonstration locale sur les 32 IRM annotées du projet."""
import io

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from src.comparaison import prevoir
from src.geometrie import mesurer_masque
from src.reconstruction3d import figure as figure3d
from controle_unet import RACINE, DONNEES, POIDS, charger, predire, manifest, lire, dice, PARTIAL

st.set_page_config(page_title="IRM prostatique", layout="wide")
resultats = RACINE / "results"
evaluation = resultats / "evaluation_28"
cas, plis = manifest(DONNEES)


def saisie(nom):
    fichier = nom + ".json"
    limites = resultats / "version_2/limites" / fichier
    manuel = evaluation / "manuel_7/annotations" / fichier
    if limites.exists():
        return "Développement", lire(limites) | lire(resultats / "version_1/germes" / fichier)
    if manuel.exists():
        return "Manuelle", lire(manuel)
    return "Automatique", lire(evaluation / "automatique/initialisations" / fichier)


@st.cache_data(max_entries=3, show_spinner="Segmentation de l’IRM sur le processeur…")
def calculer(nom, pli, entree, classiques, reseau):
    image = nib.load(cas[nom][0])
    sorties, epoque = {}, None
    if reseau:
        modele, epoque = charger(pli, plis[pli - 1])
        sorties["U-Net"] = predire(modele, image)
    if classiques:
        points = [np.array(entree[k]) for k in ("voxel_xyz", "minimum_xyz", "maximum_xyz")]
        masques = prevoir(image, *points)
        sorties.update({"A · Croissance": masques["A"], "B · Contour actif": masques["B"]})
    return sorties, epoque


@st.cache_data(max_entries=6, show_spinner="Reconstruction de la surface 3D…")
def rendre3d(zones, pas, titre):
    fig, _ = figure3d(zones, pas, titre)
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return tampon.getvalue()


st.title("IRM de la prostate")
st.caption("Prototype pédagogique · 32 cas du Medical Segmentation Decathlon · Aucun usage clinique")
noms = sorted(cas)
nom = st.sidebar.selectbox("Patient", noms, index=noms.index("prostate_42"))
pli = next(i for i, groupe in enumerate(plis, 1) if nom in groupe)
origine, entree = saisie(nom)
reseau = (POIDS / str(pli) / "best.pt").is_file()
if not reseau:
    st.info("Poids du pli indisponibles. Démonstration avec les deux méthodes classiques.")
classiques = st.sidebar.checkbox("Comparer les méthodes A et B", True) if reseau else True
canal = st.sidebar.radio("Séquence", ["T2", "ADC"], horizontal=True)
image = nib.load(cas[nom][0])
pas = image.header.get_zooms()[:3]
z = st.sidebar.slider("Coupe axiale", 1, image.shape[2], image.shape[2] // 2 + 1, key=nom) - 1
st.sidebar.caption("Espacement en mm · " + " × ".join(f"{p:.3f}" for p in pas))
if classiques:
    st.sidebar.write(f"Initialisation A et B · {origine.lower()}")
    st.sidebar.caption("Les méthodes classiques reprennent le germe et les limites enregistrés. Le U-Net utilise uniquement T2 et ADC.")
predictions, epoque = calculer(nom, pli, entree, classiques, reseau)
if reseau:
    st.caption(f"U-Net V2 · Pli {pli}/5 · Époque {epoque} · Patient exclu de l’apprentissage et de la validation interne")
choix = st.radio("Segmentation affichée", list(predictions), horizontal=True)
afficher = st.checkbox("Afficher la référence et les scores", True)
expert = None
if afficher:
    ref = nib.load(cas[nom][1])
    if not np.allclose(ref.affine, image.affine) or ref.shape != image.shape[:3]:
        st.error("Grilles incompatibles.")
        st.stop()
    expert = np.asarray(ref.dataobj)

fond = np.asarray(image.dataobj[:, :, z, int(canal == "ADC")]).T
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
for ax, titre in zip(axes, [f"{canal} · Coupe {z+1}", choix]):
    ax.imshow(fond, cmap="gray", origin="lower", aspect=pas[1]/pas[0],
              vmin=np.percentile(fond, 1), vmax=np.percentile(fond, 99.7))
    ax.set_title(titre)
    ax.axis("off")
masque = predictions[choix]
for k, couleur in [(1, "#00e1cf"), (2, "#ffac36")]:
    zone = masque[:, :, z].T == k
    if zone.any():
        axes[1].contour(zone, levels=[.5], colors=[couleur], linewidths=1.7)
if afficher and expert[:, :, z].any():
    axes[1].contour(expert[:, :, z].T > 0, levels=[.5], colors=["#ff56ae"], linestyles="--")
st.pyplot(fig)
plt.close(fig)
legende = "Turquoise · PZ   /   Orange · TZ" if choix == "U-Net" else "Turquoise · Prostate"
st.caption(legende + ("   /   Rose pointillé · Prostate de référence" if afficher else ""))
table = []
for methode, zones in predictions.items():
    mesures = mesurer_masque(zones > 0, pas)
    ligne = {"Méthode": methode, "Voxels (mL)": round(mesures["voxels_ml"], 2),
             "Ellipsoïde (mL)": round(mesures["ellipsoide_ml"], 2)}
    if afficher:
        ligne["Dice prostate"] = round(dice(zones > 0, expert > 0), 4)
    table.append(ligne)
if afficher:
    mesures = mesurer_masque(expert > 0, pas)
    table.append({"Méthode": "Expert", "Voxels (mL)": round(mesures["voxels_ml"], 2),
                  "Ellipsoïde (mL)": round(mesures["ellipsoide_ml"], 2)})
st.dataframe(table, hide_index=True, width="stretch")
if afficher and nom in PARTIAL:
    st.info("Annotation TZ absente. Seule la prostate entière est évaluée.")
elif afficher and choix == "U-Net":
    st.write(" · ".join(f"Dice {zone} {dice(masque == i, expert == i):.4f}" for i, zone in [(1, "PZ"), (2, "TZ")]))
if st.checkbox("Reconstruction 3D", False):
    st.image(rendre3d(masque, pas, f"{choix} · Reconstruction 3D"))
    st.caption("Surface lisse calculée sur une grille de 1 mm à partir de la segmentation affichée. "
               "Turquoise · PZ   /   Orange · TZ pour une annotation à deux zones.")
