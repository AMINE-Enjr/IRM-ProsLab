# IRM-ProsLab

Mini-projet de traitement d'images médicales : **segmentation de la prostate en IRM T2 et quantification volumétrique sous MATLAB**.

> Prototype pédagogique, non validé pour un usage clinique. Les résultats sur des données réelles restent à établir.

## Objectifs
- Importer une IRM NIfTI 3D.
- Prétraiter les coupes (normalisation, filtre médian, CLAHE).
- Comparer Otsu, K-means 1D et contours actifs (Chan-Vese) avec une même région d'intérêt (ROI).
- Reconstruire la prostate en 3D et calculer le volume en mL.
- Comparer aux annotations de référence : Dice et erreur volumétrique relative.

## Prérequis
MATLAB R2021b ou ultérieur recommandé, avec Image Processing Toolbox. Aucun réseau neuronal ni Statistics Toolbox requis.

## Démarrage
Dans MATLAB, ouvrir le dossier du dépôt puis exécuter :
```matlab
addpath('src')
demo_synthetic
```
La démonstration génère une IRM artificielle et un masque ellipsoïdal. Elle ne représente pas des performances cliniques.

Pour une IRM réelle :
```matlab
addpath('src')
run_project
```
Sélectionner l'IRM T2 NIfTI, éventuellement son masque de référence, les coupes contenant la prostate et un rectangle autour de l'organe sur la coupe médiane. Les paramètres de cette initialisation sont enregistrés pour reproductibilité.

## Données
Voir [data/README.md](data/README.md). Ne pas publier de données identifiantes. Les images ne sont pas livrées dans le dépôt.

## Méthodologie
Voir [docs/methodologie.md](docs/methodologie.md).

## Résultats
Le programme exporte les masques et mesures dans un fichier MAT, un tableau CSV, et des visualisations PNG (coupes et surfaces 3D). Les volumes sont calculés à partir des dimensions physiques des voxels. Les trois méthodes sont semi-automatiques : elles nécessitent une initialisation manuelle. La ROI et les limites en z doivent inclure toute la prostate.

## État du projet
Version initiale : algorithmes, démonstration synthétique et tests de calcul fournis. Exécution MATLAB et validation sur des IRM annotées à effectuer. L'interface App Designer n'est pas encore implémentée.
