# IRM-ProsLab • Soutenance de génie biomédical

UIB Suptech-Santé Essaouira, 2026–2027. ENNAJJAR Amine, HAIDA Mouad et SGHOUSSI Mohamed Amine. Encadrement par Hamza Sanbouli.

Le projet Python analyse 32 IRM de la prostate. Le rapport final inclut les volumes hors pli du U-Net et les trois mesures manuelles. Les premiers documents de rapport/ et le prototype MATLAB restent disponibles pour retracer le travail.

- [Rapport final](rapport/remise/Rapport_final.pdf) et [version Word](rapport/remise/Rapport_final.docx)
- [Soutenance finale de 20 minutes](rapport/remise/Groupe_5_GB_IRM_Prostate.pptx), [ancienne version courte en PDF](rapport/remise/Soutenance.pdf) et [préparation orale](rapport/remise/Oral_final.md)
- [Guide de démonstration et installation](rapport/remise/Guide_final.md), [carnet exécuté](notebooks/05_demo.ipynb) et [guide Python](README_Python.md)
- [Comparaison sur les 28 patients](rapport/remise/comparaison_28.csv), [lecture manuelle](rapport/remise/mesures_manuelles.csv) et [réseau](unet/README.md)

## Contributions du groupe 5

| Membre et compte GitHub | Travail réalisé | Historique |
|---|---|---|
| [ENNAJJAR Amine](https://github.com/AMINE-Enjr) | Visualisation, segmentation classique, annotations, volumétrie, statistiques, intégration et démonstration | [Phases 1 et 2](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/3dd3bea) · [Phase 3](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/a74b0a6) |
| [HAIDA Mouad](https://github.com/mouad1-haida) | Introduction, contexte médical, données, éthique et pitch de cinq minutes | [Rapport et pitch](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/3169e5f) |
| [SGHOUSSI Mohamed Amine](https://github.com/sghoussiamine) | U-Net 2D MONAI, entraînement, cinq plis par patient, reprise, tests et évaluation hors pli | [Six commits de la phase 4](https://github.com/AMINE-Enjr/IRM-ProsLab/pull/3/commits) |

## Démonstration locale

Depuis la racine du dépôt, installer Python 3.13 et télécharger séparément [Task05 Prostate](https://medicaldecathlon.com/). Le dossier `Task05_Prostate` doit contenir `dataset.json`, `imagesTr` et `labelsTr`. La démonstration utilise uniquement les 32 patients annotés. Les images et les poids restent hors de Git.

Installation sur processeur sous Windows, avec Python 3.13.2 utilisé pour nos essais.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo.txt
python -m streamlit run demo_irm.py --server.address=127.0.0.1
```

Sous Windows, le lanceur `Lancer_demo_IRM.cmd` exécute la dernière commande. Sans poids, la démonstration reprend le germe et les limites enregistrés pour A et B. Le [carnet interactif](notebooks/05_demo.ipynb) permet aussi de placer un germe.

Pour activer le U-Net, placer les cinq dossiers numérotés de 1 à 5 dans `data/runs_v2/`. Chacun contient `best.pt`, `split.json` et `history.json`. Placer `folds.json` à côté des cinq dossiers. Si les poids sont déjà dans `unet/runs_v2`, définir la variable d’environnement `IRM_POIDS` sur ce chemin. Utiliser uniquement les poids de confiance correspondant aux historiques du dépôt. Voir le [protocole V2](unet/V2.md).

La commande `python controle_unet.py` recalcule les Dice sur processeur dans `results/controle_unet/verification_cpu.csv`. Les écarts sont calculés par rapport à [l’évaluation initiale](unet/bilan/sources/patients.csv). Chaque patient passe par le modèle du pli qui l’a exclu de l’apprentissage et de la validation interne. Les cas 18 et 32 comptent uniquement pour la glande entière.

## Reproduire les analyses classiques

Installer les dépendances avec `python -m pip install -r requirements.txt`. Vérifier le code classique avec `python -m unittest discover -s tests -v` et recalculer les trois mesures avec `python -m src.comparer_manuel`. Les tests du réseau nécessitent son environnement dédié. Consulter les guides avant tout réentraînement.

Prototype pédagogique sans usage clinique. Données CC BY-SA 4.0, Antonelli et al., The Medical Segmentation Decathlon, Nature Communications (2022), https://doi.org/10.1038/s41467-022-30695-9.
Codex a contribué au code, aux contrôles et à la rédaction. Le brouillon de Mouad mentionne aussi Freebuff pour sa rédaction. Claude a aidé à rédiger et réviser le rapport et à préparer les consignes pour Codex.

---

# Archive du prototype MATLAB initial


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

## Projet Python — IRM de la prostate

Le [guide Python](README_Python.md) décrit les phases 1 et 2 sur les données publiques du Medical Segmentation Decathlon. Il présente les deux méthodes de segmentation et la comparaison des initialisations manuelle et automatique.

Consulter le [tableau des mesures](results/evaluation_28/bilan_v2.csv) et les [figures de comparaison](results/evaluation_28/figures/). Les figures et le notebook contiennent des coupes illustratives dérivées du jeu public, sous [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les volumes médicaux et les masques complets restent exclus du dépôt.
