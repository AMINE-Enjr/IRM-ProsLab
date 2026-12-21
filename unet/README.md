# Phase 4 · Segmentation prostatique en IRM

[Notebook exécuté](phase4.ipynb) · [Rapport en français](bilan/Rapport_Phase4.pdf) · [Tableau individuel](bilan/comparaison_patients.csv) · [Protocole V2](V2.md)

| Région | Patients | Dice moyen V1 | Dice moyen V2 |
|---|---:|---:|---:|
| Glande entière | 32 | 71,68 % | 82,65 % |
| Zone périphérique | 30 | 0,06 % | 51,68 % |
| Zone transitionnelle | 30 | 66,30 % | 77,85 % |

La V2 améliore le Dice périphérique des 30 patients évaluables. Les cas 24, 07 et 16
restent sous 20 %. Sur les 28 patients communs aux méthodes classiques, le Dice
global atteint 82,28 % en V2, 69,77 % en V1, 64,56 % par croissance de régions et
67,35 % par contour actif. Le bilan est exploratoire. Les résultats V1 ont guidé
la construction de V2. Aucun jeu indépendant ne confirme ces performances.

![Évolution des scores hors pli](bilan/evolution.png)

## Volumes hors pli de la V2

[Guide de mesure et de contrôle](VOLUMES.md) · Exécuter `python -m unet.volumes` sur le poste contenant les prédictions.

## Consulter le bilan sans GPU

Le carnet contient les sorties enregistrées et ne lance aucun apprentissage.
Pour le réexécuter, choisir un noyau Python avec pandas, NumPy et ipykernel
depuis la racine du dépôt ou depuis unet. Les tableaux, figures, contrôles et
intervalles sont reproductibles depuis [bilan](bilan/README.md). Utiliser un
environnement séparé pour les versions de bilan/requirements.txt. Le PDF et
les textes interprètent cette expérience précise.

## Contrôler les prédictions sur le poste local

Pour une installation Windows avec GPU NVIDIA, créer une .venv Python 3.13
depuis la racine et installer les dépendances communes et celles du réseau.
Sur un poste déjà configuré, passer directement à la commande de revue.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r unet/requirements.txt
```

Le lecteur ouvre les prédictions locales dans runs et runs_v2, contrôle leur grille
et vérifie les Dice avant affichage. Utiliser --root pour préciser le dossier
Task05_Prostate, ou définir TASK05_ROOT. Pour les cas 18 et 32, il trace la glande
entière. Les contours sont affichés localement sans export.

```powershell
.\.venv\Scripts\python.exe -m unet.revue --patient prostate_24
```

Les tests synthétiques sont accessibles via
`python -m unittest unet.test_pipeline unet.test_v2 -v`.
Les examens, les masques, les poids et les archives restent hors du dépôt.

## Protocole commun et référence V1

Les deux versions utilisent les mêmes plis externes. Pour la V2, consulter
[la stratégie de validation interne et de sélection](V2.md).
En V1, une perte non finie après 23 époques en précision mixte au pli 1
a conduit à reprendre en FP32 pour le reste de l’expérience.

Les cinq listes de folds.json sont les patients réservés à l’évaluation,
numérotées de 1 à 5. Le script folds.py les initialise avec les identifiants
de results/references.csv, triés puis mélangés avec la graine 42 et distribués
à tour de rôle. Chaque exécution recalcule les plis depuis dataset.json et
exige une égalité exacte avant toute découpe. Les 16 tests sans masque restent
inutilisés. Fixer le nombre d’époques avant l’expérience. Réserver tout réglage
à une subdivision interne des patients d’apprentissage.

Normalisation par volume et par canal (T2 puis ADC), coupes axiales 256 × 256,
interpolation bilinéaire et masques au plus proche voisin. Pas d’augmentation.
Le U-Net MONAI produit trois logits. La perte additionne le Dice souple de
la glande entière et l’entropie croisée. Pour les patients 18 et 32, on
additionne les probabilités PZ et TZ avant l’entropie croisée binaire.
L’absence de distinction dans le masque ne traduit aucune absence anatomique.

## Exécution de la V1

La fonction train_all exige une confirmation explicite et CUDA. AdamW,
taux 0,001, précision FP32, lots de deux. En cas de mémoire insuffisante,
utiliser un lot de un dans un nouveau dossier. Les poids, l’optimiseur,
les états aléatoires sont sauvegardés à
chaque fin d’époque dans unet/runs par pli. Relancer avec les mêmes arguments
pour reprendre. Employer un dossier neuf si les données ou le code changent.
Sur Colab, choisir un dossier persistant hors du dépôt et des données.

Après la dernière époque de chaque pli, les logits sont ramenés à la grille
native avant argmax. Chaque prédiction 3D hors pli conserve la transformation
affine de l’image. patients.csv contient les Dice 3D individuels et summary.csv
les effectifs, moyennes, écarts types d’échantillon et médianes. Deux masques
vides donnent 1. Les scores zonaux des cas 18 et 32 restent vides. Effectifs
attendus de 32 pour la glande et 30 par zone.

## Essai court sur GPU

Depuis la racine, lancer `python -m unet.smoke` avec le Python du projet.
Le chemin du dossier Task05_Prostate peut aussi être fourni en argument.
Deux patients du groupe d’apprentissage du premier pli servent à vérifier deux
époques avec reprise entre les deux. Le test contrôle la progression d’AdamW
et affiche le pic de mémoire PyTorch. Les poids temporaires sont supprimés.
Aucune prédiction sur le pli réservé et aucun score de performance.

## Reprise après une perte non finie

Les anciennes sauvegardes FP16 sont contrôlées puis copiées dans le même
dossier avant reprise en FP32. AdamW et les états aléatoires sont restaurés.
Le facteur de mise à l’échelle FP16 ne sert plus. Les époques déjà terminées
restent en précision mixte. Consigner cette transition dans le rapport.
Une erreur numérique arrête le calcul avant de remplacer la sauvegarde.
