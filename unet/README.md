# Phase 4 · Segmentation axiale

Depuis la racine du dépôt, sélectionner le noyau Python de .venv dans
[phase4.ipynb](phase4.ipynb). Le carnet cherche le dossier de données existant
sur le Bureau ou utilise la variable TASK05_ROOT. Aucun déplacement nécessaire.
Toutes les cellules exécutables se limitent aux contrôles.

Environnement Windows vérifié sur le portable dans requirements.txt de ce
dossier. Conserver aussi les dépendances communes à la racine. Pour tester
avec des données synthétiques uniquement, utiliser
`python -m unittest unet.test_pipeline -v`. Pour contrôler les volumes réels,
utiliser `python -m unet.pipeline "chemin/Task05_Prostate"`.

## Protocole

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

## Exécution ultérieure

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
les effectifs, moyennes, écarts types échantillonnaux et médianes. Deux masques
vides donnent 1. Les scores zonaux des cas 18 et 32 restent vides. Effectifs
attendus de 32 pour la glande et 30 par zone. Aucun résultat réel avant entraînement.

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
