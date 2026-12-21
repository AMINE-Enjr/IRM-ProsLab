# Mesurer le volume prostatique avec le U-Net V2

Ce prototype pédagogique ne convient pas à un usage clinique. Il réutilise les
prédictions hors pli enregistrées sur le poste d’entraînement. Aucun GPU ni
réentraînement nécessaire. Conserver les masques et les poids en local.

## Avec le dossier autonome

Décompresser l’archive dans un nouveau dossier, à côté du dépôt. Dans ce dossier,
ouvrir un terminal avec l’environnement Python du projet activé. Adapter les deux
chemins au poste de travail.

```powershell
python -m unittest unet.test_volumes -v
python -m unet.volumes --root "../IRM-ProsLab/Task05_Prostate" --predictions "../IRM-ProsLab/unet/runs_v2"
```

Un environnement neuf nécessite `python -m pip install numpy pandas nibabel matplotlib scipy`.

## Depuis la racine du dépôt contenant les nouveaux scripts

```powershell
python -m unet.volumes
```

Par défaut, les données se trouvent dans Task05_Prostate à la racine du projet.
La variable TASK05_ROOT ou l’option --root permet de changer ce chemin.
Chaque prédiction est attendue dans unet/runs_v2/NUMERO_DU_PLI/prostate_XX.nii.gz.
Le programme vérifie les plis, les grilles et les Dice par rapport au tableau
publié. Les cas 18 et 32 participent uniquement au contrôle de la glande entière.
Si un contrôle échoue, ne pas utiliser les anciens résultats.

## Résultats attendus dans unet/bilan/volumes_v2

- patients.csv regroupe les 32 paires de volumes, les écarts, le Dice et les distances de surface en mm.
- synthese.csv présente les moyennes et les limites d’accord.
- bland_altman.png situe chaque patient par rapport au biais moyen.

Transmettre uniquement ces trois sorties à l’équipe après un calcul réussi.
Résultats de volume sur les patients réels — **À COMPLÉTER**.

Pour chaque glande, on multiplie le nombre de voxels positifs par le produit
des trois espacements en mm puis on divise par 1 000 pour obtenir des mL.
Un écart positif signifie que le réseau surestime le volume expert.
L’erreur relative vaut 100 fois cet écart divisé par le volume expert.
Les moyennes absolues évitent que les erreurs opposées se compensent.
Les limites d’accord valent le biais plus ou moins 1,96 écart-type des écarts.
Le HD95 retient le plus grand des deux 95ᵉ percentiles directionnels.
Une prédiction vide compte pour −100 % et ses distances sont indéfinies (ND).

Les résultats restent exploratoires puisque la V1 a orienté les choix de la V2.
Codex a aidé à rédiger et à tester cette analyse. Documenter séparément tout usage
de Claude. Données du [Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9),
Antonelli et al., Nature Communications, 2022, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
