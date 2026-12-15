# IRM de la prostate — travail en équipe

Ce document répartit le travail Python entre les trois membres. La version 2 de la segmentation classique est figée. La phase 3 attend la validation de la phase 2.

## Démarrer sur son ordinateur

1. Cloner le dépôt après la mise à jour de `main`, puis lire le [README général](README.md) et le [guide Python](README_Python.md).

   ```sh
   git clone https://github.com/AMINE-Enjr/IRM-ProsLab.git
   cd IRM-ProsLab
   git branch -r
   ```

2. Choisir sa branche. Le membre 1 lance `git switch unet` et le membre 2 lance `git switch rapport`. Git reprend la branche distante correspondante. Vérifier la branche avec `git status -sb`.
3. Pour exécuter le code, créer un environnement Python 3.11 à 3.13 avec `python -m venv .venv`. L’activer avec `.\.venv\Scripts\Activate.ps1` sous PowerShell ou `source .venv/bin/activate` sous Linux ou macOS. Installer les dépendances communes avec `python -m pip install -r requirements.txt`. PyTorch et MONAI sont réservés à la phase 4.
4. Télécharger séparément la tâche 05 Prostate du [Medical Segmentation Decathlon](https://medicaldecathlon.com/). Décompresser à la racine du dépôt pour obtenir `Task05_Prostate/dataset.json`, `imagesTr/`, `labelsTr/` et `imagesTs/` dans le dossier de la tâche. Garder les données en lecture seule.
5. Vérifier l’installation avec `python -m unittest discover -s tests -v`. Pour préparer le rapport, les tableaux et figures du dépôt suffisent. Il est inutile de relancer les annotations.

## Membre 1 — branche `unet` — phase 4 uniquement

- [ ] Avant tout entraînement, lancer `nvidia-smi` sur la machine de travail. Si aucun GPU NVIDIA utilisable n’est disponible, choisir un environnement GPU dans Google Colab. Après installation de PyTorch et MONAI, vérifier avec `python -c "import torch; print(torch.cuda.is_available())"`. Documenter les versions dans un fichier de dépendances séparé.
- [ ] Préparer un U-Net 2D avec MONAI. Utiliser deux canaux en entrée, T2 puis ADC, et trois classes en sortie, fond, zone périphérique (PZ) et zone transitionnelle (TZ). Isoler le travail dans `unet/` et un notebook dédié. Ne modifier aucun fichier de segmentation classique.
- [ ] Construire cinq plis **par patient** à partir des cas annotés de `dataset.json`, avec la graine 42. Enregistrer la liste des patients de chaque pli avant de créer les coupes. Toutes les coupes et augmentations d’un patient restent dans le même pli. Réserver le pli tenu à l’écart à l’évaluation et choisir les réglages sur les patients d’entraînement.
- [ ] Conserver `prostate_18` et `prostate_32` pour la prostate entière. Exclure ces deux patients de l’évaluation PZ/TZ. Ils n’ont pas d’étiquette TZ distincte. Ne pas assimiler ce défaut d’annotation à une absence anatomique. Documenter leur traitement lors de l’apprentissage.
- [ ] Sauvegarder par pli le modèle, l’optimiseur, l’époque et les informations permettant de reprendre après interruption. Sur Colab, choisir un stockage persistant. Ne pas déposer les poids dans Git.
- [ ] Reconstruire les volumes par patient et rapporter uniquement les prédictions hors pli, obtenues avec un modèle qui n’a jamais appris sur le patient évalué. Livrer le notebook, la répartition des plis, un tableau par patient et une synthèse pour PZ, TZ et prostate entière, avec leurs effectifs.

## Membre 2 — branche `rapport`

Le rapport et le pitch sont dans [rapport.md](rapport/rapport.md), [rapport.docx](rapport/rapport.docx) et [pitch_5_min.md](rapport/pitch_5_min.md).

- [ ] Rédiger dans `rapport/` l’introduction, la problématique et le contexte médical. Expliquer l’intérêt de la mesure du volume et le principe de l’approximation par ellipsoïde. Citer les sources médicales consultées.
- [ ] Présenter les données, les deux canaux, les annotations, l’espacement des voxels et les limites des deux cas sans TZ distincte. Distinguer développement, comparaison appariée et évaluation automatique.
- [ ] Rédiger la section éthique. Mentionner le caractère pédagogique du prototype, sans usage clinique, la licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) et [Antonelli et al., « The Medical Segmentation Decathlon », Nature Communications, 2022](https://doi.org/10.1038/s41467-022-30695-9).
- [ ] Préparer le pitch de 5 minutes autour de la question de recherche, des données, des méthodes, d’un résultat vérifié, d’un échec illustré et de la répartition du travail.
- [ ] Utiliser uniquement des valeurs produites par notre code. Pour chaque chiffre, noter le CSV, le groupe, la méthode et la colonne. Pour chaque figure, conserver le lien vers le fichier généré. Inscrire **À COMPLÉTER** si un résultat manque.

## Amine — fin de phase 2 puis phase 3

- [ ] Clore la phase 2 après revue des résultats et des échecs. Conserver les réglages de la V2, les entrées originales et les groupes séparés.
- [ ] Après validation seulement, démarrer la phase 3 sur une branche issue de `main` à jour. Comparer le volume par comptage des voxels à celui de l’ellipsoïde, avec les espacements propres à chaque patient. Prévoir la comparaison manuelle sur quelques cas après accord de l’équipe.
- [ ] Produire les comparaisons appariées, les graphiques de Bland-Altman, l’étude d’anisotropie et l’analyse des erreurs à l’apex, au milieu et à la base. Transmettre les sorties vérifiées au membre 2.

## Règles communes

- Aucune nouvelle annotation ni modification de paramètre sans accord de l’équipe. Ne pas toucher aux [paramètres figés de la V2](results/version_2/parametres_figes/reglages.json).
- Ne jamais initialiser la segmentation classique avec le masque expert. Ne pas utiliser `imagesTs` pour l’évaluation. Ignorer les fichiers commençant par `._`.
- Travailler sur sa branche, vérifier `git status` et `git diff --cached`, puis proposer les changements par une demande de fusion vers `main`. Aucun envoi forcé. Ne pas écraser le travail d’un autre membre.
- Ne pas publier les données brutes, les volumes segmentés, les fichiers privés ni les identifiants. Les fichiers déjà suivis de `results/` restent suivis malgré les exclusions Git. Vérifier les modifications après chaque exécution.
- Déclarer l’usage de l’IA générative dans le rapport et à l’oral. Codex a aidé à écrire et vérifier le code et la documentation. Pour Claude et tout autre outil, préciser les usages réels et les contrôles effectués par l’équipe. Usage de Claude à confirmer — **À COMPLÉTER**.

## Repères pour le rapport

Le [bilan V2](results/evaluation_28/bilan_v2.csv) contient 78 évaluations pour 32 patients distincts. Les 7 patients annotés manuellement sont aussi évalués automatiquement. Ne pas compter ce deuxième passage comme un groupe de patients supplémentaires. Pour `prostate_42`, la méthode A automatique a produit un masque vide. Le Dice vaut 0 et l’erreur signée vaut −100 %. Les distances HD et HD95 sont indéfinies et leur moyenne porte sur 6 patients pour cette combinaison.

### Inventaire des sorties

Les chemins ci-dessous partent de `results/`. Les résultats principaux sont dans [evaluation_28](results/evaluation_28/). Les tableaux de la version 1 et leurs copies historiques ne doivent pas être additionnés.

| Dossier | Tableaux CSV | Figures PNG |
|---|---|---|
| [Racine](results/) | `references.csv`, `comparaison_filtres.csv`, `phase2_developpement.csv`, `comparaison_versions.csv` | — |
| [figures](results/figures/) | — | `prostate_28.png`, `prostate_42.png`, `placement.png`, `limites.png`, `phase2_A.png`, `phase2_B.png` |
| [version_1](results/version_1/) | `comparaison_filtres.csv`, `mesures.csv`, `phase2_developpement.csv` | `figures/phase2_A.png`, `figures/phase2_B.png` |
| [version_2](results/version_2/) | `couverture.csv`, `mesures.csv` | `figures/comparaison_A.png`, `figures/comparaison_B.png` |
| [evaluation_28](results/evaluation_28/) | `cohorte.csv`, `bilan_v2.csv` | `apercu.png` |
| [evaluation_28/figures](results/evaluation_28/figures/) | — | [synthese.png](results/evaluation_28/figures/synthese.png), [sept_apparies.png](results/evaluation_28/figures/sept_apparies.png), [echecs_dice.png](results/evaluation_28/figures/echecs_dice.png), [echecs_erreur_absolue_pct.png](results/evaluation_28/figures/echecs_erreur_absolue_pct.png) |
