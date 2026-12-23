# IRM de la prostate · Organisation du groupe

## Contributions du groupe 5

| Membre et compte GitHub | Travail réalisé | Historique |
|---|---|---|
| [ENNAJJAR Amine](https://github.com/AMINE-Enjr) | Visualisation, segmentation classique, annotations, volumétrie, statistiques, intégration et démonstration | [Phases 1 et 2](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/3dd3bea) · [Phase 3](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/a74b0a6) |
| [HAIDA Mouad](https://github.com/mouad1-haida) | Introduction, contexte médical, données, éthique et pitch de cinq minutes | [Rapport et pitch](https://github.com/AMINE-Enjr/IRM-ProsLab/commit/3169e5f) |
| [SGHOUSSI Mohamed Amine](https://github.com/sghoussiamine) | U-Net 2D MONAI, entraînement, cinq plis par patient, reprise, tests et évaluation hors pli | [Six commits de la phase 4](https://github.com/AMINE-Enjr/IRM-ProsLab/pull/3/commits) |

## Jalons et résultats

1. **Cadrage.** Comparer le volume par voxels à celui de l’ellipsoïde et évaluer la segmentation automatique. Voir le [pitch initial](rapport/pitch_5_min.md) et le [texte préparatoire](rapport/rapport.md).
2. **Prototype.** Préparer les deux séquences et comparer croissance de région et contour actif sur quatre patients. Le [plan oral](rapport/remise/Oral_final.md) comprend les interventions de cinq et dix minutes.
3. **Évaluation.** Comparer les initialisations sur sept patients, puis évaluer les 21 autres séparément. Examiner [les volumes](results/phase3/volumes.csv), [les mesures appariées](results/phase3/statistiques.csv), [l’anisotropie](results/phase3/anisotropie.csv), [le PSA fictif](results/phase3/BONUS_PSA_FICTIF.csv) et [les résultats du réseau](unet/bilan/sources/summary.csv).
4. **Soutenance.** Lire le [rapport final](rapport/remise/Rapport_final.pdf), lancer la [démonstration](README.md) et répéter la présentation de vingt minutes à trois.

## Installation

```sh
git clone https://github.com/AMINE-Enjr/IRM-ProsLab.git
cd IRM-ProsLab
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Lire le [README](README.md) pour le téléchargement séparé des données et les dépendances de la démonstration. Pour réentraîner le réseau, vérifier le GPU avec `nvidia-smi` ou utiliser un environnement GPU Colab avec stockage persistant. Consulter le [guide du réseau](unet/README.md).

## Règles communes

- Aucune nouvelle annotation ni modification de paramètre sans accord de l’équipe. Ne pas toucher aux [paramètres figés de la V2](results/version_2/parametres_figes/reglages.json).
- Ne jamais initialiser la segmentation classique avec le masque expert. Ne pas utiliser `imagesTs` pour l’évaluation. Ignorer les fichiers commençant par `._`.
- Travailler sur sa branche, vérifier `git status` et `git diff --cached`, puis proposer les changements par une demande de fusion vers `main`. Aucun envoi forcé. Ne pas écraser le travail d’un autre membre.
- Ne pas publier les données brutes, les volumes segmentés, les fichiers privés ni les identifiants. Les fichiers déjà suivis de `results/` restent suivis malgré les exclusions Git. Vérifier les modifications après chaque exécution.
- Déclarer l’usage de l’IA générative dans le rapport et à l’oral. Codex a aidé à écrire et vérifier le code et la documentation. Claude a servi à rédiger et à réviser le rapport et à préparer les consignes pour Codex. Le texte préparatoire signale aussi Freebuff.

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
