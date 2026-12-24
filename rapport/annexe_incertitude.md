# Annexe · Incertitude des résultats

Cette annexe ajoute des intervalles de confiance et des tests appariés aux résultats déjà publiés. Aucun modèle n'est réentraîné. Les sources sont les CSV du dépôt : `unet/bilan/sources/patients.csv`, `unet/bilan/sources/v1.csv`, `unet/bilan/comparaison_patients.csv` et `results/evaluation_28/bilan_v2.csv`.

## Méthode

- **Intervalles de confiance à 95 %** : bootstrap par percentile sur les patients. Chaque moyenne est recalculée sur 10 000 tirages avec remise (graine 42). Les bornes sont les percentiles 2,5 % et 97,5 %. Les patients sans valeur (masque vide, zone absente) sont exclus ; le nombre n est donné pour chaque ligne.
- **Comparaisons appariées** : différence de Dice par patient, en points de pourcentage, positive si V2 fait mieux. Test de Wilcoxon signé exact, bilatéral, puis correction de Holm sur les cinq comparaisons.
- Commande : `python -m src.intervalles`. Sorties dans `results/incertitude/` : `resume_ic.csv`, `comparaisons_appariees.csv`, `ic_dice.png` et `ecarts_apparies.png`.

## Moyennes et intervalles à 95 %

| Mesure | Modèle | n | Moyenne | IC 95 % |
|---|---|---:|---:|---|
| Dice glande entière (%) | U-Net V2 | 32 | 82,65 | 79,73 – 85,21 |
| Dice PZ (%) | U-Net V2 | 30 | 51,68 | 44,59 – 58,22 |
| Dice TZ (%) | U-Net V2 | 30 | 77,85 | 73,95 – 81,24 |
| Dice glande entière (%) | U-Net V1 | 32 | 71,68 | 65,69 – 76,80 |
| Dice glande entière (%) | Classique A (28 patients communs) | 28 | 64,56 | 57,77 – 70,42 |
| Dice glande entière (%) | Classique B (28 patients communs) | 28 | 67,35 | 63,25 – 71,16 |
| Erreur absolue de volume (%) | Classique A | 28 | 40,57 | 26,17 – 58,95 |
| Erreur absolue de volume (%) | Classique B | 28 | 49,02 | 31,23 – 72,61 |
| Erreur signée de volume (%) | Classique A | 28 | +2,39 | −18,65 – +26,59 |
| Erreur signée de volume (%) | Classique B | 28 | +24,53 | +0,32 – +52,80 |
| Distance de Hausdorff (mm) | Classique A | 27 | 17,26 | 15,58 – 19,04 |
| Distance de Hausdorff (mm) | Classique B | 28 | 16,94 | 15,17 – 18,81 |
| Distance HD95 (mm) | Classique A | 27 | 12,35 | 10,83 – 14,04 |
| Distance HD95 (mm) | Classique B | 28 | 12,84 | 11,32 – 14,52 |

## Gains appariés de V2

| Comparaison | n | Gain (points) | IC 95 % | Hausses / baisses | p Holm |
|---|---:|---:|---|---|---:|
| V2 − V1 · glande entière | 32 | +10,98 | 6,96 – 15,67 | 28 / 4 | 6,9 × 10⁻⁷ |
| V2 − V1 · PZ | 30 | +51,62 | 44,41 – 58,30 | 30 / 0 | 9,3 × 10⁻⁹ |
| V2 − V1 · TZ | 30 | +11,56 | 8,13 – 15,27 | 27 / 3 | 5,1 × 10⁻⁷ |
| V2 − A · glande entière | 28 | +17,72 | 12,30 – 24,51 | 27 / 1 | 3,1 × 10⁻⁷ |
| V2 − B · glande entière | 28 | +14,92 | 11,51 – 18,34 | 27 / 1 | 1,5 × 10⁻⁷ |

Les gains bruts égalent ceux du bilan U-Net publié (`unet/bilan/comparaisons_points.csv`). Les p-values diffèrent de ce bilan, qui utilise un test des signes : le test de Wilcoxon utilise aussi l'ampleur des écarts.

## Lecture pour la soutenance

1. Le Dice moyen de la glande entière en V2 vaut 82,65 %, avec un intervalle de confiance de 79,73 à 85,21 % sur 32 patients.
2. La zone périphérique reste la région la plus incertaine : 51,68 %, avec un intervalle de 44,59 à 58,22 % et un écart type de 19,61 points.
3. L'erreur absolue de volume des méthodes classiques est très variable : l'intervalle va de 26 % à 59 % pour la méthode A et de 31 % à 73 % pour la méthode B.
4. La méthode B surestime le volume en moyenne de +24,53 % ; son intervalle exclut de peu zéro (+0,32 %).
5. Sur les 28 patients communs, V2 dépasse la méthode A chez 27 patients et la méthode B chez 27 patients, avec un gain moyen de +17,72 et +14,92 points. Après correction de Holm, tous les tests donnent p < 0,001.
6. Ces intervalles restent exploratoires : ils ne mesurent que la variation entre patients. Ils ne capturent ni la variabilité d'un réentraînement, ni celle d'un autre centre ou d'un autre protocole.

## Limites

- 32 patients seulement, dont 30 pour les zones ; les intervalles restent larges.
- Le bootstrap suppose que les patients sont indépendants et représentatifs de la population visée.
- Les modèles partagent des données d'apprentissage entre plis et V1 a guidé la conception de V2 : les p-values ne valident pas la méthode, elles décrivent l'écart observé.
- Aucun test sur un jeu externe indépendant.
