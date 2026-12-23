> Document préparatoire de HAIDA Mouad. Les statuts sont ceux du jalon initial. Voir le [rapport final](remise/Rapport_final.pdf).

# Pitch de 5 minutes — IRM-ProsLab

**HAIDA Mouad — branche `rapport`**
Durée cible : 5 minutes. Les chiffres cités sont tous issus de `results/evaluation_28/bilan_v2.csv`, de `results/phase3/statistiques.csv` ou des CSV indiqués. Les moyennes sont recalculées depuis ces fichiers.

---

## 0:00–0:40 — Question de recherche et enjeu médical

« Bonjour. Notre projet porte sur la segmentation de la prostate en IRM T2 et ADC.

Notre question est simple : **le volume segmenté diffère-t-il de l’estimation par ellipsoïde ? Et une segmentation automatique permet-elle une mesure suffisamment précise ?**

Pourquoi cette question compte ? Parce que le volume prostatique sert à calculer la densité de PSA, utilisée dans la décision de biopsie. Une erreur de volume peut donc changer l’interprétation clinique. En pratique, on approxime souvent la prostate par un ellipsoïde : \(V \approx 0{,}52 \times L \times W \times H\). Mais la prostate n’est pas toujours un ellipsoïde parfait. »

---

## 0:40–1:20 — Les données

« Nous utilisons la tâche 05 Prostate du **Medical Segmentation Decathlon** : 32 cas annotés, avec deux canaux, T2 et ADC, et un masque en deux zones : la zone périphérique PZ et la zone transitionnelle TZ.

Les images sont en orientation RAS. Les voxels ne sont pas isotropes : le pas dans le plan est de 0,60 à 0,75 mm, mais le pas entre coupes est de 3,00 à 4,00 mm. Le rapport d’anisotropie va de 4,00 à 6,67.

Deux cas, `prostate_18` et `prostate_32`, n’ont pas d’étiquette TZ distincte. Ce n’est pas une absence anatomique : c’est une limite de l’annotation. Ils restent dans l’évaluation de la prostate entière, mais ils sont exclus de l’évaluation par zone. »

---

## 1:20–2:30 — Les méthodes

« Le projet est organisé en quatre phases.

En phase 1, nous calculons les volumes de référence à partir des masques experts, avec la formule : nombre de voxels × pas x × pas y × pas z / 1000.

En phase 2, nous avons développé deux méthodes de segmentation classique : la méthode A, une croissance de région, et la méthode B, un contour actif géodésique. Chacune est testée avec deux initialisations : manuelle ou automatique. L’initialisation automatique estime la position de la prostate à partir des exemples manuels, sans utiliser le masque expert.

Nous séparons trois groupes : 4 cas de développement, 7 cas appariés évalués avec les deux initialisations, et 21 cas en initialisation automatique seule. Au total, le bilan contient 78 évaluations pour 32 patients distincts.

La phase 3, portée par Amine, compare le volume par comptage des voxels au volume par ellipsoïde, avec Bland-Altman, tests statistiques et étude de l’anisotropie. La phase 4, portée par SGHOUSSI Mohamed Amine, développe un U-Net avec MONAI. La phase 4 est encore à compléter. »

---

## 2:30–3:20 — Un résultat vérifié

« Voici un résultat vérifié, sur les 7 patients appariés, avec la version 2 figée.

Avec l’initialisation manuelle, le Dice moyen est de **0,750** pour la méthode A et **0,745** pour la méthode B. L’erreur absolue moyenne est de **24,39 %** pour A et **20,01 %** pour B.

Avec l’initialisation automatique, sur les mêmes 7 patients, le Dice moyen tombe à **0,594** pour A et **0,666** pour B. L’erreur absolue moyenne monte à **60,81 %** pour A et **65,18 %** pour B.

Source : `results/evaluation_28/bilan_v2.csv`, groupe `Comparaison (7)`, colonnes `dice` et `erreur_absolue_pct`, initialisations `manuelle` et `automatique`, méthodes A et B.

Et la phase 3 répond directement à notre question. Sur les 32 masques experts, l’ellipsoïde donne 72,75 mL en moyenne contre 74,32 mL par comptage des voxels. Le biais est de −1,57 mL, donc faible. Mais les limites d’accord vont de −22,81 à +19,68 mL : pour un patient donné, l’écart peut dépasser 20 mL. Les tests ne sont pas significatifs (p = 0,420 et p = 0,747), mais cela ne prouve pas l’équivalence.

Source : `results/phase3/statistiques.csv`, ligne « Ellipsoïde expert − volume expert », colonnes `moyenne_1_ml`, `moyenne_2_ml`, `biais_ml`, `limite_basse_ml`, `limite_haute_ml`, `p_t`, `p_wilcoxon`. »

---

## 3:20–4:20 — Un échec illustré

« Notre échec le plus parlant est `prostate_07`. Son volume de référence est de **16,03 mL**.

Avec l’initialisation manuelle, la méthode A prédit 32,01 mL, avec +99,68 % d’erreur. Avec l’initialisation automatique, la méthode A prédit 51,81 mL, soit +223,19 % d’erreur. La méthode B automatique atteint même 62,15 mL, soit +287,72 %.

Source : `results/evaluation_28/bilan_v2.csv`, groupe `Comparaison (7)`, cas `prostate_07`, colonnes `reference_ml`, `volume_ml`, `erreur_pct`.

Un deuxième échec est plus radical : pour `prostate_42`, la méthode A avec initialisation automatique produit un masque vide. Dice = 0, erreur signée = −100 %, et les distances HD et HD95 sont indéfinies. C’est pour cela que les moyennes HD et HD95 de cette combinaison portent sur 6 patients et non sur 7.

Ces échecs montrent que les petites prostates sont souvent surestimées, que les très grosses prostates sont sous-estimées, et que l’initialisation automatique est le maillon fragile. »

---

## 4:20–5:00 — Limites, éthique et répartition du travail

« Pour finir, trois messages.

Premièrement, le prototype est **pédagogique** et **non destiné à un usage clinique**. Les données sont sous licence CC BY-SA 4.0 et viennent du Medical Segmentation Decathlon d’Antonelli et al., 2022.

Deuxièmement, il reste des limites : anisotropicité des voxels, petit effectif, dépendance à l’initialisation, et limites manuelles qui peuvent tronquer la glande. Sur les 4 cas de développement, 10,46 % à 27,92 % de la référence est hors des limites manuelles (`results/version_2/couverture.csv`).

Troisièmement, le travail est réparti ainsi : **SGHOUSSI Mohamed Amine** sur la branche `unet` pour le U-Net MONAI ; **Amine** pour la fin de la phase 2 et la phase 3, terminée sur `phase3-volumes` ; **HAIDA Mouad** sur la branche `rapport` pour l’introduction, le contexte, les données, l’éthique et ce pitch.

Merci. »

---

## Annexe — Aide-mémoire

| Élément | Valeur | Source |
|---|---|---|
| Cas annotés | 32 | `results/references.csv` (32 lignes) |
| Évaluations | 78 | `results/evaluation_28/bilan_v2.csv` (78 lignes, 32 patients) |
| Développement / appariés / automatiques | 4 / 7 / 21 | `results/evaluation_28/repartition_42.json` |
| TZ absente | `prostate_18`, `prostate_32` | `results/references.csv`, colonne `annotation` |
| Pas x-y / pas z | 0,60–0,75 mm / 3,00–4,00 mm | `results/references.csv`, colonnes `pas_x_mm`, `pas_y_mm`, `pas_z_mm` |
| Anisotropie | 4,00–6,67 | `results/references.csv`, colonne `anisotropie` |
| Volume de référence | 16,03–315,40 mL | `results/references.csv`, colonne `prostate_ml` |
| Dice manuel A / B (7 appariés) | 0,750 / 0,745 | `bilan_v2.csv`, `Comparaison (7)`, `manuelle`, `dice` |
| Dice automatique A / B (7 appariés) | 0,594 / 0,666 | `bilan_v2.csv`, `Comparaison (7)`, `automatique`, `dice` |
| Erreur absolue manuelle A / B | 24,39 % / 20,01 % | `bilan_v2.csv`, `Comparaison (7)`, `manuelle`, `erreur_absolue_pct` |
| Erreur absolue automatique A / B | 60,81 % / 65,18 % | `bilan_v2.csv`, `Comparaison (7)`, `automatique`, `erreur_absolue_pct` |
| `prostate_07` : référence | 16,03 mL | `bilan_v2.csv`, `reference_ml` |
| `prostate_07` : auto A / B | 51,81 mL (+223,19 %) / 62,15 mL (+287,72 %) | `bilan_v2.csv`, `volume_ml`, `erreur_pct` |
| `prostate_42` : auto A | masque vide, Dice 0, −100 %, HD `ND` | `bilan_v2.csv`, `prediction_vide`, `dice`, `erreur_pct` |
| Référence hors limites manuelles | 10,46 %–27,92 % | `results/version_2/couverture.csv`, colonne `reference_hors_limites_pct` |
| Phase 3 : biais ellipsoïde − voxels (expert, n=32) | −1,57 mL ; limites −22,81 à +19,68 mL | `results/phase3/statistiques.csv`, `biais_ml`, `limite_basse_ml`, `limite_haute_ml` |
| Phase 3 : ellipsoïde du masque segmenté − volume segmenté (Auto 21, A/B) | −12,80 mL (p Holm 0,00748) / −22,16 mL (p Holm 0,000214) | `results/phase3/statistiques.csv`, `biais_ml`, `p_holm_secondaire` |
| Phase 3 : anisotropie expert, variation ellipsoïde | 1,49 % (isotrope) ; 4,96 % (×2) ; 7,51 % (×3) | `results/phase3/anisotropie_moyenne.csv`, `variation_abs_pct_ellipsoide` |
| Phase 4 | **À COMPLÉTER** | — |
