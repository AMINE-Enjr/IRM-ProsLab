> Document préparatoire de HAIDA Mouad. Les statuts sont ceux du jalon initial. Voir le [rapport final](remise/Rapport_final.pdf).

# IRM-ProsLab — Rapport sur la segmentation et la volumétrie prostatique

**Mini-projet de traitement d’images médicales**  
**Membre 2 — branche `rapport` : HAIDA Mouad**
**Équipe : SGHOUSSI Mohamed Amine (branche `unet`), HAIDA Mouad (branche `rapport`), Amine (phase 2 et phase 3)**

> **Statut du document.** Ce rapport utilise uniquement des valeurs présentes dans les fichiers du dépôt ou recalculées directement depuis ces fichiers. Les résultats de la phase 3 sont disponibles dans `results/phase3/` et intégrés à la section 8. Les résultats de la phase 4 (U-Net MONAI) ne sont pas encore disponibles : ils sont signalés par **À COMPLÉTER**. Les mesures manuelles de la phase 3 restent aussi **À COMPLÉTER**. Les moyennes recalculées dans ce rapport sont des moyennes arithmétiques simples des colonnes indiquées, sans arrondi avant le calcul.

---

## 1. Introduction et problématique

La prostate est une glande de l’appareil reproducteur masculin située sous la vessie. L’IRM multiparamétrique est utilisée pour l’explorer, notamment pour la détection du cancer de la prostate. La segmentation de la prostate sur l’IRM consiste à délimiter la glande sur chaque coupe, puis à reconstruire un volume en trois dimensions.

La question centrale du projet est la suivante :

> **Le volume segmenté diffère-t-il de l’estimation par ellipsoïde ? Une segmentation automatique permet-elle une mesure suffisamment précise ?**

Pour répondre à cette question, le projet est organisé en quatre phases :

1. **Phase 1** : établir les références, décrire les données et calculer les volumes de référence.
2. **Phase 2** : développer et évaluer deux méthodes de segmentation classique, avec une initialisation manuelle ou automatique.
3. **Phase 3** : comparer le volume par comptage des voxels à l’estimation par ellipsoïde, avec analyses de Bland-Altman, tests statistiques et étude de l’anisotropie (travail d’Amine, section 8).
4. **Phase 4** : développer une segmentation par intelligence artificielle avec MONAI et U-Net. **Statut : À COMPLÉTER** (travail de SGHOUSSI Mohamed Amine, branche `unet`).

Le présent rapport couvre l’introduction, le contexte médical, les données, la méthode d’évaluation, les résultats vérifiés de la phase 2, les résultats de la phase 3 (section 8), les limites, l’éthique et le pitch de 5 minutes.

---

## 2. Contexte médical

### 2.1. Anatomie et zones de la prostate

En IRM, la prostate est souvent décrite avec deux zones principales :

- la **zone périphérique (PZ)**, en arrière et côté latéral de la glande ;
- la **zone transitionnelle (TZ)**, autour de l’urètre, qui augmente souvent de volume avec l’âge dans l’hyperplasie bénigne de la prostate.

La zone périphérique est le site le plus fréquent des cancers de la prostate. La zone transitionnelle est le siège principal de l’hyperplasie bénigne. Cette distinction anatomique justifie une annotation en deux classes, PZ et TZ, en plus de la prostate entière.

### 2.2. IRM T2 et ADC

Les données du projet contiennent deux canaux par patient :

- **T2** (canal 0) : image anatomique qui montre bien les contours de la prostate et des zones ;
- **ADC** (canal 1) : carte apparente du coefficient de diffusion, calculée à partir de l’IRM de diffusion. Elle aide à caractériser les tissus.

La combinaison T2 + ADC est courante en IRM multiparamétrique de la prostate. Le système PI-RADS v2.1 décrit l’usage de ces séquences pour l’interprétation et recommande aussi de rapporter le volume prostatique mesuré en IRM [1].

### 2.3. Intérêt de la mesure du volume prostatique

La mesure du volume prostatique a plusieurs usages :

- **Évaluer une hypertrophie bénigne** et suivre son évolution ;
- **Calculer la densité de PSA** : PSA sérique divisé par le volume prostatique. Les recommandations européennes sur le cancer de la prostate utilisent la densité de PSA dans la décision de biopsie, notamment avec des seuils autour de 0,10 à 0,15 ng/mL/cm³ [2] ;
- **Aider à la planification** de certains traitements et à la caractérisation de la taille de la glande.

Une erreur de volume peut donc changer l’interprétation de la densité de PSA. C’est pourquoi la comparaison entre méthodes de mesure est importante.

### 2.4. Principe de l’approximation par ellipsoïde

En pratique courante, le volume de la prostate est souvent estimé en assimilant la glande à un ellipsoïde. On mesure trois diamètres orthogonaux, généralement sur l’IRM T2 :

- **L** : diamètre longitudinal ou craniocaudal ;
- **W** : diamètre transverse ;
- **H** : diamètre antéro-postérieur.

La formule du volume de l’ellipsoïde est :

\[
V_{\text{ellipsoïde}} = \frac{\pi}{6} \times L \times W \times H \approx 0{,}52 \times L \times W \times H
\]

avec les diamètres en cm et le volume en cm³ (soit en mL). Cette formule est classique en échographie prostatique [3] et elle est aussi citée pour l’IRM dans PI-RADS v2.1 [1].

**Limite de principe.** L’ellipsoïde suppose une forme régulière. Or la prostate est souvent irrégulière, surtout en cas d’hyperplasie bénigne ou de volume important. L’approximation peut donc surestimer ou sous-estimer le volume réel. La segmentation voxel par voxel, elle, peut suivre une forme irrégulière, mais elle dépend de la qualité de l’image et du contour obtenu.

### 2.5. Volume par comptage des voxels

Dans le projet, le volume d’un masque binaire est calculé par la formule :

\[
V_{\text{voxels}} = \frac{N \times dx \times dy \times dz}{1000} \text{ (mL)}
\]

où \(N\) est le nombre de voxels positifs, \(dx, dy, dz\) sont les espacements en millimètres, et 1000 convertit les mm³ en mL. Cette formule est dans `src/volumes.py`. Les colonnes `PZ_ml`, `TZ_ml` et `prostate_ml` de `results/references.csv` suivent ce principe : les étiquettes 1 et 2 comptent pour PZ et TZ, et le total compte tous les voxels positifs.

**Phase 3.** La comparaison directe entre le volume par comptage des voxels et le volume par ellipsoïde, avec les espacements propres à chaque patient, est présentée en section 8 (résultats dans `results/phase3/`). La confrontation avec des mesures manuelles indépendantes reste **À COMPLÉTER**.

---

## 3. Données

### 3.1. Source et licence

Les données proviennent de la tâche 05 « Prostate » du **Medical Segmentation Decathlon** [4], téléchargée séparément du dépôt. Le dépôt ne contient ni les IRM brutes, ni les masques complets. Seuls les tableaux, figures et textes nécessaires au rapport sont versionnés.

Les données et les illustrations dérivées sont sous licence **CC BY-SA 4.0**. Les illustrations ajoutent des coupes et des superpositions colorées aux données originales.

### 3.2. Contenu du jeu de données

Le jeu contient 32 cas annotés dans `dataset.json` (partie `training`). Chaque cas possède :

- une image NIfTI à **deux canaux** : T2 puis ADC ;
- un masque de référence avec le fond (0), la zone périphérique PZ (1) et la zone transitionnelle TZ (2).

Les images `imagesTs` ne sont pas utilisées pour l’évaluation. Les fichiers commençant par `._` sont ignorés.

Le tableau `results/references.csv` décrit les 32 cas. Les valeurs suivantes en sont issues :

| Caractéristique | Valeur observée | Source (`results/references.csv`) |
|---|---|---|
| Nombre de cas | 32 | 32 lignes, colonne `cas` |
| Orientation | RAS pour les 32 cas | colonne `orientation` |
| Dimensions dans le plan | 256 × 256 à 384 × 384 | colonne `dimensions` |
| Nombre de coupes | 11 à 24 | colonne `dimensions` |
| Pas en x et y | 0,60 à 0,75 mm | colonnes `pas_x_mm`, `pas_y_mm` |
| Pas en z | 3,00 à 4,00 mm | colonne `pas_z_mm` |
| Anisotropie (pas max / pas min) | 4,00 à 6,67 | colonne `anisotropie` |
| Annotations en deux zones | 30 cas | colonne `annotation` |
| Annotations avec TZ absente | 2 cas : `prostate_18`, `prostate_32` | colonne `annotation` |

Les voxels ne sont donc pas isotropes : l’écart entre le pas dans le plan et le pas entre coupes est d’un facteur 4 à 6,7. Cela explique les bandes visibles sur certaines vues et doit être pris en compte dans toute mesure de distance ou de volume.

### 3.3. Volumes de référence

Pour les 32 cas, `prostate_ml` varie de 16,03 mL à 315,40 mL, avec une moyenne de 74,32 mL (source : `results/references.csv`, colonne `prostate_ml`, 32 valeurs). Le cas `prostate_16` est le plus volumineux avec 315,40 mL. Le cas `prostate_07` est le plus petit avec 16,03 mL.

### 3.4. Les deux cas sans TZ distincte

Pour `prostate_18` et `prostate_32`, le masque ne contient pas d’étiquette TZ distincte :

| Cas | Annotation | PZ (mL) | TZ (mL) | Prostate (mL) | Dimensions | Pas x / z (mm) |
|---|---|---:|---:|---:|---|---|
| `prostate_18` | TZ absente | 101,62 | 0,00 | 101,62 | 256×256×18×2 | 0,75 / 4,00 |
| `prostate_32` | TZ absente | 36,12 | 0,00 | 36,12 | 320×320×20×2 | 0,625 / 3,60 |

Source : `results/references.csv`, colonnes `annotation`, `PZ_ml`, `TZ_ml`, `prostate_ml`, `dimensions`, `pas_x_mm`, `pas_z_mm`, lignes `prostate_18` et `prostate_32`.

**Interprétation.** « TZ absente » signifie que l’étiquette TZ manque dans l’annotation. Cela ne veut pas dire que la zone transitionnelle n’existe pas anatomiquement. La zone étiquetée PZ couvre ici toute la prostate. Ces deux cas restent inclus dans l’évaluation de la **prostate entière**, mais ils sont exclus de l’**évaluation par zone** (`results/evaluation_28/cohorte.csv`, colonne `évaluation_par_zone` = `non`). Après exclusion, 26 cas sur 28 sont admissibles à l’évaluation par zone. Toute conclusion sur PZ et TZ doit donc être limitée aux 26 cas admissibles.

---

## 4. Méthodes

### 4.1. Phase 1 — références

La phase 1 lit les paires image/masque, vérifie la grille, l’orientation et les espacements, puis calcule les volumes de référence. Les colonnes `PZ_ml`, `TZ_ml` et `prostate_ml` de `results/references.csv` servent de référence volumétrique.

### 4.2. Phase 2 — segmentation classique, version 2 figée

La version 2 est la version retenue pour l’évaluation finale de la phase 2. Ses réglages sont figés dans `results/version_2/parametres_figes/reglages.json`. Les méthodes comparées sont :

- **Méthode A — croissance de région** : depuis un germe, la région grandit vers les voisins qui partagent une face, si les intensités des deux canaux restent proches de leur médiane locale ;
- **Méthode B — contour actif géodésique morphologique** : une sphère initiale grandit pendant 24 itérations, guidée par les gradients et les écarts d’intensité.

Les deux méthodes utilisent les mêmes prétraitements (normalisation, variante N4 pour la T2, filtre médian ou diffusion anisotrope) et une même enveloppe de limites autour du germe. La version 2 ajoute des **limites manuelles** (rectangle et coupes de début/fin) pour réduire les fuites. Les détails expérimentaux complets sont dans `README_Python.md`.

### 4.3. Initialisation manuelle et initialisation automatique

Deux modes d’initialisation sont comparés :

- **Initialisation manuelle** : l’opérateur clique un germe, trace un rectangle et fixe les coupes de début et de fin ;
- **Initialisation automatique** : la règle estime la position et la taille de la boîte à partir des exemples manuels disponibles, puis cherche un point central dont le signal T2/ADC est proche des exemples. Aucun masque expert n’entre dans cette estimation.

Pour chacun des 7 cas appariés, l’initialisation automatique utilise seulement les 6 autres exemples manuels. Pour les 21 autres cas, elle utilise les 7 exemples manuels.

### 4.4. Métriques

Pour chaque prédiction, le masque est comparé à la référence sur la grille native :

- **Dice 3D** : \(2|A \cap B| / (|A| + |B|)\). Plus il est proche de 1, meilleur est le recouvrement ;
- **Erreur signée (%)** : \(100 \times (V_{\text{prédit}} - V_{\text{expert}}) / V_{\text{expert}}\). Une valeur positive indique une surestimation, une valeur négative une sous-estimation ;
- **Erreur absolue (%)** : valeur absolue de l’erreur signée ;
- **HD (mm)** : distance de Hausdorff symétrique entre les surfaces ;
- **HD95 (mm)** : maximum des percentiles 95 des distances symétriques entre surfaces.

Lorsqu’une surface est vide, HD et HD95 sont indéfinies (`ND`). La référence est l’union des deux zones pour l’évaluation de la prostate entière.

### 4.5. Phase 3 — volumétrie et accord des méthodes ; Phase 4 — à compléter

- **Phase 3** : pour chaque masque (expert ou segmenté), le volume par comptage des voxels est comparé au volume estimé par l’ellipsoïde calculé sur ce même masque. Les écarts sont analysés par la méthode de Bland-Altman (biais moyen, limites d’accord à 95 %, intervalle de confiance à 95 % du biais), avec tests appariés de Student et de Wilcoxon (bilatéraux). Les p-values de Wilcoxon des comparaisons secondaires sont corrigées par la méthode de Holm. La phase 3 comprend aussi une simulation d’anisotropie (grille isotrope de 1 mm et coupes épaisses) et une analyse par tiers de hauteur (apex, milieu, base). Détails et résultats : section 8, fichiers de `results/phase3/`.
- **Phase 4 (À COMPLÉTER)** : U-Net 2D avec MONAI, deux canaux en entrée (T2 puis ADC), trois classes en sortie (fond, PZ, TZ), cinq plis par patient avec la graine 42. Les résultats ne sont pas encore disponibles dans ce dépôt.

---

## 5. Protocole d’évaluation et groupes de patients

Le tableau `results/evaluation_28/bilan_v2.csv` contient **78 lignes d’évaluation** pour **32 patients distincts** (colonnes `cas` et `groupe`). Les 78 lignes ne représentent pas 78 patients : un même patient peut être évalué plusieurs fois, avec deux méthodes et/ou deux initialisations.

| Groupe | Patients | Initialisation | Nombre de lignes | Rôle |
|---|---|---:|---:|---|
| Développement (4) | `prostate_00`, `01`, `02`, `41` | manuelle | 8 (4 patients × 2 méthodes) | Réglage des méthodes et des paramètres ; **pas** une évaluation indépendante |
| Comparaison (7) | `prostate_06`, `07`, `21`, `24`, `31`, `34`, `42` | manuelle **et** automatique | 28 (7 × 2 méthodes × 2 initialisations) | Comparaison appariée : chaque patient est évalué deux fois |
| Automatique (21) | les 21 autres cas | automatique | 42 (21 × 2 méthodes) | Évaluation automatique seule, sur des cas non utilisés pour le réglage manuel |

Sources : `results/evaluation_28/bilan_v2.csv` (colonnes `groupe`, `initialisation`, `cas`, `methode`), `results/evaluation_28/repartition_42.json` (tirage avec la graine 42), `results/evaluation_28/cohorte.csv` (colonnes `prostate_entière`, `évaluation_par_zone`).

**Effectifs utiles :**

- Prostate entière : 4 cas de développement + 7 cas appariés + 21 cas automatiques = 32 patients ; 28 cas hors développement.
- Évaluation par zone : 26 cas admissibles hors développement (les 28 cas hors développement moins `prostate_18` et `prostate_32`).
- Les résultats par zone PZ/TZ ne figurent pas dans `bilan_v2.csv` : **À COMPLÉTER**.

**Pourquoi séparer ces groupes ?** Les 4 cas de développement ont servi à choisir les filtres et les réglages. Leurs scores ne mesurent donc pas la performance sur de nouveaux patients. Les 7 cas appariés permettent de comparer l’initialisation manuelle et l’initialisation automatique sur les **mêmes** patients. Les 21 cas automatiques mesurent l’initialisation automatique sur d’autres patients, sans passage manuel.

---

## 6. Résultats de la phase 2

### 6.1. Résultats principaux par groupe

Le tableau suivant donne les moyennes arithmétiques par groupe, initialisation et méthode. Elles sont recalculées directement depuis `results/evaluation_28/bilan_v2.csv` (séparateur `;`, virgule décimale). Les valeurs `ND` sont exclues du calcul et l’effectif est indiqué quand il diffère du nombre de patients.

| Groupe | Initialisation | Méthode | n | Dice moyen | Erreur signée moyenne (%) | Erreur absolue moyenne (%) | HD moyenne (mm) | HD95 moyenne (mm) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Développement (4) | manuelle | A | 4 | 0,734 | −12,12 | 23,01 | 14,94 | 11,31 |
| Développement (4) | manuelle | B | 4 | 0,719 | +0,17 | 19,41 | 13,78 | 11,57 |
| Comparaison (7) | manuelle | A | 7 | 0,750 | +4,09 | 24,39 | 13,65 | 8,56 |
| Comparaison (7) | manuelle | B | 7 | 0,745 | +15,62 | 20,01 | 13,22 | 8,76 |
| Comparaison (7) | automatique | A | 7 | 0,594 | +16,22 | 60,81 | 17,29 (n=6) | 12,92 (n=6) |
| Comparaison (7) | automatique | B | 7 | 0,666 | +44,13 | 65,18 | 18,09 | 13,65 |
| Automatique (21) | automatique | A | 21 | 0,663 | −2,22 | 33,82 | 17,25 | 12,18 |
| Automatique (21) | automatique | B | 21 | 0,676 | +18,00 | 43,64 | 16,56 | 12,57 |

**Source de chaque colonne :** `results/evaluation_28/bilan_v2.csv`, groupe et initialisation et méthode indiqués, colonnes `dice`, `erreur_pct`, `erreur_absolue_pct`, `HD_mm`, `HD95_mm`. Moyennes arithmétiques sur les lignes du groupe, `ND` exclus. Pour `Comparaison (7)` / `automatique` / `A`, HD et HD95 portent sur 6 patients à cause du masque vide de `prostate_42`.

**Lecture.** Sur les 7 patients appariés, l’initialisation manuelle donne un Dice moyen de 0,750 (A) et 0,745 (B), contre 0,594 (A) et 0,666 (B) avec l’initialisation automatique. L’erreur absolue moyenne passe de 24,39 % à 60,81 % pour A, et de 20,01 % à 65,18 % pour B. L’initialisation automatique dégrade donc nettement les résultats sur ces 7 patients. Sur les 21 autres patients en initialisation automatique, le Dice moyen est de 0,663 (A) et 0,676 (B), avec une erreur absolue moyenne de 33,82 % et 43,64 %.

### 6.2. Effet des limites manuelles : version 1 contre version 2

La comparaison version 1 / version 2 est disponible uniquement pour les 4 cas de développement (`results/comparaison_versions.csv`, 8 lignes : 4 cas × 2 méthodes). Les moyennes suivantes sont recalculées par méthode :

| Méthode | Dice V1 | Dice V2 | Erreur signée V1 (%) | Erreur signée V2 (%) | Erreur absolue V1 (%) | Erreur absolue V2 (%) |
|---|---:|---:|---:|---:|---:|---:|
| A | 0,722 | 0,734 | +28,45 | −12,12 | 31,88 | 23,01 |
| B | 0,689 | 0,719 | +66,34 | +0,17 | 66,34 | 19,41 |

**Source :** `results/comparaison_versions.csv`, colonnes `dice_v1`, `dice_v2`, `erreur_pct_v1`, `erreur_pct_v2`, `erreur_absolue_pct_v1`, `erreur_absolue_pct_v2`, filtrées sur `methode` = A ou B, moyenne sur 4 cas.

L’ajout des limites manuelles réduit fortement la surestimation de la version 1 sur ces 4 cas. Cela reste un résultat de développement, obtenu sur les cas qui ont servi au réglage.

### 6.3. Couverture des limites manuelles

Le tableau `results/version_2/couverture.csv` indique la part de la référence qui se trouve hors des limites manuelles :

| Cas | Première coupe | Dernière coupe | Référence hors limites (%) |
|---|---:|---:|---:|
| `prostate_00` | 5 | 12 | 27,92 |
| `prostate_01` | 7 | 15 | 17,54 |
| `prostate_02` | 7 | 21 | 23,91 |
| `prostate_41` | 2 | 14 | 10,46 |

**Source :** `results/version_2/couverture.csv`, colonnes `premiere`, `derniere`, `reference_hors_limites_pct`. Ces pourcentages sont recalculés à partir de la colonne, sans arrondi avant le calcul.

Une partie de la référence est donc hors des limites manuelles, de 10,46 % à 27,92 %. Les limites manuelles peuvent améliorer la version 2 en réduisant les fuites, mais elles peuvent aussi tronquer une partie de la glande. C’est une limite expérimentale à discuter.

### 6.4. Figures de synthèse

Les figures suivantes sont générées par `python -m src.figures_bilan` à partir de `results/evaluation_28/bilan_v2.csv` et des masques enregistrés :

- [Synthèse par groupe et par méthode](../results/evaluation_28/figures/synthese.png) — moyennes du Dice 3D, de l’erreur absolue, de HD et de HD95 pour les 4 groupes.
- [Comparaison appariée des 7 patients](../results/evaluation_28/figures/sept_apparies.png) — effet de l’initialisation manuelle contre automatique, pour chaque patient, méthode A et méthode B.
- [Échecs — Dice 3D minimal](../results/evaluation_28/figures/echecs_dice.png) — coupe T2 avec le plus de pixels mal classés pour le pire cas de chaque groupe.
- [Échecs — erreur absolue maximale](../results/evaluation_28/figures/echecs_erreur_absolue_pct.png) — même principe pour la plus grande erreur absolue de volume.

![Synthèse des moyennes par groupe et par méthode](../results/evaluation_28/figures/synthese.png)

![Effet du choix de l'initialisation sur les sept patients appariés](../results/evaluation_28/figures/sept_apparies.png)

---

## 7. Échecs illustrés

### 7.1. Surestimation d’une petite prostate : `prostate_07`

`prostate_07` a un volume de référence de 16,03 mL. Toutes les méthodes le surestiment fortement :

| Initialisation | Méthode | Volume prédit (mL) | Erreur signée (%) | Dice |
|---|---|---:|---:|---:|
| manuelle | A | 32,01 | +99,68 | 0,614 |
| manuelle | B | 34,18 | +113,20 | 0,592 |
| automatique | A | 51,81 | +223,19 | 0,434 |
| automatique | B | 62,15 | +287,72 | 0,380 |

**Source :** `results/evaluation_28/bilan_v2.csv`, groupe `Comparaison (7)`, cas `prostate_07`, colonnes `reference_ml`, `volume_ml`, `erreur_pct`, `dice`. Le volume de référence est la colonne `reference_ml` (16,029843 mL).

Avec l’initialisation automatique, la surestimation dépasse 220 %. Ce cas illustre la difficulté des petites glandes : la règle automatique, qui suppose une géométrie proche des exemples, produit une boîte trop grande.

### 7.2. Masque vide : `prostate_42`, méthode A automatique

Pour `prostate_42`, la méthode A avec initialisation automatique produit un masque vide :

- Dice = 0,000 ;
- volume prédit = 0,00 mL pour une référence de 89,32 mL ;
- erreur signée = −100,00 % ;
- HD et HD95 = `ND` (indéfinies) ;
- colonne `prediction_vide` = `oui`.

**Source :** `results/evaluation_28/bilan_v2.csv`, groupe `Comparaison (7)`, initialisation `automatique`, méthode `A`, cas `prostate_42`, colonnes `dice`, `volume_ml`, `reference_ml`, `erreur_pct`, `HD_mm`, `HD95_mm`, `prediction_vide`.

À cause de cette ligne, les moyennes HD et HD95 de `Comparaison (7)` / `automatique` / `A` portent sur 6 patients et non sur 7. Ce point est conforme à l’avertissement de `TACHES.md`. Avec la méthode B et la même initialisation, le Dice est de 0,606 et l’erreur signée de −47,10 % (même source, méthode `B`). Avec l’initialisation manuelle, la méthode A obtient un Dice de 0,826 et une erreur de −15,57 % (même source, initialisation `manuelle`).

### 7.3. Sous-estimation des grosses prostates : `prostate_16` et `prostate_38`

Les deux plus grandes prostates de la cohorte sont fortement sous-estimées par l’initialisation automatique :

| Cas | Référence (mL) | Méthode A : volume (mL), erreur, Dice | Méthode B : volume (mL), erreur, Dice |
|---|---:|---|---|
| `prostate_16` | 315,40 | 88,26 ; −72,02 % ; 0,437 | 89,83 ; −71,52 % ; 0,443 |
| `prostate_38` | 202,35 | 58,06 ; −71,31 % ; 0,436 | 67,24 ; −66,77 % ; 0,480 |

**Source :** `results/evaluation_28/bilan_v2.csv`, groupe `Automatique (21)`, initialisation `automatique`, cas `prostate_16` et `prostate_38`, colonnes `reference_ml`, `volume_ml`, `erreur_pct`, `dice`, méthodes `A` et `B`.

Les valeurs de Dice inférieures à 0,5 et les erreurs de −66,77 % à −72,02 % montrent que l’initialisation automatique et les limites fixes ne couvrent pas les très grosses prostates.

### 7.4. Surestimation de petites et moyennes prostates : `prostate_13` et `prostate_46`

| Cas | Référence (mL) | Méthode A : volume (mL), erreur, Dice | Méthode B : volume (mL), erreur, Dice |
|---|---:|---|---|
| `prostate_13` | 33,60 | 66,68 ; +98,46 % ; 0,635 | 80,55 ; +139,75 % ; 0,576 |
| `prostate_46` | 35,06 | 61,15 ; +74,40 % ; 0,628 | 73,50 ; +109,61 % ; 0,596 |

**Source :** `results/evaluation_28/bilan_v2.csv`, groupe `Automatique (21)`, initialisation `automatique`, cas `prostate_13` et `prostate_46`, colonnes `reference_ml`, `volume_ml`, `erreur_pct`, `dice`, méthodes `A` et `B`.

### 7.5. Cas sans TZ distincte : `prostate_18` et `prostate_32`

| Cas | Méthode | Volume prédit (mL) | Référence (mL) | Erreur signée (%) | Dice |
|---|---|---:|---:|---:|---:|
| `prostate_18` | A | 44,55 | 101,62 | −56,16 | 0,560 |
| `prostate_18` | B | 58,09 | 101,62 | −42,84 | 0,644 |
| `prostate_32` | A | 38,60 | 36,12 | +6,85 | 0,681 |
| `prostate_32` | B | 47,39 | 36,12 | +31,18 | 0,650 |

**Source :** `results/evaluation_28/bilan_v2.csv`, groupe `Automatique (21)`, initialisation `automatique`, cas `prostate_18` et `prostate_32`, colonnes `volume_ml`, `reference_ml`, `erreur_pct`, `dice`, méthodes `A` et `B`.

Ces deux cas restent dans l’évaluation de la prostate entière. Ils sont exclus de l’évaluation par zone (`cohorte.csv`, colonne `évaluation_par_zone` = `non`). Leurs résultats ne disent rien sur la qualité de la segmentation PZ/TZ.

### 7.6. Synthèse des échecs

Les échecs ne sont pas limités à quelques cas isolés :

- sur `Comparaison (7)` / `automatique` / `A`, l’erreur absolue moyenne est de 60,81 % et le Dice moyen de 0,594 ;
- sur `Automatique (21)` / `automatique` / `B`, l’erreur absolue moyenne est de 43,64 % ;
- sur `Comparaison (7)` / `manuelle`, le Dice moyen est meilleur (0,750 pour A, 0,745 pour B), mais l’erreur absolue moyenne reste de 24,39 % et 20,01 %.

**Source :** `results/evaluation_28/bilan_v2.csv`, colonnes `dice` et `erreur_absolue_pct`, groupes, initialisations et méthodes indiqués dans le tableau de la section 6.1.

---

## 8. Résultats de la phase 3 — volumétrie : comptage des voxels et ellipsoïde

### 8.1. Méthode de la phase 3

La phase 3 (Amine, branche `phase3-volumes`) compare, pour chaque masque, deux estimations du volume :

- le **volume par comptage des voxels** (`voxels_ml`) : nombre de voxels positifs multiplié par le volume d’un voxel (`pas_x × pas_y × pas_z`), divisé par 1000 ;
- le **volume par ellipsoïde** (`ellipsoide_ml`) : formule π/6 × L × W × H / 1000. Les diamètres L et W sont mesurés sur la coupe axiale de plus grande aire du masque (bords externes des voxels), et H vaut le nombre de coupes occupées multiplié par le pas en Z.

Le fichier `results/phase3/volumes.csv` contient **110 lignes** : 32 masques experts et 78 masques segmentés (les 78 évaluations de la phase 2). Le fichier `results/phase3/statistiques.csv` donne, par comparaison, le biais moyen, l’écart-type des différences, les limites d’accord de Bland-Altman à 95 %, l’intervalle de confiance à 95 % du biais, la médiane des différences, l’erreur absolue moyenne, le test t de Student apparié, le test de Wilcoxon apparié exact bilatéral et la p-value secondaire corrigée par Holm (`p_holm_secondaire`). La comparaison principale (32 références expertes) est séparée des comparaisons secondaires : sa correction de Holm vaut `ND` (non définie) dans le fichier.

La **synthèse complète** est dans `results/phase3/synthese.html` (à ouvrir dans un navigateur). Les points individuels de Bland-Altman sont dans `results/phase3/paires.csv`.

> **Convention importante.** L’ellipsoïde de la phase 3 est déduit du masque (`src/geometrie.py`). Il peut différer d’une mesure manuelle lue par un opérateur sur une image. La comparaison avec des mesures manuelles indépendantes reste **À COMPLÉTER**. Le comptage des voxels du masque expert sert de référence dans les comparaisons ci-dessous.

### 8.2. Comparaison principale : ellipsoïde expert − volume expert (n = 32)

Sur les 32 masques experts, le volume moyen par ellipsoïde est de **72,75 mL** contre **74,32 mL** par comptage des voxels (source : `results/phase3/statistiques.csv`, ligne « Ellipsoïde expert − volume expert », colonnes `moyenne_1_ml` et `moyenne_2_ml` ; volumes dans `results/phase3/volumes.csv`, colonnes `voxels_ml` et `ellipsoide_ml`, groupe `Expert (32)`).

| Indicateur | Valeur | Source (`statistiques.csv`, colonne) |
|---|---:|---|
| Biais moyen (ellipsoïde − voxels) | −1,57 mL | `biais_ml` |
| Écart-type des différences | 10,84 mL | `ecart_type_ml` |
| Limites d’accord à 95 % | −22,81 à +19,68 mL | `limite_basse_ml`, `limite_haute_ml` |
| IC 95 % du biais | −5,47 à +2,34 mL | `IC95_bas_ml`, `IC95_haut_ml` |
| Médiane des différences | +1,29 mL | `mediane_diff_ml` |
| Erreur absolue moyenne | 6,93 mL | `erreur_absolue_ml` |
| Test de Student apparié | t = −0,817 ; p = 0,420 | `t`, `p_t` |
| Test de Wilcoxon exact | W = 246 ; p = 0,747 | `W`, `p_wilcoxon` |

**Lecture.** Le biais moyen est faible (−1,57 mL) et les tests ne montrent pas de différence systématique significative entre l’ellipsoïde et le comptage des voxels sur les masques experts (p = 0,420 et p = 0,747). Cela ne prouve pas l’équivalence des deux méthodes : les limites d’accord restent larges (−22,81 à +19,68 mL). Pour un même patient, l’écart peut donc dépasser 20 mL. L’absence de différence significative ne vaut pas preuve d’absence de différence, surtout avec 32 cas et de fortes valeurs extrêmes.

![Accord entre l’ellipsoïde expert et le volume expert](../results/phase3/figures/accord_expert.png)

Figure : graphique de Bland-Altman de la comparaison principale — [accord_expert.png](../results/phase3/figures/accord_expert.png).

### 8.3. Volume segmenté − volume expert

Cette comparaison mesure l’erreur de volume des segmentations de la phase 2, en mL (source : `statistiques.csv`, comparaison « Volume segmenté − volume expert »).

| Groupe | Init. | Méthode | n | Biais (mL) | Limites d’accord 95 % (mL) | p (Student) | p (Wilcoxon) | p Holm |
|---|---|---|---:|---:|---|---:|---:|---:|
| Développement (4) | manuelle | A | 4 | −8,83 | −35,66 à +18,00 | 0,287 | 0,375 | 1 |
| Développement (4) | manuelle | B | 4 | −1,55 | −28,65 à +25,56 | 0,837 | 0,875 | 1 |
| Comparaison (7) | manuelle | A | 7 | −5,71 | −27,43 à +16,01 | 0,222 | 0,219 | 1 |
| Comparaison (7) | manuelle | B | 7 | +1,39 | −15,51 à +18,30 | 0,684 | 0,688 | 1 |
| Comparaison (7) | automatique | A | 7 | −10,51 | −91,43 à +70,40 | 0,526 | 0,938 | 1 |
| Comparaison (7) | automatique | B | 7 | +4,82 | −55,92 à +65,56 | 0,695 | 0,688 | 1 |
| Automatique (21) | automatique | A | 21 | −19,98 | −138,01 à +98,06 | 0,144 | 0,320 | 1 |
| Automatique (21) | automatique | B | 21 | −9,56 | −132,19 à +113,06 | 0,492 | 0,539 | 1 |

Les biais moyens sont modérés, mais les limites d’accord sont très larges, surtout en initialisation automatique sur les 21 cas (de −138,01 à +98,06 mL pour A). Aucune comparaison n’est significative après correction de Holm (p Holm = 1 partout). Ce résultat confirme la section 6 : le problème principal est la dispersion des erreurs d’un patient à l’autre, pas un biais moyen constant.

![Accord entre le volume segmenté et le volume expert](../results/phase3/figures/accord_segmentation.png)

Figure : Bland-Altman « volume segmenté − volume expert » — [accord_segmentation.png](../results/phase3/figures/accord_segmentation.png).

### 8.4. Ellipsoïde du masque segmenté − volume segmenté

Cette comparaison applique la formule de l’ellipsoïde au masque produit par la segmentation, et la compare au comptage des voxels de ce même masque (source : `statistiques.csv`, comparaison « Ellipsoïde du masque segmenté − volume segmenté »).

| Groupe | Init. | Méthode | n | Biais (mL) | Limites d’accord 95 % (mL) | p (Wilcoxon) | p Holm |
|---|---|---|---:|---:|---|---:|---:|
| Développement (4) | manuelle | A | 4 | −11,00 | −16,39 à −5,61 | 0,125 | 1 |
| Développement (4) | manuelle | B | 4 | −17,17 | −21,12 à −13,22 | 0,125 | 1 |
| Comparaison (7) | manuelle | A | 7 | −9,06 | −25,17 à +7,05 | 0,0313 | 0,844 |
| Comparaison (7) | manuelle | B | 7 | −14,83 | −31,61 à +1,94 | 0,0313 | 0,844 |
| Comparaison (7) | automatique | A | 6* | −11,39 | −34,45 à +11,68 | 0,0938 | 1 |
| Comparaison (7) | automatique | B | 7 | −17,69 | −40,11 à +4,72 | 0,0156 | 0,469 |
| Automatique (21) | automatique | A | 21 | −12,80 | −38,15 à +12,54 | 0,000241 | 0,00748 |
| Automatique (21) | automatique | B | 21 | −22,16 | −46,38 à +2,05 | 0,00000668 | 0,000214 |

\* n = 6 : `prostate_42` est exclu (masque vide, colonne `exclus` de `statistiques.csv`).

**Lecture.** Le biais est toujours négatif : sur un masque segmenté, l’ellipsoïde donne un volume plus petit que le comptage des voxels, de −9,06 à −22,16 mL selon le groupe. Après correction de Holm, seules les deux lignes « Automatique (21) » restent significatives (p Holm = 0,00748 pour A et 0,000214 pour B). Appliquer la formule de l’ellipsoïde à un masque segmenté ne corrige donc pas l’erreur de segmentation : elle ajoute un biais négatif propre à la forme du masque.

![Accord entre l’ellipsoïde du masque segmenté et le volume segmenté](../results/phase3/figures/accord_ellipsoide_seg.png)

Figure : Bland-Altman « ellipsoïde du masque segmenté − volume segmenté » — [accord_ellipsoide_seg.png](../results/phase3/figures/accord_ellipsoide_seg.png).

### 8.5. Comparaisons croisées avec la référence experte

Deux comparaisons croisent les méthodes (source : `statistiques.csv`) :

- **Ellipsoïde expert − volume segmenté** : le biais reste modéré (par exemple −0,81 mL pour « Comparaison (7) », manuelle, B), mais les limites d’accord restent larges dès que l’initialisation est automatique (par exemple −80,74 à +115,42 mL pour « Automatique (21) », A). Aucune ligne n’est significative après Holm.
- **Ellipsoïde du masque segmenté − volume expert** : le biais est fortement négatif (par exemple −32,78 mL pour « Automatique (21) », A, avec des limites de −161,55 à +96,00 mL ; et −31,73 mL pour B). Les p-values de Wilcoxon brutes sont de 0,0239 (A) et 0,0290 (B), mais elles ne restent pas significatives après correction de Holm (0,692 et 0,812).

Ces deux comparaisons montrent que l’erreur vient surtout de la segmentation elle-même. Changer la formule de volume ne supprime pas l’erreur du contour.

![Accord entre l’ellipsoïde expert et le volume segmenté](../results/phase3/figures/accord_ellipsoide_ref_seg.png)

Figure : Bland-Altman « ellipsoïde expert − volume segmenté » — [accord_ellipsoide_ref_seg.png](../results/phase3/figures/accord_ellipsoide_ref_seg.png).

![Accord entre l’ellipsoïde du masque segmenté et le volume expert](../results/phase3/figures/accord_ellipsoide_seg_ref.png)

Figure : Bland-Altman « ellipsoïde du masque segmenté − volume expert » — [accord_ellipsoide_seg_ref.png](../results/phase3/figures/accord_ellipsoide_seg_ref.png).

### 8.6. Erreurs extrêmes de l’ellipsoïde expert

Les deux plus fortes différences de la comparaison principale concernent les deux plus grosses prostates (source : `results/phase3/paires.csv` et `results/phase3/volumes.csv`, groupe `Expert (32)`, colonnes `voxels_ml` et `ellipsoide_ml`) :

| Cas | Volume voxels (mL) | Ellipsoïde (mL) | Différence (mL) |
|---|---:|---:|---:|
| `prostate_16` | 315,40 | 276,16 | −39,24 |
| `prostate_38` | 202,35 | 171,53 | −30,82 |

L’ellipsoïde sous-estime fortement ces deux très grosses glandes, dont la forme s’écarte le plus d’un ellipsoïde régulier. Ce sont les mêmes cas que ceux déjà sous-estimés par la segmentation automatique en section 7.3.

![Erreurs extrêmes de l’ellipsoïde expert](../results/phase3/figures/extremes.png)

Figure : cas extrêmes de la comparaison principale — [extremes.png](../results/phase3/figures/extremes.png).

### 8.7. Influence de l’anisotropie

La phase 3 simule l’effet de l’espacement entre coupes : chaque masque est rééchantillonné sur une grille isotrope de 1 mm (voisin le plus proche), puis sur des grilles à coupes épaisses (1 coupe sur 2, puis 1 sur 3, avec tous les décalages possibles). Le tableau donne la **variation absolue moyenne** du volume, en % (source : `results/phase3/anisotropie_moyenne.csv`, colonnes `variation_abs_pct_voxels` et `variation_abs_pct_ellipsoide`).

| Masques | Isotrope 1 mm — voxels | Isotrope 1 mm — ellipsoïde | Pas Z × 2 — voxels | Pas Z × 2 — ellipsoïde | Pas Z × 3 — voxels | Pas Z × 3 — ellipsoïde |
|---|---:|---:|---:|---:|---:|---:|
| Expert (32) | 0,30 % | 1,49 % | 1,57 % | 4,96 % | 2,86 % | 7,51 % |

Pour tous les groupes (détail dans `anisotropie_moyenne.csv`) :

- en isotrope 1 mm, la variation du comptage des voxels reste faible (0,30 % à 1,10 % selon le groupe), celle de l’ellipsoïde est de 0,82 % à 1,73 % ;
- avec un pas Z doublé, la variation des voxels passe à 1,57 %–4,54 % et celle de l’ellipsoïde à 1,94 %–6,80 % ;
- avec un pas Z triplé, elle atteint 2,86 %–6,55 % pour les voxels et 4,01 %–9,61 % pour l’ellipsoïde.

**Lecture.** L’ellipsoïde est plus sensible à l’espacement entre coupes que le comptage des voxels, car la hauteur H dépend directement du nombre de coupes retenues. Le comptage des voxels reste la méthode la plus stable face à l’anisotropie native (pas Z de 3,00 à 4,00 mm, section 3.2). Cette étude est une simulation géométrique : elle ne crée pas l’information manquante entre les coupes réelles.

![Influence de l’anisotropie sur les volumes](../results/phase3/figures/anisotropie.png)

Figure : variation des volumes selon l’espacement simulé — [anisotropie.png](../results/phase3/figures/anisotropie.png).

### 8.8. Erreurs selon le niveau : apex, milieu, base

Chaque prostate experte est découpée en trois tiers selon son étendue en Z (appellations approximatives : apex, milieu, base). Pour chaque niveau, le Dice et les volumes en faux positifs et faux négatifs sont calculés par groupe (source : `results/phase3/niveaux_moyens.csv`, colonnes `dice`, `faux_positifs_ml`, `faux_negatifs_ml`).

Dice moyen par niveau :

| Groupe | Init. | Méthode | Apex | Milieu | Base |
|---|---|---|---:|---:|---:|
| Développement (4) | manuelle | A | 0,591 | 0,812 | 0,679 |
| Développement (4) | manuelle | B | 0,581 | 0,792 | 0,672 |
| Comparaison (7) | manuelle | A | 0,703 | 0,813 | 0,633 |
| Comparaison (7) | manuelle | B | 0,684 | 0,813 | 0,644 |
| Comparaison (7) | automatique | A | 0,559 | 0,675 | 0,504 |
| Comparaison (7) | automatique | B | 0,614 | 0,760 | 0,573 |
| Automatique (21) | automatique | A | 0,633 | 0,742 | 0,535 |
| Automatique (21) | automatique | B | 0,620 | 0,773 | 0,552 |

**Lecture.** Le milieu est toujours le niveau le mieux segmenté (Dice de 0,675 à 0,813). L’apex et la base sont plus difficiles : Dice de 0,504 à 0,703 pour l’apex, et de 0,504 à 0,679 pour la base. En initialisation automatique, les faux négatifs restent élevés à la base (par exemple 12,53 mL en moyenne pour « Automatique (21) », A ; source : `niveaux_moyens.csv`, colonne `faux_negatifs_ml`). Les extrémités de la glande, où la section devient petite, concentrent donc l’essentiel de l’erreur.

![Erreurs par niveau apex, milieu, base](../results/phase3/figures/niveaux.png)

Figure : Dice par niveau de hauteur — [niveaux.png](../results/phase3/figures/niveaux.png).

### 8.9. Bonus PSA fictif

Le fichier `results/phase3/BONUS_PSA_FICTIF.csv` calcule une **densité fictive** : un PSA fictif de 5 ng/mL est divisé par le volume de chaque prostate experte (colonnes `densite_FICTIVE_voxels_ng_ml_cm3` et `densite_FICTIVE_ellipsoide_ng_ml_cm3`). Les densités fictives vont de 0,0159 à 0,3119 ng/mL/cm³ en comptage des voxels (moyenne 0,0925), et de 0,0181 à 0,2676 ng/mL/cm³ en ellipsoïde (moyenne 0,0915).

> **Aucune valeur clinique.** Le PSA de 5 ng/mL est fictif. Ces densités servent uniquement à illustrer l’effet d’un écart de volume sur le résultat. Elles ne doivent pas être interprétées comme des valeurs médicales.

### 8.10. Limites de la phase 3

- L’ellipsoïde est mesuré sur le masque, pas lu manuellement par un opérateur : la comparaison avec des mesures manuelles indépendantes reste **À COMPLÉTER**.
- Après correction de Holm, presque aucune comparaison secondaire n’est significative. Les effectifs (4, 7 et 21 cas) et les valeurs extrêmes (`prostate_16`, `prostate_38`) limitent la puissance des tests. L’absence de significativité ne prouve pas l’équivalence.
- Les limites d’accord larges montrent que, patient par patient, l’écart entre méthodes peut être important même quand le biais moyen est faible.
- L’étude d’anisotropie est une simulation sur les masques : elle ne remplace pas une acquisition réelle à coupes épaisses.
- Les niveaux apex/milieu/base sont des tiers de l’étendue du masque expert en Z : ce sont des repères approximatifs, pas des limites anatomiques expertes.

---
## 9. Limites générales

1. **Anisotropie.** Les coupes sont espacées de 3,00 à 4,00 mm contre 0,60 à 0,75 mm dans le plan (`references.csv`). L’interpolation sur une grille de 1,5 mm ne crée pas l’information manquante entre les coupes.
2. **Petit effectif.** 32 cas annotés au total, dont 4 cas de développement, 7 cas appariés et 21 cas automatiques. Les moyennes ont une précision limitée.
3. **Dépendance à l’initialisation.** Le passage de l’initialisation manuelle à l’initialisation automatique dégrade le Dice moyen sur les 7 patients appariés (0,750 → 0,594 pour A ; 0,745 → 0,666 pour B ; source : `bilan_v2.csv`).
4. **Limites manuelles fixes.** L’enveloppe et les limites manuelles peuvent tronquer la glande : 10,46 % à 27,92 % de la référence est hors des limites manuelles sur les 4 cas de développement (`couverture.csv`).
5. **Deux cas sans TZ distincte.** `prostate_18` et `prostate_32` ne permettent pas d’évaluer PZ et TZ (`cohorte.csv`, `references.csv`).
6. **Absence de validation clinique.** Le prototype est pédagogique. Aucun résultat ne doit être utilisé pour un diagnostic ou une décision de traitement.
7. **Limites de la phase 3.** L’ellipsoïde est mesuré sur le masque et non lu manuellement (**À COMPLÉTER**) ; les effectifs sont faibles ; après correction de Holm, presque aucune comparaison secondaire n’est significative, ce qui ne prouve pas l’équivalence (section 8.10).
8. **Phase 4 non réalisée.** Les résultats de la segmentation par U-Net et par zone PZ/TZ sont **À COMPLÉTER**.

---

## 10. Éthique, données et attribution

- **Prototype pédagogique.** Ce projet est un travail universitaire. Il n’est **pas destiné à un usage clinique**.
- **Données publiques.** Les IRM proviennent de la tâche 05 Prostate du Medical Segmentation Decathlon [4]. Les données brutes, les volumes segmentés complets et les éventuels fichiers privés ne sont pas publiés dans le dépôt. Aucune donnée identifiante n’est présente.
- **Licence.** Les données et les illustrations dérivées sont sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les illustrations du dépôt ajoutent des coupes et des superpositions colorées aux données originales.
- **Citation obligatoire.** Antonelli et al., « The Medical Segmentation Decathlon », *Nature Communications*, 2022, DOI [10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9).
- **PSA fictif (phase 3).** Le fichier `results/phase3/BONUS_PSA_FICTIF.csv` utilise un PSA fictif de 5 ng/mL. Ces densités sont des illustrations pédagogiques, sans valeur clinique (section 8.9).
- **Bonnes pratiques.** Le masque expert n’initialise jamais la segmentation classique. `imagesTs` n’est pas utilisé pour l’évaluation. Les fichiers commençant par `._` sont ignorés. Les paramètres figés de la version 2 ne sont pas modifiés.

### 10.1. Déclaration d’usage de l’IA générative

- **Codex** a aidé à écrire, tester et documenter le code et la documentation du projet (voir `README_Python.md`).
- **Ce rapport** a été rédigé avec l’aide d’un assistant d’IA (Freebuff) à partir des fichiers du dépôt. Les chiffres ont été recalculés depuis les CSV et relus par l’équipe. **HAIDA Mouad reste responsable de la validation finale du texte.**
- **Claude** : usage à confirmer par l’équipe — **À COMPLÉTER**.

---

## 11. Répartition du travail

| Membre | Branche | Travail |
|---|---|---|
| **SGHOUSSI Mohamed Amine** | `unet` | Phase 4 : segmentation par intelligence artificielle avec MONAI et U-Net. Résultats **À COMPLÉTER**. |
| **HAIDA Mouad** | `rapport` | Introduction, problématique, contexte médical, données, éthique et pitch de 5 minutes. |
| **Amine** | `phase3-volumes` | Fin de la phase 2 (validation des résultats et des échecs), puis phase 3 : volumes, comparaison voxels / ellipsoïde, Bland-Altman, tests statistiques, anisotropie, erreurs apex/milieu/base, synthèse `results/phase3/synthese.html` (section 8). |

---

## 12. Références

### Références médicales consultées

1. Turkbey B., Rosenkrantz A. B., Haider M. A., et al. « Prostate Imaging Reporting and Data System Version 2.1: 2019 Update of Prostate Imaging Reporting and Data System Version 2. » *European Urology*, 2019, 76(3), p. 340–351. DOI : [10.1016/j.eururo.2019.02.033](https://doi.org/10.1016/j.eururo.2019.02.033).
2. Mottet N., et al. « EAU–EANM–ESTRO–ESUR–ISUP–SIOG Guidelines on Prostate Cancer. » European Association of Urology, 2025. Chapitre *Diagnostic Evaluation*, section 5.2.3 « Prostate-specific antigen density ». [Lien](https://uroweb.org/guidelines/prostatecancer/chapter/diagnostic-evaluation).
3. Terris M. K., Stamey T. A. « Determination of Prostate Volume by Transrectal Ultrasound. » *The Journal of Urology*, 1991, 145(5), p. 984–987. DOI : [10.1016/S0022-5347(17)38508-7](https://doi.org/10.1016/S0022-5347(17)38508-7).
4. Antonelli M., et al. « The Medical Segmentation Decathlon. » *Nature Communications*, 2022, 13, 4128. DOI : [10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9).

### Références méthodologiques

5. Chan T. F., Vese L. A. « Active Contours Without Edges. » *IEEE Transactions on Image Processing*, 2001. DOI : [10.1109/83.902291](https://doi.org/10.1109/83.902291).
6. Otsu N. « A Threshold Selection Method from Gray-Level Histograms. » *IEEE Transactions on Systems, Man, and Cybernetics*, 1979. DOI : [10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076).
7. « The Medical Segmentation Decathlon — Tâche 05 Prostate. » [https://medicaldecathlon.com/](https://medicaldecathlon.com/). Licence des données : CC BY-SA 4.0.

---

## 13. Traçabilité des chiffres et des figures

Tous les chiffres de ce rapport viennent des fichiers suivants :

| Fichier | Contenu utilisé |
|---|---|
| `results/references.csv` | Dimensions, orientation, espacements, anisotropie, types d’annotation, volumes de référence (`PZ_ml`, `TZ_ml`, `prostate_ml`). |
| `results/evaluation_28/bilan_v2.csv` | 78 évaluations, 32 patients, groupes, initialisations, méthodes, métriques. |
| `results/evaluation_28/cohorte.csv` | Cas admissibles à la prostate entière (28) et à l’évaluation par zone (26). |
| `results/evaluation_28/repartition_42.json` | Liste des 4 cas de développement, des 7 cas appariés et des 21 cas automatiques. |
| `results/comparaison_versions.csv` | Comparaison V1 / V2 sur les 4 cas de développement. |
| `results/version_2/couverture.csv` | Part de la référence hors des limites manuelles. |
| `results/evaluation_28/figures/` | Figures générées par `src/figures_bilan.py`. |
| `results/phase3/volumes.csv` | 110 masques (32 experts + 78 segmentés) : volumes voxels et ellipsoïde, diamètres, espacements. |
| `results/phase3/statistiques.csv` | Bland-Altman, IC 95 %, tests de Student et Wilcoxon, p-values corrigées par Holm. |
| `results/phase3/paires.csv` | Différences individuelles des comparaisons de Bland-Altman. |
| `results/phase3/anisotropie_moyenne.csv` | Variation absolue moyenne (%) des volumes selon l’espacement simulé. |
| `results/phase3/niveaux_moyens.csv` | Dice et volumes FP/FN par niveau (apex, milieu, base). |
| `results/phase3/BONUS_PSA_FICTIF.csv` | Densités fictives avec un PSA fictif de 5 ng/mL (aucune valeur clinique). |
| `results/phase3/synthese.html` | Synthèse complète de la phase 3, à ouvrir dans un navigateur. |
| `results/phase3/figures/` | Les 8 figures de la phase 3, générées par `src/figures_phase3.py`. |

**Rappel des liens vers les figures générées :**

- [results/evaluation_28/figures/synthese.png](../results/evaluation_28/figures/synthese.png)
- [results/evaluation_28/figures/sept_apparies.png](../results/evaluation_28/figures/sept_apparies.png)
- [results/evaluation_28/figures/echecs_dice.png](../results/evaluation_28/figures/echecs_dice.png)
- [results/evaluation_28/figures/echecs_erreur_absolue_pct.png](../results/evaluation_28/figures/echecs_erreur_absolue_pct.png)
- [results/phase3/figures/accord_expert.png](../results/phase3/figures/accord_expert.png)
- [results/phase3/figures/accord_segmentation.png](../results/phase3/figures/accord_segmentation.png)
- [results/phase3/figures/accord_ellipsoide_seg.png](../results/phase3/figures/accord_ellipsoide_seg.png)
- [results/phase3/figures/accord_ellipsoide_ref_seg.png](../results/phase3/figures/accord_ellipsoide_ref_seg.png)
- [results/phase3/figures/accord_ellipsoide_seg_ref.png](../results/phase3/figures/accord_ellipsoide_seg_ref.png)
- [results/phase3/figures/anisotropie.png](../results/phase3/figures/anisotropie.png)
- [results/phase3/figures/niveaux.png](../results/phase3/figures/niveaux.png)
- [results/phase3/figures/extremes.png](../results/phase3/figures/extremes.png)

**Éléments manquants — À COMPLÉTER :**

- Comparaison de la phase 3 avec des mesures manuelles indépendantes.
- Résultats de la phase 4 (U-Net MONAI, PZ/TZ).
- Résultats par zone PZ et TZ pour la phase 2.
- Confirmation de l’usage de Claude.
- Résultats de l’évaluation de la segmentation automatique par IA sur les 32 patients.
