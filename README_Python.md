# IRM de la prostate — segmentation et volume prostatique

Le volume segmenté diffère-t-il de l’estimation par ellipsoïde ? Une segmentation automatique permet-elle une mesure suffisamment précise ? La phase 1 établit les références nécessaires à ces comparaisons.

## Exécuter la phase 1

Télécharger la tâche 05 Prostate du [Medical Segmentation Decathlon](http://medicaldecathlon.com/). Placer le dossier Task05_Prostate à côté de src. Depuis la racine, dans un environnement Python 3.11 à 3.13, lancer les commandes suivantes.

```sh
python -m pip install -r requirements.txt
python -m src.phase1
python -m unittest discover -s tests
```

Dans VS Code ou Jupyter, choisir le même environnement puis exécuter notebooks/01_exploration.ipynb. Sur Colab, ouvrir le notebook, monter le Drive contenant le projet et lancer `%cd /content/drive/MyDrive/MonProjet` en adaptant le chemin, puis `%pip install -r requirements.txt`. Aucun tirage aléatoire en phase 1.

## Comment lire les résultats

- src/io.py utilise uniquement training dans dataset.json, ignore les noms commençant par `._` et vérifie la correspondance spatiale. imagesTs reste inutilisé.
- results/references.csv indique X × Y × Z × canaux, les pas en mm et le rapport entre le plus grand et le plus petit pas. Un rapport de 1 correspond à des voxels isotropes.
- src/volumes.py multiplie le nombre de voxels par les trois pas puis divise par 1 000 pour passer des mm³ aux mL. Les colonnes PZ et TZ comptent les étiquettes 1 et 2. Le total compte tous les voxels positifs. Les calculs précèdent tout arrondi.
- Pour prostate_18 et prostate_32, « TZ absente » désigne une étiquette manquante. La répartition anatomique reste inconnue. Vérifier ces cas avant toute évaluation par zone.
- src/visualisation.py produit dans results/figures les vues T2 (canal 0) et ADC (canal 1). Dans chaque plan, la plus grande section annotée sert uniquement à illustrer le masque. Aucun germe ni réglage de segmentation n’en est tiré. Les indices affichés commencent à 1.
- Les axes RAS vont vers la droite, l’avant et le haut du patient. En axial, la droite du patient apparaît à droite. La hauteur relative des pixels suit les pas physiques. Les bandes visibles traduisent le faible nombre de coupes. Les percentiles 1 et 99,5 ajustent le contraste de chaque vue sans modifier les données.

## Phase 2 — placer les quatre germes

Sous Windows, double-cliquer sur `Lancer_germes.cmd` à la racine du projet. Le lanceur utilise Python dans .venv si disponible. Sinon, installer les dépendances indiquées plus haut et lancer `python -m src.germes` avec une interface graphique Matplotlib (par exemple TkAgg).

1. Parcourir les coupes axiales avec la molette ou le curseur. La première vue est la coupe du milieu. Seules les IRM de imagesTr sont ouvertes.
2. Choisir une coupe où la glande est bien visible. Cliquer à l’intérieur, loin du bord, sur T2 ou ADC. Vérifier la croix commune aux deux images. Un autre clic corrige le point.
3. Cliquer sur **Enregistrer**, puis sur **Suivant**. Le compteur doit atteindre 4/4. Fermer sans enregistrer abandonne le changement en cours. À la réouverture, le premier cas restant s’affiche.
4. Pour modifier un germe sauvegardé, revenir au patient, cliquer à nouveau puis enregistrer. Le fichier de ce patient est remplacé.

Chaque fichier `results/germes/prostate_XX.json` contient un point manuel. Les coordonnées voxel_xyz suivent les axes X, Y et Z du fichier NIfTI, à partir de zéro. La coupe 8 affichée correspond donc à z = 7. La transposition pour afficher l’image ne modifie pas cet ordre.

Dans Jupyter ou Colab, depuis la racine du projet, installer `%pip install ipympl`. Sur Colab, activer aussi les widgets avec `from google.colab import output` puis `output.enable_custom_widget_manager()`. Dans une nouvelle cellule, exécuter ce code. Sauvegarder les JSON sur un disque persistant avant de quitter Colab.

```python
%matplotlib widget
from src.germes import Placement
outil = Placement()
```

Les cas 00, 01, 02 et 41 couvrent plusieurs grilles et espacements. Ils servent au réglage et leurs scores seront présentés séparément. La fonction groupes de src/cohorte.py réserve 28 autres cas pour la prostate entière. Pour les zones, elle exclut 18 et 32, ce qui laisse 26 cas hors développement.

## Phase 2 — comparer les segmentations sur les quatre cas de développement

Depuis la racine du projet, avec les quatre JSON sauvegardés, exécuter sous Windows

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m src.phase2
```

Dans un environnement activé, la commande équivalente est `python -m src.phase2`. Pour refaire seulement les planches à partir des huit masques sauvegardés, lancer `python -m src.figures_phase2`.

1. **Préparation.** Le programme relit chaque clic et conserve l’empreinte SHA-256 du JSON. Il limite les intensités aux percentiles 1 et 99 de chaque canal et les ramène entre 0 et 1. La variante N4 corrige d’abord les variations lentes de luminosité de la T2. Le seuil d’Otsu sépare le signal du fond pour cette correction.
2. **Grille de travail.** Autour du clic, le programme interpole les intensités sur une grille de 61 voxels par axe, espacés de 1,5 mm. Ainsi, une même distance en voxels représente la même longueur dans toutes les directions. Cette opération ne récupère pas les détails absents entre les coupes. Les deux filtres comparés sont la médiane sur 3 × 3 × 3 voxels et la diffusion anisotrope sur cinq itérations.
3. **Méthode A.** Depuis le clic, la croissance passe aux voisins qui partagent une face. Les deux intensités doivent rester à moins de 0,21 inclus de leur médiane locale, calculée dans un rayon de 4,5 mm.
4. **Méthode B.** Le contour actif géodésique morphologique commence par une sphère de 6 mm de rayon autour du clic. Il grandit pendant 24 itérations. Les gradients des deux images et les écarts d’intensité limitent son expansion.
5. **Limites communes.** Une enveloppe centrée sur le clic, de demi-axes 34, 30 et 32 mm, réduit les fuites. Elle peut aussi tronquer une prostate volumineuse ou décentrée. Ces valeurs sont des choix expérimentaux fixes. Une fermeture puis une ouverture 3D régularisent le masque. Le programme remplit les trous et conserve la composante reliée au clic.
6. **Évaluation.** Le masque revient sur la grille native au plus proche voisin. La référence est l’union des deux zones. Le Dice vaut deux fois le volume commun divisé par la somme des deux volumes. L’erreur signée vaut 100 × (volume prédit − volume expert) / volume expert. Une erreur positive indique une surestimation.

Le fichier `results/comparaison_filtres.csv` contient les 32 essais (4 patients × 2 méthodes × 4 prétraitements). Le filtre commun qui maximise le Dice 3D moyen sur les huit couples patient-méthode donne les huit lignes de `results/phase2_developpement.csv` et les masques de `results/segmentations/`. Les scores de développement servent au réglage. Ils ne mesurent pas la performance sur de nouveaux patients.

Les figures `results/figures/phase2_A.png` et `phase2_B.png` montrent la coupe du germe puis celle du Dice axial minimal. Les coupes où les deux masques sont vides sont ignorées. En cas d’égalité, la priorité va à la coupe ayant le plus de pixels mal classés. La numérotation des coupes commence à 1.

## Phase 2 — version 2 avec limites manuelles

La version 1 est conservée dans `results/version_1/`. Les germes de cette archive restent en lecture seule dans le nouvel outil. Les quatre sujets sont identiques. Comme les résultats de la version 1 ont déjà été vus, la nouvelle saisie sans superposition ne garantit pas un aveuglement complet.

1. Ouvrir `Lancer_limites.cmd` ou lancer `python -m src.limites`. Seules les IRM T2 et ADC et le germe vert sont affichés.
2. Sur une même coupe, cliquer sur deux coins opposés d’un rectangle englobant approximativement la prostate. Vérifier ce cadre sur les autres coupes. Deux nouveaux clics permettent de le corriger.
3. En parcourant les numéros dans l’ordre croissant, repérer les deux extrémités visibles. Sur chacune, utiliser respectivement **Première coupe** et **Dernière coupe**. Les deux coupes sont incluses. Le volume ainsi délimité doit contenir le germe initial.
4. Cliquer sur **Enregistrer** et **Suivant**. Les quatre JSON de `results/version_2/limites/` utilisent les indices natifs à partir de zéro. Les numéros affichés commencent à 1.

Après les quatre saisies, `python -m src.comparaison` applique les réglages retenus en version 1. La seule modification expérimentale est l’intersection du domaine initial avec les limites manuelles. Elle s’applique à la croissance, à l’initialisation et aux itérations du contour actif, puis après nettoyage et retour à la grille native. Une boîte trop étroite peut donc supprimer une partie de la glande.

Le tableau `results/comparaison_versions.csv` juxtapose les mesures par patient et par méthode. Les distances en mm utilisent les centres des voxels de surface (six voisins) et l’espacement natif. Pour chaque sens, on mesure la distance au point de surface le plus proche. HD est le maximum des deux maxima, HD95 le maximum des deux percentiles 95. En l’absence d’une surface, les deux distances sont indéfinies et les cellules restent vides.

Après la comparaison, `results/version_2/parametres_figes/` conserve les sources, leurs empreintes et les versions des bibliothèques. Le script refuse ensuite de relancer la comparaison dans ce dossier. Les 28 autres cas ne font pas partie de cette expérience.

## Évaluation séparée des 28 cas — saisie manuelle

Double-cliquer sur `Lancer_annotations_28.cmd` ou lancer `python -m src.annotations`. Les images T2 et ADC sont affichées sans masque expert. À chaque patient, cliquer une fois pour le germe, puis deux fois pour les coins opposés du rectangle sur une même coupe. Utiliser la molette ou le curseur pour repérer les deux extrémités. Cliquer sur **Première coupe** au plus petit numéro et **Dernière coupe** au plus grand. Les deux coupes sont incluses. Cliquer sur **Valider et avancer**.

Chaque modification est sauvegardée dans `results/evaluation_28/annotations/`. La réouverture revient au premier cas non validé. **Suivant** permet de laisser un brouillon. Les boutons **Germe** et **Rectangle** permettent de corriger le tracé. Toute correction demande une nouvelle validation. Le compteur indique les cas validés.

Le fichier `results/evaluation_28/cohorte.csv` réserve les 28 cas à la prostate entière et 26 aux zones, en excluant 18 et 32 pour ces dernières. Les quatre cas de développement restent dans `results/version_2/mesures.csv` avec leurs figures dans `results/version_2/figures/`. Présenter les deux groupes séparément. Les paramètres archivés dans `results/version_2/parametres_figes/` restent inchangés.

## Expérience finale de phase 2 — trois groupes et un passage apparié

La répartition effectivement utilisée figure dans `results/evaluation_28/repartition_42.json`. Le lanceur `Lancer_annotations_7.cmd` a servi à recueillir les sept saisies. Les quatre patients du développement restent séparés. Les sept patients tirés au sort sont chacun évalués deux fois, puis les 21 autres uniquement avec initialisation automatique. Ne pas regrouper les 78 lignes du CSV comme si elles représentaient 78 patients.

Depuis la racine, dans l’environnement du projet, les commandes de reproduction sont

```powershell
.venv/Scripts/python.exe -m src.experience
.venv/Scripts/python.exe -m src.initialisation
.venv/Scripts/python.exe -m src.bilan
.venv/Scripts/python.exe -m src.figures_bilan
```

Les deux premières commandes recalculent les prédictions. Les deux dernières permettent de refaire le bilan à partir des masques enregistrés. Les programmes contrôlent les empreintes des entrées et de la V2 figée. Les données manuelles restent dans `manuel_7/annotations`, les entrées estimées dans `automatique/initialisations`. Le champ exemples de chaque JSON automatique liste les patients utilisés.

### Comment fonctionne le démarrage automatique ?

Il s’agit d’une nouvelle règle d’initialisation commune aux deux méthodes. Les réglages de la segmentation V2 restent fixes. Pour chacun des sept cas appariés, seuls les six autres exemples manuels sont utilisés. Pour les 21 autres patients, les sept exemples sont disponibles. Aucun masque expert n’entre dans cette estimation.

1. Exprimer le centre des boîtes manuelles en fraction du champ de vue et leurs dimensions en mm. Prendre la médiane sur chaque axe et la convertir dans la grille du patient cible.
2. Normaliser les canaux T2 et ADC, puis les lisser avec un filtre gaussien d’écart-type 2 mm. Relever les deux intensités aux clics des exemples.
3. Dans la moitié centrale de la boîte estimée, rechercher le voxel qui minimise la somme des écarts au carré aux intensités médianes et au centre. Les écarts de signal sont divisés par leur écart-type avec un minimum de 0,05. Les distances sont divisées par le quart de la taille de la boîte sur chaque axe. Cette règle suppose des acquisitions centrées de manière comparable. Elle peut mal représenter les glandes très petites, volumineuses ou décalées.

Le CSV `results/evaluation_28/bilan_v2.csv` donne les mesures individuelles sur la prostate entière. Les cas 18 et 32 y restent inclus. Le signe de erreur_pct indique une surestimation si positif et une sous-estimation si négatif. Les distances sont en mm, avec ND si une surface est vide. Les figures présentent des moyennes par patient. Les colonnes pire_coupe et dice_coupe concernent le Dice axial minimal. Les planches d’échecs montrent la coupe avec le plus de pixels mal classés pour rendre les erreurs étendues visibles. Le masque expert n’intervient qu’après les prédictions pour les mesures et les figures.

## Phase 3 — volumes et accord des méthodes

Depuis la racine, activer l’environnement du projet. Les 32 références et les 78 masques locaux de la V2 sont nécessaires. Les NIfTI sont exclus de Git. Le CSV seul ne permet pas de retrouver les diamètres. Les calculs utilisent les masques existants sans relancer ni régler la segmentation.

```sh
python -m src.phase3
python -m src.accord
python -m src.figures_phase3
python -m src.synthese_phase3
python -m unittest discover -s tests
```

Ouvrir ensuite `results/phase3/synthese.html` hors ligne. Les fichiers suivants sont dans le même dossier.

- **volumes.csv** contient une ligne par masque. Le programme contrôle les groupes avec `cohorte.csv`, puis les volumes et le Dice avec `bilan_v2.csv`. Les étiquettes positives forment la prostate entière. Les deux cas sans TZ distincte restent inclus.
- Le comptage multiplie le nombre de voxels par les trois pas natifs en mm et divise par 1 000. Sur la coupe axiale de plus grande aire (première en cas d’égalité), les diamètres sont les étendues droite-gauche et antéro-postérieure du masque, mesurées entre les bords externes des voxels. La hauteur vaut le nombre de coupes de la première à la dernière incluses multiplié par le pas Z de l’en-tête. Ce pas représente ici la distance entre centres de coupes. On ne dispose pas d’une mesure indépendante de l’épaisseur acquise. Le produit des trois diamètres en mm multiplié par π/6 puis divisé par 1 000 donne des mL. Cette convention automatique diffère d’une lecture manuelle. Une forme irrégulière ou oblique peut modifier l’estimation.
- **paires.csv** donne les points de Bland-Altman. La différence est la première mesure moins la seconde. **statistiques.csv** donne le biais, son IC à 95 % selon Student, les limites d’accord estimées par le biais ± 1,96 écart-type des différences, l’écart absolu moyen et deux tests bilatéraux appariés. Le test de Student porte sur la différence moyenne. Le test exact de Wilcoxon utilise les rangs signés et suppose une distribution symétrique des différences pour interpréter un décalage de position. Les p de Wilcoxon secondaires sont corrigés ensemble par Holm. La comparaison principale des 32 références est séparée. Le faible effectif, les valeurs extrêmes et la dispersion variable avec le volume limitent l’interprétation des tests et des limites d’accord. Une absence de différence significative ne démontre pas l’équivalence.
- Le comptage de la prédiction vide est nul. Son ellipsoïde est indéfini. Seules les comparaisons qui exigent ses diamètres perdent cette paire. Les valeurs manquantes sont notées ND. Les groupes manuel et automatique des sept mêmes personnes restent séparés.
- **anisotropie.csv** conserve les simulations pour chaque masque. La grille isotrope centrée de 1 mm utilise le plus proche voisin. La simulation de coupes épaisses conserve une coupe sur deux ou trois, multiplie le pas Z en conséquence et essaie tous les décalages de départ. Chaque coupe conservée reçoit le pas entier, y compris aux extrémités. Cette simulation géométrique ne modélise ni le contraste ni le volume partiel d’une acquisition réelle. Dans **anisotropie_moyenne.csv**, la variation absolue en pourcentage est relative à la même méthode sur la grille native. On moyenne d’abord les décalages de chaque patient, puis les patients. Les dénominateurs nuls sont exclus.
- **niveaux.csv** et **niveaux_moyens.csv** répartissent l’étendue experte en trois tiers suivant Z en orientation RAS. Les appellations apex, milieu et base sont approximatives. Les débordements au-delà des bornes sont attribués au tiers extrême voisin.
- **BONUS_PSA_FICTIF.csv** applique un PSA arbitraire identique de 5 ng/mL aux deux volumes issus des références. La densité est le PSA fictif divisé par le volume en cm³. Aucune valeur biologique réelle ni interprétation clinique.

### Mesure manuelle facultative

Après accord de l’équipe pour une nouvelle mesure, lancer par exemple `python -m src.mesure_manuelle prostate_42`. Sur la T2 seule, choisir la coupe de plus grande section apparente. Cliquer sur les deux bords latéraux, puis les bords antérieur et postérieur, sur cette même coupe. Marquer la première et la dernière coupe visibles avec les boutons correspondants. Le programme conserve les clics et la mesure dans un nouveau JSON sous `results/phase3/manuel/`. X et Y sont en coordonnées image à partir de zéro et les numéros de coupe commencent à un. Voir la [comparaison des trois mesures manuelles](rapport/remise/mesures_manuelles.csv).

## Éthique et attribution

Prototype pédagogique, non destiné à un usage clinique. Données et illustrations dérivées sous [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les illustrations ajoutent des coupes et des superpositions colorées aux données originales.

Antonelli et al., « The Medical Segmentation Decathlon », Nature Communications, 2022. [Article](https://doi.org/10.1038/s41467-022-30695-9).

IA générative — Codex a aidé à programmer, tester et documenter cette phase. Claude a aidé à rédiger et réviser le rapport et à préparer les consignes pour Codex.
