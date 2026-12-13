# Protocole expérimental
1. Charger une IRM T2 3D NIfTI et ses dimensions physiques.
2. Définir les coupes contenant la prostate et une ROI rectangulaire commune, avec marge autour de la glande. Cette initialisation est manuelle.
3. Normaliser chaque coupe, appliquer un filtre médian 3x3 puis CLAHE.
4. Comparer Otsu, K-means 1D à deux classes et Chan-Vese. Pour les deux premières méthodes, sélectionner la classe majoritaire dans une ellipse centrale. Pour Chan-Vese, utiliser cette ellipse comme contour initial.
5. Appliquer fermeture, remplissage des trous et conservation de la composante connexe la plus proche du centre de la ROI.
6. Calculer V = N * dx * dy * dz / 1000 (mL), avec dimensions en mm.
7. Comparer au masque de référence sur la même grille : Dice = 2|A intersection B|/(|A|+|B|) et erreur relative = 100*abs(V-Vref)/Vref.
8. Examiner les contours sur chaque coupe, notamment apex et base. Rapporter les échecs et les paramètres sans sélectionner uniquement les meilleurs cas.

## Limites
Le contraste des tissus voisins peut entraîner des erreurs. Une ROI fixe et une initialisation elliptique sont simplificatrices ; les coupes extrêmes peuvent être surestimées. Les méthodes ne sont pas validées cliniquement. Fixer les paramètres sur des cas de développement puis évaluer séparément sur des cas non utilisés pour le réglage. Aucun résultat patient n'est revendiqué.

## Références
- Chan et Vese, Active Contours Without Edges, IEEE TIP, 2001, DOI: 10.1109/83.902291.
- Otsu, A Threshold Selection Method from Gray-Level Histograms, IEEE TSMC, 1979, DOI: 10.1109/TSMC.1979.4310076.
- PROMISE12 : https://promise12.grand-challenge.org/
