# Soutenance • IRM de la prostate
UIB Suptech-Santé Essaouira · Cycle ingénieur en génie biomédical · Hamza Sanbouli
ENNAJJAR Amine, HAIDA Mouad, SGHOUSSI Mohamed Amine

## Jalon 1 • pitch de 5 minutes
- 0–1 min · Mouad. Comment une erreur de volume modifie-t-elle la densité du PSA ? Exemple fictif du cas 42, page 2.
- 1–2 min · Mouad. Présenter les 32 T2 et ADC, la PZ et la TZ. Expliquer les deux annotations partielles.
- 2–3 min · Amine. Annoncer le développement sur quatre cas puis les sept cas appariés et les 21 autres. Décrire le germe et le contour.
- 3–4 min · Mohamed Amine. Proposer un U-Net à cinq plis, tous les examens d’un même patient dans le même pli.
- 4–5 min · Ensemble. Planning par jalon, du prototype à l’évaluation puis à la soutenance. Annoncer les critères Dice, erreur en mL et accord individuel.

## Jalon 2 • prototype de 10 minutes
- 0–2 min · Visualiser T2 et ADC puis l’espacement du cas 42.
- 2–5 min · Montrer la normalisation et la boîte. Placer le germe sur la T2 seule.
- 5–7 min · Expliquer la croissance de région et le contour actif. Comparer les contours avec l’expert après calcul.
- 7–9 min · Montrer le cas 07 et le masque vide du cas 42. Expliquer pourquoi HD est indéfinie.
- 9–10 min · Justifier le gel des paramètres avant évaluation.

## Jalon 3 • revue des résultats
Présenter les pages 5 à 9. Faire distinguer les sept patients revus des 21 autres. Expliquer la différence entre limites d’accord et intervalle du biais. Montrer l’effet du pas axial triplé.

## Soutenance finale de 20 minutes

Utiliser les [17 diapositives du groupe 5](Groupe_5_GB_IRM_Prostate.pptx).

- 0 à 4 min · HAIDA Mouad, diapositives 1 à 4. Présenter la question, les deux mesures du volume et les données.
- 4 à 9 min · ENNAJJAR Amine, diapositives 5 à 8. Montrer la démonstration et expliquer le cas d’échec.
- 9 à 12 min · ENNAJJAR Amine, diapositives 9 à 11. Distinguer biais moyen et accord individuel. Expliquer les mesures manuelles et les coupes épaisses.
- 12 à 18 min · SGHOUSSI Mohamed Amine, diapositives 12 à 15. Décrire les plis, les limites de la PZ et la comparaison sur les 28 mêmes patients.
- 18 à 20 min · Les trois membres, diapositives 16 et 17. Rappeler les rôles, les aides à la rédaction et au code, puis répondre à la question initiale.

## Archive de la présentation courte de 12 minutes
- 0–2 min · HAIDA Mouad. Question, deux canaux, 32 patients. Montrer les pages 1 et 3.
- 2–5 min · ENNAJJAR Amine. Exécuter 05_demo.ipynb sur le cas 06. Avec le germe enregistré, B donne 62,85 mL contre 60,87 mL pour l’expert. Sur B, l’ellipsoïde donne 38,58 mL. Un nouveau clic peut changer ces valeurs.
- 5–7 min · Amine. Analyser le graphique page 7. Le biais moyen de −1,57 mL ne garantit pas un accord individuel. Relier la hauteur à l’anisotropie.
- 7–10 min · SGHOUSSI Mohamed Amine. Décrire les plis et la validation interne. Contraster la PZ du cas 24 avec le contour global et montrer les erreurs des cas 16 et 38.
- 10–12 min · Ensemble. Comparer les mêmes 28 cas, page 12. Conclure sur le besoin de contrôle humain et d’une évaluation indépendante. Préciser le rôle de Codex et indiquer que Claude a aidé à rédiger et réviser le rapport et à préparer les consignes pour Codex.

## Questions probables
**Pourquoi 78 lignes pour 32 personnes ?** Deux méthodes pour 32 personnes plus un deuxième mode d’initialisation pour sept personnes.
**Pourquoi le Dice peut-il être bon malgré une erreur de volume ?** Le Dice évalue le recouvrement. La différence de volume est le bilan des faux positifs et faux négatifs.
**Pourquoi ne pas conclure à une équivalence ?** Un test de différence non significatif ne valide pas une marge d’équivalence. Les limites d’accord restent larges.
**Pourquoi l’ellipsoïde paraît-il meilleur ?** Ses diamètres proviennent du masque expert. Il a donc accès à une information indisponible aux segmentations automatiques.
**Pourquoi cinq plis par patient ?** Deux coupes voisines se ressemblent. Les répartir entre entraînement et test favoriserait artificiellement le modèle.
**Que faire en cas de problème de démonstration ?** Montrer les sorties enregistrées avant de relancer. Le mode sans clic ne nécessite pas Tk. Ne pas présenter la relecture comme un nouveau calcul.


**Comment un volume proche peut-il cacher un défaut de contour ?** Pour le cas 39, le volume diffère de 4,46 mL. La distance maximale est de 83,94 mm et la HD95 de 8,87 mm. La première est sensible au pire point de surface. La seconde résume les deux percentiles à 95 % en retenant le plus élevé. Ces nombres suggèrent une erreur localisée, à confirmer sur les masques.

## Repères pour les 13 diapositives
- Mouad, diapositives 1 à 3, 2 minutes. Poser la question et expliquer les deux annotations partielles.
- Amine, diapositives 4 à 9, 5 minutes avec la démonstration. Sur la diapositive 8, distinguer les trois lectures manuelles de l’étude complète et signaler la reprise du cas 13. Montrer l’effet des huit coupes retenues au lieu de quatorze pour le cas 29.
- Mohamed Amine, diapositives 10 à 12, 4 minutes. Expliquer la validation par patient et les deux fortes sous-estimations. Ouvrir la page 11 du rapport pour le tracé de Bland-Altman si nécessaire.
- Ensemble, diapositive 13, une minute. Répondre aux deux questions. Rappeler la portée pédagogique et la contribution des outils d’IA.
