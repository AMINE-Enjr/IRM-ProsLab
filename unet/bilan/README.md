# Phase 4 — Analyse des résultats

Ouvrir Rapport_Phase4.pdf. Les fichiers PNG reprennent les graphiques du rapport.
Les CSV utilisent le point décimal et la virgule comme séparateur.

- comparaison_patients.csv contient les Dice sur [0, 1] et les gains V2 moins V1. A et B désignent les méthodes classiques automatiques, hors des quatre cas de développement.
- comparaisons_points.csv donne les scores moyens en pourcentage et leurs différences en points. Les colonnes p et Holm contiennent les probabilités critiques brutes et ajustées du test des signes.
- historique.csv regroupe les 250 époques. Dans plis.csv, les colonnes test_ correspondent aux scores hors pli, les autres métriques à la validation interne ou à la perte d’apprentissage.
- sources contient les 13 fichiers transmis pour V2, le tableau V1 renommé v1.csv, les plis de référence et le bilan classique renommé classiques.csv.

Pour reproduire cette analyse, exécuter python analyse.py depuis ce dossier avec les dépendances de requirements.txt. Le texte du rapport est rédigé pour cette expérience précise. Le script recalcule les tableaux et graphiques. Les résultats ne constituent pas une validation clinique.
