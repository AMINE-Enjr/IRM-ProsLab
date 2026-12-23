Pour la présentation finale, utiliser [les 17 diapositives](Groupe_5_GB_IRM_Prostate.pptx) et le [guide de la démonstration Streamlit](../../README.md). Les fichiers Soutenance.pptx et Soutenance.pdf correspondent à la version courte.

# IRM-ProsLab • dossier de soutenance
Ouvrir rapport/remise/Rapport_final.pdf et rapport/remise/Oral_final.md. La version Word est modifiable.
Les rôles correspondent aux contributions Git. La présentation Soutenance.pptx inclut les notes orales. Soutenance.pdf sert de secours.
Cette compilation locale associe phase3-volumes, le code U-Net de codex/phase4-volumes et les sorties de volume transmises par l’équipe. Elle ne modifie aucune branche distante.

## Lancer la démonstration
1. Télécharger séparément [Task05 Prostate](https://medicaldecathlon.com/) et placer Task05_Prostate à la racine avec dataset.json, imagesTr et labelsTr. Aucun volume NIfTI n’est distribué.
2. Ouvrir la racine dans VS Code. Créer un environnement avec python -m venv .venv puis l’activer. Sous PowerShell utiliser .\.venv\Scripts\Activate.ps1.
3. Exécuter python -m pip install -r requirements.txt puis choisir ce noyau dans notebooks/05_demo.ipynb. Les dépendances GPU sont réservées au réseau.
4. Pour la démonstration, effacer les sorties après avoir conservé une copie du carnet. Choisir le patient, régler cliquer sur True dans un environnement local avec Tk et exécuter les cellules dans l’ordre. Cliquer dans la boîte. La saisie reste en mémoire. False rejoue la saisie archivée.
5. Vérifier les calculs par python -m unittest discover -s tests -v et python rapport/remise/comparer.py. Pour le réseau, consulter unet/README.md. Les poids et les sorties 3D restent sur la machine d’entraînement. Le module unet.volumes calcule la glande entière avec les distances et ne reproduit pas le format zonal transmis.

Les sources de la comparaison sont conservées dans rapport/remise/sources_unet. Le fichier dice_git.csv provient de unet/bilan/sources/patients.csv. Les exports et les deux scripts originaux proviennent du poste d’entraînement. Conserver ces sources séparées des exports générés.
Données du Medical Segmentation Decathlon, Antonelli et al. (2022), DOI 10.1038/s41467-022-30695-9. Images et illustrations dérivées sous CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/. Usage pédagogique uniquement. Codex a aidé au développement, à la rédaction et à la vérification. Claude a aidé à rédiger et réviser le rapport et à préparer les consignes pour Codex.


## Vérifier les distances de surface
Depuis la racine, lancer `python rapport/remise/verifier_hd.py`. Le script vérifie les 92 lignes, les plis et les six synthèses, sans ouvrir les IRM. Il compare la fonction de distance au code de src/metriques.py.
Les exports originaux HD_patients.csv et HD_synthese.csv se trouvent dans sources_unet. Pour refaire les mesures sur le poste contenant les prédictions, adapter DESKTOP, PROJECT et DATA dans une copie de VolumesV2.py et conserver HausdorffV2.py à côté. Il faut les prédictions par pli, folds.json et patients.csv dans unet/runs_v2, ainsi que les annotations expertes. Exécuter VolumesV2.py pour les volumes et HausdorffV2.py pour les distances.

## Reproduire la lecture manuelle
Depuis la racine, exécuter `python -m src.comparer_manuel` pour recalculer le tableau des trois cas à partir des saisies archivées et du CSV de phase 3. Le cas 13 utilise le second tracé du dossier reprise, car les premières bornes coïncidaient. Le fichier initial reste intact.
Pour une nouvelle séance, utiliser une copie de travail avec un dossier results/phase3/manuel vide, puis lancer `python mesures_soutenance.py`. La commande `python mesures_soutenance.py --reprise prostate_13` ouvre une seconde saisie distincte si nécessaire. Le script de comparaison de la soutenance utilise explicitement cette reprise pour le cas 13. Les fichiers existants restent protégés.
