"""Distances 3D en mm pour les prédictions hors pli V2. Exécuter avec VolumesV2.py à côté."""
import os
import tempfile
import zipfile
from pathlib import Path
import nibabel as nib
import VolumesV2 as v

# Fonction hausdorff reprise de IRM-ProsLab/src/metriques.py
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def hausdorff(prediction, reference, pas):
    """Distances symétriques en mm sur les centres des voxels de surface."""
    def surface(masque):
        bord = masque & ~ndi.binary_erosion(masque)
        return np.argwhere(bord) * np.asarray(pas)

    a, b = surface(prediction), surface(reference)
    if not len(a) or not len(b):
        # Une surface manquante empêche de mesurer les distances.
        return np.nan, np.nan
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    return max(ab.max(), ba.max()), max(np.percentile(ab, 95), np.percentile(ba, 95))


def generate(project, data, desktop):
    print("Verification des plis, masques, volumes et scores Dice V2...", flush=True)
    validated = v.measure(project, data)
    rows = []
    zones = [('prostate', 0), ('PZ', 1), ('TZ', 2)]
    for case in validated:
        pid, fold = case['patient'], case['pli']
        name = pid + '.nii.gz'
        image = nib.load(data/'labelsTr'/name)
        spacing = np.asarray(image.header.get_zooms(), dtype=float)
        v.check(np.all(np.isfinite(spacing) & (spacing > 0)), 'Pas invalide ' + pid)
        y = np.asarray(image.dataobj)
        p = np.asarray(nib.load(project/'unet/runs_v2'/str(fold)/name).dataobj)
        for zone, k in zones:
            if k and pid in v.PARTIAL:
                continue
            pred, ref = [(x == k if k else x > 0) for x in (p, y)]
            hd, h95 = hausdorff(pred, ref, spacing)
            valid = np.isfinite(hd) and np.isfinite(h95)
            rows.append(dict(patient=pid, pli=fold, region=zone,
                             hors_developpement=case['hors_developpement'],
                             statut='ok' if valid else 'prediction_vide',
                             HD_mm=hd if valid else '', HD95_mm=h95 if valid else ''))
        print(pid, flush=True)
    summary = []
    for group in ['tous', 'hors_developpement']:
        for zone, _ in zones:
            eligible = [r for r in rows if r['region']==zone and
                        (group=='tous' or r['hors_developpement'])]
            valid = [r for r in eligible if r['statut']=='ok']
            s = dict(region=zone, groupe=group, n_eligibles=len(eligible),
                     n_valides=len(valid), n_vides=len(eligible)-len(valid))
            for metric in ['HD', 'HD95']:
                a = np.array([r[metric+'_mm'] for r in valid])
                s[metric+'_moyenne_mm'] = a.mean() if a.size else ''
                s[metric+'_mediane_mm'] = np.median(a) if a.size else ''
                s[metric+'_ecart_type_mm'] = a.std(ddof=1) if a.size>1 else ''
            summary.append(s)
            print(group, zone, len(valid), '/', len(eligible), 'HD / HD95 (mm)',
                  s['HD_moyenne_mm'], s['HD95_moyenne_mm'])
    out = Path(tempfile.mkdtemp(prefix='HD_V2_', dir=desktop))
    archive = out/'Pour_Amine_HD_V2.zip'
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp)/'HD_patients.csv', Path(tmp)/'HD_synthese.csv']
        v.write(files[0], rows)
        v.write(files[1], summary)
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for f in files + [Path(v.__file__), Path(__file__)]:
                z.write(f, f.name)
    with zipfile.ZipFile(archive) as z:
        v.check(z.testzip() is None, 'Erreur ZIP')
    return archive


if __name__ == '__main__':
    result = generate(v.PROJECT, v.DATA, v.DESKTOP)
    print("OK - Envoyer uniquement", result)
    if os.name == 'nt':
        os.startfile(result.parent)
