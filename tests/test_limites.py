"""Essais synthétiques sans toucher aux limites des patients."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import nibabel as nib
import numpy as np

from src.comparaison import prevoir
from src.limites import Limites, lire_limites, verifier
from src.metriques import hausdorff


class TestLimites(unittest.TestCase):
    def test_hausdorff(self):
        a = np.zeros((10, 10, 10), dtype=bool)
        a[2, 2, 1] = True
        self.assertEqual(hausdorff(a, a, [1, 1, 4]), (0, 0))
        self.assertEqual(hausdorff(a, np.roll(a, 2, axis=2), [1, 1, 4]), (8, 8))
        a[1:5, 1:5, 1:5] = True
        b = a.copy()
        b[8, 4, 4] = True
        self.assertEqual(hausdorff(a, b, [1, 1, 4]), (4, 0))

    def test_refus(self):
        with self.assertRaises(ValueError):
            verifier([1, 2, 3], [10, 10, 8], [5, 5, 1], (20, 20, 10))

    def test_deux_methodes(self):
        image = np.ones((60, 60, 12, 2), dtype=np.float32)
        irm = nib.Nifti1Image(image, np.diag([.75, .75, 3, 1]))
        with patch("src.comparaison.corriger_biais", side_effect=lambda a, p: a):
            sorties = prevoir(irm, np.array([30, 30, 6]), [15, 16, 4], [43, 45, 8])
        for prediction in sorties.values():
            self.assertTrue(prediction[30, 30, 6])
            prediction[15:44, 16:46, 4:9] = False
            self.assertFalse(prediction.any())

    def test_saisie(self):
        with TemporaryDirectory() as dossier:
            racine = Path(dossier)
            fichier = racine / "imagesTr" / "test.nii.gz"
            fichier.parent.mkdir()
            nib.save(nib.Nifti1Image(np.zeros((40, 40, 10, 2)), np.eye(4)), fichier)
            germe = racine / "test.json"
            germe.write_text(json.dumps(dict(cas="test", voxel_xyz=[20, 20, 5],
                                             dimensions_xyz=[40, 40, 10])))
            original = germe.read_bytes()
            with patch("src.germes.liste_cas", return_value={"test": (fichier, None)}):
                outil = Limites(racine / "limites", racine, ["test"])
                outil.fig.canvas.draw()
                for point in [(33, 34), (9, 8)]:
                    x, y = outil.axes[0].transData.transform(point)
                    MouseEvent("button_press_event", outil.fig.canvas, x, y, button=1)._process()
                outil.curseur.set_val(2)
                outil.borner(0)
                outil.curseur.set_val(9)
                outil.borner(1)
                outil.enregistrer(None)
                self.assertEqual(germe.read_bytes(), original)
                self.assertEqual(lire_limites("test", outil.point, outil.forme, outil.empreinte,
                                              outil.sortie), ([9, 8, 1], [33, 34, 8]))
                plt.close(outil.fig)
