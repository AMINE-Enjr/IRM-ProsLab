"""Vérifier la reprise sans utiliser de données patient."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import nibabel as nib
import numpy as np

from src.annotations import Annotation


class TestReprise(unittest.TestCase):
    def test_reprise(self):
        with tempfile.TemporaryDirectory() as tmp:
            dossier = Path(tmp)
            image = dossier / "imagesTr" / "exemple.nii.gz"
            image.parent.mkdir()
            nib.save(nib.Nifti1Image(np.zeros((50, 50, 10, 2)), np.eye(4)), image)
            with patch("src.annotations.cohorte", return_value={"a": image, "b": image}):
                outil = Annotation(dossier)

                def clic(x, y):
                    outil.fig.canvas.draw()
                    u, v = outil.axes[0].transData.transform((x, y))
                    MouseEvent("button_press_event", outil.fig.canvas, u, v, button=1)._process()

                clic(20, 20)
                clic(36, 34)
                plt.close(outil.fig)
                outil = Annotation(dossier)
                self.assertEqual(outil.info["coin"], [36, 34, 5])
                clic(6, 8)
                outil.valider(None)
                self.assertFalse(outil.valides)
                outil.curseur.set_val(2)
                outil.borne(2, "minimum_xyz")
                outil.curseur.set_val(9)
                outil.borne(2, "maximum_xyz")
                outil.valider(None)
                self.assertEqual(outil.nom, "b")
                self.assertEqual(outil.lire("a")["minimum_xyz"], [6, 8, 1])
                self.assertEqual(outil.lire("a")["maximum_xyz"], [36, 34, 8])
                self.assertEqual(outil.lire("a")["voxel_xyz"], [20, 20, 5])
                plt.close(outil.fig)
                outil = Annotation(dossier)
                self.assertEqual(outil.nom, "b")
                self.assertEqual(outil.valides, {"a"})
                plt.close(outil.fig)
