"""Vérifier les coordonnées sans créer de vrais germes."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import nibabel as nib
import numpy as np

from src.cohorte import groupes, DEVELOPPEMENT, SANS_TZ
from src.germes import Placement


class TestGermes(unittest.TestCase):
    def test_groupes(self):
        cas = set(DEVELOPPEMENT) | SANS_TZ | {"prostate_10"}
        self.assertEqual(set(groupes(cas)[1]), SANS_TZ | {"prostate_10"})
        self.assertEqual(groupes(cas, par_zone=True)[1], ["prostate_10"])

    def test_clic_et_reprise(self):
        with tempfile.TemporaryDirectory() as tmp:
            racine = Path(tmp)
            image = racine / "imagesTr" / "exemple.nii.gz"
            image.parent.mkdir()
            irm = np.zeros((40, 30, 8, 2), dtype=np.float32)
            nib.save(nib.Nifti1Image(irm, np.eye(4)), image)
            cas = {"exemple": (image, None)}
            with patch("src.germes.liste_cas", return_value=cas):
                outil = Placement(racine, list(cas))
                outil.enregistrer(None)
                self.assertFalse(outil.fichier("exemple").exists())
                outil.curseur.set_val(3)
                for ax in outil.axes:
                    x, y = ax.transData.transform((9, 21))
                    clic = MouseEvent("button_press_event", outil.fig.canvas, x, y, button=1)
                    clic._process()
                    self.assertEqual(outil.point, [9, 21, 2])
                outil.curseur.set_val(4)
                outil.enregistrer(None)
                self.assertFalse(outil.fichier("exemple").exists())
                outil.revenir(None)
                outil.enregistrer(None)
                contenu = json.loads(outil.fichier("exemple").read_text(encoding="utf-8"))
                self.assertEqual(contenu["voxel_xyz"], [9, 21, 2])
                outil.ouvrir(0)
                self.assertEqual(outil.point, [9, 21, 2])
                self.assertEqual(outil.z, 2)
                plt.close(outil.fig)
