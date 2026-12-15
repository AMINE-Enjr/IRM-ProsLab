"""Vérifications sur de petites IRM simulées sans fichier de référence."""
from pathlib import Path
from unittest.mock import patch
import unittest

import nibabel as nib
import numpy as np

from src.initialisation import initialiser
from src.limites import verifier


class TestInitialisation(unittest.TestCase):
    @patch("src.initialisation.liste_cas", return_value={"cible": (Path("imagesTr/test.nii.gz"), None)})
    @patch("src.initialisation.nib.load")
    def test_exclusion_et_coordonnees(self, chargement, catalogue):
        forme = (60, 60, 20, 2)
        chargement.return_value = nib.Nifti1Image(np.ones(forme), np.diag([1, 1, 3, 1]))
        exemple = ([.5, .5, .5], [30, 20, 30], [.2, .3])
        exemples = {"autre": exemple, "cible": None}
        a = initialiser("cible", exemples)
        del exemples["cible"]
        b = initialiser("cible", exemples)
        self.assertEqual(a, b)
        self.assertEqual(a["exemples"], ["autre"])
        self.assertEqual(a["minimum_xyz"], [15, 20, 5])
        self.assertEqual(a["maximum_xyz"], [44, 39, 14])
        verifier(a["minimum_xyz"], a["maximum_xyz"], a["voxel_xyz"], forme[:3])
