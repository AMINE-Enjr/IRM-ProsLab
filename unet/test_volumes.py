"""Contrôles synthétiques sans GPU, données réelles ni entraînement."""
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .volumes import analyser, exporter, mesurer


class TestVolumes(unittest.TestCase):
    def test_translation(self):
        a = np.zeros((5, 5, 5), bool)
        a[2, 2, 1] = True
        m = mesurer(a, np.roll(a, 1, axis=2), (0.5, 1, 4))
        self.assertAlmostEqual(m["reference_ml"], 0.002)
        self.assertEqual(m["dice"], 0)
        self.assertEqual(m["HD_mm"], 4)
        self.assertEqual(m["HD95_mm"], 4)
        vide = mesurer(a, a & False, (1, 1, 1))
        self.assertEqual(vide["erreur_pct"], -100)
        self.assertTrue(np.isnan(vide["HD95_mm"]))

    def test_controles_et_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "1").mkdir()
            a = np.zeros((6, 6, 6), np.uint8)
            a[1:3, 1:3, 1:3] = 1
            b = a.copy()
            b[3:5, 1:3, 1:3] = 2
            ref = base / "expert.nii.gz"
            affine = np.diag([1, 1, 2, 1])
            nib.save(nib.Nifti1Image(a, affine), ref)
            cas = {"prostate_18": (None, ref), "prostate_32": (None, ref)}
            for nom, masque in zip(cas, [a, b]):
                nib.save(nib.Nifti1Image(masque, affine), base / "1" / f"{nom}.nii.gz")
            scores = pd.DataFrame(dict(fold=[1, 1], whole=[1, 2/3]), index=list(cas))
            args = cas, [list(cas)], base, scores
            table = analyser(*args)
            exporter(table, base)
            bilan = pd.read_csv(base / "synthese.csv", sep=";", decimal=",").iloc[0]
            self.assertAlmostEqual(bilan.biais_ml, 0.008)
            self.assertAlmostEqual(bilan.erreur_absolue_pct, 50)
            self.assertTrue((base / "bland_altman.png").is_file())
            scores.loc["prostate_18", "whole"] = 0
            with self.assertRaisesRegex(ValueError, "Dice"):
                analyser(*args)
            nib.save(nib.Nifti1Image(a, np.eye(4)), base / "1/prostate_18.nii.gz")
            with self.assertRaisesRegex(ValueError, "grilles"):
                analyser(*args)
