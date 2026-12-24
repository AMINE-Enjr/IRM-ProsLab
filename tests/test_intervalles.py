import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.intervalles import bootstrap_ic, executer, holm


class TestIntervalles(unittest.TestCase):
    def test_bootstrap_contient_la_moyenne(self):
        valeurs = [10, 20, 30, 40, 50]
        ic = bootstrap_ic(valeurs)
        self.assertEqual(ic["n"], 5)
        self.assertAlmostEqual(ic["moyenne"], 30.0)
        self.assertLess(ic["ic_bas"], 30.0)
        self.assertGreater(ic["ic_haut"], 30.0)
        self.assertEqual(ic, bootstrap_ic(valeurs))  # graine fixe

    def test_valeurs_manquantes_ignorees(self):
        ic = bootstrap_ic([1, 2, np.nan, 3])
        self.assertEqual(ic["n"], 3)
        self.assertAlmostEqual(ic["moyenne"], 2.0)

    def test_trop_peu_de_valeurs(self):
        with self.assertRaises(ValueError):
            bootstrap_ic([1, np.nan])

    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])

    def test_executer(self):
        with tempfile.TemporaryDirectory() as dossier:
            detail, apparies = executer(dossier)
            self.assertEqual(len(detail), 14)
            self.assertEqual(len(apparies), 5)
            self.assertEqual(apparies["n"].tolist(), [32, 30, 30, 28, 28])
            for nom in ("resume_ic.csv", "comparaisons_appariees.csv", "ic_dice.png", "ecarts_apparies.png"):
                self.assertTrue((Path(dossier) / nom).is_file())
            self.assertTrue((apparies["p_holm"] < 0.001).all())
            self.assertTrue((detail["ic_bas"] < detail["moyenne"]).all())
            self.assertTrue((detail["moyenne"] < detail["ic_haut"]).all())
