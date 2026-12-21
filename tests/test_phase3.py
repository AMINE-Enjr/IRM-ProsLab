"""Contrôles géométriques sur des objets dont les dimensions sont connues."""
import unittest
import numpy as np
from src.geometrie import mesurer_masque, variantes
from src.mesure_manuelle import calcul


class TestGeometrie(unittest.TestCase):
    def test_mesure_manuelle(self):
        resultat = calcul([(0, 1), (20, 1), (3, 10), (3, 0)], [2, 6], (.5, 1, 2))
        self.assertAlmostEqual(resultat["ellipsoide_ml"], np.pi/6)

    def test_pave(self):
        a = np.zeros((24, 16, 8), bool)
        a[2:22, 3:13, 1:6] = True
        m = mesurer_masque(a, (.5, 1, 2))
        self.assertEqual(m["voxels_ml"], 1)
        self.assertAlmostEqual(m["ellipsoide_ml"], np.pi/6)
        self.assertEqual(m["coupe_max"], 2)
        self.assertEqual(m["hauteur_mm"], 10)

    def test_vide(self):
        m = mesurer_masque(np.zeros((3, 4, 5), bool), (1, 1, 1))
        self.assertEqual(m["voxels_ml"], 0)
        self.assertTrue(np.isnan(m["ellipsoide_ml"]))

    def test_diametres_sur_meme_coupe(self):
        a = np.zeros((12, 12, 6), bool)
        a[:, 2, 0] = True
        a[2:6, 1:9, 1] = True
        a[3, :, 3] = True
        m = mesurer_masque(a, (.5, .75, 3))
        self.assertEqual([m["droite_gauche_mm"], m["antero_posterieur_mm"], m["hauteur_mm"]], [2, 6, 12])

    def test_resolutions(self):
        a = np.ones((12, 14, 6), bool)
        for _, _, image, pas in variantes(a, (1, 1, 2)):
            self.assertAlmostEqual(mesurer_masque(image, pas)["voxels_ml"], 2.016)
