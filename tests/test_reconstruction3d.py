import unittest

import matplotlib.pyplot as plt
import numpy as np

from src import reconstruction3d as r3


def masque_deux_zones():
    """Ellipsoïde de 18 mL environ, avec noyau central TZ d'environ 3,4 mL."""
    pas = (1.0, 1.0, 3.0)
    x, y, z = [np.arange(n) * p for n, p in zip((48, 48, 12), pas)]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    glande = ((X - 24) / 18) ** 2 + ((Y - 24) / 16) ** 2 + ((Z - 18) / 15) ** 2 <= 1
    noyau = ((X - 24) / 10) ** 2 + ((Y - 24) / 9) ** 2 + ((Z - 18) / 9) ** 2 <= 1
    zones = np.zeros(glande.shape, dtype=np.uint8)
    zones[glande] = 1
    zones[noyau] = 2
    return zones, pas


class TestReconstruction3D(unittest.TestCase):
    def test_champ_isotrope(self):
        zones, pas = masque_deux_zones()
        champ = r3.champ_isotrope(zones > 0, pas)
        self.assertEqual(champ.shape, (48, 48, 36))
        self.assertTrue(champ.any())

    def test_maillages_deux_zones(self):
        zones, pas = masque_deux_zones()
        regions = r3.maillages(zones, pas)
        self.assertEqual(set(regions), {"PZ", "TZ"})
        verts, faces = r3.maillage(zones > 0, pas)
        volume = r3.volume_maillage(verts, faces)
        self.assertGreater(volume, 15)
        self.assertLess(volume, 20)
        self.assertGreater(r3.aire_maillage(verts, faces), 0)

    def test_mesurer_deux_zones(self):
        zones, pas = masque_deux_zones()
        mesures = r3.mesurer(zones, pas)
        self.assertEqual(mesures["annotation"], "deux zones")
        self.assertGreater(mesures["volume_voxels_ml"], 14)
        self.assertLess(mesures["volume_voxels_ml"], 22)
        self.assertTrue(-6 < mesures["ecart_maillage_pct"] < 0)
        self.assertTrue(np.isfinite(mesures["aire_PZ_mm2"]))
        self.assertTrue(np.isfinite(mesures["aire_TZ_mm2"]))

    def test_mesurer_zone_globale(self):
        zones, pas = masque_deux_zones()
        globale = np.where(zones > 0, 1, 0).astype(np.uint8)
        mesures = r3.mesurer(globale, pas)
        self.assertEqual(mesures["annotation"], "globale")
        self.assertTrue(np.isnan(mesures["aire_PZ_mm2"]))
        self.assertTrue(np.isnan(mesures["aire_TZ_mm2"]))

    def test_figure_reutilise_les_maillages(self):
        zones, pas = masque_deux_zones()
        regions = r3.maillages(zones, pas)
        fig, rendus = r3.figure(zones, pas, "test", regions)
        self.assertIs(rendus, regions)
        plt.close(fig)
        globale = np.where(zones > 0, 1, 0).astype(np.uint8)
        fig, rendus = r3.figure(globale, pas, "test")
        self.assertEqual(set(rendus), {"prostate"})
        plt.close(fig)

    def test_masque_vide(self):
        pas = (1.0, 1.0, 1.0)
        vide = np.zeros((8, 8, 8), dtype=np.uint8)
        with self.assertRaises(ValueError):
            r3.maillages(vide, pas)
        with self.assertRaises(ValueError):
            r3.figure(vide, pas, "test")
