import unittest
import numpy as np

from src.metriques import dice, pire_coupe
from src.pretraitement import grille_initiale, grille_locale, CENTRE
from src.segmentation import composante_germe, CLIC, TAILLE


class TestPhase2(unittest.TestCase):
    def test_dice(self):
        a = np.zeros((8, 8, 8), dtype=bool)
        self.assertEqual(dice(a, a), 1)
        a[:4] = True
        self.assertEqual(dice(a, a), 1)
        self.assertEqual(dice(a, ~a), 0)
        self.assertEqual(dice(a, np.roll(a, 2, axis=0)), .5)

    def test_coupe_vide_et_egalite(self):
        p = np.zeros((6, 6, 5), dtype=bool)
        r = p.copy()
        r[1:3, 1:3, 1] = True
        p[1:5, 1:5, 3] = True
        self.assertEqual(pire_coupe(p, r), 3)

    def test_conserver_clic(self):
        a = np.zeros((30, 28, 12), dtype=float)
        clic = np.array([13, 10, 7])
        a[tuple(clic)] = 1
        pas = [.625, .625, 3.6]
        locale = grille_locale(a, pas, clic)
        self.assertAlmostEqual(locale[(CENTRE,)*3], 1)
        retour = grille_initiale(locale > .5, a.shape, pas, clic)
        self.assertTrue(retour[tuple(clic)])

    def test_composante(self):
        zone = np.zeros(TAILLE, dtype=bool)
        zone[CLIC] = True
        zone[1:5, 1:5, 1:5] = True
        self.assertEqual(composante_germe(zone).sum(), 1)
