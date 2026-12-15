import unittest

import numpy as np

from src.volumes import volume_ml


class TestVolume(unittest.TestCase):
    def test_pave_anisotrope(self):
        # Le pavé mesure 10 × 10 × 10 mm, avec du fond autour.
        masque = np.zeros((24, 12, 8), dtype=bool)
        masque[2:22, 1:11, 2:7] = True
        self.assertAlmostEqual(volume_ml(masque, (0.5, 1, 2)), 1.0)
        self.assertEqual(volume_ml(masque & False, (0.5, 1, 2)), 0)
