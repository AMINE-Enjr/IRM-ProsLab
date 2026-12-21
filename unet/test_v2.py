import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from . import v2

FOLDS = json.loads((v2.HERE / "folds.json").read_text())
CASES = {p: p for group in FOLDS for p in group}


def synthetic(pid, pair):
    y = torch.zeros(2, 32, 32, dtype=torch.long)
    y[:, 6:26, 6:26] = 1
    if pid not in v2.PARTIAL:
        y[:, 10:22, 10:22] = 2
    x = torch.stack([(y == 1).float(), (y == 2).float()], dim=1)
    return x, y, torch.full((2,), pid in v2.PARTIAL)


class TestV2(unittest.TestCase):
    def test_partition(self):
        for i, held in enumerate(FOLDS, 1):
            train, val = v2.partition(CASES, held, i)
            self.assertEqual(sorted(train + val + held), sorted(CASES))
            self.assertEqual(len(val), 4)
            self.assertFalse(set(val) & v2.PARTIAL)

    def test_zones(self):
        z = torch.tensor([0., 5., -2.]).reshape(1, 3, 1, 1).requires_grad_()
        y = torch.ones(1, 1, 1, dtype=torch.long)
        for partial in [True, False]:
            a, b = [v2.objective(t, y, torch.tensor([partial]), torch.tensor([1., 8., 4.]))
                    for t in (z, z[:, [0, 2, 1]])]
            if partial:
                torch.testing.assert_close(a, b)
            else:
                self.assertLess(a.item(), b.item())
            b.backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    @patch.object(v2, "slices", synthetic)
    @patch.object(v2, "volume", synthetic)
    def test_learning(self):
        initial, final = v2.probe(CASES, FOLDS, "cpu", 40)
        self.assertLess(final[0], initial[0])
        self.assertGreater(final[1], initial[1])

    def test_resume(self):
        train, val = v2.partition(CASES, FOLDS[0], 1)
        def inputs(pid, pair):
            self.assertIn(pid, train)
            return synthetic(pid, pair)

        def valid(pid, pair):
            self.assertIn(pid, val)
            return synthetic(pid, pair)

        with tempfile.TemporaryDirectory() as tmp, patch.object(v2, "slices", inputs), \
                patch.object(v2, "volume", valid), patch.object(v2, "evaluate") as score, \
                patch.object(v2, "network", lambda: torch.nn.Conv2d(2, 3, 1)):
            def run(name, stop=None):
                folder = Path(tmp) / name
                v2.fit(CASES, FOLDS[0], 1, folder, 2, "cpu", stop)
                return torch.load(folder / "last.pt", weights_only=True)
            run("resume", 1)
            score.assert_not_called()
            resumed = run("resume")
            score.assert_called_once()
            self.assertEqual(score.call_args.args[2], FOLDS[0])
            full = run("full")
            self.assertEqual(full["history"], resumed["history"])
            torch.testing.assert_close(full["model"], resumed["model"])
            self.assertEqual(resumed["best_epoch"],
                             max(resumed["history"], key=lambda r: r["score"])["epoch"])
