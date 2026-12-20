import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .folds import HERE, PARTIAL, manifest
from .pipeline import check, evaluate, objective, reports, train_all, dice


class Tests(unittest.TestCase):
    def test_guard(self):
        with self.assertRaises(ValueError):
            train_all(".", 1)

    def test_partial(self):
        z = torch.tensor([0., 3., -2.]).view(1, 3, 1, 1)
        y = torch.ones(1, 1, 1, dtype=torch.long)
        for flag in (True, False):
            losses = [objective(t, y, torch.tensor([flag])) for t in (z, z[:, [0, 2, 1]])]
            self.assertEqual(torch.allclose(*losses), flag)
        self.assertEqual(dice(y.bool(), y.bool()), 1)
        self.assertEqual(dice(y.bool(), ~y.bool()), 0)

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("imagesTr", "labelsTr", "out"):
                (root / name).mkdir()
            folds = json.loads((HERE / "folds.json").read_text())
            meta = dict(modality={"0":"T2","1":"ADC"},
                        labels={"0":"background","1":"PZ","2":"TZ"}, training=[])
            for pid in reversed(sum(folds, [])):
                y = np.zeros((24, 24, 2), np.uint8)
                y[4:16] = 1
                if pid not in PARTIAL:
                    y[8:12] = 2
                x = np.stack([y, y], -1)
                pair = dict(image=f"imagesTr/{pid}.nii.gz", label=f"labelsTr/{pid}.nii.gz")
                for k, a in (("image", x), ("label", y)):
                    nib.save(nib.Nifti1Image(a, np.eye(4)), root / pair[k])
                meta["training"].append(pair)
            f = root / "dataset.json"
            f.write_text(json.dumps(meta))
            check(root)
            cases, groups = manifest(root)
            model = torch.nn.Conv2d(2, 3, 1)
            rows = []
            for i, group in enumerate(groups, 1):
                rows.extend(evaluate(model, cases, group, i, root / "out"))
            self.assertEqual([r["n"] for r in reports(rows, root / "out")], [32, 30, 30])
            self.assertEqual(nib.load(root / "out/prostate_18.nii.gz").shape, y.shape)
            meta["training"].append(meta["training"][0])
            f.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                manifest(root)

    def test_restore_legacy_and_reject_invalid(self):
        from unittest.mock import patch
        from .pipeline import fit_fold
        x = torch.randn(2, 2, 64, 64)
        sample = (x, torch.ones(2, 64, 64, dtype=torch.long), torch.zeros(2, dtype=torch.bool))
        with tempfile.TemporaryDirectory() as tmp, patch("unet.pipeline.slices", return_value=sample):
            folder = Path(tmp)
            path = folder / "last.pt"

            def run(stop):
                fit_fold({"example": None}, [], 1, folder, 3, 2, device="cpu",
                         stop_after=stop, evaluate_held=False)

            run(1)
            state = torch.load(path, weights_only=True)
            del state["precision"]
            state["scaler"] = {"scale": 512.0}
            torch.save(state, path)
            original = path.read_bytes()
            run(2)
            self.assertEqual(original, (folder / "before-fp32-epoch-1.pt").read_bytes())
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["epoch"], 2)
            self.assertEqual(saved["precision"], "fp32")
            self.assertEqual(int(saved["optimizer"]["state"][0]["step"]), 2)
            valid = path.read_bytes()
            x.fill_(float("nan"))
            with self.assertRaisesRegex(FloatingPointError, "inputs"):
                run(3)
            self.assertEqual(valid, path.read_bytes())
            saved["optimizer"]["state"][0]["exp_avg"].fill_(float("inf"))
            torch.save(saved, path)
            with self.assertRaisesRegex(FloatingPointError, "saved optimizer"):
                run(3)
