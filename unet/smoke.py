"""Two short epochs with a fresh model and optimizer restored between them."""
import sys
import tempfile
from pathlib import Path

import torch

from .pipeline import fit_fold, manifest
from .folds import PARTIAL


def smoke(cases, folds, device="cuda"):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        print(torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()
    train = sorted(set(cases) - set(folds[0]))
    ids = [next(p for p in train if p not in PARTIAL),
           next(p for p in train if p in PARTIAL)]
    subset = {p: cases[p] for p in ids}
    print("Training subset only", ids, flush=True)
    with tempfile.TemporaryDirectory(prefix="unet-smoke-") as tmp:
        folder = Path(tmp)
        previous = None
        steps = 0
        for epoch in (1, 2):
            fit_fold(subset, folds[0], 1, folder, 2, 2, device=device,
                     stop_after=epoch, evaluate_held=False)
            state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            moments = state["optimizer"]["state"]
            current = max((int(v["step"]) for v in moments.values()), default=0)
            weights = state["model"]
            if state["epoch"] != epoch or current <= steps:
                raise RuntimeError("Optimizer did not advance")
            if not all(torch.isfinite(w).all() for w in weights.values()):
                raise RuntimeError("Nonfinite weights")
            if previous is not None and all(torch.equal(previous[k], w) for k, w in weights.items()):
                raise RuntimeError("Parameters unchanged after resume")
            previous, steps = weights, current
            print("Checkpoint epoch", epoch, "optimizer steps", steps)
    if device == "cuda":
        print("Peak PyTorch allocated / reserved (MiB)",
              torch.cuda.max_memory_allocated() // 2**20,
              torch.cuda.max_memory_reserved() // 2**20)
    print("PASS: training and checkpoint resume. Temporary weights removed.")


if __name__ == "__main__":
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() /
            "Desktop/Mini Project IRM/Mini Project IRM Prostate/Mini Project IRM Prostate/Task05_Prostate")
    smoke(*manifest(root))
