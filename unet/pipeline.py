"""Phase 4. L’importation du module ne lance aucun apprentissage."""
import csv
import shutil
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import UNet
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .folds import HERE, PARTIAL, manifest


def network():
    return UNet(spatial_dims=2, in_channels=2, out_channels=3,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)


def volume(pid, pair):
    image, label = map(nib.load, pair)
    a = image.get_fdata(dtype=np.float32)
    b = np.asarray(label.dataobj)
    if (b.ndim != 3 or a.shape != b.shape + (2,) or
            not np.allclose(image.affine, label.affine) or
            not np.isfinite(a).all() or not np.isin(b, [0, 1, 2]).all() or
            (2 not in b) != (pid in PARTIAL)):
        raise ValueError(f"Unexpected image or mask for {pid}")
    x = torch.from_numpy(a).permute(2, 3, 0, 1)
    std, mean = torch.std_mean(x, dim=(0, 2, 3), keepdim=True, correction=0)
    x = F.interpolate((x - mean) / std.clamp_min(1e-6), (256, 256),
                      mode="bilinear", align_corners=False)
    return x, torch.tensor(b.astype(np.int64)).movedim(2, 0), image


def slices(pid, pair):
    x, y, _ = volume(pid, pair)
    mask = F.interpolate(y[:, None].float(), (256, 256), mode="nearest")
    return x, mask[:, 0].long(), torch.full((len(x),), pid in PARTIAL)


def objective(logits, y, partial):
    # Regrouper PZ et TZ si la frontière interne manque.
    z = logits.float()
    binary = torch.stack((z[:, 0], z[:, 1:].logsumexp(1)), dim=1)
    ce = F.cross_entropy(z, y, reduction="none")
    fg = F.cross_entropy(binary, (y > 0).long(), reduction="none")
    prob = binary.softmax(1)[:, 1]
    truth = y > 0
    dice = (2 * (prob * truth).sum((1, 2)) + 1) / (
        prob.sum((1, 2)) + truth.sum((1, 2)) + 1)
    return torch.where(partial[:, None, None], fg, ce).mean() + 1 - dice.mean()


def dice(a, b):
    n = int(a.sum() + b.sum())
    return 2 * int((a & b).sum()) / n if n else 1.0


@torch.inference_mode()
def evaluate(model, cases, held, fold, folder):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for pid in held:
        x, y, image = volume(pid, cases[pid])
        logits = torch.cat([model(batch.to(device)).cpu() for batch in x.split(2)])
        pred = F.interpolate(logits, y.shape[1:], mode="bilinear",
                             align_corners=False).argmax(1)
        array = pred.movedim(0, 2).numpy().astype(np.uint8)
        nib.save(nib.Nifti1Image(array, image.affine), folder / (pid + ".nii.gz"))
        row = dict(patient=pid, fold=fold, whole=dice(pred > 0, y > 0))
        for k, name in enumerate(("PZ", "TZ"), 1):
            row[name] = None if pid in PARTIAL else dice(pred == k, y == k)
        rows.append(row)
    return rows


def reports(rows, folder):
    if len(rows) != 32 or len({r["patient"] for r in rows}) != 32:
        raise ValueError("Incomplete or duplicate out-of-fold results")
    summary = []
    for key in ("whole", "PZ", "TZ"):
        scores = [r[key] for r in rows if r[key] is not None]
        summary.append(dict(region=key, n=len(scores), mean=np.mean(scores),
                            sd=np.std(scores, ddof=1), median=np.median(scores)))
    for name, table in [("patients", rows), ("summary", summary)]:
        with (folder / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return summary


def validate_state(tree, name):
    if isinstance(tree, dict):
        for key, value in tree.items():
            validate_state(value, f"{name}.{key}")
    elif isinstance(tree, (list, tuple)):
        for index, value in enumerate(tree):
            validate_state(value, f"{name}[{index}]")
    elif torch.is_tensor(tree) and not torch.isfinite(tree).all():
        raise FloatingPointError(f"Non-finite {name}. Checkpoint not replaced.")


def fit_fold(cases, held, fold, folder, epochs, batch_size, *,
             device="cuda", stop_after=None, evaluate_held=True):
    if stop_after is not None and evaluate_held:
        raise ValueError("Partial runs cannot evaluate held-out patients")
    cuda = device == "cuda"
    folder.mkdir(exist_ok=True)
    train = sorted(set(cases) - set(held))
    config = dict(train=train, held=held, fold=fold, batch=batch_size, epochs=epochs)
    torch.manual_seed(42 + fold)
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = folder / "last.pt"
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Checkpoint configuration mismatch. Use a new output folder.")
        validate_state(state["model"], "saved model")
        validate_state(state["optimizer"], "saved optimizer")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["gpu"])
        start = state["epoch"]
        if "precision" not in state and start < epochs:
            backup = folder / f"before-fp32-epoch-{start}.pt"
            if not backup.exists():
                tmp = backup.with_suffix(".tmp")
                shutil.copyfile(path, tmp)
                tmp.replace(backup)
            print("Preserved original checkpoint", backup, flush=True)
        print(f"Fold {fold}: restored epoch {start}, FP32", flush=True)
    if start < epochs:
        data = TensorDataset(*(torch.cat(items) for items in zip(
            *(slices(pid, cases[pid]) for pid in train))))
        loader = DataLoader(data, batch_size=batch_size, shuffle=True)
        for epoch in range(start, min(epochs, stop_after or epochs)):
            model.train()
            total = 0.
            for batch, (x, y, partial) in enumerate(loader, 1):
                where = f"fold {fold}, epoch {epoch + 1}, batch {batch}"
                opt.zero_grad(set_to_none=True)
                validate_state(x, f"inputs at {where}")
                logits = model(x.to(device))
                validate_state(logits, f"FP32 logits at {where}")
                loss = objective(logits, y.to(device), partial.to(device))
                validate_state(loss, f"loss at {where}")
                loss.backward()
                norm = torch.nn.utils.get_total_norm(
                    [p.grad for p in model.parameters() if p.grad is not None])
                validate_state(norm, f"gradient norm at {where}")
                opt.step()
                total += loss.item() * len(x)
            validate_state(model.state_dict(), "model at " + where)
            validate_state(opt.state_dict(), "optimizer at " + where)
            tmp = path.with_suffix(".tmp")
            torch.save(dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                            precision="fp32", epoch=epoch + 1,
                            cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if cuda else None), tmp)
            tmp.replace(path)
            print(f"Fold {fold}, epoch {epoch + 1}/{epochs}, FP32 loss={total / len(data):.5f}", flush=True)
    if evaluate_held:
        return evaluate(model, cases, held, fold, folder)


def train_all(root, epochs, *, batch_size=2, output=HERE / "runs", confirm=False):
    if confirm is not True or epochs < 1 or batch_size < 1:
        raise ValueError("Explicit confirmation and positive epoch and batch counts required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Keep outputs outside the dataset")
    cases, folds = manifest(root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "folds.json").write_text(json.dumps(folds, indent=2))
    rows = []
    for i, held in enumerate(folds, 1):
        rows.extend(fit_fold(cases, held, i, output / str(i), epochs, batch_size))
    return reports(rows, output)


@torch.inference_mode()
def check(root):
    cases, folds = manifest(Path(root))
    print("Verified folds", list(map(len, folds)))
    for pid, pair in cases.items():
        volume(pid, pair)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = network().to(device).eval()
    x, _, _ = slices(folds[0][0], cases[folds[0][0]])
    out = model(x[:2].to(device))
    if tuple(out.shape) != (2, 3, 256, 256) or not torch.isfinite(out).all():
        raise ValueError("Unexpected forward pass")
    print(device, tuple(out.shape), "OK, no training")


if __name__ == "__main__":
    import sys
    check(sys.argv[1])
