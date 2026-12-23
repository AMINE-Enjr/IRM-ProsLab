"""V2: patient-separated validation, balanced training and native-grid scoring."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .folds import HERE, PARTIAL, manifest
from .pipeline import dice, evaluate, network, reports, slices, validate_state, volume

ROOT = Path.home() / "Desktop/Mini Project IRM/Mini Project IRM Prostate/Mini Project IRM Prostate/Task05_Prostate"
OUT = HERE / "runs_v2"


def partition(cases, held, fold):
    pool = sorted(set(cases) - set(held))
    val = sorted(random.Random(42 + fold).sample(sorted(set(pool) - PARTIAL), 4))
    return sorted(set(pool) - set(val)), val


def prepare(cases, ids):
    x, y, partial = [torch.cat(col) for col in zip(*(slices(p, cases[p]) for p in ids))]
    counts = torch.bincount(y[~partial].flatten(), minlength=3).float()
    if counts.min() == 0:
        raise ValueError("Missing class in inner training data")
    weights = (counts[0] / counts).sqrt().clamp(1, 20)
    return (x, y, partial), weights


def sample_order(y, partial):
    # Total probability mass per available stratum: PZ, other prostate, empty.
    pz = (y == 1).flatten(1).any(1) & ~partial
    fg = (y > 0).flatten(1).any(1)
    mass = torch.zeros(len(y))
    for mask, share in [(pz, .65), (fg & ~pz, .20), (~fg, .15)]:
        mass[mask] = share / mask.sum().clamp_min(1)
    return torch.multinomial(mass, len(y), replacement=True)


def augment(x, y):
    # Same spatial transform on both channels and the mask.
    if torch.rand(()) < .5:
        x, y = x.flip(2), y.flip(1)
    angle = (torch.rand(len(x), device=x.device) - .5) * math.radians(20)
    c, s = angle.cos(), angle.sin()
    zero = torch.zeros_like(c)
    theta = torch.stack((c, -s, zero, s, c, zero), 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)
    gain = .9 + .2 * torch.rand_like(x[:, :, :1, :1])
    return x * gain + .05 * torch.randn_like(gain), y[:, 0].long()


def soft_loss(p, t):
    return 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)


def objective(z, y, partial, weights):
    # Marginal likelihood for cases with no reliable zonal boundary.
    logp = z.log_softmax(1)
    fg = y > 0
    known = ~partial[:, None, None]
    exact = -logp.gather(1, y[:, None])[:, 0]
    binary = -torch.where(fg, logp[:, 1:].logsumexp(1), logp[:, 0])
    w = torch.where(known, weights[y], torch.where(fg, weights[1:].mean(), weights[0]))
    ce = (torch.where(known, exact, binary) * w).sum() / w.sum()
    p = logp.exp()
    whole = soft_loss(p[:, 1:].sum(1), fg)
    zones = [soft_loss(p[:, k] * known, (y == k) & known) for k in (1, 2)]
    return ce + .5 * whole + sum(zones) / 2


def update(model, opt, batch, weights, transform=True):
    x, y, partial = batch
    model.train()
    if transform:
        x, y = augment(x, y)
    opt.zero_grad(set_to_none=True)
    loss = objective(model(x), y, partial, weights)
    validate_state(loss, "training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item()


@torch.inference_mode()
def validation(model, cases, ids, device):
    model.eval()
    scores = []
    for pid in ids:
        x, y, _ = volume(pid, cases[pid])
        z = torch.cat([model(b.to(device)).cpu() for b in x.split(2)])
        validate_state(z, "validation logits")
        pred = F.interpolate(z, y.shape[1:], mode="bilinear", align_corners=False).argmax(1)
        scores.append([dice(pred == k, y == k) for k in (1, 2)] +
                      [dice(pred > 0, y > 0), int(not (pred == 1).any())])
    return dict(zip(("PZ", "TZ", "whole", "empty_PZ"),
                    [mean(col) if i < 3 else sum(col) for i, col in enumerate(zip(*scores))]))


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def fit(cases, held, fold, folder, epochs, device, stop=None):
    train, val = partition(cases, held, fold)
    config = dict(version=2, train=train, val=val, held=held, fold=fold, epochs=epochs,
                  lr=.0003, batch=2, seed=42 + fold)
    folder.mkdir(parents=True, exist_ok=True)
    plan = folder / "split.json"
    if plan.exists() and json.loads(plan.read_text()) != config:
        raise ValueError("Split or configuration changed")
    plan.write_text(json.dumps(config, indent=2))
    torch.manual_seed(config["seed"])
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    last = folder / "last.pt"
    history, best, best_epoch = [], None, 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Incompatible V2 checkpoint")
        validate_state(state, "checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
    if len(history) < epochs:
        data, weights = prepare(cases, train)
        weights = weights.to(device)
        print("Fold", fold, "class weights", weights.tolist(), flush=True)
        for epoch in range(len(history) + 1, (stop or epochs) + 1):
            total = 0.
            for idx in sample_order(data[1], data[2]).split(2):
                batch = tuple(t[idx].to(device) for t in data)
                total += len(idx) * update(model, opt, batch, weights)
            metrics = validation(model, cases, val, device)
            score = (metrics["PZ"] + metrics["TZ"]) / 2
            if not history or score > history[best_epoch - 1]["score"]:
                best_epoch = epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = dict(epoch=epoch, loss=total / len(data[0]), score=score, **metrics)
            history.append(row)
            validate_state(model.state_dict(), "model")
            validate_state(opt.state_dict(), "optimizer")
            save(last, dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                            epoch=epoch, history=history, best=best, best_epoch=best_epoch,
                            weights=weights.tolist(), cpu=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state() if device == "cuda" else None))
            print("Fold", fold, row, flush=True)
    (folder / "history.json").write_text(json.dumps(history, indent=2))
    if len(history) == epochs:
        model.load_state_dict(best)
        save(folder / "best.pt", dict(model=best, epoch=best_epoch, config=config))
        return evaluate(model, cases, held, fold, folder)


def probe(cases, folds, device, steps=40):
    # Overfit a fixed pair of positive training slices, without augmentation.
    train, _ = partition(cases, folds[0], 1)
    ids = [p for p in train if p not in PARTIAL][:2]
    torch.manual_seed(43)
    data, weights = prepare(cases, ids)
    counts = (data[1] == 1).sum((1, 2))
    boundary = volume(ids[0], cases[ids[0]])[0].shape[0]
    idx = [counts[:boundary].argmax().item(), boundary + counts[boundary:].argmax().item()]
    if counts[idx].min() == 0:
        raise ValueError("Probe needs two PZ-positive slices")
    batch = tuple(t[idx].to(device) for t in data)
    weights = weights.to(device)
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    print("Training-only probe", ids, flush=True)
    for step in range(steps + 1):
        if step:
            update(model, opt, batch, weights, transform=False)
        if step % 10 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                z = model(batch[0])
                loss = objective(z, *batch[1:], weights).item()
                pred = z.argmax(1)
                pz, tz = [dice(pred == k, batch[1] == k) for k in (1, 2)]
                print(f"Step {step}: loss={loss:.4f} PZ={pz:.4f} TZ={tz:.4f} "
                      f"PZ pixels={int((pred == 1).sum())}", flush=True)
                if step == 0:
                    initial = loss, pz
    print("PZ learning signal" if loss < initial[0] and pz > initial[1] else "Review probe")
    return initial, (loss, pz)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "train"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    cases, folds = manifest(args.root)
    if args.mode == "probe":
        probe(cases, folds, "cuda")
        return
    if not args.confirm:
        parser.error("Full training requires --confirm")
    if OUT.resolve().is_relative_to(args.root.resolve()) or OUT.resolve() == (HERE / "runs").resolve():
        parser.error("Unsafe output directory")
    OUT.mkdir(exist_ok=True)
    (OUT / "folds.json").write_text(json.dumps(folds, indent=2))
    rows = []
    for i, held in enumerate(folds, 1):
        rows.extend(fit(cases, held, i, OUT / str(i), 50, "cuda"))
    print(reports(rows, OUT))


if __name__ == "__main__":
    main()
