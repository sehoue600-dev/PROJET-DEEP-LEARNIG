"""Entraînement d'une expérience pour une graine.

    python -m floodfusion.train --data /content/sen1floods11 --exp xattn_md --seed 0

Sauvegarde runs/<exp>/seed<k>/best.pt (meilleur IoU eau sur la validation) et history.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config, save_environment
from .data import Sen1Floods11, get_norm_stats
from .experiments import EXPERIMENTS
from .metrics import Confusion
from .models import build_model, uses_s2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def masked_loss(logits, label):
    """BCE + Dice, calculées uniquement sur les pixels valides (label != -1)."""
    logits = logits[:, 0]
    valid = label >= 0
    if valid.sum() == 0:
        return logits.sum() * 0
    y = label[valid].float()
    z = logits[valid]
    bce = F.binary_cross_entropy_with_logits(z, y)
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def modality_dropout(batch, p: float):
    """Retire S2 (mis à zéro, s2_avail = False) pour une fraction p des exemples du lot."""
    if p <= 0:
        return batch
    drop = torch.rand(batch["s2"].shape[0], device=batch["s2"].device) < p
    batch["s2"] = batch["s2"] * (~drop).view(-1, 1, 1, 1).to(batch["s2"].dtype)
    batch["s2_avail"] = batch["s2_avail"] & ~drop
    return batch


@torch.no_grad()
def predict_proba(model, batch, amp=True):
    with torch.autocast(batch["s1"].device.type, enabled=amp and batch["s1"].is_cuda):
        return torch.sigmoid(model(batch).float())[:, 0]


@torch.no_grad()
def evaluate_loader(model, loader, device, amp=True) -> dict:
    model.eval()
    conf = Confusion()
    for batch in loader:
        batch = to_device(batch, device)
        conf.update(predict_proba(model, batch, amp) > 0.5, batch["label"])
    return conf.compute()


def train(data, exp, seed, out="runs", epochs=60, batch_size=8, crop=256, lr=5e-4,
          enc_lr_factor=0.2, patience=15, workers=2, pretrained=True, repeats=2,
          device=None, max_steps=None, verbose=True, md_prob=None):
    cfg = EXPERIMENTS[exp]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(seed)
    run_dir = Path(out) / exp / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    stats = get_norm_stats(data)
    train_ds = Sen1Floods11(data, "train", stats, train=True, crop=crop)
    train_ds.ids = train_ds.ids * repeats  # plusieurs recadrages par tuile et par époque
    val_ds = Sen1Floods11(data, "valid", stats)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, num_workers=workers, drop_last=True,
                          generator=g, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    val_dl = DataLoader(val_ds, 4, num_workers=workers, persistent_workers=workers > 0)

    model = build_model(cfg, pretrained).to(device)
    enc_ids = {id(p) for p in model.encoder_params()}
    other = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) in enc_ids], "lr": lr * enc_lr_factor},
                             {"params": other, "lr": lr}], weight_decay=1e-4)
    steps = epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr * enc_lr_factor, lr], total_steps=steps,
                                                pct_start=0.05)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    md = (cfg["md"] if md_prob is None or cfg["md"] == 0 else md_prob) if uses_s2(cfg.get("modality", cfg["arch"])) else 0.0

    best, best_ep, hist = -1.0, -1, []
    t0 = time.time()
    step = 0
    for ep in range(epochs):
        model.train()
        losses = []
        for batch in train_dl:
            batch = modality_dropout(to_device(batch, device), md)
            with torch.autocast(device.type, enabled=amp):
                loss = masked_loss(model(batch).float(), batch["label"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break
        val = evaluate_loader(model, val_dl, device, amp)
        row = {"epoch": ep, "loss": float(np.mean(losses)), "val_iou_water": val["iou_water"],
               "val_f1": val["f1"], "time_s": round(time.time() - t0, 1)}
        hist.append(row)
        if val["iou_water"] > best:
            best, best_ep = val["iou_water"], ep
            torch.save({"cfg": cfg, "exp": exp, "seed": seed, "state_dict": model.state_dict(),
                        "epoch": ep, "val": val}, run_dir / "best.pt")
        if verbose:
            print(f"[{exp} s{seed}] ep {ep:3d}  loss {row['loss']:.4f}  val IoU eau {val['iou_water']:.4f}"
                  f"  (meilleur {best:.4f} @ {best_ep})  {row['time_s']:.0f}s", flush=True)
        if (max_steps and step >= max_steps) or ep - best_ep >= patience:
            break

    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    n_params = sum(p.numel() for p in model.parameters())
    (run_dir / "summary.json").write_text(json.dumps({"exp": exp, "seed": seed, "best_val_iou": best,
                                                      "best_epoch": best_ep, "epochs_run": len(hist),
                                                      "time_s": round(time.time() - t0, 1),
                                                      "params": n_params,
                                                      "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                                                      "hyperparams": {"epochs": epochs, "batch_size": batch_size, "crop": crop,
                                                                      "lr": lr, "enc_lr_factor": enc_lr_factor,
                                                                      "patience": patience, "repeats": repeats, "md": md}},
                                                     indent=1))
    return best


def main():
    c = load_config()
    t = c["entrainement"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--exp", required=True, nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=c["graines"]["principales"])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=t["epoques_max"])
    ap.add_argument("--patience", type=int, default=t["patience"])
    ap.add_argument("--batch-size", type=int, default=t["taille_lot"])
    ap.add_argument("--lr", type=float, default=t["lr"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true", help="ignore les runs déjà terminés")
    a = ap.parse_args()
    save_environment(a.out)
    for exp in a.exp:
        for s in a.seeds:
            if a.skip_existing and (Path(a.out) / exp / f"seed{s}" / "summary.json").exists():
                print(f"déjà fait : {exp} graine {s}")
                continue
            train(a.data, exp, s, a.out, a.epochs, a.batch_size, crop=t["recadrage"], lr=a.lr,
                  enc_lr_factor=t["facteur_lr_encodeur"], patience=a.patience, workers=a.workers,
                  pretrained=not a.no_pretrained, repeats=t["repetitions_par_epoque"], max_steps=a.max_steps)


if __name__ == "__main__":
    main()
