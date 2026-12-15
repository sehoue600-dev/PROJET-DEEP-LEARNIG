"""Interprétation : poids accordé à chaque modalité, Grad-CAM par modalité, analyse des
erreurs par type de surface et galerie de prédictions.

    python -m floodfusion.interpret --data /content/sen1floods11 --runs runs --out resultats --seed 0

Sorties dans resultats/interpretation/ :
    poids_modalites_portes.csv    porte apprise g (poids de S1) par échelle et par scénario (modèle à attention croisée)
    attribution_gradient.csv      part de S1 / S2 dans |gradient x entrée| (fusion précoce et attention croisée)
    erreurs_par_surface.csv       taux d'erreur par type de surface (catégories approchées par indices spectraux)
    gradcam_<tuile>.png           Grad-CAM S1 / S2 et carte de la porte pour quelques tuiles
    galerie_<scenario>.png        prédictions des principaux modèles
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import Sen1Floods11, get_norm_stats, simulate_clouds, scenario_rng
from .evaluate import find_runs, load_run
from .models import FusionNet
from .train import predict_proba, to_device

SCENARIOS = ["full", "clouds_50", "s2_missing"]


# ------------------------------------------------------------------ poids des modalités
@torch.no_grad()
def gate_stats(model: FusionNet, data, stats, split, device):
    rows = []
    for sc in SCENARIOS:
        ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
        sums = np.zeros((4, 3))  # échelle x (tous, eau, non-eau) : somme de g
        cnts = np.zeros((4, 3))
        for batch in DataLoader(ds, 2):
            batch = to_device(batch, device)
            model(batch)
            lab = batch["label"]
            for i, g in enumerate(model.last_gates):
                g = F.interpolate(g.float(), size=lab.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
                for j, m in enumerate([lab >= 0, lab == 1, lab == 0]):
                    sums[i, j] += g[m].sum().item()
                    cnts[i, j] += m.sum().item()
        for i, stride in enumerate([4, 8, 16, 32]):
            r = sums[i] / np.maximum(cnts[i], 1)
            rows.append({"scenario": sc, "echelle (pas)": stride, "poids S1 (tous pixels)": r[0],
                         "poids S1 (eau)": r[1], "poids S1 (non-eau)": r[2],
                         "poids S2 (tous pixels)": 1 - r[0]})
    return pd.DataFrame(rows)


def grad_x_input(model, data, stats, split, device, name, max_tiles=40):
    rows = []
    for sc in SCENARIOS[:2]:
        ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
        ds.ids = ds.ids[:max_tiles]
        a1 = a2 = 0.0
        for batch in DataLoader(ds, 1):
            batch = to_device(batch, device)
            batch["s1"].requires_grad_(True)
            batch["s2"].requires_grad_(True)
            logits = model(batch)[:, 0]
            valid = batch["label"] >= 0
            target = (logits * ((logits > 0) & valid)).sum()
            model.zero_grad(set_to_none=True)
            target.backward()
            a1 += (batch["s1"].grad * batch["s1"]).abs().sum().item()
            a2 += (batch["s2"].grad * batch["s2"]).abs().sum().item()
        rows.append({"modele": name, "scenario": sc, "part S1": a1 / max(a1 + a2, 1e-12),
                     "part S2": a2 / max(a1 + a2, 1e-12)})
    return rows


# ------------------------------------------------------------------------- Grad-CAM
def gradcam_fusion(model: FusionNet, batch):
    """Grad-CAM sur le dernier étage de chaque encodeur ; cible = logits des pixels prédits eau."""
    feats = {}

    def hook(key):
        def fn(_, __, out):
            f = out[-1]
            f.retain_grad()
            feats[key] = f
        return fn

    h1 = model.s1_enc.register_forward_hook(hook("s1"))
    h2 = model.s2_enc.register_forward_hook(hook("s2"))
    try:
        logits = model(batch)[:, 0]
        target = (logits * (logits > 0)).sum()
        model.zero_grad(set_to_none=True)
        target.backward()
    finally:
        h1.remove()
        h2.remove()
    cams = {}
    size = batch["s1"].shape[-2:]
    for k, f in feats.items():
        w = f.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * f).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0]
        cams[k] = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
    gate = F.interpolate(model.last_gates[0].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
    return cams, gate.detach().cpu().numpy(), torch.sigmoid(logits[0]).detach().cpu().numpy()


def rgb(s2_raw, scale):
    x = np.stack([s2_raw[3], s2_raw[2], s2_raw[1]], -1) / scale
    x = np.nan_to_num(x)
    return np.clip(x / max(np.percentile(x, 98), 1e-6), 0, 1)


def label_img(lab):
    out = np.zeros(lab.shape + (3,))
    out[lab == 1] = (0.15, 0.49, 0.88)
    out[lab == 0] = (0.93, 0.93, 0.93)
    out[lab < 0] = (0.55, 0.55, 0.55)
    return out


def raw_s2(ds, i, scenario):
    t = ds._raw(i)
    s2 = t["s2"]
    if scenario.startswith("clouds_"):
        s2 = simulate_clouds(s2, int(scenario.split("_")[1]) / 100, scenario_rng(t["id"], scenario), ds.scale)
    return t, s2


def save_gradcams(model, data, stats, split, device, out_dir, tiles):
    for sc in ["full", "clouds_50"]:
        ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
        for tid in tiles:
            i = ds.ids.index(tid)
            batch = to_device({k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
                               for k, v in ds[i].items()}, device)
            cams, gate, prob = gradcam_fusion(model, batch)
            t, s2 = raw_s2(ds, i, sc)
            panels = [(rgb(s2, ds.scale), "S2 (vraies couleurs)"), (t["s1"][1], "S1 VH (dB)"),
                      (label_img(t["label"]), "Vérité terrain"), (prob > 0.5, "Prédiction"),
                      (cams["s1"], "Grad-CAM encodeur S1"), (cams["s2"], "Grad-CAM encodeur S2"),
                      (gate, "Porte : poids de S1")]
            fig, axs = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.6), dpi=150)
            for ax, (img, title) in zip(axs, panels):
                cmap = None if np.ndim(img) == 3 else ("gray" if title.startswith("S1") else
                                                     "Blues" if title == "Prédiction" else "magma")
                vmin, vmax = (0, 1) if title.startswith(("Grad", "Porte")) else (None, None)
                ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(title, fontsize=8)
                ax.axis("off")
            fig.suptitle(f"{tid} — scénario {sc}", fontsize=9, x=0.01, ha="left")
            fig.tight_layout()
            fig.savefig(out_dir / f"gradcam_{tid}_{sc}.png", bbox_inches="tight")
            plt.close(fig)


# ------------------------------------------------------------- erreurs par type de surface
def surface_masks(s1_raw, s2_raw, label):
    """Catégories approchées (pas de carte d'occupation du sol dans Sen1Floods11) :
    - ville / bâti : NDBI > 0 et NDVI < 0,25
    - végétation : NDVI > 0,5 (parmi les pixels d'eau : végétation inondée probable)
    - surfaces sombres en radar hors eau : VH < -24 dB et label non-eau
      (ombres de relief, surfaces lisses : pièges classiques du radar)
    """
    b4, b8, b11 = s2_raw[3], s2_raw[7], s2_raw[11]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndbi = (b11 - b8) / (b11 + b8 + 1e-6)
    vh = s1_raw[1]
    valid = label >= 0
    return {
        "Ville / bâti": valid & (ndbi > 0) & (ndvi < 0.25),
        "Végétation (eau sous végétation si label eau)": valid & (ndvi > 0.5),
        "Surfaces sombres en radar hors eau (ombres de relief probables)": valid & (vh < -24) & (label == 0),
        "Tous les pixels": valid,
    }


@torch.no_grad()
def surface_errors(models: dict, data, stats, split, device):
    ds = Sen1Floods11(data, split, stats, cache=False)
    acc = {}
    for i in range(len(ds)):
        t = ds._raw(i)
        batch = to_device({k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
                           for k, v in ds[i].items()}, device)
        masks = surface_masks(np.nan_to_num(t["s1"], nan=0), np.nan_to_num(t["s2"], nan=0), t["label"])
        y = t["label"]
        for name, model in models.items():
            pred = (predict_proba(model, batch)[0] > 0.5).cpu().numpy()
            for cat, m in masks.items():
                a = acc.setdefault((name, cat), np.zeros(4))
                a += [np.sum(m & pred & (y == 1)), np.sum(m & pred & (y == 0)),
                      np.sum(m & ~pred & (y == 1)), np.sum(m & ~pred & (y == 0))]
    rows = []
    for (name, cat), (tp, fp, fn, tn) in acc.items():
        n = tp + fp + fn + tn
        rows.append({"modele": name, "surface": cat, "pixels": int(n),
                     "part eau (label)": (tp + fn) / max(n, 1),
                     "taux de fausses alarmes (FP / non-eau)": fp / max(fp + tn, 1),
                     "rappel eau (TP / eau)": tp / max(tp + fn, 1) if tp + fn else np.nan,
                     "IoU eau": tp / max(tp + fp + fn, 1) if tp + fn else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- galerie
@torch.no_grad()
def gallery(models: dict, data, stats, split, device, out_dir, tiles):
    for sc in SCENARIOS:
        ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
        ncol = 3 + len(models)
        fig, axs = plt.subplots(len(tiles), ncol, figsize=(2.1 * ncol, 2.2 * len(tiles)), dpi=150, squeeze=False)
        for r, tid in enumerate(tiles):
            i = ds.ids.index(tid)
            t, s2 = raw_s2(ds, i, sc)
            batch = to_device({k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
                               for k, v in ds[i].items()}, device)
            s2_img = rgb(s2, ds.scale) if sc != "s2_missing" else np.zeros(t["label"].shape + (3,))
            panels = [(s2_img, "S2" if sc != "s2_missing" else "S2 absent"), (t["s1"][1], "S1 VH"),
                      (label_img(t["label"]), "Vérité")]
            for name, model in models.items():
                p = predict_proba(model, batch)[0].cpu().numpy() > 0.5
                panels.append((label_img(np.where(t["label"] < 0, -1, p.astype(int))), name))
            for c, (img, title) in enumerate(panels):
                ax = axs[r, c]
                ax.imshow(img, cmap="gray" if np.ndim(img) == 2 else None)
                ax.axis("off")
                if r == 0:
                    ax.set_title(title, fontsize=8)
            axs[r, 0].text(-8, 256, tid, rotation=90, va="center", ha="right", fontsize=7)
        fig.suptitle(f"Scénario : {sc}", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / f"galerie_{sc}.png", bbox_inches="tight")
        plt.close(fig)


def pick_tiles(data, stats, split, n=4):
    """Tuiles de test avec une part d'eau notable, de pays différents."""
    ds = Sen1Floods11(data, split, stats, cache=False)
    cands = []
    for i, tid in enumerate(ds.ids):
        lab = ds._raw(i)["label"]
        valid = (lab >= 0).sum()
        if valid:
            cands.append(((lab == 1).sum() / valid, tid))
    cands.sort(reverse=True)
    chosen, countries = [], set()
    for frac, tid in cands:
        c = tid.split("_")[0]
        if c not in countries and 0.05 < frac < 0.8:
            chosen.append(tid)
            countries.add(c)
        if len(chosen) == n:
            break
    return chosen or [t for _, t in cands[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="resultats")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out) / "interpretation"
    out.mkdir(parents=True, exist_ok=True)
    stats = get_norm_stats(a.data)
    runs = find_runs(a.runs)

    def get(exp):
        p = runs.get(exp, {}).get(a.seed)
        return load_run(p, device)[0] if p else None

    names = {"unet_s1": "U-Net S1", "unet_s1s2": "Fusion précoce", "unet_s1s2_md": "Fusion précoce + MD",
             "xattn_md": "Attention croisée + MD"}
    models = {lbl: m for e, lbl in names.items() if (m := get(e)) is not None}
    tiles = pick_tiles(a.data, stats, a.split)
    print("tuiles choisies :", tiles)

    xattn = models.get("Attention croisée + MD")
    if xattn is not None:
        gate_stats(xattn, a.data, stats, a.split, device).to_csv(out / "poids_modalites_portes.csv", index=False)
        save_gradcams(xattn, a.data, stats, a.split, device, out, tiles[:3])
    attr = []
    for lbl in ["Fusion précoce", "Attention croisée + MD"]:
        if lbl in models:
            attr += grad_x_input(models[lbl], a.data, stats, a.split, device, lbl)
    if attr:
        pd.DataFrame(attr).to_csv(out / "attribution_gradient.csv", index=False)
    if models:
        surface_errors(models, a.data, stats, a.split, device).to_csv(out / "erreurs_par_surface.csv", index=False)
        gallery(models, a.data, stats, a.split, device, out, tiles)
    print("interprétation écrite dans", out)


if __name__ == "__main__":
    main()
