"""Démonstration et export du meilleur modèle.

Export (poids en demi-précision + config + statistiques de normalisation dans un seul fichier,
assez petit pour GitHub, < 100 Mo) :
    python -m floodfusion.predict export --runs runs --data DATA --exp xattn_md --out weights

Prédiction sur des fichiers GeoTIFF (S2 facultatif : sans S2, le modèle passe en mode radar seul) :
    python -m floodfusion.predict run --weights weights/xattn_md_best.pt \
        --s1 Bolivia_103757_S1Hand.tif --s2 Bolivia_103757_S2Hand.tif --out demo/ [--clouds 50]

Sorties : <id>_proba.tif (probabilité d'eau, géoréférencée), <id>_masque.tif, <id>_apercu.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import S1_CLIP, get_norm_stats, scenario_rng, simulate_clouds, read_tif
from .models import build_model


# ----------------------------------------------------------------------------- export
def export_best(runs_dir, data, exp, out_dir) -> Path:
    cands = []
    for p in Path(runs_dir).glob(f"{exp}/seed*/summary.json"):
        s = json.loads(p.read_text())
        cands.append((s["best_val_iou"], p.parent / "best.pt", s["seed"]))
    if not cands:
        raise SystemExit(f"Aucun run entraîné pour {exp}")
    val, path, seed = max(cands)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{exp}_best.pt"
    torch.save({"cfg": ck["cfg"], "exp": exp, "seed": seed, "val_iou_water": val,
                "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()},
                "norm_stats": get_norm_stats(data)}, dest)
    print(f"{dest} : graine {seed}, IoU eau validation {val:.4f}, {dest.stat().st_size / 1e6:.1f} Mo")
    return dest


def load_weights(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"], pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return model.to(device).eval(), ck


# ------------------------------------------------------------------------- inférence
@torch.no_grad()
def predict_arrays(model, s1, s2, stats, clouds=0.0, tile_id="demo", device="cpu"):
    """s1 (2,H,W) en dB ; s2 (13,H,W) brut ou None. Renvoie la probabilité d'eau (H,W)."""
    m1 = np.array(stats["s1"]["mean"], np.float32)[:, None, None]
    sd1 = np.array(stats["s1"]["std"], np.float32)[:, None, None]
    m2 = np.array(stats["s2"]["mean"], np.float32)[:, None, None]
    sd2 = np.array(stats["s2"]["std"], np.float32)[:, None, None]
    s1 = np.clip(s1.astype(np.float32), *S1_CLIP)
    avail = s2 is not None
    if not avail:
        s2 = np.zeros((13,) + s1.shape[1:], np.float32)
    elif clouds > 0:
        s2 = simulate_clouds(s2.astype(np.float32), clouds / 100, scenario_rng(tile_id, f"clouds_{int(clouds)}"),
                             float(stats.get("s2_scale", 10000.0)))
    x1 = np.nan_to_num((s1 - m1) / sd1, nan=0.0, posinf=0.0, neginf=0.0)
    x2 = np.nan_to_num((s2 - m2) / sd2, nan=0.0, posinf=0.0, neginf=0.0) if avail else np.zeros_like(s2)
    h, w = x1.shape[1:]
    ph, pw = (-h) % 32, (-w) % 32  # les encodeurs divisent la résolution par 32
    t1 = F.pad(torch.from_numpy(x1)[None], (0, pw, 0, ph))
    t2 = F.pad(torch.from_numpy(x2)[None], (0, pw, 0, ph))
    batch = {"s1": t1.to(device), "s2": t2.to(device), "s2_avail": torch.tensor([avail], device=device)}
    p = torch.sigmoid(model(batch).float())[0, 0, :h, :w]
    return p.cpu().numpy(), s2


def _rgb(s2, scale=10000.0):
    x = np.stack([s2[3], s2[2], s2[1]], -1) / scale
    x = np.nan_to_num(x)
    return np.clip(x / max(np.percentile(x, 98), 1e-6), 0, 1)


def predict_files(weights, s1_path, s2_path=None, out_dir="demo", clouds=0.0, label_path=None, device=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_weights(weights, device)
    s1 = read_tif(s1_path)
    s2 = read_tif(s2_path) if s2_path else None
    tid = Path(s1_path).stem.replace("_S1Hand", "")
    prob, s2_used = predict_arrays(model, s1, s2, ck["norm_stats"], clouds, tid, device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(s1_path) as src:
        prof = src.profile.copy()
    prof.update(count=1, dtype="float32", nodata=None)
    with rasterio.open(out / f"{tid}_proba.tif", "w", **prof) as dst:
        dst.write(prob.astype(np.float32)[None])
    prof.update(dtype="uint8")
    with rasterio.open(out / f"{tid}_masque.tif", "w", **prof) as dst:
        dst.write((prob > 0.5).astype(np.uint8)[None])

    panels = [(_rgb(s2_used) if s2 is not None else np.zeros(prob.shape + (3,)),
               "S2" + (f" + {int(clouds)} % nuages" if clouds and s2 is not None else "" if s2 is not None else " absent")),
              (s1[1], "S1 VH (dB)"), (prob, "Probabilité d'eau"), (prob > 0.5, "Masque prédit")]
    if label_path:
        lab = read_tif(label_path)[0]
        panels.append((np.where(lab < 0, 0.5, lab), "Vérité terrain"))
    fig, axs = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.2), dpi=130)
    for ax, (img, title) in zip(axs, panels):
        ax.imshow(img, cmap=None if np.ndim(img) == 3 else ("gray" if "VH" in title else "Blues"),
                  vmin=None if "VH" in title or np.ndim(img) == 3 else 0, vmax=None if "VH" in title or np.ndim(img) == 3 else 1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{tid} — {ck['cfg']['label']}", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{tid}_apercu.png", bbox_inches="tight")
    plt.close(fig)
    return prob


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", default="runs")
    e.add_argument("--data", required=True)
    e.add_argument("--exp", nargs="+", default=["xattn_md"])
    e.add_argument("--out", default="weights")
    r = sub.add_parser("run")
    r.add_argument("--weights", required=True)
    r.add_argument("--s1", required=True)
    r.add_argument("--s2", default=None)
    r.add_argument("--label", default=None)
    r.add_argument("--clouds", type=float, default=0.0)
    r.add_argument("--out", default="demo")
    a = ap.parse_args()
    if a.cmd == "export":
        for exp in a.exp:
            export_best(a.runs, a.data, exp, a.out)
    else:
        predict_files(a.weights, a.s1, a.s2, a.out, a.clouds, a.label)


if __name__ == "__main__":
    main()
