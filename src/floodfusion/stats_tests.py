"""Tests statistiques entre la méthode proposée et la meilleure baseline (exigence commune).

    python -m floodfusion.stats_tests --data DATA --runs runs --out resultats \
        --a xattn_md --b unet_s1s2 --split test --scenario full

Trois analyses complémentaires :

1. McNemar (pixels, graine par graine). Tableau 2 x 2 des pixels où un seul des deux modèles
   a raison : b = A juste / B faux, c = A faux / B juste. Statistique avec correction de
   continuité chi2 = (|b - c| - 1)^2 / (b + c), 1 degré de liberté. Avec des millions de pixels
   spatialement corrélés, ce test est presque toujours significatif : il est donné parce qu'il est
   exigé, mais on l'interprète avec prudence (pixels non indépendants).
2. Wilcoxon apparié sur l'IoU eau par tuile (moyenne des graines) : l'unité statistique est la
   tuile, beaucoup plus défendable que le pixel. Tuiles sans eau ni prédiction d'eau exclues.
3. Bootstrap (2000 tirages de tuiles) de la différence d'IoU eau cumulée : intervalle de
   confiance à 95 %.

Sorties : resultats/tests_statistiques.csv et resultats/iou_par_tuile_<A>_vs_<B>_<split>_<scenario>.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from .data import Sen1Floods11, get_norm_stats
from .evaluate import find_runs, load_run
from .experiments import EXPERIMENTS, LATE_FUSION
from .train import predict_proba, to_device


@torch.no_grad()
def tile_predictions(model, data, stats_, split, scenario, device, partner=None):
    """{tuile: (pred bool, label int8)} ; partner = 2e modèle pour la fusion tardive."""
    ds = Sen1Floods11(data, split, stats_, scenario=scenario, cache=False)
    out = {}
    for batch in DataLoader(ds, 2):
        ids = batch["id"]
        batch = to_device(batch, device)
        p = predict_proba(model, batch)
        if partner is not None and scenario != "s2_missing":
            p = (p + predict_proba(partner, batch)) / 2
        pred = (p > 0.5).cpu().numpy()
        lab = batch["label"].cpu().numpy()
        for k, tid in enumerate(ids):
            out[tid] = (pred[k], lab[k])
    return out


def model_predictions(runs, exp, seed, data, stats_, split, scenario, device):
    if exp in LATE_FUSION:
        e1, e2, _ = LATE_FUSION[exp]
        m1 = load_run(runs[e1][seed], device)[0]
        m2 = load_run(runs[e2][seed], device)[0]
        return tile_predictions(m1, data, stats_, split, scenario, device, partner=m2)
    return tile_predictions(load_run(runs[exp][seed], device)[0], data, stats_, split, scenario, device)


def mcnemar(pa, pb, y):
    v = y >= 0
    ca, cb = (pa == (y == 1))[v], (pb == (y == 1))[v]
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    if b + c == 0:
        return b, c, 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, chi2, float(stats.chi2.sf(chi2, 1))


def counts(p, y):
    v = y >= 0
    p, t = p[v], y[v] == 1
    return np.array([np.sum(p & t), np.sum(p & ~t), np.sum(~p & t)])  # tp, fp, fn


def iou(c):
    return c[0] / max(c.sum(), 1)


def run(data, runs_dir, out, a, b, split="test", scenario="full", n_boot=2000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = find_runs(runs_dir)

    def seeds_of(e):
        if e in LATE_FUSION:
            e1, e2, _ = LATE_FUSION[e]
            return sorted(set(runs.get(e1, {})) & set(runs.get(e2, {})))
        return sorted(runs.get(e, {}))

    seeds = sorted(set(seeds_of(a)) & set(seeds_of(b)))
    if not seeds:
        raise SystemExit(f"Aucune graine commune entraînée pour {a} et {b}")
    stats_ = get_norm_stats(data)
    rows, tile_counts = [], {a: {}, b: {}}
    for s in seeds:
        pa = model_predictions(runs, a, s, data, stats_, split, scenario, device)
        pb = model_predictions(runs, b, s, data, stats_, split, scenario, device)
        A = np.concatenate([pa[t][0].ravel() for t in pa])
        B = np.concatenate([pb[t][0].ravel() for t in pa])
        Y = np.concatenate([pa[t][1].ravel() for t in pa])
        bb, cc, chi2, p = mcnemar(A, B, Y)
        rows.append({"test": "McNemar (pixels)", "graine": s, "A": a, "B": b, "decoupage": split,
                     "scenario": scenario, "b (A juste, B faux)": bb, "c (A faux, B juste)": cc,
                     "statistique": chi2, "p": p, "significatif (0,05)": p < 0.05})
        for t in pa:
            tile_counts[a].setdefault(t, []).append(counts(pa[t][0], pa[t][1]))
            tile_counts[b].setdefault(t, []).append(counts(pb[t][0], pb[t][1]))

    tiles = sorted(tile_counts[a])
    ca = np.array([np.sum(tile_counts[a][t], 0) for t in tiles], float)  # sommes sur les graines
    cb = np.array([np.sum(tile_counts[b][t], 0) for t in tiles], float)
    per_tile = pd.DataFrame({"tuile": tiles,
                             f"IoU {a}": [iou(x) if x.sum() else np.nan for x in ca],
                             f"IoU {b}": [iou(x) if x.sum() else np.nan for x in cb]})
    per_tile["difference"] = per_tile[f"IoU {a}"] - per_tile[f"IoU {b}"]
    d = per_tile.dropna()
    if len(d) >= 6 and np.any(d["difference"] != 0):
        w = stats.wilcoxon(d[f"IoU {a}"], d[f"IoU {b}"])
        rows.append({"test": "Wilcoxon apparié (IoU par tuile)", "graine": "moyenne", "A": a, "B": b,
                     "decoupage": split, "scenario": scenario, "n tuiles": len(d),
                     "mediane difference": float(d["difference"].median()),
                     "statistique": float(w.statistic), "p": float(w.pvalue),
                     "significatif (0,05)": w.pvalue < 0.05})

    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(tiles), len(tiles))
        diffs.append(iou(ca[idx].sum(0)) - iou(cb[idx].sum(0)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    obs = iou(ca.sum(0)) - iou(cb.sum(0))
    rows.append({"test": "Bootstrap tuiles (différence d'IoU eau)", "graine": "toutes", "A": a, "B": b,
                 "decoupage": split, "scenario": scenario, "difference observee": obs,
                 "IC95 bas": lo, "IC95 haut": hi, "significatif (0,05)": not (lo <= 0 <= hi)})

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    per_tile.to_csv(out / f"iou_par_tuile_{a}_vs_{b}_{split}_{scenario}.csv", index=False)
    res = pd.DataFrame(rows)
    path = out / "tests_statistiques.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.A == a) & (old.B == b) & (old.decoupage == split) & (old.scenario == scenario))]
        res = pd.concat([old, res], ignore_index=True)
    res.to_csv(path, index=False)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="resultats")
    ap.add_argument("--a", default="xattn_md", help="méthode proposée")
    ap.add_argument("--b", default="unet_s1s2", help="meilleure baseline")
    ap.add_argument("--split", default="test")
    ap.add_argument("--scenarios", nargs="+", default=["full", "clouds_50", "s2_missing"])
    x = ap.parse_args()
    for sc in x.scenarios:
        print(run(x.data, x.runs, x.out, x.a, x.b, x.split, sc).to_string())


if __name__ == "__main__":
    main()
