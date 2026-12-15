"""Évaluation de tous les runs entraînés sur le test officiel et la Bolivie, dans chaque scénario.

    python -m floodfusion.evaluate --data /content/sen1floods11 --runs runs --out resultats

Écrit resultats/results.csv : une ligne par (modèle, graine, découpage, scénario).
Scénarios : full (S1+S2), s2_missing (S2 absent), clouds_25/50/75 (nuages simulés sur S2).
La fusion tardive moyenne les probabilités des U-Net S1 et S2 de même graine ;
quand S2 manque, elle se replie sur le U-Net S1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import SCENARIOS, Sen1Floods11, get_norm_stats, read_otsu, read_split
from .experiments import EXPERIMENTS, LATE_FUSION
from .metrics import Confusion
from .models import build_model, uses_s2
from .train import predict_proba, to_device


def load_run(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def find_runs(runs_dir) -> dict:
    """{exp: {seed: chemin best.pt}}"""
    out = {}
    for p in sorted(Path(runs_dir).glob("*/seed*/best.pt")):
        exp, seed = p.parent.parent.name, int(p.parent.name.replace("seed", ""))
        if exp in EXPERIMENTS:
            out.setdefault(exp, {})[seed] = p
    return out


def otsu_rows(data, splits):
    rows = []
    for split in splits:
        conf = Confusion()
        ds = Sen1Floods11(data, split, get_norm_stats(data), cache=False)
        for tid in ds.ids:
            lab = ds._raw(ds.ids.index(tid))["label"]
            conf.update(read_otsu(data, tid) == 1, lab)
        m = conf.compute()
        for sc in SCENARIOS:  # Otsu n'utilise que S1 : identique dans tous les scénarios
            rows.append({"model": "otsu", "label": "Seuillage d'Otsu sur VH", "seed": 0,
                         "split": split, "scenario": sc, **m})
    return rows


@torch.no_grad()
def run_model_rows(model, exp, seed, data, stats, splits, scenarios, device, workers=2):
    cfg = EXPERIMENTS[exp]
    needs_s2 = uses_s2(cfg.get("modality", cfg["arch"]))
    rows = []
    for split in splits:
        computed = None
        for sc in scenarios:
            if not needs_s2 and computed is not None:
                m = computed  # entrée identique dans tous les scénarios
            else:
                ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
                conf = Confusion()
                for batch in DataLoader(ds, 4, num_workers=workers):
                    batch = to_device(batch, device)
                    conf.update(predict_proba(model, batch) > 0.5, batch["label"])
                m = conf.compute()
                computed = m
            rows.append({"model": exp, "label": cfg["label"], "seed": seed, "split": split, "scenario": sc, **m})
    return rows


@torch.no_grad()
def late_fusion_rows(m1, m2, seed, data, stats, splits, scenarios, device, workers=2):
    key, (e1, e2, label) = next(iter(LATE_FUSION.items()))
    rows = []
    for split in splits:
        for sc in scenarios:
            ds = Sen1Floods11(data, split, stats, scenario=sc, cache=False)
            conf = Confusion()
            for batch in DataLoader(ds, 4, num_workers=workers):
                batch = to_device(batch, device)
                p1 = predict_proba(m1, batch)
                if sc == "s2_missing":
                    p = p1
                else:
                    p = (p1 + predict_proba(m2, batch)) / 2
                conf.update(p > 0.5, batch["label"])
            rows.append({"model": key, "label": label, "seed": seed, "split": split, "scenario": sc,
                         **conf.compute()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="resultats")
    ap.add_argument("--splits", nargs="+", default=["test", "bolivia"])
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--exp", nargs="*", default=None, help="limiter à certaines expériences")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    old = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    stats = get_norm_stats(a.data)
    runs = find_runs(a.runs)
    rows = []

    if a.exp is None or "otsu" in a.exp:
        rows += otsu_rows(a.data, a.splits)
    for exp, seeds in runs.items():
        if a.exp and exp not in a.exp:
            continue
        for seed, path in sorted(seeds.items()):
            print(f"évaluation {exp} graine {seed}", flush=True)
            model, _ = load_run(path, device)
            rows += run_model_rows(model, exp, seed, a.data, stats, a.splits, a.scenarios, device, a.workers)
            del model
    key, (e1, e2, _) = next(iter(LATE_FUSION.items()))
    if (a.exp is None or key in a.exp) and e1 in runs and e2 in runs:
        for seed in sorted(set(runs[e1]) & set(runs[e2])):
            print(f"évaluation fusion tardive graine {seed}", flush=True)
            m1, _ = load_run(runs[e1][seed], device)
            m2, _ = load_run(runs[e2][seed], device)
            rows += late_fusion_rows(m1, m2, seed, a.data, stats, a.splits, a.scenarios, device, a.workers)

    new = pd.DataFrame(rows)
    if len(old):
        keys = ["model", "seed", "split", "scenario"]
        old = old.merge(new[keys], on=keys, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(csv_path, index=False)
    print(f"{len(rows)} lignes écrites dans {csv_path}")


if __name__ == "__main__":
    main()
