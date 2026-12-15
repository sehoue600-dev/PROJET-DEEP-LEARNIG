"""Coût de calcul (exigence commune) : paramètres, FLOPs, temps d'inférence GPU / CPU, temps
d'entraînement (lu dans summary.json), matériel.

    python -m floodfusion.cost --runs runs --out resultats

Les FLOPs sont comptés par torch.utils.flop_counter pour une tuile entière 512 x 512
(1 multiplication-addition = 2 FLOPs). Le temps d'inférence est la médiane de 20 passages
après 5 passages de chauffe.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from .experiments import EXPERIMENTS
from .models import build_model


def dummy_batch(n=1, size=512, device="cpu"):
    return {"s1": torch.randn(n, 2, size, size, device=device), "s2": torch.randn(n, 13, size, size, device=device),
            "s2_avail": torch.ones(n, dtype=torch.bool, device=device),
            "label": torch.zeros(n, size, size, dtype=torch.long, device=device)}


def count_flops(model, size=512) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    model = model.cpu().eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(dummy_batch(1, size))
    return float(fc.get_total_flops())


@torch.no_grad()
def latency(model, device, size=512, warmup=5, reps=20) -> float:
    model = model.to(device).eval()
    b = dummy_batch(1, size, device)
    for _ in range(warmup):
        model(b)
    times = []
    for _ in range(reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return 1000 * statistics.median(times)


def train_times(runs_dir, exp):
    vals = []
    for p in Path(runs_dir).glob(f"{exp}/seed*/summary.json"):
        s = json.loads(p.read_text())
        vals.append((s["time_s"], s["epochs_run"], s.get("device", "?")))
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="resultats")
    ap.add_argument("--exp", nargs="*", default=[e for e in EXPERIMENTS if e != "prithvi"])
    ap.add_argument("--cpu-reps", type=int, default=5)
    a = ap.parse_args()
    gpu = torch.device("cuda") if torch.cuda.is_available() else None
    rows = []
    for exp in a.exp:
        cfg = EXPERIMENTS[exp]
        try:
            m = build_model(cfg, pretrained=False)
        except Exception as e:  # ex. terratorch absent
            print(f"{exp} ignoré : {e}")
            continue
        r = {"modele": exp, "label": cfg["label"],
             "parametres (M)": sum(p.numel() for p in m.parameters()) / 1e6,
             "GFLOPs (tuile 512x512)": count_flops(m) / 1e9,
             "inference CPU (ms/tuile)": latency(m, torch.device("cpu"), warmup=1, reps=a.cpu_reps)}
        if gpu is not None:
            r["inference GPU (ms/tuile)"] = latency(m, gpu)
            r["GPU"] = torch.cuda.get_device_name(0)
        tt = train_times(a.runs, exp)
        if tt:
            r["entrainement moyen (min)"] = sum(t for t, _, _ in tt) / len(tt) / 60
            r["epoques moyennes"] = sum(e for _, e, _ in tt) / len(tt)
            r["materiel entrainement"] = tt[0][2]
        rows.append(r)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del m
        if gpu is not None:
            torch.cuda.empty_cache()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(2).to_csv(out / "cout_calcul.csv", index=False)
    print(df.round(2).to_string())


if __name__ == "__main__":
    main()
