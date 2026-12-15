"""Chargement de Sen1Floods11 (partie HandLabeled), normalisation et scénarios de test.

Arborescence attendue (celle produite par telecharger_sen1floods11.ps1 ou par gsutil) :
    <racine>/S1Hand/<id>_S1Hand.tif            2 bandes (VV, VH) en dB, float32, NaN possibles
    <racine>/S2Hand/<id>_S2Hand.tif            13 bandes Sentinel-2 L1C
    <racine>/LabelHand/<id>_LabelHand.tif      -1 = sans donnée, 0 = non-eau, 1 = eau
    <racine>/S1OtsuLabelHand/<id>_S1OtsuLabelHand.tif
    <racine>/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

S1_BANDS = ["VV", "VH"]
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
# Bandes Sentinel-2 équivalentes aux 6 bandes HLS utilisées par Prithvi-EO :
# Blue (B2), Green (B3), Red (B4), NIR narrow (B8A), SWIR1 (B11), SWIR2 (B12)
HLS_IDX = [1, 2, 3, 8, 11, 12]

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}

S1_CLIP = (-50.0, 5.0)  # dB

# Signature spectrale approximative d'un nuage épais (réflectance TOA, ordre de S2_BANDS)
CLOUD_SIGNATURE = np.array(
    [0.50, 0.50, 0.50, 0.50, 0.52, 0.55, 0.56, 0.57, 0.57, 0.25, 0.08, 0.35, 0.25],
    dtype=np.float32,
)


# --------------------------------------------------------------------------- fichiers
def _find_split_dir(root: Path) -> Path:
    for cand in [root / "flood_handlabeled", root / "splits" / "flood_handlabeled", root / "splits"]:
        if (cand / SPLIT_FILES["train"]).exists():
            return cand
    raise FileNotFoundError(f"Fichiers de découpage introuvables sous {root}")


def read_split(root: str | Path, split: str) -> list[str]:
    """Identifiants de tuiles (ex. 'Bolivia_103757') d'un découpage officiel."""
    path = _find_split_dir(Path(root)) / SPLIT_FILES[split]
    ids = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            m = re.match(r"(.+?)_S1Hand", Path(row[0].strip()).name)
            if m:
                ids.append(m.group(1))
    if not ids:
        raise ValueError(f"Aucune tuile lue dans {path}")
    return ids


def tile_path(root, tile_id: str, kind: str) -> Path:
    return Path(root) / kind / f"{tile_id}_{kind}.tif"


def read_tif(path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def load_tile(root, tile_id: str) -> dict:
    s1 = read_tif(tile_path(root, tile_id, "S1Hand"))
    s2 = read_tif(tile_path(root, tile_id, "S2Hand"))
    label = read_tif(tile_path(root, tile_id, "LabelHand"))[0]
    label = np.where(np.isfinite(label), label, -1).astype(np.int8)
    s1 = np.clip(s1, *S1_CLIP)  # NaN conservés
    return {"id": tile_id, "s1": s1, "s2": s2, "label": label}


# --------------------------------------------------------------------- normalisation
def compute_norm_stats(root, ids: list[str]) -> dict:
    """Moyenne et écart-type par bande, calculés sur l'entraînement uniquement."""
    acc = {}
    for tid in ids:
        t = load_tile(root, tid)
        for key in ("s1", "s2"):
            x = t[key].reshape(t[key].shape[0], -1).astype(np.float64)
            valid = np.isfinite(x)
            x0 = np.where(valid, x, 0.0)
            a = acc.setdefault(key, [0.0, 0.0, 0.0])
            a[0] = a[0] + valid.sum(1)
            a[1] = a[1] + x0.sum(1)
            a[2] = a[2] + (x0 ** 2).sum(1)
    stats = {}
    for key, (n, s, ss) in acc.items():
        mean = s / n
        std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
        stats[key] = {"mean": mean.tolist(), "std": std.tolist()}
    # Échelle de S2 : réflectance x 10000 (valeurs entières) ou réflectance brute
    stats["s2_scale"] = 10000.0 if float(np.mean(stats["s2"]["mean"])) > 50 else 1.0
    return stats


def get_norm_stats(root, cache: str | Path | None = None) -> dict:
    cache = Path(cache) if cache else Path(root) / "norm_stats.json"
    if cache.exists():
        return json.loads(cache.read_text())
    stats = compute_norm_stats(root, read_split(root, "train"))
    cache.write_text(json.dumps(stats, indent=1))
    return stats


# ------------------------------------------------------------------- nuages simulés
def _fractal_noise(h: int, w: int, rng: np.random.Generator, octaves=(4, 8, 16, 32)) -> np.ndarray:
    """Bruit fractal lisse (approximation du bruit de Perlin) dans [0, 1]."""
    out = torch.zeros(1, 1, h, w)
    amp = 1.0
    for o in octaves:
        g = torch.from_numpy(rng.standard_normal((1, 1, o + 1, o + 1)).astype(np.float32))
        out += amp * F.interpolate(g, size=(h, w), mode="bicubic", align_corners=True)
        amp *= 0.5
    n = out[0, 0].numpy()
    return (n - n.min()) / (n.max() - n.min() + 1e-8)


def simulate_clouds(s2: np.ndarray, coverage: float, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Ajoute des nuages épais à bords doux sur une image S2 brute (13, H, W).

    `coverage` = fraction de la tuile couverte (0 à 1). Les nuages remplacent la
    réflectance par une signature de nuage texturée ; l'optique sous le nuage est perdue,
    comme pendant une vraie crue.
    """
    if coverage <= 0:
        return s2
    _, h, w = s2.shape
    shape = _fractal_noise(h, w, rng)
    thr = np.quantile(shape, 1.0 - coverage)
    alpha = np.clip((shape - thr) / 0.06, 0.0, 1.0)  # transition douce sur les bords
    texture = 0.85 + 0.3 * _fractal_noise(h, w, rng, octaves=(16, 32, 64))
    cloud = CLOUD_SIGNATURE[:, None, None] * texture[None] * scale
    s2 = np.nan_to_num(s2, nan=0.0)
    return ((1 - alpha)[None] * s2 + alpha[None] * cloud).astype(np.float32)


def scenario_rng(tile_id: str, scenario: str) -> np.random.Generator:
    seed = int(hashlib.md5(f"{tile_id}|{scenario}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed)


SCENARIOS = ["full", "s2_missing", "clouds_25", "clouds_50", "clouds_75"]


# --------------------------------------------------------------------------- Dataset
class Sen1Floods11(Dataset):
    """Renvoie un dict : s1 (2,H,W), s2 (13,H,W), label (H,W) int64, s2_avail (bool), id.

    scenario : 'full' | 's2_missing' | 'clouds_<pourcentage>' (ex. 'clouds_50')
    train    : recadrage aléatoire `crop` + retournements / rotations de 90°
    """

    def __init__(self, root, split: str, stats: dict, scenario: str = "full",
                 train: bool = False, crop: int = 256, cache: bool = True, ids=None):
        self.root = Path(root)
        self.ids = list(ids) if ids is not None else read_split(root, split)
        self.split = split
        self.stats = stats
        self.scenario = scenario
        self.train = train
        self.crop = crop
        self.cache = {} if cache else None
        self.m1 = np.array(stats["s1"]["mean"], np.float32)[:, None, None]
        self.sd1 = np.array(stats["s1"]["std"], np.float32)[:, None, None]
        self.m2 = np.array(stats["s2"]["mean"], np.float32)[:, None, None]
        self.sd2 = np.array(stats["s2"]["std"], np.float32)[:, None, None]
        self.scale = float(stats.get("s2_scale", 10000.0))

    def __len__(self):
        return len(self.ids)

    def _raw(self, i):
        tid = self.ids[i]
        if self.cache is not None and tid in self.cache:
            t = self.cache[tid]
            return {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float16 else v)
                    for k, v in t.items()}
        t = load_tile(self.root, tid)
        if self.cache is not None:
            self.cache[tid] = {"id": tid, "s1": t["s1"].astype(np.float16),
                               "s2": t["s2"].astype(np.float16), "label": t["label"]}
        return t

    def __getitem__(self, i):
        t = self._raw(i)
        s1, s2, label = t["s1"], t["s2"], t["label"]
        s2_avail = True
        if self.scenario == "s2_missing":
            s2_avail = False
        elif self.scenario.startswith("clouds_"):
            cov = int(self.scenario.split("_")[1]) / 100.0
            s2 = simulate_clouds(s2, cov, scenario_rng(t["id"], self.scenario), self.scale)

        s1 = np.nan_to_num((s1 - self.m1) / self.sd1, nan=0.0, posinf=0.0, neginf=0.0)
        s2 = np.nan_to_num((s2 - self.m2) / self.sd2, nan=0.0, posinf=0.0, neginf=0.0)
        if not s2_avail:
            s2 = np.zeros_like(s2)

        s1, s2, label = torch.from_numpy(s1), torch.from_numpy(s2), torch.from_numpy(label.astype(np.int64))
        if self.train:
            s1, s2, label = self._augment(s1, s2, label)
        return {"s1": s1.float(), "s2": s2.float(), "label": label,
                "s2_avail": torch.tensor(s2_avail), "id": t["id"]}

    def _augment(self, s1, s2, label):
        h, w = label.shape
        c = min(self.crop, h, w)
        y = np.random.randint(0, h - c + 1)
        x = np.random.randint(0, w - c + 1)
        s1, s2, label = s1[:, y:y + c, x:x + c], s2[:, y:y + c, x:x + c], label[y:y + c, x:x + c]
        k = np.random.randint(4)
        if k:
            s1, s2, label = torch.rot90(s1, k, (1, 2)), torch.rot90(s2, k, (1, 2)), torch.rot90(label, k, (0, 1))
        if np.random.rand() < 0.5:
            s1, s2, label = s1.flip(2), s2.flip(2), label.flip(1)
        return s1.contiguous(), s2.contiguous(), label.contiguous()


def read_otsu(root, tile_id: str) -> np.ndarray:
    x = read_tif(tile_path(root, tile_id, "S1OtsuLabelHand"))[0]
    return np.where(np.isfinite(x), x, -1).astype(np.int8)


def export_splits_csv(root, out_csv) -> "Path":
    """Écrit le découpage utilisé (identique pour tous les modèles) : tuile, découpage, pays (= crue)."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tuile", "decoupage", "evenement"])
        for split in SPLIT_FILES:
            for tid in read_split(root, split):
                w.writerow([tid, split, tid.split("_")[0]])
    return out_csv
