"""Lecture de configs/config.yaml et enregistrement de l'environnement (reproductibilité)."""
from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"

DEFAULTS = {"entrainement": {"epoques_max": 60, "patience": 15, "taille_lot": 8, "recadrage": 256,
                             "repetitions_par_epoque": 2, "lr": 5e-4, "facteur_lr_encodeur": 0.2,
                             "weight_decay": 1e-4, "modality_dropout": 0.3},
            "graines": {"principales": [0, 1, 2, 3, 4], "ablations": [0, 1, 2]}}


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else CONFIG_PATH
    if not path.exists():
        return DEFAULTS
    import yaml
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, {})
        for kk, vv in v.items():
            cfg[k].setdefault(kk, vv)
    return cfg


def environment() -> dict:
    pkgs = {}
    for p in ["torch", "torchvision", "segmentation-models-pytorch", "transformers", "timm", "rasterio",
              "numpy", "pandas", "scipy", "matplotlib", "terratorch"]:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    env = {"python": sys.version.split()[0], "plateforme": platform.platform(), "paquets": pkgs}
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return env


def save_environment(out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "environnement.json"
    p.write_text(json.dumps(environment(), indent=1, ensure_ascii=False), encoding="utf-8")
    return p
