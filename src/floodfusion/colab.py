"""Outils communs aux notebooks Colab : données, dossiers de travail sur Google Drive.

Chaque notebook est indépendant : il appelle `prepare()` qui
  1. garantit que les données sont sur le disque local de Colab (lecture rapide) :
     copie depuis le cache du Drive si elle existe, sinon téléchargement officiel
     (bucket public Google Cloud `sen1floods11`, ≈ 1,7 Go, 2 à 4 minutes sur Colab)
     puis mise en cache sur le Drive pour les sessions suivantes ;
  2. renvoie les chemins DATA (données), RUNS (poids entraînés) et RES (résultats),
     ces deux derniers sur le Drive pour survivre aux déconnexions de Colab.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDERS = ["S1Hand", "S2Hand", "LabelHand", "S1OtsuLabelHand"]


def _complete(d: Path) -> bool:
    return all((d / f).is_dir() and len(list((d / f).glob("*.tif"))) >= 446 for f in FOLDERS) and \
        (d / "flood_handlabeled" / "flood_train_data.csv").exists()


def find_data(base: Path) -> Path | None:
    for cand in [base, *base.glob("*"), *base.glob("*/*")]:
        if cand.is_dir() and _complete(cand):
            return cand
    return None


def ensure_data(local="/content/data/sen1floods11", drive_dir=None) -> Path:
    local = Path(local)
    if (d := find_data(local)) is not None:
        return d
    # 1) données déjà présentes dans le dépôt (data/sen1floods11)
    if (d := find_data(REPO / "data" / "sen1floods11")) is not None:
        return d
    # 2) cache zip sur le Drive
    cache = Path(drive_dir) / "sen1floods11.zip" if drive_dir else None
    if cache and cache.exists():
        print("Copie des données depuis le cache du Drive...")
        local.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(cache) as z:
            z.extractall(local)
        if (d := find_data(local)) is not None:
            return d
    # 3) téléchargement officiel
    print("Téléchargement de Sen1Floods11 (HandLabeled) depuis le bucket public officiel...")
    subprocess.run([sys.executable, str(REPO / "scripts" / "telecharger_sen1floods11.py"), "--out", str(local),
                    "--workers", "24"], check=True)
    if cache:
        print("Mise en cache sur le Drive (une seule fois)...")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path("/content/sen1floods11.zip")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for p in local.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(local))
        shutil.copy(tmp, cache)
        tmp.unlink()
    d = find_data(local)
    if d is None:
        raise RuntimeError("Données incomplètes après téléchargement : relancez la cellule.")
    return d


def prepare(drive_project="/content/drive/MyDrive/projet_inondations"):
    """Renvoie (DATA, RUNS, RES) et affiche le GPU disponible."""
    import torch
    drive_project = Path(drive_project)
    runs, res = drive_project / "runs", drive_project / "resultats"
    runs.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    data = ensure_data(drive_dir=drive_project)
    n = {f: len(os.listdir(data / f)) for f in FOLDERS}
    print("Données :", data, n)
    print("GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "AUCUN (activez un GPU T4)")
    return str(data), str(runs), str(res)
