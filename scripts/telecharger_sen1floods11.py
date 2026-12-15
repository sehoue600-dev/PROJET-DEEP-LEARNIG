"""Téléchargement de la partie « HandLabeled » de Sen1Floods11 (v1.1) depuis le bucket public
Google Cloud Storage `sen1floods11`, sans compte Google ni gsutil (bibliothèque standard uniquement).

Ce qui est téléchargé (≈ 1,7 Go, 446 tuiles 512 x 512) :
    S1Hand/            Sentinel-1 (VV, VH) en dB, float32
    S2Hand/            Sentinel-2 L1C, 13 bandes, uint16 (réflectance x 10000)
    LabelHand/         masque annoté à la main : -1 sans donnée, 0 non-eau, 1 eau
    S1OtsuLabelHand/   masque de référence obtenu par seuillage d'Otsu sur VH
    flood_handlabeled/ découpages officiels (train / valid / test / bolivia)

Usage :
    python scripts/telecharger_sen1floods11.py                       # vers data/sen1floods11
    python scripts/telecharger_sen1floods11.py --out /content/data   # sur Colab

Relancer la commande reprend là où elle s'est arrêtée (fichiers complets ignorés).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "sen1floods11"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
MEDIA = f"https://storage.googleapis.com/{BUCKET}/"
BASE = "v1.1/data/flood_events/HandLabeled/"
PREFIXES = {
    "S1Hand": BASE + "S1Hand/",
    "S2Hand": BASE + "S2Hand/",
    "LabelHand": BASE + "LabelHand/",
    "S1OtsuLabelHand": BASE + "S1OtsuLabelHand/",
    "flood_handlabeled": "v1.1/splits/flood_handlabeled/",
}
EXPECTED_TILES = 446


def http_get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sen1floods11-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_objects(prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        q = {"prefix": prefix, "maxResults": "1000", "fields": "items(name,size,md5Hash),nextPageToken"}
        if token:
            q["pageToken"] = token
        data = json.loads(http_get(API + "?" + urllib.parse.urlencode(q)))
        items += data.get("items", [])
        token = data.get("nextPageToken")
        if not token:
            return [i for i in items if not i["name"].endswith("/")]


def download(obj: dict, dest: Path, retries: int = 5) -> str:
    size = int(obj["size"])
    if dest.exists() and dest.stat().st_size == size:
        return "déjà là"
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = MEDIA + urllib.parse.quote(obj["name"])
    for k in range(retries):
        try:
            data = http_get(url)
            if len(data) != size:
                raise IOError(f"taille {len(data)} au lieu de {size}")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return "ok"
        except Exception as e:  # réseau instable : on réessaie avec une attente croissante
            if k == retries - 1:
                raise RuntimeError(f"{obj['name']} : {e}") from e
            time.sleep(2 * (k + 1))
    return "?"


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(root / "data" / "sen1floods11"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", nargs="*", default=list(PREFIXES), help="sous-dossiers à télécharger")
    a = ap.parse_args()
    out = Path(a.out)

    jobs = []
    for folder in a.only:
        objs = list_objects(PREFIXES[folder])
        print(f"{folder:18s} {len(objs):4d} fichiers, {sum(int(o['size']) for o in objs) / 1e6:8.1f} Mo", flush=True)
        (out / folder).mkdir(parents=True, exist_ok=True)
        jobs += [(o, out / folder / Path(o["name"]).name) for o in objs]
    total = sum(int(o["size"]) for o, _ in jobs)
    print(f"Total : {len(jobs)} fichiers, {total / 1e9:.2f} Go -> {out}", flush=True)

    done, failed, t0 = 0, [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(download, o, d): o for o, d in jobs}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                failed.append(str(e))
            done += 1
            if done % 50 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} fichiers ({el / 60:.1f} min)", flush=True)

    for folder in ["S1Hand", "S2Hand", "LabelHand", "S1OtsuLabelHand"]:
        if folder in a.only:
            n = len(list((out / folder).glob("*.tif")))
            flag = "OK" if n == EXPECTED_TILES else f"ATTENTION : {EXPECTED_TILES} attendues"
            print(f"{folder:18s} {n} tuiles  {flag}")
    if failed:
        print(f"\n{len(failed)} échecs (relancez la commande pour les reprendre) :")
        print("\n".join(failed[:20]))
        sys.exit(1)
    print("Téléchargement terminé.")


if __name__ == "__main__":
    main()
