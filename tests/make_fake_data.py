"""Génère un faux jeu au format Sen1Floods11 (HandLabeled) pour tester le pipeline sans les vraies données."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import rasterio
from rasterio.transform import from_origin
from floodfusion.data import _fractal_noise

def write(path, arr, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=dtype, crs="EPSG:4326", transform=from_origin(0, 0, 1e-4, 1e-4)) as dst:
        dst.write(arr.astype(dtype))

def main(root, sizes=(("train", 12), ("valid", 4), ("test", 6), ("bolivia", 3)), size=256):
    root = Path(root); rng = np.random.default_rng(0)
    countries = ["Ghana", "India", "Mekong", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain", "Sri-Lanka", "USA"]
    for split, n in sizes:
        lines = []
        for k in range(n):
            c = "Bolivia" if split == "bolivia" else countries[(k + hash(split)) % len(countries)]
            tid = f"{c}_{rng.integers(10000, 999999)}"
            water = _fractal_noise(size, size, rng) > rng.uniform(0.55, 0.75)
            veg = _fractal_noise(size, size, rng) > 0.5
            vv = np.where(water, -20, -9) + rng.normal(0, 2.5, (size, size))
            vh = np.where(water, -27, -16) + rng.normal(0, 2.5, (size, size))
            s1 = np.stack([vv, vh]).astype(np.float32)
            s1[:, :20, :] = np.nan
            base = np.array([1400, 1200, 1100, 1000, 1300, 1900, 2200, 2500, 2600, 600, 15, 2100, 1500])[:, None, None]
            wat = np.array([1300, 1100, 900, 600, 500, 400, 350, 300, 280, 120, 10, 150, 100])[:, None, None]
            vegm = np.where(veg, 1.25, 0.9)
            s2 = np.where(water[None], wat, base * vegm) + rng.normal(0, 80, (13, size, size))
            label = water.astype(np.int16)
            label[_fractal_noise(size, size, rng) > 0.9] = -1
            otsu = (vh < -22).astype(np.int16)
            write(root / "S1Hand" / f"{tid}_S1Hand.tif", s1, "float32")
            write(root / "S2Hand" / f"{tid}_S2Hand.tif", np.clip(s2, 0, None), "uint16")
            write(root / "LabelHand" / f"{tid}_LabelHand.tif", label[None], "int16")
            write(root / "S1OtsuLabelHand" / f"{tid}_S1OtsuLabelHand.tif", otsu[None], "int16")
            lines.append(f"{tid}_S1Hand.tif,{tid}_LabelHand.tif")
        d = root / "flood_handlabeled"; d.mkdir(parents=True, exist_ok=True)
        (d / f"flood_{split}_data.csv").write_text("\n".join(lines) + "\n")
    print("faux jeu écrit dans", root)

if __name__ == "__main__":
    main(sys.argv[1])
