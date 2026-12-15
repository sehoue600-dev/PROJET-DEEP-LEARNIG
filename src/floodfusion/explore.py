"""Exploration des données (tâche 1) : statistiques par découpage et figures.

    python -m floodfusion.explore --data /content/sen1floods11 --out resultats

Sorties dans resultats/exploration/ :
    stats_par_tuile.csv      part d'eau, part sans donnée, pays, découpage, NaN S1, moyenne VH
    stats_par_decoupage.csv  résumé par découpage
    stats_par_pays.csv       résumé par pays (événement)
    controle_qualite.csv     doublons (empreinte MD5 des images), tuiles corrompues ou vides, NaN
    signature_spectrale.csv  moyenne de chaque bande S2 et de VV / VH pour l'eau et la non-eau (entraînement)
    fig_signature_spectrale.png
    splits.csv               découpage utilisé (identifiants de tuiles), identique pour tous les modèles
    fig_exemples.png         4 tuiles : S2 vraies couleurs, VV, VH, masque
    fig_histogrammes.png     distribution de VV et VH pour l'eau et la non-eau (entraînement)
    fig_part_eau.png         part d'eau par tuile, par découpage
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import S2_BANDS, export_splits_csv, get_norm_stats, load_tile, read_split
from .interpret import label_img, rgb

SPLITS = ["train", "valid", "test", "bolivia"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="resultats")
    a = ap.parse_args()
    out = Path(a.out) / "exploration"
    out.mkdir(parents=True, exist_ok=True)
    stats = get_norm_stats(a.data)
    scale = stats.get("s2_scale", 10000.0)

    export_splits_csv(a.data, out / "splits.csv")
    rows, hist = [], {"VV": {0: [], 1: []}, "VH": {0: [], 1: []}}
    qc, hashes = [], {}
    spec = {c: [np.zeros(15), np.zeros(15)] for c in (0, 1)}  # somme, effectif par bande
    rng = np.random.default_rng(0)
    for split in SPLITS:
        for tid in read_split(a.data, split):
            try:
                t = load_tile(a.data, tid)
            except Exception as e:  # fichier illisible
                qc.append({"tuile": tid, "decoupage": split, "probleme": f"illisible : {e}"})
                continue
            lab = t["label"]
            for key in ("s1", "s2"):
                h = hashlib.md5(np.nan_to_num(t[key]).tobytes()).hexdigest()
                if h in hashes:
                    qc.append({"tuile": tid, "decoupage": split, "probleme": f"{key} identique à {hashes[h]}"})
                hashes.setdefault(h, tid)
            if np.isnan(t["s1"]).all():
                qc.append({"tuile": tid, "decoupage": split, "probleme": "S1 entièrement vide (NaN)"})
            if np.nanmax(t["s2"]) <= 0:
                qc.append({"tuile": tid, "decoupage": split, "probleme": "S2 entièrement nul"})
            if (lab < 0).all():
                qc.append({"tuile": tid, "decoupage": split, "probleme": "aucun pixel annoté"})
            n = lab.size
            valid = lab >= 0
            rows.append({"tuile": tid, "pays": tid.split("_")[0], "decoupage": split,
                         "part_eau": (lab == 1).sum() / max(valid.sum(), 1),
                         "part_sans_donnee": (lab < 0).sum() / n,
                         "part_nan_s1": float(np.isnan(t["s1"]).any(0).mean()),
                         "vh_moyen_eau_dB": float(np.nanmean(t["s1"][1][lab == 1])) if (lab == 1).any() else np.nan,
                         "vh_moyen_non_eau_dB": float(np.nanmean(t["s1"][1][lab == 0])) if (lab == 0).any() else np.nan})
            if split == "train":
                x = np.concatenate([t["s2"] / scale, t["s1"]], 0)
                for c in (0, 1):
                    v = x[:, lab == c]
                    ok = np.isfinite(v)
                    spec[c][0] += np.where(ok, v, 0).sum(1)
                    spec[c][1] += ok.sum(1)
                for b, name in enumerate(["VV", "VH"]):
                    for c in (0, 1):
                        v = t["s1"][b][lab == c]
                        v = v[np.isfinite(v)]
                        if len(v):
                            hist[name][c].append(rng.choice(v, min(len(v), 2000), replace=False))
    df = pd.DataFrame(rows)
    df.to_csv(out / "stats_par_tuile.csv", index=False)
    qc = pd.DataFrame(qc, columns=["tuile", "decoupage", "probleme"])
    qc.to_csv(out / "controle_qualite.csv", index=False)
    print(f"Contrôle qualité : {len(qc)} problème(s) signalé(s)")
    names = S2_BANDS + ["VV (dB)", "VH (dB)"]
    sig = pd.DataFrame({"bande": names, "non-eau": spec[0][0] / np.maximum(spec[0][1], 1),
                        "eau": spec[1][0] / np.maximum(spec[1][1], 1)})
    sig.to_csv(out / "signature_spectrale.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), dpi=150, gridspec_kw={"width_ratios": [4, 1]})
    xs = np.arange(13)
    for c, col, lbl in [("non-eau", "#f47230", "Non-eau"), ("eau", "#257de0", "Eau")]:
        axs[0].plot(xs, sig[c][:13], marker="o", color=col, label=lbl)
        axs[1].bar([0 + (c == "eau") * 0.4, 1 + (c == "eau") * 0.4], sig[c][13:], width=0.38, color=col)
    axs[0].set_xticks(xs)
    axs[0].set_xticklabels(S2_BANDS, fontsize=7)
    axs[0].set_ylabel("Réflectance TOA", fontsize=8)
    axs[0].set_title("Signature spectrale S2 moyenne (entraînement)", fontsize=9, loc="left")
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].set_xticks([0.2, 1.2])
    axs[1].set_xticklabels(["VV", "VH"], fontsize=8)
    axs[1].set_title("S1 moyen (dB)", fontsize=9, loc="left")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_signature_spectrale.png", bbox_inches="tight")
    plt.close(fig)
    summ = df.groupby("decoupage").agg(tuiles=("tuile", "count"), pays=("pays", "nunique"),
                                        part_eau_moyenne=("part_eau", "mean"),
                                        part_eau_mediane=("part_eau", "median"),
                                        tuiles_sans_eau=("part_eau", lambda x: int((x == 0).sum())),
                                        part_sans_donnee=("part_sans_donnee", "mean")).reindex(SPLITS)
    summ.to_csv(out / "stats_par_decoupage.csv")
    df.groupby("pays").agg(tuiles=("tuile", "count"), part_eau=("part_eau", "mean"),
                           decoupages=("decoupage", lambda x: ",".join(sorted(set(x))))).to_csv(out / "stats_par_pays.csv")
    print(summ.to_string())

    # Figure : exemples
    ex = df[(df.decoupage == "train") & (df.part_eau.between(0.1, 0.6))].drop_duplicates("pays").head(4)
    if len(ex) == 0:
        ex = df.head(4)
    fig, axs = plt.subplots(len(ex), 4, figsize=(9, 2.3 * len(ex)), dpi=150, squeeze=False)
    for r, tid in enumerate(ex.tuile):
        t = load_tile(a.data, tid)
        for c, (img, title, cmap) in enumerate([(rgb(t["s2"], scale), "S2 (vraies couleurs)", None),
                                                (t["s1"][0], "S1 VV (dB)", "gray"), (t["s1"][1], "S1 VH (dB)", "gray"),
                                                (label_img(t["label"]), "Masque (bleu = eau, gris = sans donnée)", None)]):
            axs[r, c].imshow(img, cmap=cmap)
            axs[r, c].axis("off")
            if r == 0:
                axs[r, c].set_title(title, fontsize=8)
        axs[r, 0].text(-8, 256, tid, rotation=90, va="center", ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_exemples.png", bbox_inches="tight")
    plt.close(fig)

    # Figure : histogrammes VV / VH
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), dpi=150)
    for ax, name in zip(axs, ["VV", "VH"]):
        for c, col, lbl in [(0, "#f47230", "Non-eau"), (1, "#257de0", "Eau")]:
            if hist[name][c]:
                ax.hist(np.concatenate(hist[name][c]), bins=80, range=(-40, 5), density=True, alpha=0.55,
                        color=col, label=lbl)
        ax.set_title(f"Rétrodiffusion {name} (entraînement)", fontsize=9, loc="left")
        ax.set_xlabel("dB", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_histogrammes.png", bbox_inches="tight")
    plt.close(fig)

    # Figure : part d'eau par tuile
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.boxplot([df[df.decoupage == s].part_eau * 100 for s in SPLITS], tick_labels=SPLITS)
    ax.set_ylabel("Part d'eau dans la tuile (%)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Part d'eau par tuile selon le découpage", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_part_eau.png", bbox_inches="tight")
    plt.close(fig)
    print("exploration écrite dans", out)


if __name__ == "__main__":
    main()
