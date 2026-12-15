"""Tableaux (moyenne ± écart-type sur les graines) et figures à partir de resultats/results.csv.

    python -m floodfusion.report --results resultats

Produit dans resultats/ :
    tableau_principal.md / .csv   S1+S2 complet, test et Bolivie
    tableau_robustesse.md / .csv  IoU eau par scénario + pertes quand S2 manque ou est nuageux
    tableau_ablations.md / .csv
    fig_robustesse_nuages.png     IoU eau en fonction de la couverture nuageuse (test)
    fig_comparaison.png           IoU eau par méthode, test et Bolivie
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["otsu", "unet_s1", "unet_s2", "unet_s1s2", "segformer_s1s2", "late", "unet_s1s2_md", "xattn_md", "prithvi"]
ABLATION_ORDER = ["xattn_md", "xattn_nomd", "concat_md", "unet_s1", "unet_vv", "unet_vh"]
SCEN_LABEL = {"full": "S1+S2", "s2_missing": "S2 absent", "clouds_25": "Nuages 25 %",
              "clouds_50": "Nuages 50 %", "clouds_75": "Nuages 75 %"}
SPLIT_LABEL = {"test": "Test officiel", "bolivia": "Bolivie"}

# Couleur fixe par méthode (palette catégorielle validée, ordre fixe ; références en gris)
COLORS = {"segformer_s1s2": "#9c6b30", "unet_s2": "#257de0", "unet_s1s2": "#f47230", "late": "#00b894", "unet_s1s2_md": "#f2a600",
          "xattn_md": "#6a4ce2", "prithvi": "#ee7fac", "unet_s1": "#7a7a7a", "otsu": "#b0b0b0"}
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def fmt(m, s, n):
    return f"{100 * m:.1f}" if n < 2 or pd.isna(s) else f"{100 * m:.1f} ± {100 * s:.1f}"


def summarize(df):
    g = df.groupby(["model", "label", "split", "scenario"])
    agg = g[["iou_water", "f1", "accuracy"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = g.size()
    return agg.reset_index()


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def ordered(models, order):
    return [m for m in order if m in models] + sorted(m for m in models if m not in order)


def table_main(s):
    rows = []
    sub = s[s.scenario == "full"]
    for m in ordered(set(sub.model), ORDER):
        if m in ("xattn_nomd", "concat_md", "unet_vv", "unet_vh"):
            continue
        r = {"Méthode": sub[sub.model == m].label.iloc[0]}
        for sp in ["test", "bolivia"]:
            x = sub[(sub.model == m) & (sub.split == sp)]
            if len(x):
                x = x.iloc[0]
                n = x.n_seeds
                r[f"IoU eau — {SPLIT_LABEL[sp]}"] = fmt(x.iou_water_mean, x.iou_water_std, n)
                r[f"F1 — {SPLIT_LABEL[sp]}"] = fmt(x.f1_mean, x.f1_std, n)
                r[f"Exactitude — {SPLIT_LABEL[sp]}"] = fmt(x.accuracy_mean, x.accuracy_std, n)
        r["Graines"] = int(sub[sub.model == m].n_seeds.max())
        rows.append(r)
    return pd.DataFrame(rows)


def table_robust(s, split="test"):
    rows = []
    sub = s[s.split == split]
    for m in ordered(set(sub.model), ORDER):
        if m in ("unet_vv", "unet_vh"):
            continue
        x = sub[sub.model == m].set_index("scenario")
        r = {"Méthode": x.label.iloc[0]}
        for sc in SCEN_LABEL:
            if sc in x.index:
                r[SCEN_LABEL[sc]] = fmt(x.loc[sc, "iou_water_mean"], x.loc[sc, "iou_water_std"], x.loc[sc, "n_seeds"])
        if "full" in x.index and "s2_missing" in x.index:
            r["Perte si S2 absent (points)"] = f"{100 * (x.loc['full', 'iou_water_mean'] - x.loc['s2_missing', 'iou_water_mean']):.1f}"
        if "full" in x.index and "clouds_50" in x.index:
            r["Perte à 50 % de nuages (points)"] = f"{100 * (x.loc['full', 'iou_water_mean'] - x.loc['clouds_50', 'iou_water_mean']):.1f}"
        rows.append(r)
    return pd.DataFrame(rows)


def table_ablation(s, split="test"):
    rows = []
    sub = s[s.split == split]
    for m in [m for m in ABLATION_ORDER if m in set(sub.model)]:
        x = sub[sub.model == m].set_index("scenario")
        r = {"Variante": x.label.iloc[0]}
        for sc in ["full", "s2_missing", "clouds_50"]:
            if sc in x.index:
                r[f"IoU eau — {SCEN_LABEL[sc]}"] = fmt(x.loc[sc, "iou_water_mean"], x.loc[sc, "iou_water_std"], x.loc[sc, "n_seeds"])
        rows.append(r)
    return pd.DataFrame(rows)


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9a9a9a")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_robustness(s, out, split="test"):
    sub = s[s.split == split]
    xs = {"full": 0, "clouds_25": 25, "clouds_50": 50, "clouds_75": 75}
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    _style(ax)
    models = [m for m in ORDER if m in set(sub.model)]
    for m in models:
        x = sub[sub.model == m].set_index("scenario")
        pts = [(xs[k], x.loc[k, "iou_water_mean"] * 100, (x.loc[k, "iou_water_std"] if pd.notna(x.loc[k, "iou_water_std"]) else 0) * 100)
               for k in xs if k in x.index]
        if not pts:
            continue
        ref = m in ("otsu", "unet_s1")
        c = COLORS.get(m, "#444444")
        X, Y, E = zip(*pts)
        if ref:  # non affectés par S2 : ligne horizontale jusqu'à « S2 absent », sans barres
            X, Y, E = X + (100,), Y + (Y[0],), tuple(0 for _ in range(len(X) + 1))
        ax.errorbar(X, Y, yerr=None if ref else E, color=c, lw=1.5 if ref else 2, ls="--" if ref else "-",
                    marker=None if ref else "o", ms=5, capsize=2, label=x.label.iloc[0])
        if "s2_missing" in x.index:
            y = x.loc["s2_missing", "iou_water_mean"] * 100
            ax.plot([100], [y], marker="D" if not ref else None, ms=6, color=c, ls="none")
    ax.axvline(87.5, color=GRID, lw=1)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "S2 absent"])
    ax.set_xlim(-6, 106)
    ax.set_xlabel("Couverture nuageuse simulée sur S2", color=INK2, fontsize=9)
    ax.set_ylabel("IoU de la classe eau (%)", color=INK2, fontsize=9)
    ax.set_title(f"Robustesse à la dégradation de S2 — {SPLIT_LABEL[split]}", loc="left", color=INK, fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_comparison(s, out):
    sub = s[s.scenario == "full"]
    models = [m for m in ORDER if m in set(sub.model)]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    _style(ax)
    w = 0.38
    for j, sp in enumerate(["test", "bolivia"]):
        vals, errs = [], []
        for m in models:
            x = sub[(sub.model == m) & (sub.split == sp)]
            vals.append(x.iou_water_mean.iloc[0] * 100 if len(x) else 0)
            errs.append((x.iou_water_std.iloc[0] if len(x) and pd.notna(x.iou_water_std.iloc[0]) else 0) * 100)
        pos = [i + (j - 0.5) * w for i in range(len(models))]
        ax.bar(pos, vals, w * 0.92, yerr=errs, capsize=2, color="#257de0" if sp == "test" else "#f47230",
               label=SPLIT_LABEL[sp], error_kw={"elinewidth": 0.8, "ecolor": INK2})
    labels = [sub[sub.model == m].label.iloc[0] for m in models]
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("IoU de la classe eau (%)", color=INK2, fontsize=9)
    ax.set_title("Comparaison des méthodes avec S1 et S2 complets", loc="left", color=INK, fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="resultats")
    a = ap.parse_args()
    d = Path(a.results)
    s = summarize(pd.read_csv(d / "results.csv"))
    s.to_csv(d / "resume_par_modele.csv", index=False)
    parts = []
    for name, t in [("tableau_principal", table_main(s)), ("tableau_robustesse", table_robust(s, "test")),
                    ("tableau_robustesse_bolivie", table_robust(s, "bolivia")), ("tableau_ablations", table_ablation(s))]:
        if len(t):
            t.to_csv(d / f"{name}.csv", index=False)
            md = to_md(t)
            (d / f"{name}.md").write_text(md)
            parts.append(f"## {name}\n\n{md}\n")
    fig_robustness(s, d / "fig_robustesse_nuages.png")
    fig_comparison(s, d / "fig_comparaison.png")
    (d / "tous_les_tableaux.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
