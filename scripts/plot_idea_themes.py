"""Theme shares of two models' ideas (data/{pair dir}/q1_differences{tag}.json from idea_differences.py).
Each row is a theme (Ward group of type centroids), named by its most frequent type. Bars: share of each model's
ideas in the theme; right: number of types each model produced in it. Sorted by the difference in share.
Usage: plot_idea_themes.py [--kind claude] [--tag _thr20]   -> figures/idea_themes_{kind}.png
"""
import argparse, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_overlap import PAIRS20

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
COLOR = {"G1": "#2a78d6", "K1": "#1baf7a", "C1": "#eb6834"}
ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="claude")
ap.add_argument("--tag", default="_thr20")
a = ap.parse_args()
d, sa, sb, name, models = PAIRS20[a.kind]
res = json.load(open(f"{d}/q1_differences{a.tag}.json"))
rows = sorted(res["themes"], key=lambda r: r["share_m"] - r["share_n"])


def label(x, n=62):
    x = " ".join(x.split())
    return x if len(x) <= n else x[:n - 1] + "…"


y = np.arange(len(rows))
h = 0.38
fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.8))
ax.barh(y + h / 2, [r["share_m"] for r in rows], h, color=COLOR[sa], label=models[0], edgecolor=SURF, lw=1)
ax.barh(y - h / 2, [r["share_n"] for r in rows], h, color=COLOR[sb], label=models[1], edgecolor=SURF, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([label(r["names"][0]) for r in rows], fontsize=7.8)
xmax = max(max(r["share_m"], r["share_n"]) for r in rows)
for yi, r in zip(y, rows):
    ax.text(xmax * 1.04, yi, f"{r['types_m']:>4d} / {r['types_n']:>4d}", va="center", fontsize=7.8, color=INK2,
            family="monospace")
ax.text(xmax * 1.04, len(rows) - 0.3, "types", fontsize=7.8, color=INK2)
ax.set_xlim(0, xmax * 1.18)
ax.set_xlabel("share of the model's ideas in the theme", fontsize=8)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.suptitle(f"{name}, Q1, {a.tag[1:].replace('thr', 'dist < 0.')}: ideas by theme ({len(rows)} Ward groups of "
             f"the {res['types']} idea types), 600 calls x 20 ideas per model.\nEach theme is named by its most "
             "frequent type. Top: themes where the first model puts more of its ideas.",
             fontsize=9.5, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = f"figures/idea_themes_{a.kind}.png"
fig.savefig(out, dpi=150)
print(out)
