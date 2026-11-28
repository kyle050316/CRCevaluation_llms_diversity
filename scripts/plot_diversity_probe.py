"""Chart: distinct ideas per config at an equal number of ideas (half-sample mean, 5-95% range),
Q1 and Q2 side by side, colored by what was changed relative to the default (temperature 1, 10/call)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("data/diversity_probe")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CAT = [("20 ideas per call", "#2a78d6"), ("temperature > 1", "#eb6834"), ("reasoning effort set", "#1baf7a"),
       ("default: temperature 1, 10 per call", "#eda100"), ("1 idea per call", "#e87ba4")]
MODEL = {"g54mini": "gpt-5.4-mini", "g54": "gpt-5.4", "g55": "gpt-5.5", "g56terra": "gpt-5.6-terra",
         "g61terra": "gpt-6.1-terra", "g62sol": "gpt-6.2-sol", "g62astra": "gpt-6.2-astra", "g6luna": "gpt-6-luna",
         "g4o": "gpt-4o", "g41": "gpt-4.1"}


def describe(name):
    n = name.replace("q2_", "").replace("(existing)", "")
    parts = n.split("_")
    model = MODEL[parts[0]]
    b = int(parts[-1][1:])
    temp = next((p for p in parts if p.startswith("T")), None)
    eff = next((p for p in parts if p in ("low", "medium", "high", "xhigh", "max")), None)
    t = {"T1": 1.0, "T13": 1.3, "T15": 1.5, "T18": 1.8}.get(temp, None)
    label = model + (f", effort {eff}" if eff else "") + (f", T={t:g}" if t else "") + f", {b}/call"
    cat = 4 if b == 1 else 0 if b == 20 else 1 if (t and t > 1) else 2 if eff else 3
    return label, cat


plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
qs = [q for q in ("q1", "q2") if (P / f"{q}_diversity.json").exists()]
R = {q: json.load(open(P / f"{q}_diversity.json")) for q in qs}
h = max(len(R[q]) for q in qs)
fig, axs = plt.subplots(1, len(qs), figsize=(6.2 * len(qs), 0.27 * h + 1.8), squeeze=False)
dropped = []
for ax, q in zip(axs[0], qs):
    dropped += [f"{q.upper()} {describe(r['name'])[0]} (only {r['format_ok']:.0%} of calls well-formed)"
                for r in R[q] if r["format_ok"] < 0.5]
    rs = sorted([r for r in R[q] if r["format_ok"] >= 0.5], key=lambda r: r["half_clusters_0.15"][0])
    for k, r in enumerate(rs):
        lab, cat = describe(r["name"])
        m, lo, hi = r["half_clusters_0.15"]
        ax.barh(k, m, height=0.62, color=CAT[cat][1])
        ax.plot([lo, hi], [k, k], color=INK, lw=1)
        ax.text(hi + 1, k, f"{m:.0f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rs))); ax.set_yticklabels([describe(r["name"])[0] for r in rs])
    n_half = rs[0]["half_n"]
    ax.set_xlabel(f"distinct ideas among {n_half} ideas\n(mean over random halves of the calls; line = 5-95%)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title({"q1": "Q1: uses of an LLM", "q2": "Q2: why reasoning fails"}[q], loc="left", fontsize=10, color=INK)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in CAT]
fig.legend(handles, [n for n, _ in CAT], loc="lower center", ncol=3, frameon=False, fontsize=8.5)
if dropped:
    fig.text(0.01, 0.005, "Left out: " + "; ".join(dropped) + ".", fontsize=7.5, color=INK2)
fig.suptitle("OpenAI models and settings: idea diversity at an equal number of ideas\n"
             "(idea cores embedded with bge-m3; pooled clustering at cosine distance 0.15)",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 1))
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/openai_diversity_probe.png", dpi=170)
print("wrote figures/openai_diversity_probe.png")
