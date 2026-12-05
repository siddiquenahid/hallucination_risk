"""Figures for the project, written as PDFs next to this script.
Usage: python figures/make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELED = ROOT / "outputs" / "labeled"
RESULTS = ROOT / "outputs" / "results" / "popqa"
OUT = HERE
OUT.mkdir(exist_ok=True)

MODELS = [("gemini", "Gemini 3.5 Flash-Lite"), ("gemma", "Gemma-4-31B-it"), ("qwen", "Qwen3.8-27B")]
# Colour-blind-safe categorical slots, each paired with its own marker and line style.
COLOR = {"gemini": "#2a78d6", "gemma": "#eb6834", "qwen": "#1baf7a"}
MARKER = {"gemini": "o", "gemma": "s", "qwen": "^"}
LINE = {"gemini": "-", "gemma": "--", "qwen": ":"}

COL_W = 3.03      # ACL column width in inches
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.3,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def plain(model):
    d = pd.read_csv(LABELED / f"{model}_popqa.csv")
    return d[d["pass"] == "plain"].reset_index(drop=True)


# ---------------------------------------------------------------- Figure: H3 by popularity
def fig_popularity():
    fig, axes = plt.subplots(1, 3, figsize=(2 * COL_W + 0.3, 1.65), sharey=True)
    for ax, (m, name) in zip(axes, MODELS):
        d = plain(m)
        grp = pd.qcut(d.log_pop.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        t = pd.crosstab(grp, d.label, normalize="index").mul(100)
        t["wrong"] = t.hallucinated + t.abstained
        x = np.arange(1, 6)
        ax.plot(x, t["wrong"], color="#222222", ls="-", marker="D", ms=3, lw=1.1, label="All wrong (hallucinated + abstained)")
        ax.plot(x, t["abstained"], color="#8a8a8a", ls="--", marker="s", ms=3, lw=1.1, label="Abstained")
        ax.plot(x, t["hallucinated"], color="#d1373a", ls="-", marker="o", ms=3.5, lw=1.8, label="Hallucinated")
        ax.set_title(f"({'abc'[[k for k, _ in MODELS].index(m)]}) {name}")
        ax.set_xticks(x)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)
        print(f"[H3] {m}: halluc {t.hallucinated.round(1).tolist()} wrong {t.wrong.round(1).tolist()}")
    axes[0].set_ylabel("% of answers")
    fig.supxlabel("Popularity quintile (1 = least popular, 5 = most popular)", fontsize=8, y=-0.06)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.10))
    fig.savefig(OUT / "popularity_rates.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: H2 odds ratios
def fig_odds():
    # From results.md (logit with subject-clustered standard errors).
    est = {"gemini": (2.91, 2.66, 3.19, 3.72), "gemma": (1.10, 1.00, 1.21, 3.58), "qwen": (1.35, 1.24, 1.48, 2.42)}
    fig, ax = plt.subplots(figsize=(COL_W, 1.45))
    for i, (m, name) in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        o, lo, hi, conf = est[m]
        ax.errorbar(o, y + 0.12, xerr=[[o - lo], [hi - o]], fmt=MARKER[m], color=COLOR[m], ms=4.5,
                    capsize=2.5, elinewidth=1.1, label="All hallucinations (95% CI)" if i == 0 else None)
        ax.plot(conf, y - 0.15, marker=MARKER[m], mfc="white", mec=COLOR[m], mew=1.1, ms=4.5, ls="none",
                label="Confident hallucinations only" if i == 0 else None)
    ax.axvline(1, color="#666666", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([1, 1.5, 2, 3, 4])
    ax.set_xticklabels(["1", "1.5", "2", "3", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.85, 4.6)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([n for _, n in MODELS][::-1])
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("Odds ratio of a famous namesake (log scale)")
    ax.grid(axis="x", lw=0.4, color="#dddddd")
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color="#333333", marker="o", ms=4.5, lw=1.1, label="All hallucinations, 95% CI"),
               Line2D([], [], color="#333333", marker="o", mfc="white", ms=4.5, ls="none", label="Confident hallucinations only")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    fig.savefig(OUT / "namesake_odds.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure: flagging curve
def fig_flagging():
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    for m, name in MODELS:
        r = pd.read_csv(RESULTS / f"risk_scores_{m}.csv")
        y = (r.label == "hallucinated").to_numpy()
        order = np.argsort(-r.risk.to_numpy(), kind="stable")
        caught = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
        frac = np.arange(len(caught)) / len(order)
        ax.plot(frac * 100, caught * 100, color=COLOR[m], ls=LINE[m], label=name)
        k = int(len(order) * 0.20)
        ax.plot(20, caught[k] * 100, marker=MARKER[m], color=COLOR[m], ms=4, mec="white", mew=0.6, zorder=5)
        print(f"[flag] {m}: top 20% catch {y[order][:k].sum() / y.sum():.1%}")
    ax.plot([0, 100], [0, 100], color="#888888", lw=0.8, ls="-.", label="Random flagging")
    ax.axvline(20, color="#bbbbbb", lw=0.6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("% of questions flagged (highest risk first)")
    ax.set_ylabel("% of hallucinations caught")
    ax.grid(lw=0.4, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "flagging_curve.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- numbers quoted in the text
def confidence_auroc():
    for m, _ in MODELS:
        d = plain(m)
        s = d[d.label.isin(["correct", "hallucinated"]) & d.confidence.notna()]
        a = roc_auc_score(s.label == "correct", s.confidence)
        print(f"[conf] {m}: AUROC correct vs hallucinated = {a:.3f} (n = {len(s):,})")


if __name__ == "__main__":
    fig_popularity()
    fig_odds()
    fig_flagging()
    confidence_auroc()
    print("figures written to", OUT)
