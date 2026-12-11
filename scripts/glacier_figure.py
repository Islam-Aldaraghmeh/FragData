"""Poster figure: where MS3 says GLACIER's fragment is wrong, GLACIER's prediction is worse.
All molecules pooled (val + test runs). Run glacier_stats.py for both splits first.

    .venv/bin/python scripts/glacier_figure.py            # -> results/glacier_ms3_alignment/figure.{png,svg}
    .venv/bin/python scripts/glacier_figure.py --stacked  # -> figure_stacked.*, panels one above the other (landscape poster)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from magma_research.data.dataset import REPO_ROOT

DIRS = [REPO_ROOT / "results/glacier_ms3_alignment", REPO_ROOT / "results/glacier_ms3_alignment_test"]
BLUE, ORANGE, GREY, TEXT, MUTED, GRID = "#257de0", "#f47230", "#b9c7d4", "#15222b", "#4a5f6b", "#dde3e6"
QCOL = [ORANGE, GREY, GREY, BLUE]   # worst quartile orange, best blue: the colours of the bad / good examples on the poster
LABELS = ["worst\n25 %", "", "", "best\n25 %"]
plt.rcParams.update({"font.family": ["Avenir Next", "Helvetica Neue", "Arial"], "font.size": 27, "svg.fonttype": "none"})


def bars(ax, groups, fmt, rng):
    """Bar = mean per quartile; whisker = 95 % bootstrap interval of the mean."""
    m = np.array([g.mean() for g in groups])
    ci = np.array([np.percentile([rng.choice(g, len(g)).mean() for _ in range(1000)], [2.5, 97.5]) for g in groups])
    x = np.arange(4)
    ax.bar(x, m, width=0.66, color=QCOL, edgecolor="white", linewidth=2)
    ax.errorbar(x, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=5)
    for xi, v, hi in zip(x, m, ci[:, 1]):
        ax.text(xi, hi, fmt.format(v), ha="center", va="bottom", color=TEXT, fontsize=29, fontweight="bold")
    ax.set_xticks(x, LABELS)
    for t, c in zip(ax.get_xticklabels(), QCOL):
        t.set_color(c); t.set_fontweight("bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=27)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, ci[:, 1].max() * 1.15)


def main():
    rng = np.random.default_rng(0)
    peaks = pd.concat([pd.read_csv(d / "peaks_with_error.csv") for d in DIRS])
    spectra = pd.concat([pd.read_csv(d / "spectra.csv") for d in DIRS]).dropna(subset=["align_gnn", "glacier_cos"])
    r, p = pearsonr(peaks.align_gnn, peaks.err)

    stacked = "--stacked" in sys.argv
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 14.5)) if stacked else plt.subplots(1, 2, figsize=(16, 7.5))
    q = pd.qcut(peaks.align_gnn, 4, labels=False)
    bars(a, [peaks.err[q == k].to_numpy() for k in range(4)], "{:.2f}", rng)
    a.set_title("GLACIER's error per peak", loc="left", color=TEXT, fontsize=31, fontweight="bold", pad=14)
    a.set_ylabel("|log predicted − log measured|", color=MUTED)
    a.set_xlabel(f"MS3 alignment of the fragment (quartiles)\nr = {r:.2f}, p ≈ 0, {len(peaks):,} peaks", color=MUTED)

    qs = pd.qcut(spectra.align_gnn, 4, labels=False)
    bars(b, [(spectra.glacier_cos[qs == k] < 0.5).to_numpy().astype(float) for k in range(4)], "{:.0%}", rng)
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    b.set_title("Spectra GLACIER gets wrong", loc="left", color=TEXT, fontsize=31, fontweight="bold", pad=14)
    b.set_ylabel("share of spectra with cosine < 0.5", color=MUTED)
    b.set_xlabel(f"mean alignment of the spectrum's peaks\n{len(spectra):,} spectra", color=MUTED)

    fig.tight_layout(pad=1.2, w_pad=3, h_pad=3)
    name = "figure_stacked" if stacked else "figure"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(DIRS[0] / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.4)
    print(f"r = {r:.3f}, p = {p:.1e}")


if __name__ == "__main__":
    main()
