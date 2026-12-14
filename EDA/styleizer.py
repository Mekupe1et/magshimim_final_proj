import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from cycler import cycler

OUT_DIR = Path("EDA output")

PARCHMENT = "#E8DDC4"
BROWN     = "#6F4027"
TAN       = "#C9B58F"
PALETTE   = ["#6F4027", "#B5651D", "#8A9A5B", "#C9A66B", "#9C6644", "#5B6C5D"]

CHRONO_RC = {
    "font.family": "serif",
    "font.serif": ["Bitter", "Rockwell", "Roboto Slab", "Arvo", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "figure.facecolor": PARCHMENT,
    "axes.facecolor": PARCHMENT,
    "text.color": BROWN,
    "axes.labelcolor": BROWN,
    "axes.edgecolor": BROWN,
    "xtick.color": BROWN,
    "ytick.color": BROWN,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": TAN,
    "grid.linewidth": 0.8,
    "axes.prop_cycle": cycler(color=PALETTE),
}


def _build_path(title, kind, path=None):
    """EDA output/<title>_<kind>.png  (or EDA output/<path> if you pass one)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if path:
        return OUT_DIR / Path(path).name
    slug = re.sub(r"[^\w\-]+", "_", title or "").strip("_")
    name = f"{slug}_{kind}" if slug else kind
    return OUT_DIR / f"{name}.png"


def chrono_pie(values, labels=None, *, path=None, title=None, dpi=300,
               min_pct=5, figsize=(8, 6)):
    if isinstance(values, pd.Series):
        labels = values.index if labels is None else labels
        values = values.values
    values = np.asarray(values, dtype=float)
    labels = list(labels) if labels is not None else [str(i) for i in range(len(values))]
    pcts = values / values.sum() * 100
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(values))]

    with plt.rc_context(CHRONO_RC):
        fig, ax = plt.subplots(figsize=figsize)
        wedges, _, autotexts = ax.pie(
            values, colors=colors, startangle=90, counterclock=False,
            autopct=lambda p: f"{p:.1f}%" if p >= min_pct else "",
            pctdistance=0.7,
            wedgeprops=dict(edgecolor=PARCHMENT, linewidth=2),
        )
        for t in autotexts:
            t.set_color(PARCHMENT)
            t.set_fontsize(13)

        ax.grid(False)
        ax.axis("equal")
        ax.legend(wedges, [f"{l}  ({p:.1f}%)" for l, p in zip(labels, pcts)],
                  loc="center left", bbox_to_anchor=(1.02, 0.5),
                  frameon=False, fontsize=13)
        if title:
            ax.set_title(title, fontsize=18, pad=14)

        out = _build_path(title, "pie", path)
        fig.savefig(out, transparent=True, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.show()


def _is_pie(plot_func):
    return getattr(plot_func, "__name__", "") == "pie"


def chrono_plot(plot_func, *args, path=None, title=None, xlabel=None,
                ylabel=None, dpi=300, **kwargs):
    """
    chrono_plot(sns.barplot, data=df, x="a", y="b", title="My Title")
      -> saves EDA output/My_Title_barplot.png
    chrono_plot(plt.pie, counts, title="Dominant Person")
      -> saves EDA output/Dominant_Person_pie.png
    """
    kind = getattr(plot_func, "__name__", "plot")

    # ---- pie: route to the dedicated function ----
    if _is_pie(plot_func):
        values = args[0] if args else kwargs.pop("x")
        labels = kwargs.pop("labels", None)
        extra = {k: kwargs[k] for k in ("min_pct", "figsize") if k in kwargs}
        return chrono_pie(values, labels, path=path, title=title, dpi=dpi, **extra)

    # ---- everything else ----
    with plt.rc_context(CHRONO_RC):
        plot_func(*args, **kwargs)
        fig = plt.gcf()
        axes = fig.get_axes()

        for ax in axes:
            ax.tick_params(labelsize=11, colors=BROWN)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(1.5)
            leg = ax.get_legend()
            if leg:
                leg.get_frame().set_facecolor(PARCHMENT)
                leg.get_frame().set_edgecolor(TAN)

        visible = [a for a in axes if a.axison]
        if len(visible) > 1:
            # multi-panel figure: title goes above the whole figure
            if title:
                fig.suptitle(title, fontsize=20, fontweight="bold", y=1.02)
        else:
            ax = visible[0] if visible else axes[0]
            if title:
                ax.set_title(title, fontsize=18, pad=14)
            if xlabel:
                ax.set_xlabel(xlabel, fontsize=12)
            if ylabel:
                ax.set_ylabel(ylabel, fontsize=12)
        if title:
            ax.set_title(title, fontsize=18, pad=14)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=12)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12)

        fig.tight_layout()
        out = _build_path(title, kind, path)
        fig.savefig(out, transparent=True, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.show()