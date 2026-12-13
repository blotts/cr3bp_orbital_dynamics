"""Shared figure formatting and output locations."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from pathlib import Path
from cycler import cycler

COLORS = {
    "blue": "#2563EB",
    "orange": "#F97316",
    "green": "#10B981",
    "purple": "#8B5CF6",
    "red": "#EF4444",
    "cyan": "#06B6D4",
    "pink": "#EC4899",
    "lime": "#84CC16",
    "amber": "#F59E0B",
    "indigo": "#4F46E5",
    "text": "#172033",
    "muted_text": "#475569",
    "axis": "#94A3B8",
    "grid": "#CBD5E1",
    "background": "#FFFFFF",
}

# Default line colors are shared across all analysis scripts.
PALETTE = (
    COLORS["blue"],
    COLORS["green"],
    COLORS["red"],
    COLORS["purple"],
    COLORS["orange"],
    COLORS["cyan"],
    COLORS["pink"],
    COLORS["lime"],
    COLORS["amber"],
    COLORS["indigo"],
)


# Matplotlib defaults for consistent axes, legends and saved figures.
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "font.size": 10.5,
    "mathtext.fontset": "dejavusans",
    "text.color": COLORS["text"],
    "figure.facecolor": COLORS["background"],
    "figure.dpi": 120,
    "figure.figsize": (7.2, 4.5),
    "axes.facecolor": COLORS["background"],
    "axes.edgecolor": COLORS["axis"],
    "axes.linewidth": 0.8,
    "axes.labelcolor": COLORS["text"],
    "axes.labelsize": 11,
    "axes.labelpad": 7,
    "axes.titlesize": 12.5,
    "axes.titleweight": "normal",
    "axes.titlepad": 8,
    "figure.titlesize": 15,
    "figure.titleweight": "normal",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=PALETTE),
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": COLORS["grid"],
    "grid.alpha": 0.55,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "xtick.color": COLORS["muted_text"],
    "ytick.color": COLORS["muted_text"],
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "legend.title_fontsize": 9.5,
    "legend.handlelength": 2.0,
    "legend.handletextpad": 0.6,
    "legend.labelspacing": 0.45,
    "image.cmap": "viridis",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": COLORS["background"],
    "savefig.edgecolor": "none",
    "savefig.pad_inches": 0.08,
}


# Resolve output paths relative to the project, regardless of the working directory.
FIG_DIR = Path(__file__).resolve().parent / "figures"
DATA_DIR = Path(__file__).resolve().parent / "data"

INK = COLORS["text"]
MUTED = COLORS["muted_text"]
BLUE = COLORS["blue"]
GREEN = COLORS["green"]
CORAL = COLORS["red"]


def prepare_output():
    FIG_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)


def save_figure(fig, name):
    path = FIG_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def style_axis(ax, xlim, ylim, xlabel="x", ylabel="y"):
    ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    # Equal axis scaling preserves the geometry of orbit and zero-velocity plots.
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=COLORS["grid"], alpha=0.26, linewidth=0.65)
    ax.tick_params(labelsize=9)
    ax.spines["left"].set_color("#B8C6D7")
    ax.spines["bottom"].set_color("#B8C6D7")


# Apply the shared style when this module is imported.
mpl.rcParams.update(STYLE)
