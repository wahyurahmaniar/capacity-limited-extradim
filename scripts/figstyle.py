"""Shared figure style for the manuscript.

Every figure is drawn at frac * TEXTWIDTH inches and included in the
manuscript at width = frac\\textwidth, so one point in a script is one point
on the page and text sizes agree across figures without per-figure scaling.

Colors follow the usual-plot convention: pure blue, red and green for up to
three series; magenta, orange, purple and cyan when more are needed.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 6.30          # inches; 160 mm text block

C = {"blue": "#0000FF", "red": "#FF0000", "green": "#008000",
     "magenta": "#FF00FF", "orange": "#FF8000", "purple": "#8000FF",
     "cyan": "#00B0F0", "black": "#000000"}

LABEL_PT = 9.0            # panel letters, identical in every figure

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "lines.linewidth": 1.2,
    "savefig.dpi": 500,
    "figure.dpi": 500,
})


def width(frac):
    """Figure width in inches for inclusion at frac * textwidth."""
    return frac * TEXTWIDTH


def panel_label(fig, ax, label, dy=0.0):
    """Panel letter centered below an axes, in figure coordinates.

    The letter sits a fixed distance under the lowest artist of the axes
    (tick labels and axis label included), so it never collides with them.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
    pos = ax.get_position()
    x = 0.5 * (pos.x0 + pos.x1)
    fig.text(x, bb.y0 - 0.012 + dy, label, ha="center", va="top",
             fontsize=LABEL_PT)


_HERE = os.path.dirname(os.path.abspath(__file__))
_FIGS = os.path.join(_HERE, "..", "figures")
FIGDIR = _FIGS if os.path.isdir(_FIGS) else os.path.join(_HERE, "..")


def out(name):
    """Path of an output figure: ../figures/ when that folder exists, else ../."""
    return os.path.join(FIGDIR, name)


def data(name):
    """Path of a data file kept beside the scripts."""
    return os.path.join(_HERE, name)
