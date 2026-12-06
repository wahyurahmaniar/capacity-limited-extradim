"""Graphical abstract: confined detector, finite record, and what the record
allows. A schematic, not a data plot (IOP asks that graphical abstracts are
not images of or from graphs). Arrows sit on one centered line; no grey.

1. A compact extra dimension drawn as a circle. One Kaluza-Klein level holds
   a bright mode (blue), largest at the detector position y0, and a dark
   mode (red, dashed), which vanishes there, so the confined detector
   (triangle) sees the bright mode only. The level drawn has three
   wavelengths around the circle; every level splits the same way.
2. Every outcome enters a record of M bits; a readout error
   eta flips some bits (red).
3. The three operational regimes of Definition 4 and the reconstruction
   guarantee of Theorem 3.

IOP displays the image 500 px wide, so text is kept large and short.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from figstyle import C, out

W_IN, H_IN = 5.2, 2.08
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
XMAX = 15.0
YMAX = XMAX * H_IN / W_IN
ax.set_xlim(0, XMAX)
ax.set_ylim(0, YMAX)
ax.set_aspect("equal")
ax.axis("off")

BK, BL, RD, GN, OR = C["black"], C["blue"], C["red"], C["green"], C["orange"]
YC = 3.25                       # center line of the three stages
FS = 7.5


def arrow(x0, x1, y=YC, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle=style,
                                 mutation_scale=9, lw=1.0, color=BK,
                                 shrinkA=0, shrinkB=0, zorder=2))


for x, t in ((2.30, "confined detector"), (6.99, "finite record"),
             (12.40, "what the record allows")):
    ax.text(x, YMAX - 0.45, t, ha="center", va="center", fontsize=9)

# ------------------------------------------------------------- 1
cx, r0, amp, k = 2.30, 1.22, 0.32, 3
th = np.linspace(0.0, 2.0 * np.pi, 721)
ax.plot(cx + r0 * np.cos(th), YC + r0 * np.sin(th), color=BK, lw=0.6)
for f, col, ls, lw in ((np.cos, BL, "-", 1.5), (np.sin, RD, "--", 1.3)):
    r = r0 + amp * f(k * th)                       # detector at angle 0
    ax.plot(cx + r * np.cos(th), YC + r * np.sin(th), color=col, ls=ls, lw=lw)
ax.plot([cx + r0], [YC], marker="^", ms=6.5, mfc="white", mec=BK, mew=1.0,
        zorder=5)
ax.text(cx, YC, "extra\ndimension", ha="center", va="center", fontsize=FS,
        linespacing=1.1)
for yy, kind, lab in ((1.20, "det", r"detector at $y_0$"),
                      (0.78, "-", "bright mode, seen"),
                      (0.36, "--", "dark mode, unseen")):
    if kind == "det":
        ax.plot([0.90], [yy], marker="^", ms=6.5, mfc="white", mec=BK, mew=1.0)
    else:
        ax.plot([0.55, 1.25], [yy, yy], color=BL if kind == "-" else RD,
                lw=1.4, ls=kind)
    ax.text(1.42, yy, lab, ha="left", va="center", fontsize=FS)

# ------------------------------------------------------------- 2
arrow(cx + r0 + amp + 0.18, 5.05)
bits, flip = "01001101", 4
cw, chh, tx0 = 0.46, 0.56, 5.15
for i, b in enumerate(bits):
    col = RD if i == flip else BK
    ax.add_patch(Rectangle((tx0 + i * cw, YC - chh / 2), cw, chh, lw=0.9,
                           ec=BK, fc="white", zorder=3))
    ax.text(tx0 + (i + 0.5) * cw, YC, b, ha="center", va="center",
            fontsize=9, color=col, zorder=4)
ax.add_patch(Rectangle((tx0 + flip * cw, YC - chh / 2), cw, chh, lw=1.2,
                       ec=RD, fc="none", zorder=4))
tx1 = tx0 + len(bits) * cw
txc = 0.5 * (tx0 + tx1)
arrow(tx0, tx1, y=YC + 0.62, style="<|-|>")
ax.text(txc, YC + 0.95, r"record of $M$ bits", ha="center", va="center",
        fontsize=FS)
ax.text(txc, YC - 0.62, r"readout error $\eta$", ha="center", va="center",
        fontsize=FS, color=RD)
ax.text(txc, 1.15, "reconstruction guaranteed:", ha="center", va="center",
        fontsize=FS)
ax.text(txc, 0.62, r"$\bar{F}\geq2^{-(\chi_{\mathrm{src}}-\chi_{\mathrm{rec}})}$",
        ha="center", va="center", fontsize=9)

# ------------------------------------------------------------- 3
SX, BX0, BW, BH, DY = 9.55, 9.95, 4.90, 0.80, 1.05
ax.plot([tx1, SX], [YC, YC], color=BK, lw=1.0, zorder=2)
ax.plot([SX, SX], [YC - DY, YC + DY], color=BK, lw=1.0, zorder=2)
for yc, ec, fc, text in ((YC + DY, BL, "#bcd4ff", "measurable"),
                         (YC, OR, "#ffd29e", "present in the detector,\nlost by the record"),
                         (YC - DY, GN, "#c8ecc8", "indistinguishable")):
    ax.add_patch(FancyBboxPatch((BX0, yc - BH / 2), BW, BH,
                                boxstyle="round,pad=0.0,rounding_size=0.12",
                                lw=1.0, ec=ec, fc=fc, zorder=3))
    ax.text(BX0 + BW / 2, yc, text, ha="center", va="center", fontsize=8,
            linespacing=1.05, zorder=4)
    arrow(SX, BX0, y=yc)

plt.rcParams["pdf.fonttype"] = 42             # TrueType fonts in the PDF
fig.savefig(out("GA_extradim.png"), dpi=500)
fig.savefig(out("GA_extradim.pdf"))
print("GA_extradim written")
