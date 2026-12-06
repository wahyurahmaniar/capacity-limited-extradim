"""Figure 2: field, detector, measurement, record and reconstruction, drawn
as a picture of the setup.

Top, on one center line: the field lives on M4 x T^n, drawn as a tube whose
length stands for the large dimensions and whose circumference is one
compact direction. The magnified cross-section at the detector shows one
Kaluza-Klein level (three wavelengths around the circle, for visibility;
every level splits the same way): the bright mode B (blue) is largest at the
detector position y0 (triangle), the dark mode U (red, dashed) vanishes
there. The two-level detector couples to B alone (blue wavy line), decays
from |up> to |down> across the gap Omega, is read out with error eta, and
the outcome enters the record. The hypothesis test compares the record
distributions of the two hypotheses, separated by Delta_rec, and the
recovery map returns rho-hat; both act on the record alone.
Bottom band, red dashed: the label operations of Definition 2 on the dark
modes, an instrument that reads the label u, kept or discarded; no physical
operation performs them.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Rectangle, Ellipse
from figstyle import C, width, out

XMAX, YBOT, YMAX = 16.0, 0.52, 8.13       # drawing units; the page width is 16
W_IN = width(1.0)
H_IN = W_IN * (YMAX - YBOT) / XMAX
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, XMAX)
ax.set_ylim(YBOT, YMAX)
ax.set_aspect("equal")
ax.axis("off")

BK, BL, RD, GN = C["black"], C["blue"], C["red"], C["green"]
FS, FSS = 9.0, 8.0
YC = 5.15                       # center line of the physical chain
DASH = (0, (3, 2))
TH = np.linspace(0.0, 2.0 * np.pi, 721)


def arrow(p0, p1, col=BK, ls="-", lw=0.9, style="-|>", ms=8, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                                 lw=lw, color=col, ls=ls, shrinkA=0, shrinkB=0,
                                 zorder=z))


def rbox(x0, yc, w, h, ec, ls="-", lw=0.95, r=0.12, z=3, fc="white"):
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), w, h,
                                boxstyle="round,pad=0.0,rounding_size=%g" % r,
                                lw=lw, ec=ec, fc=fc, ls=ls, zorder=z))


def dial(xc, yc, col, s=1.0):
    ax.add_patch(Arc((xc, yc - 0.14 * s), 0.60 * s, 0.50 * s, theta1=15,
                     theta2=165, lw=0.9, ec=col, zorder=4))
    ax.plot([xc, xc + 0.20 * s], [yc - 0.14 * s, yc + 0.20 * s], color=col,
            lw=0.9, zorder=4)


def header(x0, x1, text, col=BK):
    ax.text(0.5 * (x0 + x1), YMAX - 0.30, text, ha="center", va="center",
            fontsize=FS, color=col)
    ax.plot([x0, x1], [YMAX - 0.58] * 2, color=col, lw=0.8)


header(0.15, 8.35, "physical interaction")
header(8.60, 12.15, "measurement and record")
header(12.55, 15.85, "inference", GN)

# ------------------------------------------------------------- spacetime tube
xa, xb, Rc, w, x0 = 0.30, 2.50, 0.48, 0.17, 1.40
front = np.linspace(-np.pi / 2, np.pi / 2, 181)
back = np.linspace(np.pi / 2, 3 * np.pi / 2, 181)
for yy in (YC + Rc, YC - Rc):
    ax.plot([xa, xb], [yy, yy], color=BK, lw=0.9)
ax.plot(xb + w * np.cos(TH), YC + Rc * np.sin(TH), color=BK, lw=0.9)
for xc, lw in ((xa, 0.9), (x0, 0.7)):
    ax.plot(xc + w * np.cos(front), YC + Rc * np.sin(front), color=BK, lw=lw)
    ax.plot(xc + w * np.cos(back), YC + Rc * np.sin(back), color=BK, lw=0.5,
            ls=":")
ax.plot([x0 + w], [YC], marker="^", ms=4.0, mfc="white", mec=BK, mew=0.8,
        zorder=5)
ax.text(0.5 * (xa + xb + w) - 0.12, YC - Rc - 0.66,
        r"field $\Phi$ on $\mathcal{M}_4\times\mathbb{T}^{n}$",
        ha="center", va="center", fontsize=FSS)
for yy, ls, c, lab in ((3.55, "-", BL, r"bright mode $B$"),
                       (3.17, "--", RD, r"dark mode $U$")):
    ax.plot([0.40, 1.05], [yy, yy], color=c, lw=1.2, ls=ls)
    ax.text(1.20, yy, lab, ha="left", va="center", fontsize=FSS)

# ------------------------------------------------------------- magnified cross-section
cx, r0, amp, k = 4.30, 1.02, 0.27, 3
Rl = r0 + amp + 0.07                     # outline of the magnified view
ax.plot(cx + Rl * np.cos(TH), YC + Rl * np.sin(TH), color=BK, lw=0.5, ls=":")
for ang, sgn in ((115.0, 1.0), (245.0, -1.0)):
    a = np.radians(ang)
    ax.plot([x0, cx + Rl * np.cos(a)], [YC + sgn * Rc, YC + Rl * np.sin(a)],
            color=BK, lw=0.5, ls=":")
ax.plot(cx + r0 * np.cos(TH), YC + r0 * np.sin(TH), color=BK, lw=0.6)
for f, col, ls, lw in ((np.cos, BL, "-", 1.3), (np.sin, RD, "--", 1.2)):
    r = r0 + amp * f(k * TH)                 # detector at angle 0
    ax.plot(cx + r * np.cos(TH), YC + r * np.sin(TH), color=col, ls=ls, lw=lw)
ax.plot([cx + r0], [YC], marker="^", ms=6.0, mfc="white", mec=BK, mew=1.0,
        zorder=5)
ax.text(cx + r0 + 0.50, YC - 0.34, r"$y_0$", ha="center", va="center",
        fontsize=FSS)
a = np.radians(200.0)
ax.plot([cx, cx + r0 * np.cos(a)], [YC, YC + r0 * np.sin(a)], color=BK, lw=0.6)
ax.text(cx + 0.48 * np.cos(a), YC + 0.48 * np.sin(a) + 0.20, r"$R$",
        ha="center", va="center", fontsize=FSS)

# ------------------------------------------------------------- coupling and detector
DX0, DW, DH = 7.10, 1.25, 1.30
wx0, wx1 = cx + Rl + 0.05, DX0
xs = np.linspace(wx0, wx1, 300)
ax.plot(xs, YC + 0.075 * np.sin(2 * np.pi * (xs - wx0) / 0.20), color=BL, lw=1.1)
ax.text(0.5 * (wx0 + wx1) - 0.07, YC + 0.38, r"$\mathcal{U}_{DB}$: $g$, $T$",
        ha="center", va="center", fontsize=FSS)
rbox(DX0, YC, DW, DH, BL)
lx0, lx1 = DX0 + 0.16, DX0 + 0.66
for yy, lab in ((YC + 0.32, r"$|{\uparrow}\rangle$"),
                (YC - 0.32, r"$|{\downarrow}\rangle$")):
    ax.plot([lx0, lx1], [yy, yy], color=BK, lw=1.1, zorder=4)
    ax.text(lx1 + 0.07, yy, lab, ha="left", va="center", fontsize=FSS, zorder=4)
ax.plot([lx0 + 0.12], [YC + 0.32], marker="o", ms=3.0, color=BK, zorder=5)
arrow((lx0 + 0.31, YC + 0.30), (lx0 + 0.31, YC - 0.30), lw=0.8, ms=6, z=4)
ax.text(lx0 + 0.38, YC, r"$\Omega$", ha="left", va="center", fontsize=FSS,
        zorder=4)
ax.text(DX0 + DW / 2, YC - 0.92, r"detector $D$", ha="center", va="center",
        fontsize=FSS)

# ------------------------------------------------------------- readout and record
MX0, MW, MH = 8.70, 0.85, 0.80
rbox(MX0, YC, MW, MH, BL)
dial(MX0 + MW / 2, YC, BL)
arrow((DX0 + DW, YC), (MX0, YC))
ax.text(MX0 + MW / 2, YC - 0.92, "readout", ha="center", va="center", fontsize=FSS)
ax.text(MX0 + MW / 2, YC - 1.24, r"error $\eta$", ha="center", va="center",
        fontsize=FSS)
TX0, CW, CH = 9.95, 0.42, 0.48
bits = ["0", "1", "0", "0", r"$\cdots$"]
for i, b in enumerate(bits):
    ax.add_patch(Rectangle((TX0 + i * CW, YC - CH / 2), CW, CH, lw=0.9, ec=BK,
                           fc="white", zorder=3))
    ax.text(TX0 + (i + 0.5) * CW, YC, b, ha="center", va="center", fontsize=FS,
            zorder=4)
TX1 = TX0 + len(bits) * CW
tc = 0.5 * (TX0 + TX1)
arrow((MX0 + MW, YC), (TX0, YC))
ax.text(tc, YC + 0.55, r"record $Y$", ha="center", va="center", fontsize=FS)
for yy, t in ((YC - 0.92, r"$\nu$ runs"), (YC - 1.24, r"$K$ outcomes per run"),
              (YC - 1.56, r"$M$ bits")):
    ax.text(tc, yy, t, ha="center", va="center", fontsize=FSS)

# ------------------------------------------------------------- inference
SX, DY, IX = 12.40, 1.00, 12.92
ax.plot([TX1, SX], [YC, YC], color=BK, lw=0.9, zorder=2)
ax.plot([SX, SX], [YC - DY, YC + DY], color=BK, lw=0.9, zorder=2)
for yy in (YC + DY, YC - DY):
    arrow((SX, yy), (IX, yy))
# hypothesis test: record distributions of the two hypotheses
hb = YC + DY - 0.26
xg = np.linspace(IX + 0.05, IX + 1.75, 300)
ax.plot([xg[0], xg[-1]], [hb, hb], color=BK, lw=0.7)
for mu, fc in ((IX + 0.65, "#c8ecc8"), (IX + 1.15, "none")):
    yg = hb + 0.52 * np.exp(-0.5 * ((xg - mu) / 0.16) ** 2)
    if fc != "none":
        ax.fill_between(xg, hb, yg, color=fc, lw=0, zorder=1)
    ax.plot(xg, yg, color=GN, lw=1.1, zorder=2)
arrow((IX + 0.65, hb + 0.66), (IX + 1.15, hb + 0.66), style="<|-|>", ms=6, lw=0.8)
ax.text(IX + 0.90, hb + 0.90, r"$\Delta_{\mathrm{rec}}$", ha="center",
        va="center", fontsize=FS)
ax.text(IX + 0.90, hb - 0.26, "hypothesis test", ha="center", va="center",
        fontsize=FSS)
# recovery map: reconstructed state on the Bloch sphere
bx, by, br = IX + 0.60, YC - DY, 0.42
ax.add_patch(Ellipse((bx, by), 2 * br, 2 * br, fc="none", ec=GN, lw=1.0, zorder=2))
ax.plot(bx + br * np.cos(front + np.pi / 2), by + 0.12 * np.sin(front + np.pi / 2),
        color=GN, lw=0.6, ls=":")
ax.plot(bx + br * np.cos(back + np.pi / 2), by + 0.12 * np.sin(back + np.pi / 2),
        color=GN, lw=0.6)
tip = (bx + 0.85 * br * np.cos(np.radians(55)), by + 0.85 * br * np.sin(np.radians(55)))
arrow((bx, by), tip, col=GN, lw=1.0, ms=6, z=3)
ax.plot([bx], [by], marker="o", ms=2.0, color=GN, zorder=4)
ax.text(tip[0] + 0.30, tip[1] + 0.10, r"$\hat{\rho}$", ha="center", va="center",
        fontsize=FS)
ax.text(bx + 0.30, by - br - 0.26, r"recovery map $\mathcal{R}$", ha="center",
        va="center", fontsize=FSS)

# ------------------------------------------------------------- bookkeeping band
BY0, BY1 = 0.62, 2.62
ax.add_patch(FancyBboxPatch((0.15, BY0), 15.70, BY1 - BY0,
                            boxstyle="round,pad=0.0,rounding_size=0.12",
                            lw=0.8, ec=RD, fc="none", ls=DASH, zorder=0))
ax.text(15.62, BY1 - 0.30, "mathematical bookkeeping, no physical operation",
        ha="right", va="center", fontsize=FSS, color=RD)
IYC, IW, IH = 1.50, 1.30, 0.95
arrow((cx, YC - Rl - 0.03), (cx, IYC + IH / 2), RD, ls="--", lw=1.0)
ax.text(cx + 0.15, 3.25, r"$U$", ha="left", va="center", fontsize=FS, color=RD)
rbox(cx - IW / 2, IYC, IW, IH, RD, ls=DASH, lw=0.8)
dial(cx, IYC + 0.12, RD)
ax.text(cx, IYC - 0.30, r"$\{\mathcal{I}_{\mathbf{u}}\}$", ha="center",
        va="center", fontsize=FSS, color=RD)
for yy, kept, lab in ((IYC + 0.28, True, r"label kept: $\Lambda_{\mathrm{lab}}$"),
                      (IYC - 0.28, False,
                       r"label discarded: $\Lambda_{\mathrm{sh}}=\mathrm{Tr}_{U}$,"
                       r" the reduction the detector receives")):
    arrow((cx + IW / 2, yy), (cx + IW / 2 + 0.65, yy), RD, ls="--", lw=0.8)
    c0 = cx + IW / 2 + 0.75
    ax.add_patch(Rectangle((c0, yy - 0.17), 0.34, 0.34, lw=0.8, ec=RD, fc="white",
                           zorder=3))
    ax.text(c0 + 0.17, yy, r"$\mathbf{u}$", ha="center", va="center",
            fontsize=FSS, color=RD, zorder=4)
    if not kept:
        for s in (1, -1):
            ax.plot([c0 - 0.06, c0 + 0.40], [yy - 0.22 * s, yy + 0.22 * s],
                    color=RD, lw=1.0, zorder=5)
    ax.text(c0 + 0.50, yy, lab, ha="left", va="center", fontsize=FSS, color=RD)

fig.savefig(out("fig2.png"), dpi=500)
print("fig2.png written")
