"""Figure 4: the four-qubit source.

(a) Recovery with a reference qubit: guaranteed fidelity 2^{-I(X:U|B)}
    (dashed) beside the fidelity achieved by the universal recovery map
    fixed by rho_BU alone (solid), against lambda, for theta = pi/4 and pi/6.
(b)-(d) One shadow from two resolutions of the unresolved qubit at
    theta = pi/6, in the {|000>, |111>} block of H_B. Resolved in the
    computational basis (b) the source gives two diagonal conditional states;
    resolved in |+->, (c), it gives two states carrying coherence of opposite
    sign. Averaging either ensemble returns one shadow (d).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from figstyle import C, LABEL_PT, width, out, data, panel_label

FW, FH = width(1.0), 3.55
fig = plt.figure(figsize=(FW, FH))
X0, X1 = 0.52, FW - 0.12           # common left and right edges, inches


def box(left, bottom, w, h):
    """Axes rectangle given in inches."""
    return [left / FW, bottom / FH, w / FW, h / FH]


# ------------------------------------------------------------------ (a)
d = np.load(data("data_fig4.npz"))
x = d["lam"] / np.pi
ax = fig.add_axes(box(X0, 1.97, X1 - X0, FH - 0.06 - 1.97))
for key, col in (("pi4", C["red"]), ("pi6", C["blue"])):
    a = d[key]
    ax.plot(x, a[:, 3], color=col, ls="-")
    ax.plot(x, a[:, 1], color=col, ls="--")
ax.set_xlim(0, 0.5)
ax.set_ylim(0.2, 0.7)
ax.set_xticks([0, 0.125, 0.25, 0.375, 0.5])
ax.set_xticklabels(["0", "0.125", "0.25", "0.375", "0.5"])
ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax.set_xlabel(r"$\lambda/\pi$")
ax.set_ylabel(r"fidelity")
h1 = [Line2D([0], [0], color=C["red"]), Line2D([0], [0], color=C["blue"])]
l1 = ax.legend(h1, [r"$\theta=\pi/4$", r"$\theta=\pi/6$"], loc="upper left",
               handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)
ax.add_artist(l1)
h2 = [Line2D([0], [0], color=C["black"], ls="-"),
      Line2D([0], [0], color=C["black"], ls="--")]
ax.legend(h2, ["achieved", "guaranteed"], loc="lower right", handlelength=1.8,
          borderaxespad=0.3, labelspacing=0.3)
panel_label(fig, ax, "(a)")

# ------------------------------------------------------------- (b)-(d)
th = np.pi / 6
c, s_ = np.cos(th), np.sin(th)
Z = [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0]])]
Xb = [np.array([[c * c, c * s_], [c * s_, s_ * s_]]),
      np.array([[c * c, -c * s_], [-c * s_, s_ * s_]])]
shadow = 0.75 * Z[0] + 0.25 * Z[1]
assert np.max(np.abs(shadow - 0.5 * (Xb[0] + Xb[1]))) < 1e-12

cmap = LinearSegmentedColormap.from_list("rwb", [C["red"], "#ffffff", C["blue"]])
CB_W, CB_GAP = 0.10, 0.13           # colorbar width and gap to the last tile
g_in, g_out = 0.22, 1.10            # gaps inside and between groups, in tiles
cb_x = X1 - 0.12 - CB_W             # leave room for the colorbar tick labels
side = (cb_x - CB_GAP - X0) / (5 + 2 * g_in + 2 * g_out)
bottom = 0.40
offs = [0.0, 1 + g_in, 2 + g_in + g_out, 3 + 2 * g_in + g_out, 4 + 2 * g_in + 2 * g_out]
tiles = [(Z[0], r"$\rho_B^{(0)}$"), (Z[1], r"$\rho_B^{(1)}$"),
         (Xb[0], r"$\rho_B^{(+)}$"), (Xb[1], r"$\rho_B^{(-)}$"),
         (shadow, r"$\Lambda_{\mathrm{sh}}(\rho)$")]
im = None
for o, (m, lab) in zip(offs, tiles):
    t = fig.add_axes(box(X0 + o * side, bottom, side, side))
    im = t.imshow(m, cmap=cmap, vmin=-1.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            v = m[i, j]
            t.text(j, i, ("%.2f" % v).replace("-", "−"), ha="center", va="center",
                   fontsize=7.5, color="white" if abs(v) > 0.55 else "black")
    t.set_xticks([])
    t.set_yticks([])
    for sp in t.spines.values():
        sp.set_linewidth(0.7)
    t.set_title(lab, fontsize=8.5, pad=4.0)
cax = fig.add_axes(box(cb_x, bottom, CB_W, side))
cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
cb.ax.tick_params(labelsize=7.5, length=2, width=0.6)
cb.outline.set_linewidth(0.7)
for lo, hi, lab in ((0, 1, "(b)"), (2, 3, "(c)"), (4, 4, "(d)")):
    xc = X0 + 0.5 * (offs[lo] + offs[hi] + 1.0) * side
    fig.text(xc / FW, (bottom - 0.105) / FH, lab, ha="center", va="top", fontsize=LABEL_PT)

fig.savefig(out("fig4.png"), dpi=500)
print("fig4.png written")
