"""Figure 7: reconstruction of a quantum emitted into the first Kaluza-Klein
level of three compact directions by a bulk emitter at phi = (0, 0, pi/2).

(a) Reference density V|Psi(y)|^2 on the plane y2 = 0; plus marks the
    emitter, the triangle the confined detector at y = 0, named in a legend
    above the map.
(b) Profiles along y3 at y1 = y2 = 0: reference; reconstruction from a
    quantum record of all three labels with depolarizing noise 0.1; from a
    quantum record of two labels; from the confined detector's click bit.
(c) Average fidelity of the fixed universal recovery map against record
    capacity: quantum label records (labels of r directions kept coherently,
    r log2 3 bits), noiseless and with noise 0.1, beside the guarantee; the
    classical label record (measured labels, fidelity 1/6 at every capacity);
    the confined detector at Q = 1; the star is a quantum record of the six
    modes of the level, log2 6 bits.
(d) The same against the noise strength for r = 3, r = 2, the classical
    label record and the confined detector (noise = readout error).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import C, width, panel_label, out, data

d = np.load(data("data_fig7.npz"))
fig, axes = plt.subplots(2, 2, figsize=(width(1.0), 4.85))

# ------------------------------------------------------------------ (a)
ax = axes[0, 0]
ref = d["ref"]
g = np.linspace(-np.pi, np.pi, 241)
plane = np.empty((g.size, g.size))
for i, y3 in enumerate(g):
    for k, y1 in enumerate(g):
        f = np.array([np.exp(1j * s * yv) for yv in (y1, 0.0, y3) for s in (+1, -1)])
        plane[i, k] = np.real(f @ ref @ f.conj())
im = ax.imshow(plane, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi],
               cmap="Blues", vmin=0, vmax=6, aspect="auto")
ax.plot([0], [0.5 * np.pi], "+", ms=9, mew=1.4, color=C["red"], label="emitter")
ax.plot([0], [0], "^", ms=5.5, mfc="none", mec=C["black"], mew=1.0, label="confined detector")
# marker legend above the map, so that it covers none of the density
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
          handlelength=1.0, columnspacing=1.6, borderaxespad=0.15, handletextpad=0.4)
ticks = [-np.pi, -0.5 * np.pi, 0, 0.5 * np.pi, np.pi]
tl = [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]
ax.set_xticks(ticks)
ax.set_xticklabels(tl)
ax.set_yticks(ticks)
ax.set_yticklabels(tl)
ax.set_xlabel(r"$y_1/R$")
ax.set_ylabel(r"$y_3/R$")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 2, 4, 6])
cb.ax.tick_params(labelsize=7.5, length=2, width=0.6)
cb.set_label(r"$V_3|\psi_{\alpha}|^{2}$", fontsize=8.5)

# ------------------------------------------------------------------ (b)
ax = axes[0, 1]
yy = d["yy"]
yc = np.mod(yy + np.pi, 2 * np.pi) - np.pi
o = np.argsort(yc)
for key, col, ls, lab in (("prof_ref", C["black"], "-", "reference"),
                          ("prof_r3p", C["blue"], "--", r"three labels, $\gamma=0.1$"),
                          ("prof_r2", C["red"], "-.", "two labels"),
                          ("prof_conf", C["green"], ":", r"confined, $Q=1$")):
    ax.plot(yc[o], d[key][o], color=col, ls=ls, lw=1.3 if ls == ":" else 1.2, label=lab)
ax.set_xlim(-np.pi, np.pi)
ax.set_ylim(0, 8.6)
ax.set_xticks(ticks)
ax.set_xticklabels(tl)
ax.set_yticks([0, 2, 4, 6, 8])
ax.set_xlabel(r"$y_3/R$")
ax.set_ylabel(r"density $V_3\langle\mathbf{y}|\hat{\rho}|\mathbf{y}\rangle$")
ax.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.0,
          borderaxespad=0.3, labelspacing=0.2)

# ------------------------------------------------------------------ (c)
ax = axes[1, 0]
pg = d["pg"]
j1 = int(np.argmin(np.abs(pg - 0.1)))
cap = np.array([0.0, 1.0, 2.0, 3.0]) * np.log2(3.0)
Cg = np.linspace(0, 6, 601)
r_of_C = np.minimum(3, np.floor(Cg / np.log2(3.0) + 1e-12)).astype(int)
for jj, col in ((0, C["blue"]), (j1, C["red"])):
    F = np.array([d["F_r%d" % r][jj] for r in range(4)])
    G = np.array([d["G_r%d" % r][jj] for r in range(4)])
    ax.plot(Cg, F[r_of_C], color=col, ls="-")
    ax.plot(Cg, G[r_of_C], color=col, ls="--")
    ax.plot(cap, F, "o", ms=3.0, color=col)
Cc = Cg[Cg >= 1.0]
ax.plot(Cc, np.full_like(Cc, d["F_c"][0]), color=C["green"], ls="-")
ax.plot(Cc, np.full_like(Cc, d["G_c"][0]), color=C["green"], ls="--")
Cl = Cg[Cg >= np.log2(3.0)]
ax.plot(Cl, np.full_like(Cl, d["F_cl"][0]), color=C["orange"], ls="-")
six = float(d["six_mode_bits"])
ax.plot([six], [1.0], marker="*", ms=8, color=C["black"], zorder=5, clip_on=False)
ax.text(six - 0.22, 1.0, "six modes, quantum", ha="right", va="center", fontsize=7.5)
ax.set_xlim(0, 6)
ax.set_ylim(0, 1.05)
ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
ax.set_xlabel(r"record capacity (bits)")
ax.set_ylabel(r"average fidelity")
h1 = [Line2D([0], [0], color=C["blue"]), Line2D([0], [0], color=C["red"]),
      Line2D([0], [0], color=C["orange"]), Line2D([0], [0], color=C["green"])]
l1 = ax.legend(h1, [r"quantum labels, $\gamma=0$", r"quantum labels, $\gamma=0.1$",
                    "classical labels", r"confined, $Q=1$"],
               loc="upper left", bbox_to_anchor=(0.0, 0.87), handlelength=1.5,
               borderaxespad=0.3, labelspacing=0.2)
ax.add_artist(l1)
h2 = [Line2D([0], [0], color=C["black"], ls="-"), Line2D([0], [0], color=C["black"], ls="--")]
ax.legend(h2, ["achieved", "guaranteed"], loc="center left", bbox_to_anchor=(0.0, 0.38),
          handlelength=1.8, borderaxespad=0.3, labelspacing=0.2)

# ------------------------------------------------------------------ (d)
ax = axes[1, 1]
for key, col, lab in (("r3", C["blue"], "three quantum labels"), ("r2", C["red"], "two quantum labels"),
                      ("cl", C["orange"], "classical labels"), ("c", C["green"], r"confined, $Q=1$")):
    ax.plot(pg, d["F_%s" % key], color=col, ls="-", label=lab)
    if key != "cl":
        ax.plot(pg, d["G_%s" % key], color=col, ls="--")
ax.set_xlim(0, 0.6)
ax.set_ylim(0, 1.05)
ax.set_xlabel(r"noise strength $\gamma$")
ax.set_ylabel(r"average fidelity")
l3 = ax.legend(loc="upper right", handlelength=1.5, borderaxespad=0.3, labelspacing=0.2)
ax.add_artist(l3)
ax.legend(h2, ["achieved", "guaranteed"], loc="center right", bbox_to_anchor=(1.0, 0.55),
          handlelength=1.8, borderaxespad=0.3, labelspacing=0.2)

fig.subplots_adjust(left=0.085, right=0.985, top=0.955, bottom=0.11, wspace=0.30, hspace=0.42)
for ax, lab in zip(axes.ravel(), ("(a)", "(b)", "(c)", "(d)")):
    panel_label(fig, ax, lab)
fig.savefig(out("fig7.png"), dpi=500)
print("fig7.png written")
