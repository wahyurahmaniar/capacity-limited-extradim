"""Figure 1: the two classical viewing operations on a four-cube, a visual
analogy only.

(a) Shadows under rank-three maps at rotation angles 0 and 40 degrees in the
    x1 x4 plane. Vertices with x4 = -1 and their edges in blue, x4 = +1 in
    red; edges along x4 run inside those edges. At 0 degrees every image point carries two
    vertices, drawn as half-blue, half-red markers, so the shadow is one cube.
(b) Sections of the four-cube by the hyperplanes x1+x2+x3+x4 = xi for
    xi = -4, -2, 0, 2, 4: a point, a tetrahedron, an octahedron, a
    tetrahedron and a point, in green, so that blue and red keep the single
    meaning of the legend in (a). One fixed camera throughout.
Each row carries a triad of the three retained coordinates and a circled dot
for the unresolved one.
"""
import itertools
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from figstyle import C, LABEL_PT, width, out, data

AZ, EL = np.deg2rad(52.0), np.deg2rad(24.0)


def cam(P3):
    Rz = np.array([[np.cos(AZ), -np.sin(AZ), 0],
                   [np.sin(AZ), np.cos(AZ), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(EL), -np.sin(EL)],
                   [0, np.sin(EL), np.cos(EL)]])
    Q = (Rx @ Rz @ np.atleast_2d(P3).T).T
    return Q[:, 0], Q[:, 2], Q[:, 1]          # screen x, screen y, depth


V4 = np.array(list(itertools.product([-1, 1], repeat=4)), dtype=float)
EDGES = [(i, j) for i in range(16) for j in range(i + 1, 16)
         if np.sum(np.abs(V4[i] - V4[j])) == 2]
assert len(EDGES) == 32


def rot14(phi):
    R = np.eye(4)
    R[0, 0] = R[3, 3] = np.cos(phi)
    R[0, 3] = -np.sin(phi)
    R[3, 0] = np.sin(phi)
    return R


def shadow(phi_deg):
    return ((rot14(np.deg2rad(phi_deg)) @ V4.T).T)[:, :3]


NORMAL = np.ones(4) / 2.0
BASIS = np.linalg.qr(np.column_stack([NORMAL, np.eye(4)[:, :3]]))[0][:, 1:]


def section(xi):
    pts = []
    for e in EDGES:
        a, b = V4[e[0]], V4[e[1]]
        sa, sb = a.sum(), b.sum()
        if (sa - xi) * (sb - xi) < 0:
            pts.append(a + ((xi - sa) / (sb - sa)) * (b - a))
    for v in V4:
        if abs(v.sum() - xi) < 1e-9:
            pts.append(v)
    P = np.unique(np.round(np.array(pts), 9), axis=0)
    return (P - xi / 4.0) @ BASIS


def triad(ax, origin, scale, labels, unresolved):
    """Retained axes as arrows, the unresolved axis as a circled dot."""
    ox, oy = origin
    for k, lab in enumerate(labels):
        e = np.zeros(3)
        e[k] = 1.0
        dx, dy, _ = cam(e)
        ax.annotate("", xy=(ox + scale * dx[0], oy + scale * dy[0]), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["black"],
                                    mutation_scale=6, shrinkA=0, shrinkB=0))
        ax.text(ox + 1.38 * scale * dx[0], oy + 1.38 * scale * dy[0], lab,
                ha="center", va="center", fontsize=7.5)
    ax.plot([ox], [oy], marker="o", ms=5.2, mfc="white", mec=C["black"], mew=0.8,
            zorder=5)
    ax.plot([ox], [oy], marker=".", ms=2.6, color=C["black"], zorder=6)
    ax.text(ox, oy - 0.36 * scale, unresolved, ha="center", va="top",
            fontsize=7.5, color=C["black"])


fig = plt.figure(figsize=(width(1.0), 3.55))
BLUE, RED, GREEN = C["blue"], C["red"], C["green"]

# ------------------------------------------------------------------ (a)
pos_a = [(0.13, 0.50, 0.33, 0.46), (0.59, 0.50, 0.33, 0.46)]
for (x0, y0, w, h), phi, labs, unres in zip(
        pos_a, (0.0, 40.0),
        ([r"$x_1$", r"$x_2$", r"$x_3$"], [r"$x_1'$", r"$x_2$", r"$x_3$"]),
        (r"$x_4$", r"$x_4'$")):
    ax = fig.add_axes([x0, y0, w, h])
    X, Y, _ = cam(shadow(phi))
    for i, j in EDGES:
        along4 = V4[i, 3] != V4[j, 3]
        if along4:
            continue          # covered by the edges of the two cells
        col = BLUE if V4[i, 3] < 0 else RED
        if phi == 0.0:
            col = C["black"]
        ax.plot([X[i], X[j]], [Y[i], Y[j]], color=col, lw=0.85, zorder=2)
    for k in range(16):
        col = BLUE if V4[k, 3] < 0 else RED
        if phi == 0.0:
            ax.plot(X[k], Y[k], "o", ms=4.6, mfc=col, mec=col, mew=0.0,
                    fillstyle="left" if V4[k, 3] < 0 else "right", zorder=4)
        else:
            ax.plot(X[k], Y[k], "o", ms=3.2, color=col, zorder=4)
    span = max(np.ptp(X), np.ptp(Y))
    ax.set_xlim(X.min() - 0.08 * span, X.max() + 0.08 * span)
    ax.set_ylim(Y.min() - 0.08 * span, Y.max() + 0.08 * span)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5 * (X.min() + X.max()), Y.min() - 0.11 * span,
            r"$\zeta=%d^{\circ}$" % phi, ha="center", va="top", fontsize=8.0)
    tri = fig.add_axes([x0 - 0.115, y0 + 0.02, 0.10, 0.18])
    tri.set_xlim(-1, 1)
    tri.set_ylim(-1, 1)
    tri.set_aspect("equal")
    tri.axis("off")
    triad(tri, (0.0, -0.1), 0.62, labs, unres)

# ------------------------------------------------------------------ (b)
xis = (-4.0, -2.0, 0.0, 2.0, 4.0)
all3 = np.vstack([section(x) for x in xis if abs(x) < 4])
Xa, Ya, _ = cam(all3)
span = max(np.ptp(Xa), np.ptp(Ya))
cx, cy = 0.5 * (Xa.min() + Xa.max()), 0.5 * (Ya.min() + Ya.max())
W = 0.146
for m, xi in enumerate(xis):
    ax = fig.add_axes([0.125 + m * (W + 0.03), 0.095, W, 0.31])
    P3 = section(xi)
    X, Y, Dz = cam(P3)
    if len(P3) == 1:
        ax.plot(X, Y, "o", ms=3.4, color=GREEN, zorder=4)
    else:
        hull = ConvexHull(P3)
        faces = []
        for s, eq in zip(hull.simplices, hull.equations):
            faces.append((np.mean(Dz[s]), s))
        for _, s in sorted(faces, key=lambda t: -t[0]):
            ax.add_patch(Polygon(np.column_stack([X[s], Y[s]]), closed=True,
                                 fc=GREEN, alpha=0.10, ec="none", zorder=1))
        Rz = np.array([[np.cos(AZ), -np.sin(AZ), 0],
                       [np.sin(AZ), np.cos(AZ), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(EL), -np.sin(EL)],
                       [0, np.sin(EL), np.cos(EL)]])
        front = [(Rx @ Rz @ eq[:3])[1] < 0 for eq in hull.equations]
        adj = {}
        for f, s in enumerate(hull.simplices):
            for a, b in itertools.combinations(s, 2):
                adj.setdefault((min(a, b), max(a, b)), []).append(f)
        for (a, b), fs in adj.items():
            hidden = not any(front[f] for f in fs)
            ax.plot([X[a], X[b]], [Y[a], Y[b]], color=GREEN, zorder=2,
                    lw=0.7 if hidden else 0.9, ls=(0, (2.2, 1.6)) if hidden else "-",
                    alpha=0.75 if hidden else 1.0)
        ax.plot(X, Y, "o", ms=2.6, color=GREEN, zorder=4)
    ax.set_xlim(cx - 0.62 * span, cx + 0.62 * span)
    ax.set_ylim(cy - 0.62 * span, cy + 0.62 * span)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(cx, cy - 0.66 * span, r"$\xi=%d$" % xi, ha="center", va="top", fontsize=8.0)
tri = fig.add_axes([0.01, 0.14, 0.10, 0.18])
tri.set_xlim(-1, 1)
tri.set_ylim(-1, 1)
tri.set_aspect("equal")
tri.axis("off")
triad(tri, (0.0, -0.1), 0.62, [r"$f_1$", r"$f_2$", r"$f_3$"], r"$\xi$")

print("shadow 0 deg distinct image points:",
      len(np.unique(np.round(shadow(0.0), 9), axis=0)))
print("shadow 40 deg distinct image points:",
      len(np.unique(np.round(shadow(40.0), 9), axis=0)))
for xi in xis:
    print("section xi=%+d vertices:" % xi, len(section(xi)))

fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=3.2, lw=0.85, label=r"$x_4=-1$"),
                    Line2D([], [], color=RED, marker="o", ms=3.2, lw=0.85, label=r"$x_4=+1$")],
           loc="upper center", bbox_to_anchor=(0.525, 0.985), ncol=1, handlelength=1.8,
           labelspacing=0.3, borderaxespad=0.0)
fig.text(0.5, 0.455, "(a) shadows", ha="center", va="top", fontsize=LABEL_PT)
fig.text(0.5, 0.048, "(b) sections", ha="center", va="top", fontsize=LABEL_PT)
fig.savefig(out("fig1.png"), dpi=500)
print("fig1.png written")
