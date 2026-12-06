"""Numerical backing for every quantitative claim and every figure.

A  capacity windows, Fano thresholds, records built from qubits
B  four-qubit source: basis dependence, X-R-U recovery, achieved fidelity
C  field model: KK spectra, detector response, operational dimension
D  detection: trace distance, run counts, observability regimes
E  record capacity from apparatus parameters, resolvability envelopes
F  reconstruction of a Kaluza-Klein emitter family from capacity-limited records
H  coupling sets: dark dimension of a level, reconstruction from the bright
   sector, physical absorption efficiency, optimal recovery

Writes results.json (every number quoted in the text) and data_fig*.npz.
"""
import json
import os
import sys
import numpy as np

import field as fd
import recovery as rc
import capacity as cp

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # outputs beside the scripts
OUT = {}


def r4(x):
    return round(float(x), 4)


# ============================================================ A
qs = [2, 3, 4]
OUT["window_d3"] = {str(q): [r4(3 * np.log2(q)), r4(4 * np.log2(q))] for q in qs}
eps_list = [0.0, 0.01, 0.05, 0.10]
OUT["capacity_needed_D3_q2"] = {"%.2f" % e: r4(max(0.0, (1 - e) * 3 - float(cp.h2(e))))
                                for e in eps_list}
OUT["record_qubits_10"] = {str(q): int(np.floor(10 / np.log2(q) + 1e-12)) for q in qs}
OUT["cmi_for_fidelity"] = {"%.2f" % f: r4(-np.log2(f)) for f in (0.99, 0.95, 0.90)}
print("A.", OUT["window_d3"], OUT["capacity_needed_D3_q2"], OUT["record_qubits_10"])

# ============================================================ B
th = np.pi / 6
k = lambda b: np.eye(2)[b]
ket = lambda bits: np.array([1.0 + 0j]) if not bits else np.kron(k(bits[0]), ket(bits[1:]))
psi = np.cos(th) * ket([0, 0, 0, 0]) + np.sin(th) * ket([1, 1, 1, 1])
rho = np.outer(psi, psi.conj())


def resolve(basis):
    out = {}
    for lab, b in basis.items():
        K = np.kron(np.eye(8), b.conj().reshape(1, 2))
        blk = K @ rho @ K.conj().T
        p = float(np.real(np.trace(blk)))
        out[lab] = (p, blk / p, blk)
    return out


Z = resolve({"0": k(0), "1": k(1)})
X = resolve({"+": (k(0) + k(1)) / np.sqrt(2), "-": (k(0) - k(1)) / np.sqrt(2)})
shadow = rc.ptrace(rho, [2, 2, 2, 2], [0, 1, 2])
assert max(np.max(np.abs(shadow - sum(v[2] for v in Z.values()))),
           np.max(np.abs(shadow - sum(v[2] for v in X.values())))) < 1e-12
OUT["basis_Z_probs"] = [r4(Z["0"][0]), r4(Z["1"][0])]
OUT["basis_X_probs"] = [r4(X["+"][0]), r4(X["-"][0])]
OUT["X_cond_coherence"] = [r4(np.real(X["+"][1][0, 7])), r4(np.real(X["-"][1][0, 7]))]
OUT["shadow_diag"] = [r4(np.real(shadow[0, 0])), r4(np.real(shadow[7, 7]))]
OUT["S_shadow"] = r4(rc.vn(shadow))

lams = np.linspace(0.0, np.pi / 2, 91)
curves = {}
for name, t in (("pi4", np.pi / 4), ("pi6", np.pi / 6)):
    rows = [rc.four_qubit(t, l) for l in lams]
    curves[name] = np.array([[r["cmi"], r["guarantee"], r["F_petz"], r["F_univ"]] for r in rows])
    assert np.all(curves[name][:, 3] >= curves[name][:, 1] - 1e-9)
    assert np.all(np.diff(curves[name][:, 0]) < 1e-9)
np.savez("data_fig4.npz", lam=lams, pi4=curves["pi4"], pi6=curves["pi6"])
c4, c6 = curves["pi4"], curves["pi6"]
i_q = 45                                         # lambda = pi/4
OUT["xru"] = {
    "pi4_I_lam0": r4(c4[0, 0]), "pi4_G_lam0": r4(c4[0, 1]), "pi4_F_lam0": r4(c4[0, 3]),
    "pi4_I_lampi2": r4(c4[-1, 0]), "pi4_G_lampi2": r4(c4[-1, 1]), "pi4_F_lampi2": r4(c4[-1, 3]),
    "pi4_G_lampi4": r4(c4[i_q, 1]), "pi4_F_lampi4": r4(c4[i_q, 3]), "pi4_Fpetz_lampi4": r4(c4[i_q, 2]),
    "pi6_I_lam0": r4(c6[0, 0]), "pi6_G_lam0": r4(c6[0, 1]), "pi6_F_lam0": r4(c6[0, 3]),
    "pi6_I_lampi2": r4(c6[-1, 0]), "pi6_G_lampi2": r4(c6[-1, 1]), "pi6_F_lampi2": r4(c6[-1, 3]),
    "max_gap_pi4": r4(np.max(c4[:, 3] - c4[:, 1])),
    "max_gap_pi6": r4(np.max(c6[:, 3] - c6[:, 1])),
}
print("B.", OUT["xru"])

# ============================================================ C
T, g2, pf, NMAX, DSTAR = 5.0, 3.5e-4, 1e-3, 10 ** 8, 0.9
OUT["params"] = dict(T_over_R=T, g2=g2, pf=pf, Nmax=NMAX, Dstar=DSTAR,
                     sigmaE_R=r4(1 / (np.sqrt(2) * T)))
OUT["r3"] = [int(x) for x in fd.r_counts(3, 5)[1:]]
OUT["first_level_degeneracy"] = {str(n): int(fd.r_counts(n, 1)[1]) for n in (1, 2, 3)}
Om = np.round(np.arange(0.30, 3.0001, 0.01), 4)
F = {n: fd.response(Om, T, n) for n in range(4)}
Fc = {n: fd.response_continuum(Om, T, n, nk=700) for n in (1, 2, 3)}
Fc[0] = F[0]
idx = lambda w: int(np.argmin(np.abs(Om - w)))
OUT["ratio"] = {str(n): {"%.1f" % w: r4(F[n][idx(w)] / F[0][idx(w)])
                         for w in (0.8, 1.0, 1.5, 2.0, 3.0)} for n in (1, 2, 3)}
OUT["P0_at_1"] = float("%.3g" % (g2 * F[0][idx(1.0)]))
OUT["Pmax"] = r4(g2 * max(F[n].max() for n in range(4)))
deff = {n: fd.d_eff(Om, F[n]) for n in range(4)}
deff_c = {n: fd.d_eff(Om, Fc[n]) for n in range(4)}
OUT["d_eff"] = {str(n): {"%.1f" % w: r4(deff[n][idx(w)]) for w in (0.5, 1.5, 3.0)}
                for n in range(4)}
OUT["d_eff_cont"] = {str(n): r4(deff_c[n][idx(2.0)]) for n in (1, 2, 3)}
OUT["d_eff_secant_2_3"] = {str(n): r4(2.0 + np.log(F[n][idx(3.0)] / F[n][idx(2.0)]) / np.log(1.5))
                           for n in range(4)}
assert abs(OUT["d_eff"]["0"]["1.5"] - 3.0) < 2e-3
lev = {n: fd.levels(n, 9) for n in range(4)}
# sensitivity to R at fixed probe energy and duration: Omega0 = 2/R_ref, T = 5 R_ref
Om0 = 2.0
Rg = np.round(np.arange(0.15, 1.751, 0.005), 4)          # R / R_ref
ex = {n: np.array([fd.response(np.array([Om0]), T, n, R=R)[0] for R in Rg])
      / fd.response(np.array([Om0]), T, 0)[0] - 1.0 for n in (1, 2, 3)}
P0s = g2 * fd.response(np.array([Om0]), T, 0)[0]


def excess_needed(N):
    lo, hi = 1e-6, 10.0
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if fd.tv_binom(N, fd.noisy(P0s, pf), fd.noisy(P0s * (1 + mid), pf)) >= DSTAR:
            hi = mid
        else:
            lo = mid
    return hi


thr = {N: excess_needed(N) for N in (10 ** 4, 10 ** 6, 10 ** 8)}
Rmin = {}
for N, e in thr.items():
    Rmin[N] = {}
    for n in (1, 2, 3):
        j = np.argmax(ex[n] >= e)
        Rmin[N][n] = float(Rg[j]) if ex[n][j] >= e else np.nan
OUT["sensitivity"] = {"Omega0_Rref": Om0, "P0": float("%.3g" % P0s),
                      "excess_needed": {str(N): float("%.3g" % e) for N, e in thr.items()},
                      "Omega0_Rmin": {str(N): {str(n): r4(Om0 * Rmin[N][n]) for n in (1, 2, 3)}
                                      for N in thr}}
print("C.", OUT["ratio"], OUT["d_eff"], OUT["sensitivity"])

# ============================================================ D
Nfix = 10 ** 5
Ddet = {n: fd.tv_binom(Nfix, g2 * F[0], g2 * F[n]) for n in (1, 2, 3)}
Drec = {n: fd.tv_binom(Nfix, fd.noisy(g2 * F[0], pf), fd.noisy(g2 * F[n], pf)) for n in (1, 2, 3)}
Dpair = {(a, b): fd.tv_binom(Nfix, fd.noisy(g2 * F[a], pf), fd.noisy(g2 * F[b], pf))
         for a, b in ((0, 1), (1, 2), (2, 3))}
Dpair3 = {(a, b): fd.tv_binom(1000, fd.noisy(g2 * F[a], pf), fd.noisy(g2 * F[b], pf))
          for a, b in ((0, 1), (1, 2), (2, 3))}
OUT["pair_1e3"] = {"%d%d" % k: {"%.1f" % w: r4(v[idx(w)]) for w in (1.0, 1.5, 2.0, 3.0)}
                   for k, v in Dpair3.items()}
OUT["pair_1e5"] = {"%d%d" % k: {"%.1f" % w: r4(v[idx(w)]) for w in (1.0, 1.5, 2.0)}
                   for k, v in Dpair.items()}
np.savez("data_fig5.npz", Om=Om, D01=Dpair[(0, 1)], D12=Dpair[(1, 2)], D23=Dpair[(2, 3)], F0=F[0], F1=F[1], F2=F[2], F3=F[3],
         Fc1=Fc[1], Fc2=Fc[2], Fc3=Fc[3],
         m0=lev[0][0], w0=lev[0][1], m1=lev[1][0], w1=lev[1][1],
         m2=lev[2][0], w2=lev[2][1], m3=lev[3][0], w3=lev[3][1],
         Rg=Rg, ex1=ex[1], ex2=ex[2], ex3=ex[3],
         thr4=thr[10 ** 4], thr6=thr[10 ** 6], thr8=thr[10 ** 8],
         Ddet1=Ddet[1], Ddet2=Ddet[2], Ddet3=Ddet[3],
         Drec1=Drec[1], Drec2=Drec[2], Drec3=Drec[3], Nfix=Nfix, Dstar=DSTAR)

Om7 = np.round(np.arange(0.40, 3.0001, 0.01), 4)
F7 = {n: fd.response(Om7, T, n) for n in range(4)}
Cstar, Cstar0, Ddet_max = {}, {}, {}
for n in (1, 2, 3):
    p0, p1 = g2 * F7[0], g2 * F7[n]
    Ddet_max[n] = fd.tv_binom(NMAX, p0, p1)
    Cstar[n] = np.array([fd.runs_needed(fd.noisy(a, pf), fd.noisy(b, pf), DSTAR, NMAX)
                         for a, b in zip(p0, p1)], float)
    Cstar0[n] = np.array([fd.runs_needed(a, b, DSTAR, NMAX) for a, b in zip(p0, p1)], float)
Mcount = {n: np.where(np.isfinite(Cstar[n]), np.ceil(np.log2(np.where(np.isfinite(Cstar[n]), Cstar[n], 1.0) + 1.0)), np.nan)
          for n in (1, 2, 3)}
np.savez("data_fig6.npz", Om=Om7, Nmax=NMAX, Dstar=DSTAR,
         **{"Cstar%d" % n: Cstar[n] for n in (1, 2, 3)},
         **{"Mcount%d" % n: Mcount[n] for n in (1, 2, 3)},
         **{"Cstar0_%d" % n: Cstar0[n] for n in (1, 2, 3)},
         **{"Ddetmax%d" % n: Ddet_max[n] for n in (1, 2, 3)})
edge = {}
for n in (1, 2, 3):
    ok = np.nonzero(Ddet_max[n] >= DSTAR)[0]
    okr = np.nonzero(np.isfinite(Cstar[n]))[0]
    edge[n] = (float(Om7[ok[0]]), float(Om7[okr[0]]))
j15 = int(np.argmin(np.abs(Om7 - 1.5)))
j10 = int(np.argmin(np.abs(Om7 - 1.0)))
OUT["detection"] = {
    "Omega_c_det": {str(n): edge[n][0] for n in (1, 2, 3)},
    "Omega_c_rec": {str(n): edge[n][1] for n in (1, 2, 3)},
    "Cstar_1.5": {str(n): int(Cstar[n][j15]) for n in (1, 2, 3)},
    "Cstar0_1.5": {str(n): int(Cstar0[n][j15]) for n in (1, 2, 3)},
    "Cstar_1.0": {str(n): int(Cstar[n][j10]) for n in (1, 2, 3)},
    "count_bits_1.5": {str(n): int(np.ceil(np.log2(Cstar[n][j15] + 1))) for n in (1, 2, 3)},
    "Ddet_1e5_at_1.5": {str(n): r4(Ddet[n][idx(1.5)]) for n in (1, 2, 3)},
    "Drec_1e5_at_1.5": {str(n): r4(Drec[n][idx(1.5)]) for n in (1, 2, 3)},
}
print("D.", OUT["detection"])

Om3 = 1.2
F3c = {n: fd.response(np.array([Om3]), T, n)[0] for n in range(4)}
Cg = np.unique(np.round(np.logspace(1, 7, 241)))
D3c = {}
for n in (1, 2, 3):
    D3c["det%d" % n] = fd.tv_binom(Cg, g2 * F3c[0], g2 * F3c[n])
    D3c["rec%d" % n] = fd.tv_binom(Cg, fd.noisy(g2 * F3c[0], pf), fd.noisy(g2 * F3c[n], pf))
np.savez("data_fig3c.npz", C=Cg, Om=Om3, **D3c)
OUT["fig3c"] = {"Omega": Om3,
                "Cstar_det": {str(n): int(fd.runs_needed(g2 * F3c[0], g2 * F3c[n], DSTAR, NMAX))
                              for n in (1, 2, 3)},
                "Cstar_rec": {str(n): int(fd.runs_needed(fd.noisy(g2 * F3c[0], pf),
                                                         fd.noisy(g2 * F3c[n], pf), DSTAR, NMAX))
                              for n in (1, 2, 3)}}
# detection brackets: D*/D1 <= N* and N* <= ln(1-D*)/ln F_root
br = {}
for n in (1, 2, 3):
    for w in (1.0, 1.5, 2.0):
        a, b = fd.noisy(g2 * F[0][idx(w)], pf), fd.noisy(g2 * F[n][idx(w)], pf)
        Ns = fd.runs_needed(a, b, DSTAR, NMAX)
        Fr = np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))
        lo, hi = DSTAR / abs(b - a), np.log(1 - DSTAR) / np.log(Fr)
        assert lo <= Ns <= hi + 1, (n, w, lo, Ns, hi)
        br["%d_%.1f" % (n, w)] = [int(np.ceil(lo)), int(Ns), int(np.ceil(hi))]
OUT["brackets"] = br
# below-threshold suppression bound on the excess emission probability
from scipy.special import gamma as Gam
sup = {}
for n in (1, 2, 3):
    ms, mult, _ = fd.levels(n, 40)
    for w in (0.5, 0.6, 0.7):
        bound = g2 * T ** 2 / (2 * np.pi) * sum(
            r * np.exp(-((m - w) * T) ** 2) * (np.sqrt(2 * m) * Gam(0.75) / (2 * T ** 1.5) + 1 / (2 * T ** 2))
            for m, r in zip(ms[1:], mult[1:]))
        exact = g2 * (fd.response(np.array([w]), T, n)[0] - fd.response(np.array([w]), T, 0)[0])
        assert 0 <= exact <= bound, (n, w, exact, bound)
        sup["%d_%.1f" % (n, w)] = [float("%.3g" % exact), float("%.3g" % bound)]
OUT["suppression"] = sup
print("D2.", OUT["fig3c"], OUT["brackets"], OUT["suppression"])

# ============================================================ E
pgrid = np.linspace(0.0, 0.5, 501)
Kout = 256
Ip = cp.c_sym(Kout, pgrid)
NDIM = 9
env_p = {e: cp.envelope(Ip, 2, e, NDIM) for e in (0.01, 0.05, 0.10)}


def bt_for(I):
    """Time-bandwidth product at which the best bank readout carries I bits
    per absorbed event; c* grows as log2(BT) - 1.25, which brackets it."""
    lo, hi = 2.0 ** (I + 0.8), 2.0 ** (I + 1.8)
    while cp.c_star(lo)[0] >= I:
        lo /= 1.3
    while cp.c_star(hi)[0] < I:
        hi *= 1.3
    for _ in range(22):
        mid = np.sqrt(lo * hi)
        if cp.c_star(mid)[0] >= I:
            hi = mid
        else:
            lo = mid
    return hi


OUT["BT_for_window"] = {str(q): round(bt_for(3 * np.log2(q)), 1) for q in qs}
mbits, eps3b, NDIR3 = 10, 0.05, 9
pm = np.linspace(0.0, 0.2, 401)
Imem = mbits * (1.0 - cp.h2(pm))
env_m = cp.envelope(Imem, 2, eps3b, NDIR3)


def rep_err(r, p):
    from scipy.stats import binom
    j = np.arange(r + 1)
    w = binom.pmf(j, r, p)
    e = np.sum(w[j > r / 2])
    if r % 2 == 0:
        e += 0.5 * w[r // 2]
    return e


unc, rep = [], []
for p in pm:
    Dmax = min(NDIR3, mbits)
    du = Dmax if p == 0 else min(Dmax, int(np.floor(np.log(1 - eps3b) / np.log(1 - p) + 1e-12)))
    dr = 0
    for D in range(1, Dmax + 1):
        if (1 - rep_err(mbits // D, p)) ** D >= 1 - eps3b:
            dr = D
    unc.append(du)
    rep.append(max(dr, du))
unc, rep = np.array(unc), np.array(rep)
assert np.all(env_m >= rep) and np.all(rep >= unc)
np.savez("data_fig3b.npz", p=pm, env=env_m, rep=rep, unc=unc, m=mbits, eps=eps3b, N=NDIR3)
jj = lambda v: int(np.argmin(np.abs(pm - v)))
OUT["fig3b"] = {"%.2f" % v: [int(env_m[jj(v)]), int(rep[jj(v)]), int(unc[jj(v)])]
                for v in (0.01, 0.05, 0.10, 0.20)}
print("E2.", OUT["BT_for_window"], OUT["fig3b"])
c10, K10 = cp.c_star(10.0)
c100, K100 = cp.c_star(100.0)
c1000, K1000 = cp.c_star(1000.0)
eta100 = float(cp.eta_bank(100.0 / K100)[0])
OUT["capacity"] = {
    "c_BT10": r4(c10), "K_BT10": K10,
    "c_BT100": r4(c100), "K_BT100": K100, "c_BT1000": r4(c1000), "K_BT1000": K1000,
    "eta_BT100": r4(eta100), "fano_BT100": r4(float(cp.c_sym(K100, eta100))),
    "I_K256_p0": r4(Ip[0]), "I_K256_p05": r4(Ip[50]), "I_K256_p50": r4(Ip[-1]),
    "D_p_at_0.10": {"%.2f" % e: int(env_p[e][100]) for e in env_p},
}
print("E.", OUT["capacity"])

# ============================================================ F
rs = [0, 1, 2, 3]
pg = np.round(np.linspace(0.0, 0.6, 25), 4)
tab = {}
for p in pg:
    for r in rs:
        tab[(r, p)] = rc.kk_family(rc.LabelRecord(r, float(p)))
    tab[("c", p)] = rc.kk_family(rc.BrightRecord(float(p)))
    tab[("cl", p)] = rc.kk_family(rc.ClassicalLabelRecord(3, float(p)))
for key, v in tab.items():
    assert v["F_univ"] >= v["guarantee"] - 1e-9, (key, v)
phis = np.array([0.0, 0.0, 0.5 * np.pi])
ref, out3n = rc.reconstructed(rc.LabelRecord(3, 0.1), phis)
_, out2 = rc.reconstructed(rc.LabelRecord(2, 0.0), phis)
_, outc = rc.reconstructed(rc.BrightRecord(0.0), phis)
# density V |Psi(y)|^2 on the line y1 = y2 = 0 and on the plane y2 = 0
yy = np.linspace(0.0, 2 * np.pi, 361)


def dens_line(w):
    f = np.array([[np.exp(1j * s_ * (0.0 if j < 2 else y)) for j in range(3) for s_ in (+1, -1)]
                  for y in yy])
    return np.real(np.einsum("ya,ab,yb->y", f, w, f.conj()))


def dens_plane(w, n=181):
    g = np.linspace(0.0, 2 * np.pi, n)
    out = np.empty((n, n))
    for i, y3 in enumerate(g):
        for k_, y1 in enumerate(g):
            f = np.array([np.exp(1j * s_ * yv) for yv in (y1, 0.0, y3) for s_ in (+1, -1)])
            out[i, k_] = np.real(f @ w @ f.conj())
    return g, out


prof = {"ref": dens_line(ref), "r3p": dens_line(out3n), "r2": dens_line(out2), "conf": dens_line(outc)}
gpl, plane = dens_plane(ref)
avg = lambda f: np.trapezoid(f, yy) / (2 * np.pi)
assert np.ptp(prof["r2"]) < 1e-9 and abs(avg(prof["r2"]) - avg(prof["ref"])) < 1e-9
OUT["profile"] = {"ref_peak_y3": r4(yy[np.argmax(prof["ref"])] / np.pi),
                  "conf_peak_y3": r4(yy[np.argmax(prof["conf"])] / np.pi),
                  "ref_max": r4(prof["ref"].max()), "ref_min": r4(prof["ref"].min()),
                  "r2_value": r4(avg(prof["r2"])), "r3p_max": r4(prof["r3p"].max()),
                  "conf_max": r4(prof["conf"].max())}
print("F2.", OUT["profile"])
np.savez("data_fig7.npz", pg=pg, ref=ref, rec2=out2, yy=yy, gpl=gpl, plane=plane,
         prof_ref=prof["ref"], prof_r3p=prof["r3p"], prof_r2=prof["r2"], prof_conf=prof["conf"],
         **{"F_r%d" % r: np.array([tab[(r, p)]["F_univ"] for p in pg]) for r in rs},
         **{"G_r%d" % r: np.array([tab[(r, p)]["guarantee"] for p in pg]) for r in rs},
         F_c=np.array([tab[("c", p)]["F_univ"] for p in pg]),
         G_c=np.array([tab[("c", p)]["guarantee"] for p in pg]),
         F_cl=np.array([tab[("cl", p)]["F_univ"] for p in pg]),
         G_cl=np.array([tab[("cl", p)]["guarantee"] for p in pg]),
         six_mode_bits=np.log2(6.0))
j01 = int(np.argmin(np.abs(pg - 0.1)))
OUT["kk"] = {
    "chi_src": r4(tab[(3, 0.0)]["chi_src"]),
    "F_p0": [r4(tab[(r, 0.0)]["F_univ"]) for r in rs],
    "G_p0": [r4(tab[(r, 0.0)]["guarantee"]) for r in rs],
    "chi_rec_p0": [r4(tab[(r, 0.0)]["chi_rec"]) for r in rs],
    "F_p01": [r4(tab[(r, pg[j01])]["F_univ"]) for r in rs],
    "G_p01": [r4(tab[(r, pg[j01])]["guarantee"]) for r in rs],
    "conf_F_p0": r4(tab[("c", 0.0)]["F_univ"]), "conf_G_p0": r4(tab[("c", 0.0)]["guarantee"]),
    "conf_chi_p0": r4(tab[("c", 0.0)]["chi_rec"]),
    "conf_Fmin_p0": r4(tab[("c", 0.0)]["F_univ_min"]),
    "distinct": {str(r): tab[(r, 0.0)]["n_distinct"] for r in rs},
    "distinct_conf": tab[("c", 0.0)]["n_distinct"], "family": tab[(3, 0.0)]["n_family"],
    "petz_equals_univ": bool(all(abs(v["F_petz"] - v["F_univ"]) < 1e-9 for v in tab.values())),
    "classical_F": r4(max(tab[("cl", p)]["F_univ"] for p in pg)),
    "classical_chi": r4(max(tab[("cl", p)]["chi_rec"] for p in pg)),
    "classical_distinct": rc.kk_family(rc.ClassicalLabelRecord(3, 0.0))["n_distinct"],
    "conf_Q05_F": r4(rc.kk_family(rc.ConfinedClick(0.5, 0.0))["F_univ"]),
    "conf_best_formula": bool(all(
        abs(rc.measure_prepare_best(rc.ConfinedClick(Qv, ev).M) - (1 / 6 + (1 - 2 * ev) * Qv / 18)) < 1e-12
        for Qv in (1.0, 0.5, 0.1) for ev in (0.0, 1e-3, 0.1))),
    "six_mode_bits": r4(np.log2(6.0)), "ternary_bits": r4(3 * np.log2(3.0)),
}
print("F.", OUT["kk"])

# recorded dimension of the zero mode at finite switching, Eq. (drec0), checked
# against the numerical slope of the response
from scipy.special import erf as _erf
_def = lambda x: np.exp(-x ** 2) / (np.exp(-x ** 2) + np.sqrt(np.pi) * x * (1 + _erf(x)))
_Om = np.linspace(0.3, 3.0, 541)
_d_num = 2 + np.gradient(np.log(np.ravel(fd.response(_Om, T, 0))), np.log(_Om))
assert np.max(np.abs(_d_num - (3 - _def(_Om * T)))[3:-3]) < 1e-4
OUT["drec0"] = {"deficit_OmT2.5": float("%.3g" % _def(2.5)), "deficit_OmT5": float("%.3g" % _def(5.0)),
                "drec_OmT1.5": r4(3 - _def(1.5)), "limit_OmT0": r4(3 - _def(1e-9))}
print("G.", OUT["drec0"])

# ============================================================ H
# coupling sets: rank of the coupling matrix of a level (n = 3) for monopole
# detectors at one compact point, at points in general position, on the
# half-period lattice, and for couplings to compact derivatives at one point
rng7 = np.random.default_rng(7)
GEN = [tuple(rng7.uniform(0.0, 2.0 * np.pi, 3)) for _ in range(30)]
LAT = [tuple(np.pi * np.array(b, float)) for b in np.ndindex(2, 2, 2)]
ranks = {}
for s in range(1, 6):
    ranks[str(s)] = {"r": int(len(rc.level_vectors(3, s))),
                     "one_point": rc.coupling_rank(3, s, points=[(0.3, 1.1, 2.0)] * 6),
                     "generic": [rc.coupling_rank(3, s, points=GEN[:A]) for A in range(1, 31)],
                     "lattice": rc.coupling_rank(3, s, points=LAT),
                     "multipole": [rc.coupling_rank(3, s, order=m) for m in range(5)]}
    assert ranks[str(s)]["generic"][-1] == min(30, ranks[str(s)]["r"])
    assert all(ranks[str(s)]["generic"][A - 1] == min(A, ranks[str(s)]["r"]) for A in range(1, 31))
OUT["coupling_ranks"] = ranks

# reconstruction of the emitter family from the bright sector of a coupling set
mono0 = rc.coupling_vector("mono")
dip = [rc.coupling_vector("dip", j=j) for j in range(3)]
quad = [rc.coupling_vector("quad", j=j) for j in range(3)]
SETS = {
    "one_point": [[mono0] * A for A in (1, 6)],
    "multipole": [[mono0] + dip[:k] for k in range(4)] + [[mono0] + dip + quad[:k] for k in (1, 2)],
    "points": [[rc.coupling_vector("mono", y=GEN[a]) for a in range(A)] for A in range(1, 7)],
    "lattice": [[rc.coupling_vector("mono", y=y) for y in LAT]],
}
recon = {}
for name, lst in SETS.items():
    recon[name] = []
    for vecs in lst:
        ch = rc.BrightSector(vecs)
        k = rc.kk_family(ch)
        fo, up = rc.optimal_recovery(ch)
        assert up - fo < 1e-3
        recon[name].append({"couplings": len(vecs), "rank": ch.rank, "F_univ": r4(k["F_univ"]),
                            "F_opt": r4(fo), "guarantee": r4(k["guarantee"]),
                            "chi_rec": r4(k["chi_rec"])})
OUT["coupling_recon"] = recon
print("H1.", ranks["1"], recon)

# physical absorption efficiency: at first order a normalized quantum is
# absorbed with probability at most the detector's own emission probability
# into the first level, g^2 (T^2/2pi) r_n(1) J_1(Omega) (Cauchy-Schwarz)
def q_max(Om):
    J1 = float(np.ravel(fd.J(np.array([Om]), 1.0, T))[0])
    return g2 * T ** 2 / (2.0 * np.pi) * int(fd.r_counts(3, 1)[1]) * J1


Q15, Q30 = q_max(1.5), q_max(3.0)
kq = rc.kk_family(rc.ConfinedClick(Q15, pf))
OUT["Q_phys"] = {"Q_1.5": float("%.3g" % Q15), "Q_3.0": float("%.3g" % Q30),
                 "gain_max": float("%.2g" % ((1 - 2 * pf) * Q30 / 18.0)),
                 "F_best_1.5": round(1 / 6 + (1 - 2 * pf) * Q15 / 18.0, 6),
                 "F_univ_1.5": round(kq["F_univ"], 6), "chi_rec_1.5": float("%.2g" % kq["chi_rec"])}
assert q_max(1.2) < Q15 < q_max(2.0) < Q30
print("H2.", OUT["Q_phys"])

# optimal recovery of the label records, with its dual certificate
opt = {}
for rr in (3, 2):
    for gv in (0.0, 0.1):
        fo, up = rc.optimal_recovery(rc.LabelRecord(rr, gv))
        assert up - fo < 1e-4
        opt["%d_g%s" % (rr, gv)] = r4(fo)
OUT["opt_labels"] = opt
print("H3.", opt)

with open("results.json", "w") as f:
    json.dump(OUT, f, indent=1, sort_keys=True)
print("results.json written")
