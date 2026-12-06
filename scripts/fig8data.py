"""Data for Fig. 8: the capacity-limited account against existing treatments.

(a) Detection error against probe energy. The response alone, with every
    run of the budget recorded without error, against the record of
    capacity C9 written with readout error, and a Monte Carlo simulation of
    that record with the likelihood-ratio test.
(b) Reconstruction of the emitter family: the universal map applied to a
    single record against decode-then-prepare (tomography) from N records.
(c) Fidelity of the universal map, of decode-then-prepare and of the best
    coherent recovery from a single record against the record noise.
The label-decoding curves of a bulk and a confined detector are also stored
(bulk*, conf*) for reference; the figure does not draw them.

Writes data_fig8.npz and the "comparison" entry of results.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field as fd          # noqa: E402
import recovery as rc       # noqa: E402

R = json.load(open(os.path.join(HERE, "results.json")))
G2, PF, NMAX = R["params"]["g2"], R["params"]["pf"], int(R["params"]["Nmax"])
TARGET = 0.5 * (1.0 - R["params"]["Dstar"])         # error at the target distance
C9 = 10 ** 4                                          # bits; K = 2, one bit per run
rng = np.random.default_rng(20261031)
OUT = {}

# ------------------------------------------------------------------ (a)
d6 = np.load(os.path.join(HERE, "data_fig5.npz"))
Om = d6["Om"]
P = {n: G2 * d6["F%d" % n] for n in range(4)}
err_resp, err_rec, mc = {}, {}, {}
for n in (1, 2, 3):
    err_resp[n] = 0.5 * (1.0 - fd.tv_binom(NMAX, P[0], P[n]))
    p0, p1 = fd.noisy(P[0], PF), fd.noisy(P[n], PF)
    err_rec[n] = 0.5 * (1.0 - fd.tv_binom(C9, p0, p1))
    pts = []
    for level in (0.40, 0.30, 0.20, 0.10, 0.05, 0.02):
        j = int(np.argmin(np.abs(err_rec[n] - level)))
        if j not in pts:
            pts.append(j)
    rows = []
    M = 40000
    for j in sorted(pts):
        a, b = p0[j], p1[j]
        llr = lambda c: c * np.log(b / a) + (C9 - c) * np.log((1 - b) / (1 - a))
        c0 = rng.binomial(C9, a, M)
        c1 = rng.binomial(C9, b, M)
        l0, l1 = llr(c0), llr(c1)
        e = 0.5 * (np.mean(l0 > 0) + 0.5 * np.mean(l0 == 0)
                   + np.mean(l1 < 0) + 0.5 * np.mean(l1 == 0))
        se = np.sqrt(e * (1 - e) / (2 * M))
        rows.append((Om[j], e, se, err_rec[n][j]))
    mc[n] = np.array(rows)


def edge(err):
    """Smallest probe energy from which the error stays at or below target."""
    ok = err <= TARGET
    for j in range(len(ok)):
        if ok[j:].all():
            return float(Om[j])
    return float("nan")


OUT["edge_resp"] = {str(n): round(edge(err_resp[n]), 2) for n in (1, 2, 3)}
OUT["edge_rec"] = {str(n): round(edge(err_rec[n]), 2) for n in (1, 2, 3)}
dev = max(np.max(np.abs(mc[n][:, 1] - mc[n][:, 3])) for n in (1, 2, 3))
sem = max(np.max(mc[n][:, 2]) for n in (1, 2, 3))
OUT["mc_max_dev"] = float("%.4f" % dev)
OUT["mc_max_se"] = float("%.4f" % sem)
print("(a) edges response", OUT["edge_resp"], "record", OUT["edge_rec"],
      "MC max |dev| %.4f, max s.e. %.4f" % (dev, sem))

# ------------------------------------------------------------------ (b)
Cb = np.linspace(0.0, 4.0, 801)
bulk = {n: np.minimum(2.0 ** np.floor(Cb + 1e-12), 2 * n) / (2 * n) for n in (1, 2, 3)}
conf = {n: np.full_like(Cb, 1.0 / (2 * n)) for n in (1, 2, 3)}

# ------------------------------------------------------------------ (c), (d)
L = np.array(rc.LEVEL)                                  # 6 x 27, level basis
states = [rc.emitter_state(phi) for phi in rc.FAMILY]
V = np.array([L.conj() @ s for s in states])            # 64 x 6
NF = len(states)
proj = np.einsum("ai,aj->aij", V, V.conj())             # 64 x 6 x 6


def isqrt_psd(S, tol=1e-12):
    w, U = np.linalg.eigh(S)
    keep = w > tol * w.max()
    return (U[:, keep] / np.sqrt(w[keep])) @ U[:, keep].conj().T


def decoders(channel):
    """Outcome probabilities P[alpha, beta] of the pretty-good measurement
    and of a direct readout of the record in its own basis (the recorded
    labels, or the recorded bit of the confined detector)."""
    sig = [channel(np.outer(s, s.conj())) for s in states]
    S = sum(sig) / NF
    Sih = isqrt_psd(S)
    pgm = np.array([[np.real(np.trace(Sih @ sb @ Sih @ sa)) / NF for sb in sig]
                    for sa in sig])
    read = np.array([np.real(np.diag(sa)) for sa in sig])    # labels or the bit
    out = []
    for Pm in (pgm, read):
        assert np.allclose(Pm.sum(axis=1), 1.0, atol=1e-8)
        Pm = np.clip(Pm, 0.0, None)
        out.append(Pm / Pm.sum(axis=1, keepdims=True))
    return out


def f_single(Pm):
    """Decode-then-prepare from one record with the best preparation."""
    F = 0.0
    for b in range(Pm.shape[1]):
        A = np.einsum("a,aij->ij", Pm[:, b] / NF, proj)
        F += np.linalg.eigvalsh(A)[-1]
    return float(F)


def f_copies(Pm, N, trials=4000):
    """Decode-then-prepare from N records of member 0 (the problem is
    covariant): independent decoding of each record, posterior over the
    family, best preparation for the posterior."""
    logP = np.log(np.maximum(Pm, 1e-300))               # alpha x beta
    counts = rng.multinomial(N, Pm[0] / Pm[0].sum(), size=trials)
    lp = counts @ logP.T                                # trials x alpha
    lp -= lp.max(axis=1, keepdims=True)
    post = np.exp(lp)
    post /= post.sum(axis=1, keepdims=True)
    A = np.einsum("ta,aij->tij", post, proj)
    w, U = np.linalg.eigh(A)
    top = U[:, :, -1]
    return float(np.mean(np.abs(top @ V[0].conj()) ** 2))


Ns = np.unique(np.round(np.logspace(0, np.log10(400), 24)).astype(int))
copies = {}
for g in (0.0, 0.1):
    ch = rc.LabelRecord(3, g)
    pgm, read = decoders(ch)
    univ = rc.kk_family(ch)["F_univ"]
    copies[g] = (univ, np.array([f_copies(pgm, int(N)) for N in Ns]))
    print("(c) gamma=%.1f universal %.4f, decode-then-prepare N=1: %.4f" %
          (g, univ, copies[g][1][0]))
univ01, fc01 = copies[0.1]
cross = int(Ns[np.argmax(fc01 >= univ01)]) if np.any(fc01 >= univ01) else -1
OUT["copies_cross_g01"] = cross

gs = np.round(np.linspace(0.0, 0.6, 25), 4)
adv, fdp, fun = {}, {}, {}
for key, mk in (("3", lambda g: rc.LabelRecord(3, g)), ("2", lambda g: rc.LabelRecord(2, g)),
                ("c", lambda g: rc.BrightRecord(g))):
    a_, d_, u_ = [], [], []
    for g in gs:
        ch = mk(float(g))
        pgm, read = decoders(ch)
        fd1 = max(f_single(pgm), f_single(read))
        fu = rc.kk_family(ch)["F_univ"]
        a_.append(fu - fd1)
        d_.append(fd1)
        u_.append(fu)
    adv[key], fdp[key], fun[key] = np.array(a_), np.array(d_), np.array(u_)
    print("(d) %s: decode-then-prepare at gamma=0 %.4f, universal %.4f, advantage %.4f" %
          (key, d_[0], u_[0], a_[0]))
# best coherent recovery of the same quantum records (dual-certified optimum)
fopt = {}
for key, rr in (("3", 3), ("2", 2)):
    fopt[key] = np.array([rc.optimal_recovery(rc.LabelRecord(rr, float(g)))[0] for g in gs])
    assert np.all(fopt[key] >= fun[key] - 1e-6)
OUT["opt_single_g01"] = {k: round(float(fopt[k][np.argmin(np.abs(gs - 0.1))]), 4) for k in fopt}
OUT["dp_single_g0"] = {k: round(float(fdp[k][0]), 4) for k in fdp}
OUT["univ_single_g0"] = {k: round(float(fun[k][0]), 4) for k in fun}
OUT["dp_single_g01"] = {k: round(float(fdp[k][np.argmin(np.abs(gs - 0.1))]), 4) for k in fdp}
OUT["adv_sign_change"] = {k: (float(gs[np.argmax(adv[k] < 0)]) if np.any(adv[k] < 0) else None)
                          for k in adv}

np.savez(os.path.join(HERE, "data_fig8.npz"), Om=Om, C9=C9, target=TARGET,
         **{"resp%d" % n: err_resp[n] for n in (1, 2, 3)},
         **{"rec%d" % n: err_rec[n] for n in (1, 2, 3)},
         **{"mc%d" % n: mc[n] for n in (1, 2, 3)},
         Cb=Cb, **{"bulk%d" % n: bulk[n] for n in (1, 2, 3)},
         **{"conf%d" % n: conf[n] for n in (1, 2, 3)},
         Ns=Ns, univ0=copies[0.0][0], fc0=copies[0.0][1], univ01=univ01, fc01=fc01,
         gs=gs, **{"adv_" + k: adv[k] for k in adv}, **{"fdp_" + k: fdp[k] for k in fdp},
         **{"fun_" + k: fun[k] for k in fun}, **{"fopt_" + k: fopt[k] for k in fopt})
R["comparison"] = OUT
json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1, sort_keys=True)
print(json.dumps(OUT, indent=1))
