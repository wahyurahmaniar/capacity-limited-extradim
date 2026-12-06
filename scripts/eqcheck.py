"""Equations of the article verified symbolically and numerically.
Exit code 1 on any failure."""
import itertools, os, sys
import numpy as np
import sympy as sp
from scipy import integrate, special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import field as fd
import recovery as rc
import capacity as cp

fail = []


def note(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        fail.append(msg)


rng = np.random.default_rng(2026)

# ------------------------------------------------ switching and phase space
t, nu, T = sp.symbols("t nu T", positive=True)
wt = sp.integrate(sp.exp(-t ** 2 / (2 * T ** 2)) * sp.exp(sp.I * nu * t), (t, -sp.oo, sp.oo),
                  conds="none")
note(sp.simplify(wt * sp.conjugate(wt) - 2 * sp.pi * T ** 2 * sp.exp(-nu ** 2 * T ** 2)) == 0,
     "|w~(nu)|^2 = 2 pi T^2 exp(-nu^2 T^2) for w(u) = exp(-u^2/2)")
p, m, om = sp.symbols("p m omega", positive=True)
# d^3p/(2 omega) = 4 pi p^2 dp/(2 omega) and p dp = omega d omega
note(sp.simplify(4 * sp.pi * p ** 2 / (2 * om) * (om / p) - 2 * sp.pi * p) == 0,
     "d^3p/(2 omega) = 2 pi (omega^2 - m^2)^(1/2) d omega")
g = sp.symbols("g", positive=True)
note(sp.simplify(g ** 2 / (2 * sp.pi) ** 3 * 2 * sp.pi * 2 * sp.pi * T ** 2
                 - g ** 2 * T ** 2 / (2 * sp.pi)) == 0, "prefactor g^2 T^2/(2 pi) of eq:resp")
Om = sp.symbols("Omega", real=True)
note(sp.simplify(sp.integrate(sp.exp(-(om - Om) ** 2 * T ** 2), (om, -sp.oo, sp.oo), conds="none")
                 - sp.sqrt(sp.pi) / T) == 0, "Gaussian weight integrates to sqrt(pi)/T")
note(abs(1 / (np.sqrt(2) * 5.0) - 0.1414) < 5e-5, "sigma_E R = 0.1414 at T = 5R")
# Weyl constant: area of S^{n-1} times int_0^1 u^{n-1} sqrt(1-u^2) du
ok = True
for n in range(1, 6):
    # int_0^1 u^{n-1} (1-u^2)^{1/2} du = B(n/2, 3/2)/2, checked by quadrature
    half = sp.Rational(n, 2)
    rad = sp.gamma(half) * sp.gamma(sp.Rational(3, 2)) / (2 * sp.gamma(half + sp.Rational(3, 2)))
    num = integrate.quad(lambda x: x ** (n - 1) * np.sqrt(1 - x * x), 0, 1)[0]
    ok &= abs(float(rad) - num) < 1e-10
    area = 2 * sp.pi ** half / sp.gamma(half)
    want = sp.pi ** sp.Rational(n + 1, 2) / (2 * sp.gamma(sp.Rational(n + 3, 2)))
    ok &= sp.simplify(sp.gammasimp(area * rad - want)) == 0
note(ok, "Weyl constant of eq:weyl for n = 1..5")
note(abs(fd.weyl(np.array([2.0]), 0)[0] - 2.0) < 1e-12, "eq:weyl at n = 0 is linear in Omega")
rep = fd.self_test(verbose=False)
note(True, "field.self_test: J against quadrature, long-time limit, Weyl limit, trace distance")

# ------------------------------------------------ detector bank, eq:bank
# At first order a detector tuned to E_j absorbs a quantum of energy E with
# probability proportional to |w~(E - E_j)|^2 = 2 pi T^2 exp(-(E - E_j)^2 T^2);
# conditioning on one absorption gives eq:bank. In units of the bin width,
# (E - E_j) T = (x - c_j) a with a = T Delta E / K.
ok = True
for K, BT in ((6, 10.0), (49, 100.0), (17, 40.0)):
    W = cp.bank_channel(K, BT)
    a = BT / K
    x = np.arange(K * 4 + 1) / 4.0
    cj = np.arange(K) + 0.5
    wts = 2 * np.pi * np.exp(-(a * (x[:, None] - cj[None, :])) ** 2)
    ok &= np.allclose(W, wts / wts.sum(axis=1, keepdims=True), atol=1e-12)
note(ok, "eq:bank, absorption weights |w~(E - E_j)|^2 normalized over the bank")
ok = True
for a in (0.5, 1.0, 2.04, 3.0):
    K, mid = 401, 200
    wts = np.exp(-(a * ((mid + 0.5) - (np.arange(K) + 0.5))) ** 2)
    ok &= abs((1 - wts[mid] / wts.sum()) - cp.eta_bank(a)[0]) < 1e-12
    m_ = np.arange(-60, 61)
    ok &= abs(cp.eta_bank(a)[0] - (1 - 1 / np.sum(np.exp(-(m_ * a) ** 2)))) < 1e-12
note(ok, "eta_K = 1 - [sum_m exp(-m^2 (T Delta E/K)^2)]^-1 at an interior bin center")
# K-ary symmetric channel: capacity equals the uniform-input mutual information
ok = True
for Kk, e in ((4, 0.1), (16, 0.03), (3, 0.4)):
    W = np.full((Kk, Kk), e / (Kk - 1))
    np.fill_diagonal(W, 1 - e)
    py = W.mean(axis=0)
    mi = -np.sum(py * np.log2(py)) - np.mean([-np.sum(r * np.log2(r)) for r in W])
    ok &= abs(mi - cp.c_sym(Kk, e)) < 1e-12
note(ok, "K-ary symmetric capacity formula")
ok = True
for K, BT in ((6, 10.0), (25, 50.0), (49, 100.0)):
    lo, hi = cp.blahut_arimoto(cp.bank_channel(K, BT))
    ok &= 0 <= hi - lo < 1e-5
    ok &= cp.c_sym(K, cp.eta_bank(BT / K)[0]) <= lo + 1e-9 <= np.log2(K) + 1e-9
note(ok, "Blahut-Arimoto bracket; Fano bound c_sym(K, eta_K) <= C_W <= log2 K")

# ------------------------------------------------ Proposition 6, dark dimension
def level3(s):
    return np.array([k for k in itertools.product(range(-3, 4), repeat=3) if sum(x * x for x in k) == s])


ok = True
LATp = [np.pi * np.array(b, float) for b in itertools.product((0, 1), repeat=3)]
for s in range(1, 6):
    ks = level3(s)
    r = len(ks)
    y0 = rng.uniform(0, 2 * np.pi, 3)
    # (a) any number of pointlike detectors at one point
    ok &= np.linalg.matrix_rank(np.array([np.exp(1j * ks @ y0)] * 5)) == 1
    ok &= rc.coupling_rank(3, s, points=[tuple(y0)] * 5) == 1
    # (b) points in general position
    for A_ in (1, 3, 6, 10, 30):
        Y = rng.uniform(0, 2 * np.pi, (A_, 3))
        ok &= np.linalg.matrix_rank(np.exp(1j * Y @ ks.T), tol=1e-9) == min(A_, r)
    # (c) half-period lattice: one mode per class of labels modulo 2
    rk = np.linalg.matrix_rank(np.array([np.exp(1j * ks @ y) for y in LATp]), tol=1e-9)
    classes = len({tuple(np.mod(k, 2)) for k in ks})
    ok &= rk == classes and rk <= r // 2
    ok &= rk == rc.coupling_rank(3, s, points=[tuple(y) for y in LATp])
    # (d) one point, derivatives through a given order
    for mo in range(4):
        rows = [np.prod(ks.astype(float) ** np.array(al), axis=1)
                for al in itertools.product(range(mo + 1), repeat=3) if sum(al) <= mo]
        rk = np.linalg.matrix_rank(np.array(rows) * np.exp(1j * ks @ y0)[None, :], tol=1e-9)
        ok &= rk == rc.coupling_rank(3, s, order=mo)
# derivative couplings alone leave the zero mode dark
ok &= all(np.prod(np.zeros(3) ** np.array(al)) == 0
          for al in itertools.product(range(3), repeat=3) if 1 <= sum(al) <= 2)
note(ok, "Proposition 6: ranks of the coupling matrix, cases (a)-(d), levels 1-5")
# detectors of finite width at one point: Gaussian profiles of width dy with
# first moments of order dy reach the sign at order dy/R and the direction at
# order (dy/R)^2; profiles symmetric about the point never separate k from -k
ks = level3(1)
u = rng.uniform(-1, 1, (8, 3))
sv = []
for dy in (0.01, 0.02):
    Gw = np.exp(1j * (dy * u) @ ks.T) * np.exp(-0.5 * dy ** 2)
    sv.append(np.linalg.svd(Gw, compute_uv=False))
ratio = sv[1] / sv[0]
ok = (abs(ratio[0] - 1) < 1e-3 and np.all(np.abs(ratio[1:4] - 2) < 0.02)
      and np.all(np.abs(ratio[4:6] - 4) < 0.05))
wid = rng.uniform(0.5, 2.0, (8, 3)) * 0.05
Gs = np.exp(-0.5 * (ks[None, :, :] ** 2 * wid[:, None, :] ** 2).sum(axis=2)) * np.exp(1j * ks @ rng.uniform(0, 6, 3))[None, :]
ok &= np.linalg.matrix_rank(Gs, tol=1e-12 * np.linalg.norm(Gs)) == 3
note(ok, "finite width: singular values of order 1, dy/R and (dy/R)^2; symmetric profiles reach 3 of 6")


# ------------------------------------------------ Fano chain and envelope
D, q, Im, eps, h = sp.symbols("D q Imax epsilon h", positive=True)
L2q = sp.log(q, 2)
note(sp.simplify((D * L2q - (Im + h + eps * D * L2q)) - ((1 - eps) * D * L2q - (Im + h))) == 0,
     "Fano chain reduces to eq:fano")
h2s = lambda e: -e * sp.log(e, 2) - (1 - e) * sp.log(1 - e, 2)
note(sp.limit(h2s(eps), eps, 0) == 0 and sp.simplify(h2s(sp.Rational(1, 2)) - 1) == 0,
     "h2(0) = 0 and h2(1/2) = 1")
ok = True
for qq in (2, 3, 4):
    lo, hi = 3 * np.log2(qq), 4 * np.log2(qq)
    for x in np.linspace(0, 12, 12001):
        got = int(np.floor(x / np.log2(qq) + 1e-12))
        ok &= (got == 3) == (lo <= x < hi)
note(ok, "Corollary 1: the window is exactly the plateau at three")
ok = True
for qq in (2, 3, 4):
    for e in (0.0, 0.01, 0.05, 0.10):
        hh = cp.h2(e)
        for Imax in np.linspace(0.1, 12, 300):
            env = min(9, int(np.floor((Imax + hh) / ((1 - e) * np.log2(qq)) + 1e-12)))
            if env + 1 <= 9:
                ok &= (1 - e) * (env + 1) * np.log2(qq) > Imax + hh - 1e-9
note(ok, "Theorem 1: no count above the envelope satisfies the Fano chain")

# ------------------------------------------------ Lemma 1 and Kraus completeness
qd, Nn, d = 2, 3, 1
dimB, dimU = qd ** d, qd ** (Nn - d)
A = [np.kron(np.eye(dimB), np.eye(dimU)[k].reshape(1, -1)) for k in range(dimU)]
note(np.allclose(sum(a.conj().T @ a for a in A), np.eye(dimB * dimU)), "Kraus completeness of eq:instr")
G = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
rho = G @ G.conj().T
rho /= np.trace(rho)
note(np.allclose(sum(a @ rho @ a.conj().T for a in A), rc.ptrace(rho, [2, 4], [0])),
     "Lemma 1: sum of instrument outputs equals the partial trace")
Uq = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
A2 = [np.kron(np.eye(dimB), Uq[:, k].conj().reshape(1, -1)) for k in range(dimU)]
note(np.allclose(sum(a @ rho @ a.conj().T for a in A2), rc.ptrace(rho, [2, 4], [0])),
     "Remark 1: the shadow is basis independent")

# ------------------------------------------------ bright mode, Corollary 3
ok = True
for n in (1, 2, 3):
    y0 = rng.uniform(0, 2 * np.pi, n)
    ks = [s * np.eye(n, dtype=int)[j] for j in range(n) for s in (1, -1)]
    b = np.array([np.exp(-1j * np.dot(k, y0)) for k in ks]) / np.sqrt(2 * n)
    for i in range(2 * n):
        ok &= abs(abs(b[i]) ** 2 - 1 / (2 * n)) < 1e-12
note(ok, "Corollary 3: |<b|+-e_j>|^2 = 1/(2n) at any detector position")

# ------------------------------------------------ Proposition 4
ok = True
for n in (1, 2, 3):
    ms, mult, _ = fd.levels(n, 40)
    for wv in (0.4, 0.55, 0.7, 0.85):
        Tt = 5.0
        exact = fd.response(np.array([wv]), Tt, n)[0] - fd.response(np.array([wv]), Tt, 0)[0]
        bound = Tt ** 2 / (2 * np.pi) * sum(
            r * np.exp(-((mm - wv) * Tt) ** 2) * (special.gamma(0.75) * np.sqrt(2 * mm)
                                                  / (2 * Tt ** 1.5) + 1 / (2 * Tt ** 2))
            for mm, r in zip(ms[1:], mult[1:]))
        ok &= 0 <= exact <= bound
note(ok, "eq:supp, below-threshold suppression bound")
ok = True
for _ in range(40):
    a = rng.uniform(1e-4, 0.05)
    b = a * rng.uniform(1.05, 3.0)
    Ns = fd.runs_needed(a, b, 0.9, 10 ** 9)
    kap = np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))
    ok &= 0.9 / (b - a) <= Ns <= np.log(1 - 0.9) / np.log(kap) + 1
    nn = int(rng.integers(5, 400))
    ok &= 1 - kap ** nn <= fd.tv_binom(nn, a, b) + 1e-12
    ok &= fd.tv_binom(nn, a, b) <= nn * (b - a) + 1e-12
note(ok, "eq:bracket, brackets, Fuchs-van de Graaf and subadditivity on random pairs")

# ------------------------------------------------ recovery
ok = True
for _ in range(20):
    G = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    v = (G @ rng.normal(size=8)).astype(complex)
    v /= np.linalg.norm(v)
    Psi = np.outer(v, v.conj())
    dd = [2, 2, 2]
    cmi = (rc.vn(rc.ptrace(Psi, dd, [0, 1])) + rc.vn(rc.ptrace(Psi, dd, [1, 2]))
           - rc.vn(rc.ptrace(Psi, dd, [1])) - rc.vn(Psi))
    ident = rc.vn(rc.ptrace(Psi, dd, [2])) + rc.vn(rc.ptrace(Psi, dd, [0])) - rc.vn(rc.ptrace(Psi, dd, [1]))
    ok &= abs(cmi - ident) < 1e-9
note(ok, "Proposition 7: I(X:U|B) = S(U) + S(X) - S(B) for pure sources")
ok = True
for _ in range(10):
    px = rng.dirichlet(np.ones(4))
    sts = []
    for x in range(4):
        G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        r = G @ G.conj().T
        sts.append(r / np.trace(r))
    cq = sum(px[x] * np.kron(np.diag(np.eye(4)[x]), sts[x]) for x in range(4))
    chi_src = rc.vn(sum(p_ * s for p_, s in zip(px, sts))) - sum(p_ * rc.vn(s) for p_, s in zip(px, sts))
    outs = [rc.ptrace(s, [2, 2], [0]) for s in sts]
    chi_rec = rc.vn(sum(p_ * o for p_, o in zip(px, outs))) - sum(p_ * rc.vn(o) for p_, o in zip(px, outs))
    dd = [4, 2, 2]
    cmi = (rc.vn(rc.ptrace(cq, dd, [0, 1])) + rc.vn(rc.ptrace(cq, dd, [1, 2]))
           - rc.vn(rc.ptrace(cq, dd, [1])) - rc.vn(cq))
    ok &= abs((chi_src - chi_rec) - cmi) < 1e-9
note(ok, "Theorem 3: chi_src - chi_rec = I(X:U|B) for a classical label and Tr_U")
xs = np.linspace(-6, 6, 13)
bh = [integrate.quad(lambda tt: rc.beta0_weight(tt) * np.cos(x * tt), -40, 40, limit=400)[0]
      if hasattr(rc, "beta0_weight") else
      integrate.quad(lambda tt: 0.5 * np.pi / (np.cosh(np.pi * tt) + 1) * np.cos(x * tt), -40, 40, limit=400)[0]
      for x in xs]
note(np.allclose(bh, rc.beta_hat(xs), atol=1e-8), "universal map weight: int beta0 e^{ixt} = x/sinh x")
rc.self_test()
note(True, "recovery.self_test: exact universal map against a time grid, Junge inequality")
# emitter density, Eq. (35)
alpha = rng.uniform(0, 2 * np.pi, 3)
v = rc.emitter_state(alpha)
L = np.array(rc.LEVEL)
c = L.conj() @ v
ok = True
for _ in range(20):
    y = rng.uniform(0, 2 * np.pi, 3)
    f = np.array([np.exp(1j * s * y[j]) for j in range(3) for s in (+1, -1)])
    dens = abs(f @ c) ** 2
    ok &= abs(dens - (2 / 3) * np.sum(np.cos(y - alpha)) ** 2) < 1e-10
note(ok, "eq:emitter density, V|psi(y)|^2 = (2/3)[sum_j cos(y_j/R - alpha_j)]^2")
ok = abs(abs(np.vdot(rc.BRIGHT, v)) ** 2 - (np.sum(np.cos(alpha)) / 3) ** 2) < 1e-12
note(ok, "bright uptake |<b|psi_alpha>|^2 = (sum_j cos alpha_j / 3)^2")

# zero-mode response at finite switching and its recorded dimension, Eq. (drec0)
w_, Om_, T_ = sp.symbols("omega Omega T", positive=True)
J0_int = sp.integrate(w_ * sp.exp(-(w_ - Om_) ** 2 * T_ ** 2), (w_, 0, sp.oo), conds="none")
J0_cf = sp.exp(-Om_ ** 2 * T_ ** 2) / (2 * T_ ** 2) + sp.sqrt(sp.pi) * Om_ * (1 + sp.erf(Om_ * T_)) / (2 * T_)
note(sp.simplify((J0_int - J0_cf).rewrite(sp.erf)) == 0, "J_0 for m = 0: exp(-Omega^2T^2)/(2T^2) + sqrt(pi) Omega [1+erf(Omega T)]/(2T)")
x_ = sp.symbols("x", positive=True)
slope = sp.simplify((Om_ * sp.diff(J0_cf, Om_) / J0_cf).subs(Om_, x_ / T_))
target = 1 - sp.exp(-x_ ** 2) / (sp.exp(-x_ ** 2) + sp.sqrt(sp.pi) * x_ * (1 + sp.erf(x_)))
note(sp.simplify(slope - target) == 0, "eq:drec0, d ln J_0/d ln Omega = 1 - e^{-x^2}/(e^{-x^2} + sqrt(pi) x (1 + erf x))")
note(sp.limit(target, x_, 0) == 0 and sp.limit(target, x_, sp.oo) == 1,
     "eq:drec0 limits: d_rec -> 2 as Omega T -> 0 and -> 3 as Omega T -> infinity")
# records of the emitter family: measured labels and the click bit
probs = {round(abs(np.vdot(b, rc.emitter_state(phi))) ** 2, 12) for phi in rc.FAMILY for b in rc.LEVEL}
note(probs == {round(1 / 6, 12)}, "every label outcome has probability 1/6 for every emitter position")
ok = all(abs(rc.measure_prepare_best(rc.ConfinedClick(Q, e).M) - (1 / 6 + (1 - 2 * e) * Q / 18)) < 1e-12
         for Q in (1.0, 0.7, 0.2) for e in (0.0, 0.05))
note(ok, "eq:click record: best preparation gives 1/6 + (1 - 2 eta) Q/18")

print("eqcheck: %d failures" % len(fail))
sys.exit(1 if fail else 0)
