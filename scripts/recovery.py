"""Recovery maps: Petz, rotated Petz, and the universal map of Junge et al.

For a reference sigma and a channel N, the rotated Petz map is
    R^t(w) = sigma^{it} P( N(sigma)^{-it} w N(sigma)^{it} ) sigma^{-it},
    P(X)   = sigma^{1/2} N^dag( N(sigma)^{-1/2} X N(sigma)^{-1/2} ) sigma^{1/2},
and the universal map is int dt beta0(t) R^{t/2}, beta0(t) = (pi/2)/(cosh(pi t)+1).
In the eigenbases of sigma and N(sigma) every rotation is a phase
exp(i t Delta), and int beta0(t) exp(i t Delta/2) dt = (Delta/2)/sinh(Delta/2),
so the universal map is evaluated exactly, with no grid in t.

Two families are treated.

  four_qubit  the X-R-U source |Psi(theta, lambda)>. sigma = 1_X (x) rho_RU and
              N = id_X (x) Tr_U, so the map acts on R alone and is fixed by
              rho_RU; its achieved fidelity is set beside 2^{-I(X:U|R)}.

  kk_family   a quantum emitted into the first Kaluza-Klein level of three
              compact directions by a bulk emitter at angular position phi.
              sigma is the family average, N the record channel; one map is
              applied to every member and the achieved average fidelity is
              set beside 2^{-(chi_src - chi_rec)}.

Fidelity is the squared Uhlmann fidelity; every target is pure, so
F(psi, omega) = <psi|omega|psi>.
"""
import itertools
import numpy as np


# ---------------------------------------------------------------- algebra
def herm(a):
    return 0.5 * (a + a.conj().T)


def vn(rho):
    w = np.linalg.eigvalsh(herm(rho))
    w = w[w > 1e-13]
    return float(-np.sum(w * np.log2(w)))


def eig_support(rho, tol=1e-12):
    w, V = np.linalg.eigh(herm(rho))
    keep = w > tol * max(1.0, w.max())
    return w[keep], V[:, keep]


def mpow(rho, a):
    """rho^a on the support, zero on the kernel; a may be complex."""
    w, V = eig_support(rho)
    return (V * w.astype(complex) ** a) @ V.conj().T


def ptrace(rho, dims, keep):
    n = len(dims)
    keep = sorted(keep)
    drop = [i for i in range(n) if i not in keep]
    r = rho.reshape(list(dims) + list(dims))
    for k, i in enumerate(drop):
        r = np.trace(r, axis1=i - k, axis2=i - k + (n - k))
    dk = int(np.prod([dims[i] for i in keep]))
    return r.reshape(dk, dk)


def relent(rho, sig):
    """D(rho||sig) in bits, sig possibly unnormalized, supp rho in supp sig."""
    return float(np.real(np.trace(rho @ (logm2(rho) - logm2(sig)))))


def logm2(a):
    w, V = eig_support(a)
    return (V * np.log2(w)) @ V.conj().T


def beta_hat(x):
    """int beta0(t) exp(i x t) dt = x / sinh x."""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    m = np.abs(x) > 1e-10
    out[m] = x[m] / np.sinh(x[m])
    return out


class Recovery:
    """Petz and universal recovery for a fixed (sigma, N). Each target's
    achieved fidelity is a contraction of one precomputed tensor."""

    def __init__(self, sigma, call, adj):
        self.call, self.adj = call, adj
        Ns = call(sigma)
        self.s, self.Vs = eig_support(sigma)
        self.n, self.Vn = eig_support(Ns)
        ds, dn = len(self.s), len(self.n)
        G = np.empty((ds, ds, dn, dn), complex)
        for a in range(dn):
            for b in range(dn):
                X = adj(np.outer(self.Vn[:, a], self.Vn[:, b].conj()))
                G[:, :, a, b] = self.Vs.conj().T @ X @ self.Vs
        G *= np.sqrt(np.outer(self.s, self.s))[:, :, None, None]
        G /= np.sqrt(np.outer(self.n, self.n))[None, None, :, :]
        ls, ln = np.log(self.s), np.log(self.n)
        Delta = (ls[:, None, None, None] - ls[None, :, None, None]
                 - ln[None, None, :, None] + ln[None, None, None, :])
        self.G = G
        self.GW = G * beta_hat(0.5 * Delta)

    def fidelities(self, target, record):
        p = self.Vs.conj().T @ target
        w = self.Vn.conj().T @ record @ self.Vn
        C = np.einsum("c,d,ab->cdab", p.conj(), p, w)
        return (float(np.real(np.sum(self.G * C))),
                float(np.real(np.sum(self.GW * C))))

    def output(self, record, universal=True):
        """Recovered operator, in the original basis."""
        w = self.Vn.conj().T @ record @ self.Vn
        K = self.GW if universal else self.G
        X = np.einsum("cdab,ab->cd", K, w)
        return self.Vs @ X @ self.Vs.conj().T


def brute_universal(sigma, call, adj, target, record, tmax=12.0, nt=6001):
    """Grid evaluation of the universal map, for cross-checking Recovery."""
    Ns = call(sigma)
    s_h, n_mh = mpow(sigma, 0.5), mpow(Ns, -0.5)
    t = np.linspace(-tmax, tmax, nt)
    wt = 0.5 * np.pi / (np.cosh(np.pi * t) + 1.0) * (t[1] - t[0])
    acc = 0.0
    for ti, wi in zip(t, wt):
        A = mpow(Ns, -1j * 0.5 * ti)
        w = n_mh @ (A @ record @ A.conj().T) @ n_mh
        w = s_h @ adj(w) @ s_h
        B = mpow(sigma, 1j * 0.5 * ti)
        w = B @ w @ B.conj().T
        acc += wi * np.real(target.conj() @ w @ target)
    return float(acc)


# ---------------------------------------------------- four-qubit X-R-U source
# R spans {|000>, |111>} and is carried as a qubit, which changes no entropy
# and no fidelity. Subsystem order X, R, U.
def psi_xru(th, lam):
    k0, k1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    r1 = np.cos(lam) * k0 + np.sin(lam) * k1
    v = (np.cos(th) * np.kron(np.kron(k0, k0), k0)
         + np.sin(th) * np.kron(np.kron(k1, r1), k1))
    return v.astype(complex)


def trU(w):
    return ptrace(w, [2, 2, 2], [0, 1])


def trU_adj(Y):
    return np.kron(Y, np.eye(2))


def four_qubit(th, lam):
    """I(X:U|R), the guarantee, and achieved fidelities of the Petz and the
    universal map fixed by rho_RU alone (sigma = 1_X (x) rho_RU)."""
    v = psi_xru(th, lam)
    Psi = np.outer(v, v.conj())
    d = [2, 2, 2]
    rRU = ptrace(Psi, d, [1, 2])
    cmi = (vn(ptrace(Psi, d, [0, 1])) + vn(rRU) - vn(ptrace(Psi, d, [1]))
           - vn(Psi))
    ident = (vn(ptrace(Psi, d, [2])) + vn(ptrace(Psi, d, [0]))
             - vn(ptrace(Psi, d, [1])))
    assert abs(cmi - ident) < 1e-9
    rec = Recovery(np.kron(np.eye(2), rRU), trU, trU_adj)
    Fp, Fu = rec.fidelities(v, trU(Psi))
    cmi = max(cmi, 0.0)
    return dict(cmi=cmi, guarantee=2.0 ** (-cmi), F_petz=Fp, F_univ=Fu)


# ------------------------------------------------- Kaluza-Klein emitter family
NDIR = 3
DQ = 3                                     # qutrit per direction: k_j = -1, 0, +1
IDX = {-1: 0, 0: 1, +1: 2}


def basis_state(j, sgn):
    """|sgn e_j>: direction j carries k_j = sgn, the others k = 0."""
    labs = [0] * NDIR
    labs[j] = sgn
    v = np.zeros(DQ ** NDIR, complex)
    v[np.ravel_multi_index([IDX[l] for l in labs], [DQ] * NDIR)] = 1.0
    return v


LEVEL = [basis_state(j, s) for j in range(NDIR) for s in (+1, -1)]
P6 = sum(np.outer(b, b.conj()) for b in LEVEL)


def emitter_state(phi):
    """First-level quantum from a bulk emitter at phi_j = y_j/R:
    amplitudes exp(-i k.phi)/sqrt(6)."""
    v = np.zeros(DQ ** NDIR, complex)
    for j in range(NDIR):
        for s in (+1, -1):
            v += np.exp(-1j * s * phi[j]) * basis_state(j, s)
    return v / np.sqrt(2 * NDIR)


PHASES = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
FAMILY = [np.array(p) for p in itertools.product(PHASES, repeat=NDIR)]
BRIGHT = emitter_state(np.zeros(NDIR))     # mode a brane detector at y = 0 couples to


class LabelRecord:
    """Unrestricted detector recording the KK labels of the first r
    directions; each recorded qutrit then suffers depolarizing noise p."""

    def __init__(self, r, p):
        self.r, self.p = r, p
        self.dout = DQ ** r

    def __call__(self, rho):
        if self.r == 0:
            return np.array([[np.trace(rho)]], complex)
        w = ptrace(rho, [DQ] * NDIR, list(range(self.r)))
        for q in range(self.r):
            w = self._site(w, q)
        return w

    def adj(self, Y):
        if self.r == 0:
            return Y[0, 0] * np.eye(DQ ** NDIR)
        for q in range(self.r):
            Y = self._site(Y, q)          # depolarizing is self-adjoint
        return np.kron(Y, np.eye(DQ ** (NDIR - self.r)))

    def _site(self, w, q):
        """(1-p) w + p Tr_q(w) (x) 1_q/3, site q kept in place."""
        if self.p == 0.0:
            return w
        if self.r == 1:
            return (1.0 - self.p) * w + self.p * np.trace(w) * np.eye(DQ) / DQ
        red = ptrace(w, [DQ] * self.r, [i for i in range(self.r) if i != q])
        full = np.kron(red, np.eye(DQ) / DQ)
        rest = self.r - 1
        perm = list(range(rest))
        perm.insert(q, rest)
        T = full.reshape([DQ] * (2 * self.r))
        T = T.transpose(perm + [x + self.r for x in perm])
        return (1.0 - self.p) * w + self.p * T.reshape(self.dout, self.dout)


class BrightRecord:
    """3D-confined detector: one bit recording uptake by the bright mode,
    flipped with probability p."""

    def __init__(self, p):
        self.p = p
        Pb = np.outer(BRIGHT, BRIGHT.conj())
        M1 = (1.0 - p) * Pb + p * (P6 - Pb)
        self.M = [P6 - M1, M1]
        self.dout = 2

    def __call__(self, rho):
        return np.diag([np.trace(M @ rho) for M in self.M]).astype(complex)

    def adj(self, Y):
        return Y[0, 0] * self.M[0] + Y[1, 1] * self.M[1]


class ClassicalLabelRecord:
    """Detector array recording the KK labels of the first r directions as
    measured outcomes; each stored trit is replaced by a uniform one with
    probability p. The record is classical: no coherence between labels
    survives, and every label outcome has probability 1/6 for every member
    of the emitter family."""

    def __init__(self, r, p):
        self.r, self.p = r, p
        labs = list(itertools.product(range(DQ), repeat=NDIR))
        outs = list(itertools.product(range(DQ), repeat=r))
        self.E = [np.diag([np.prod([(1.0 - p) * (o[k] == l[k]) + p / DQ for k in range(r)])
                           for l in labs]).astype(complex) for o in outs]
        self.dout = len(outs)

    def __call__(self, rho):
        return np.diag([np.trace(E @ rho) for E in self.E]).astype(complex)

    def adj(self, Y):
        return sum(Y[i, i] * E for i, E in enumerate(self.E))


class ConfinedClick:
    """3D-confined detector prepared in its ground state (Eq. eq:click): it
    absorbs the emitted quantum with probability Q |<b|psi>|^2 and the readout
    flips the click bit with probability eta. ConfinedClick(1, p) is
    BrightRecord(p)."""

    def __init__(self, Q, eta):
        Pb = np.outer(BRIGHT, BRIGHT.conj())
        M1 = eta * P6 + (1.0 - 2.0 * eta) * Q * Pb
        self.M = [P6 - M1, M1]
        self.dout = 2

    def __call__(self, rho):
        return np.diag([np.trace(M @ rho) for M in self.M]).astype(complex)

    def adj(self, Y):
        return Y[0, 0] * self.M[0] + Y[1, 1] * self.M[1]


class BrightSector:
    """Record of an observer whose couplings reach the first-level label
    states in the span of vecs (one vector per independent coupling): the
    reduction of a single quantum to the bright sector of that coupling set,
    with the bright components kept coherently and the weight in the dark
    sector left as the bright vacuum. One monopole detector at y = 0 gives
    the bright-mode record of rank one."""

    def __init__(self, vecs):
        V = np.array(vecs, complex).T
        U, s, _ = np.linalg.svd(V, full_matrices=False)
        self.rank = int(np.sum(s > 1e-9 * s.max()))
        self.B = U[:, :self.rank]
        self.PB = self.B @ self.B.conj().T
        self.dout = self.rank + 1

    def __call__(self, rho):
        out = np.zeros((self.dout, self.dout), complex)
        out[:self.rank, :self.rank] = self.B.conj().T @ rho @ self.B
        out[self.rank, self.rank] = np.trace((P6 - self.PB) @ rho)
        return out

    def adj(self, Y):
        return (self.B @ Y[:self.rank, :self.rank] @ self.B.conj().T
                + Y[self.rank, self.rank] * (P6 - self.PB))


def coupling_vector(kind, y=(0.0, 0.0, 0.0), j=0):
    """First-level label state absorbed through one coupling at the compact
    point y (angles y_j/R): 'mono' couples to Phi, 'dip' to the derivative
    along direction j, 'quad' to the second derivative along j."""
    v = np.zeros(DQ ** NDIR, complex)
    for i in range(NDIR):
        for s in (+1, -1):
            k = np.zeros(NDIR)
            k[i] = s
            amp = np.exp(-1j * s * y[i])
            if kind == "dip":
                amp *= -1j * k[j]
            elif kind == "quad":
                amp *= -k[j] ** 2
            v += amp * basis_state(i, s)
    return v


def level_vectors(n, s):
    """Kaluza-Klein labels k in Z^n with k.k = s."""
    rng = range(-int(np.floor(np.sqrt(s))), int(np.floor(np.sqrt(s))) + 1)
    return np.array([k for k in itertools.product(rng, repeat=n) if sum(x * x for x in k) == s])


def coupling_rank(n, s, points=(), order=-1):
    """Rank of the coupling matrix of a level: rows exp(i k.y_a) for monopole
    couplings at the points y_a (angles y_j/R), and rows k^alpha for every
    coupling at y = 0 to a compact derivative of order |alpha| <= order
    (order 0: the monopole alone; order -1: no coupling at y = 0)."""
    ks = level_vectors(n, s)
    rows = [np.exp(1j * ks @ np.asarray(y, float)) for y in points]
    for m in range(order + 1):
        for alpha in itertools.product(range(m + 1), repeat=n):
            if sum(alpha) == m:
                rows.append(np.prod(ks.astype(complex) ** np.array(alpha), axis=1))
    if not rows:
        return 0
    return int(np.linalg.matrix_rank(np.array(rows), tol=1e-9))


def optimal_recovery(channel, iters=20000, tol=1e-12):
    """Largest average fidelity over the emitter family of any recovery
    channel acting on the record. The average fidelity is Tr(A J), linear in
    the Choi operator J of the recovery (input: record, output: the
    six-dimensional first level, which holds every target). The iteration of
    Reimpell and Werner, J -> (L^-1/2 (x) 1) J A J (L^-1/2 (x) 1) with
    L = Tr_out J A J, raises Tr(A J) monotonically; the dual operator
    Y = Tr_out(A J) certifies the optimum when Y (x) 1 - A >= 0, Tr Y then
    bounding every recovery from above. Returns (value, upper bound)."""
    L = np.array(LEVEL)
    states = [emitter_state(phi) for phi in FAMILY]
    d = channel.dout
    A = np.zeros((d * 6, d * 6), complex)
    for v in states:
        Y = channel(np.outer(v, v.conj()))
        w = L.conj() @ v
        A += np.kron(Y.T, np.outer(w, w.conj())) / len(states)
    A = herm(A)
    I6 = np.eye(6)
    J = np.kron(np.eye(d), I6 / 6.0)
    f_old = float(np.real(np.trace(A @ J)))
    for _ in range(iters):
        JAJ = herm(J @ A @ J)
        Lam = ptrace(JAJ, [d, 6], [0])
        w, V = np.linalg.eigh(herm(Lam))
        keep = w > 1e-14 * w.max()
        Li = (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].conj().T
        Pk = V[:, ~keep] @ V[:, ~keep].conj().T
        J = herm(np.kron(Li, I6) @ JAJ @ np.kron(Li, I6) + np.kron(Pk, I6 / 6.0))
        f = float(np.real(np.trace(A @ J)))
        if abs(f - f_old) < tol:
            break
        f_old = f
    Y = herm(ptrace(A @ J, [d, 6], [0]))
    lam = float(np.linalg.eigvalsh(np.kron(Y, I6) - A).min())
    upper = float(np.real(np.trace(Y))) - min(lam, 0.0) * d
    return f, upper


def measure_prepare_best(povm):
    """Average fidelity over the emitter family of the best procedure for a
    classical record with POVM elements povm: for each outcome, the pure state
    of largest average fidelity under the posterior."""
    rhos = [np.outer(s, s.conj()) for s in (emitter_state(phi) for phi in FAMILY)]
    return float(sum(np.linalg.eigvalsh(sum(np.real(np.trace(E @ r)) * r for r in rhos)
                                        / len(rhos))[-1] for E in povm))


def kk_family(channel):
    states = [emitter_state(phi) for phi in FAMILY]
    rhos = [np.outer(s, s.conj()) for s in states]
    sig = sum(rhos) / len(rhos)
    assert np.allclose(sig, P6 / 6.0)
    chi_src = vn(sig) - np.mean([vn(r) for r in rhos])
    outs = [channel(r) for r in rhos]
    chi_rec = vn(channel(sig)) - np.mean([vn(o) for o in outs])
    rec = Recovery(sig, channel, channel.adj)
    F = np.array([rec.fidelities(s, o) for s, o in zip(states, outs)])
    distinct = []
    for o in outs:
        if not any(np.max(np.abs(o - q)) < 1e-9 for q in distinct):
            distinct.append(o)
    dchi = max(chi_src - chi_rec, 0.0)
    return dict(chi_src=chi_src, chi_rec=chi_rec, guarantee=2.0 ** (-dchi),
                F_petz=float(F[:, 0].mean()), F_univ=float(F[:, 1].mean()),
                F_univ_min=float(F[:, 1].min()), n_distinct=len(distinct),
                n_family=len(states))


def reconstructed(channel, phi):
    """Reference and universal-map reconstruction of one member, written in
    the level basis (+e1, -e1, +e2, -e2, +e3, -e3)."""
    states = [emitter_state(p) for p in FAMILY]
    sig = sum(np.outer(s, s.conj()) for s in states) / len(states)
    rec = Recovery(sig, channel, channel.adj)
    v = emitter_state(phi)
    out = rec.output(channel(np.outer(v, v.conj())))
    L = np.array(LEVEL)
    return L.conj() @ np.outer(v, v.conj()) @ L.T, L.conj() @ out @ L.T


# ---------------------------------------------------------------- tests
def self_test():
    rng = np.random.default_rng(7)
    # exact universal map against the grid, and the Junge et al. inequality
    for trial in range(6):
        dA, dB = 2, 3
        G = rng.normal(size=(dA * dB, dA * dB)) + 1j * rng.normal(size=(dA * dB, dA * dB))
        sig = G @ G.conj().T
        sig /= np.trace(sig)
        call = lambda w: ptrace(w, [dA, dB], [0])
        adj = lambda Y: np.kron(Y, np.eye(dB))
        v = rng.normal(size=dA * dB) + 1j * rng.normal(size=dA * dB)
        v /= np.linalg.norm(v)
        rho = np.outer(v, v.conj())
        rec = Recovery(sig, call, adj)
        Fp, Fu = rec.fidelities(v, call(rho))
        Fb = brute_universal(sig, call, adj, v, call(rho))
        assert abs(Fu - Fb) < 1e-6, (Fu, Fb)
        dD = relent(rho, sig) - relent(call(rho), call(sig))
        assert -np.log2(Fu) <= dD + 1e-9, (Fu, dD)
    # four-qubit closed forms at the ends of the family
    for th in (np.pi / 4, np.pi / 6):
        a = four_qubit(th, 0.0)
        assert abs(a["F_petz"] - (np.cos(th) ** 6 + np.sin(th) ** 6)) < 1e-9
        b = four_qubit(th, np.pi / 2)
        assert abs(b["F_petz"] - (np.cos(th) ** 4 + np.sin(th) ** 4)) < 1e-9
        for lam in np.linspace(0, np.pi / 2, 7):
            c = four_qubit(th, lam)
            assert c["F_univ"] >= c["guarantee"] - 1e-9, (th, lam, c)
    # KK family closed forms for noiseless label records
    for r, F in ((0, 1 / 6), (1, 8 / 36), (2, 0.5), (3, 1.0)):
        res = kk_family(LabelRecord(r, 0.0))
        assert abs(res["F_petz"] - F) < 1e-9, (r, res)
        assert res["F_univ"] >= res["guarantee"] - 1e-9
    # channels: trace preserving on the level, adjoints correct
    ch = LabelRecord(2, 0.3)
    X = rng.normal(size=(27, 27)) + 1j * rng.normal(size=(27, 27))
    Y = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    assert abs(np.trace(ch(X)) - np.trace(X)) < 1e-9
    assert abs(np.trace(Y.conj().T @ ch(X)) - np.trace(ch.adj(Y).conj().T @ X)) < 1e-8
    # classical label records carry nothing about the emitter position
    for r in range(4):
        for p in (0.0, 0.1):
            res = kk_family(ClassicalLabelRecord(r, p))
            assert abs(res["F_univ"] - 1 / 6) < 1e-9 and abs(res["chi_rec"]) < 1e-9, (r, p, res)
    # confined click record: equals the bright bit at Q = 1, best preparation 1/6 + (1-2 eta) Q/18
    for p in (0.0, 0.2):
        a, b = ConfinedClick(1.0, p), BrightRecord(p)
        assert all(np.allclose(x, y) for x, y in zip(a.M, b.M))
    for Q, eta in ((1.0, 0.0), (0.5, 0.0), (0.3, 0.1)):
        assert abs(measure_prepare_best(ConfinedClick(Q, eta).M) - (1 / 6 + (1 - 2 * eta) * Q / 18)) < 1e-12
    chb = BrightRecord(0.2)
    Yb = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Xs = P6 @ X @ P6
    assert abs(np.trace(Yb.conj().T @ chb(Xs)) - np.trace(chb.adj(Yb).conj().T @ Xs)) < 1e-8
    print("recovery.self_test: all checks passed")


if __name__ == "__main__":
    self_test()
