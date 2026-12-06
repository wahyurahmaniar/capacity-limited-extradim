"""Scalar field on M4 x T^n probed by an Unruh-DeWitt detector confined to
the three large dimensions.

Units: hbar = c = 1. Lengths are measured in units of the compactification
radius R (equal radii unless stated) and energies in units of 1/R.

Contents
  r_counts      multiplicities r_n(s) of the Kaluza-Klein levels
  levels        distinct KK masses and multiplicities
  J             Gaussian-smeared single-channel emission integral
  response      emission probability per unit g^2, F_n(Omega; T)
  weyl          large-radius (decompactified) asymptote of the KK sum
  tv_binom      exact trace distance between N-run detector records
  self_test     checks every formula against an independent evaluation
"""
import numpy as np
from scipy import stats, integrate, special


# --------------------------------------------------------------- spectrum
def r_counts(n, smax):
    """r_n(s) = #{k in Z^n : k.k = s}, s = 0..smax."""
    c1 = np.zeros(smax + 1, dtype=np.int64)
    kmax = int(np.floor(np.sqrt(smax)))
    for k in range(-kmax, kmax + 1):
        c1[k * k] += 1
    c = np.zeros(smax + 1, dtype=np.int64)
    c[0] = 1
    for _ in range(n):
        c = np.convolve(c, c1)[: smax + 1]
    return c


def levels(n, smax, R=1.0, m0=0.0):
    """Distinct KK masses m_s = sqrt(m0^2 + s/R^2), multiplicities, and s."""
    c = r_counts(n, smax)
    s = np.nonzero(c)[0]
    return np.sqrt(m0 ** 2 + s / R ** 2), c[s].astype(float), s


def levels_aniso(radii, mmax, m0=0.0):
    """Distinct masses and multiplicities for unequal radii."""
    radii = np.asarray(radii, float)
    grids = [np.arange(-int(mmax * r) - 1, int(mmax * r) + 2) for r in radii]
    K = np.array(np.meshgrid(*grids, indexing="ij")).reshape(len(radii), -1).T
    m2 = m0 ** 2 + np.sum((K / radii) ** 2, axis=1)
    m2 = m2[m2 <= mmax ** 2 + 1e-12]
    u, cnt = np.unique(np.round(m2, 10), return_counts=True)
    return np.sqrt(u), cnt.astype(float)


# --------------------------------------------------------------- response
def J(Omega, m, T, nv=6000):
    """J(Omega) = int_m^inf sqrt(w^2 - m^2) exp(-(w - Omega)^2 T^2) dw.

    The substitution w = m + v^2 removes the square-root edge, leaving the
    smooth integrand 2 v^2 sqrt(v^2 + 2m) exp(-(m + v^2 - Omega)^2 T^2).
    """
    Omega = np.atleast_1d(np.asarray(Omega, float))
    wmax = Omega.max() + 9.0 / T
    if wmax <= m:
        return np.zeros_like(Omega)
    v = np.linspace(0.0, np.sqrt(wmax - m), nv)
    f = 2.0 * v ** 2 * np.sqrt(v ** 2 + 2.0 * m)
    out = np.empty_like(Omega)
    for i0 in range(0, Omega.size, 256):
        Om = Omega[i0:i0 + 256]
        E = np.exp(-(((m + v[None, :] ** 2) - Om[:, None]) * T) ** 2)
        out[i0:i0 + 256] = np.trapezoid(f[None, :] * E, v, axis=1)
    return out


def response(Omega, T, n, R=1.0, m0=0.0, mass_levels=None):
    """Emission probability of an excited detector per unit g^2,

        F_n(Omega) = T^2/(2 pi) * sum_s r_n(s) J(Omega, m_s, T),

    for Gaussian switching exp(-t^2/(2 T^2)) and effective 4D coupling
    g = lambda / sqrt(V_n). P_n = g^2 F_n at leading order.
    """
    Omega = np.atleast_1d(np.asarray(Omega, float))
    if mass_levels is None:
        smax = int(np.ceil(((Omega.max() + 9.0 / T) * R) ** 2)) + 1
        ms, mult, _ = levels(n, smax, R, m0)
    else:
        ms, mult = mass_levels
    tot = np.zeros_like(Omega)
    for m, w in zip(ms, mult):
        if m < Omega.max() + 9.0 / T:
            tot += w * J(Omega, m, T)
    return T ** 2 / (2.0 * np.pi) * tot


def rate_sum(Omega, n, R=1.0, m0=0.0):
    """Long-time limit S_n(Omega) = sum_s r_n(s) sqrt(Omega^2 - m_s^2)_+ ;
    F_n -> sqrt(pi) T S_n / (2 pi) as T -> infinity."""
    Omega = np.atleast_1d(np.asarray(Omega, float))
    smax = int(np.ceil((Omega.max() * R) ** 2)) + 1
    ms, mult, _ = levels(n, smax, R, m0)
    d = Omega[:, None] ** 2 - ms[None, :] ** 2
    return np.sum(mult[None, :] * np.sqrt(np.clip(d, 0.0, None)), axis=1)


def weyl(Omega, n, R=1.0):
    """Large-radius asymptote of S_n for m0 = 0:
    R^n pi^{(n+1)/2} Omega^{n+1} / (2 Gamma((n+3)/2))."""
    Omega = np.asarray(Omega, float)
    return (R ** n * np.pi ** ((n + 1) / 2.0) * Omega ** (n + 1)
            / (2.0 * special.gamma((n + 3) / 2.0)))


def response_continuum(Omega, T, n, R=1.0, nk=1500):
    """Finite-T response of the decompactified (4+n)-dimensional field with
    the same coupling: the KK sum replaced by R^n int d^n kappa."""
    Omega = np.atleast_1d(np.asarray(Omega, float))
    if n == 0:
        return response(Omega, T, 0, R)
    kmax = Omega.max() + 9.0 / T
    kap = np.linspace(0.0, kmax, nk)
    A = 2.0 * np.pi ** (n / 2.0) / special.gamma(n / 2.0)
    vals = np.array([J(Omega, k, T, nv=3000) for k in kap])   # nk x nOmega
    integ = np.trapezoid(kap[:, None] ** (n - 1) * vals, kap, axis=0)
    return T ** 2 / (2.0 * np.pi) * R ** n * A * integ


def d_eff(Omega, F):
    """Operational dimension 2 + dlnF/dlnOmega of a response curve."""
    return 2.0 + np.gradient(np.log(F), np.log(Omega))


# ------------------------------------------------------- distinguishability
def tv_binom(N, p0, p1):
    """Exact trace distance between rho0^{(x)N} and rho1^{(x)N} for diagonal
    qubit states with excited-to-ground probabilities p0, p1.

    The states commute, so the trace distance is the total-variation distance
    of Bin(N, p0) and Bin(N, p1). The likelihood ratio is monotone in the
    click count c, so the distance is F0(c*) - F1(c*) at the crossing c*.
    """
    N = np.asarray(N, float)
    p0, p1 = np.broadcast_arrays(np.asarray(p0, float), np.asarray(p1, float))
    lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
    out = np.zeros(np.broadcast(N, lo).shape)
    ok = (hi > lo) & (lo > 0) & (hi < 1)
    a = np.log(np.where(ok, hi / np.where(lo > 0, lo, 1), 1.0))
    b = np.log(np.where(ok, (1 - lo) / np.where(hi < 1, 1 - hi, 1), 1.0))
    cstar = np.floor(N * b / np.where(ok, a + b, 1.0))
    d = stats.binom.cdf(cstar, N, lo) - stats.binom.cdf(cstar, N, hi)
    return np.where(ok, d, 0.0)


def noisy(P, pf):
    """Click probability after symmetric readout error pf."""
    return pf + (1.0 - 2.0 * pf) * np.asarray(P)


def runs_needed(p0, p1, Dstar, Nmax):
    """Smallest N <= Nmax with tv_binom(N, p0, p1) >= Dstar, else inf."""
    if tv_binom(Nmax, p0, p1) < Dstar:
        return np.inf
    lo, hi = 0, int(Nmax)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tv_binom(mid, p0, p1) >= Dstar:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------- tests
def self_test(verbose=True):
    rep = {}
    # multiplicities
    r3 = r_counts(3, 9)
    assert list(r3[:6]) == [1, 6, 12, 8, 6, 24], r3
    assert list(r_counts(2, 5)) == [1, 4, 4, 0, 4, 8]
    assert list(r_counts(1, 9)) == [1, 2, 0, 0, 2, 0, 0, 0, 0, 2]
    # anisotropic enumeration reduces to the equal-radius count
    ms, mult = levels_aniso([1.0, 1.0, 1.0], 2.0)
    ms2, mult2, _ = levels(3, 4)
    assert np.allclose(ms, ms2) and np.allclose(mult, mult2)
    # J against adaptive quadrature at sample points
    for (Om, m, T) in [(1.3, 1.0, 5.0), (0.9, 1.0, 5.0), (2.4, 1.4142, 5.0),
                       (3.0, 0.0, 5.0), (1.05, 1.0, 20.0)]:
        f = lambda w: np.sqrt(max(w * w - m * m, 0.0)) * np.exp(-((w - Om) * T) ** 2)
        ref = integrate.quad(f, m, Om + 12.0 / T, limit=400,
                             points=[Om] if Om > m else None)[0]
        got = J(np.array([Om]), m, T)[0]
        assert abs(got - ref) <= 1e-7 * max(1.0, abs(ref)) + 1e-12, (Om, m, T, got, ref)
    # long-time limit: F -> sqrt(pi) T S / (2 pi) away from thresholds
    T = 400.0
    Om = np.array([0.5, 1.5, 2.3, 2.9])
    for n in (0, 1, 2, 3):
        F = response(Om, T, n)
        lim = np.sqrt(np.pi) * T * rate_sum(Om, n) / (2.0 * np.pi)
        assert np.max(np.abs(F / lim - 1.0)) < 2e-3, (n, F / lim)
    # Weyl asymptote of the KK sum
    errs = {}
    for n in (1, 2, 3):
        Om = np.array([40.0])
        errs[n] = float(rate_sum(Om, n)[0] / weyl(Om, n)[0] - 1.0)
        assert abs(errs[n]) < 0.02, (n, errs[n])
    rep["weyl_rel_err_at_40"] = errs
    # n = 0 reduces to the 3+1 massless rate
    assert np.allclose(rate_sum(np.array([0.7, 2.0]), 0), [0.7, 2.0])
    # exact trace distance against the direct sum
    for N, a, b in [(50, 0.1, 0.2), (400, 0.01, 0.013), (7, 0.3, 0.31)]:
        k = np.arange(N + 1)
        direct = 0.5 * np.sum(np.abs(stats.binom.pmf(k, N, a) - stats.binom.pmf(k, N, b)))
        assert abs(tv_binom(N, a, b) - direct) < 1e-12, (N, a, b)
    # trace distance never decreases with N
    Ns = np.unique(np.round(np.logspace(0, 6, 80)))
    d = tv_binom(Ns, 1e-3, 1.3e-3)
    assert np.all(np.diff(d) > -1e-12)
    if verbose:
        print("field.self_test: all checks passed", rep)
    return rep


if __name__ == "__main__":
    self_test()
