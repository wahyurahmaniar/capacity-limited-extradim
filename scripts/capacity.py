"""Record capacity from apparatus parameters, and the resolvability envelope.

A two-level detector read out with bit-flip probability eta gives a binary
symmetric channel of capacity 1 - h2(eta) per run.

A spectroscopic record uses a bank of K two-level detectors whose absorption
lines, set by Gaussian switching of duration T, are centered on K bins
spanning an energy window B. Conditioned on one absorption, a quantum of
energy E fires detector j with probability proportional to
exp(-(E - E_j)^2 T^2). In units of the bin width B/K the channel depends on
a = B T / K alone, its errors fall off with the distance between bins, and
its capacity c_bank(K, BT), computed by Blahut-Arimoto over event energies
anywhere in the window, depends on bandwidth and duration only through BT.
c*(BT) = max_K c_bank(K, BT). At an interior bin center the misassignment
probability is eta_K = 1 - 1/sum_m exp(-m^2 a^2); by Fano's inequality the
K-ary symmetric channel with that error, c_sym(K, eta_K), bounds c_bank from
below.
"""
import numpy as np
from scipy.special import erfc


def h2(e):
    e = np.asarray(e, float)
    out = np.zeros_like(e)
    m = (e > 0) & (e < 1)
    out[m] = -e[m] * np.log2(e[m]) - (1 - e[m]) * np.log2(1 - e[m])
    return out


def c_sym(K, p):
    """Capacity of the K-ary symmetric channel with error probability p."""
    K = np.asarray(K, float)
    p = np.asarray(p, float)
    return np.log2(K) - h2(p) - p * np.log2(np.maximum(K - 1, 1.0))


def eta_bank(a):
    """Misassignment probability at an interior bin center of the bank."""
    m = np.arange(1, 64)
    return 1.0 - 1.0 / (1.0 + 2.0 * np.sum(np.exp(-(np.outer(np.atleast_1d(a), m)) ** 2), axis=1))


def bank_channel(K, BT, L=4):
    """Row-stochastic channel of the detector bank, conditioned on one
    absorption: event energies on L points per bin, window edges included,
    detectors at the bin centers, all in units of the bin width."""
    a = float(BT) / K
    x = np.arange(K * L + 1) / L
    c = np.arange(K) + 0.5
    lw = -(a * (x[:, None] - c[None, :])) ** 2
    lw -= lw.max(axis=1, keepdims=True)
    W = np.exp(lw)
    return W / W.sum(axis=1, keepdims=True)


def blahut_arimoto(W, gap=1e-6, itmax=200000):
    """Capacity in bits of the channel W (rows: inputs), with the upper
    bound max_x D(W_x||q) within gap of the returned lower bound."""
    logW = np.log(np.maximum(W, 1e-300))
    p = np.full(W.shape[0], 1.0 / W.shape[0])
    for _ in range(itmax):
        q = p @ W
        D = np.einsum("ij,ij->i", W, logW - np.log(q)[None, :])
        lo, hi = float(p @ D), float(D.max())
        if hi - lo < gap * np.log(2.0):
            break
        p *= np.exp(D - hi)
        p /= p.sum()
    return lo / np.log(2.0), hi / np.log(2.0)


def c_bank(K, BT):
    """Capacity of the bank readout per absorbed event, in bits."""
    if K == 1:
        return 0.0
    return blahut_arimoto(bank_channel(K, BT))[0]


def c_star(BT):
    """Best capacity per absorbed event over the number of detectors, and
    that number. The optimum lies at a = BT/K between 1 and 3."""
    lo, hi = max(2, int(np.floor(BT / 3.0))), max(2, int(np.ceil(BT / 1.0)))
    if hi - lo <= 40:
        Ks = list(range(lo, hi + 1))
        cs = [c_bank(K, BT) for K in Ks]
        i = int(np.argmax(cs))
        return float(cs[i]), int(Ks[i])
    # unimodal in K: integer golden-section search
    cache = {}
    f = lambda K: cache.setdefault(K, c_bank(K, BT))
    a, b = lo, hi
    while b - a > 4:
        m1, m2 = a + (b - a) // 3, b - (b - a) // 3
        if f(m1) < f(m2):
            a = m1
        else:
            b = m2
    Ks = list(range(a, b + 1))
    i = int(np.argmax([f(K) for K in Ks]))
    return float(f(Ks[i])), int(Ks[i])


def envelope(I, q, eps, N):
    """Resolvability envelope D(eps) = min{N, floor((I + h2)/((1-eps) log2 q))}."""
    I = np.asarray(I, float)
    return np.minimum(N, np.floor((I + h2(eps)) / ((1.0 - eps) * np.log2(q)) + 1e-12))


def self_test():
    # symmetric channel: noiseless limit and the binary case
    assert abs(c_sym(256, 0.0) - 8.0) < 1e-12
    assert abs(c_sym(2, 0.11) - (1 - h2(0.11))) < 1e-12
    # Blahut-Arimoto reproduces the symmetric-channel capacity
    for K, e in ((4, 0.1), (6, 0.25)):
        W = np.full((K, K), e / (K - 1))
        np.fill_diagonal(W, 1 - e)
        assert abs(blahut_arimoto(W, gap=1e-9)[0] - c_sym(K, e)) < 1e-6
    # bank: Fano lower bound, log2 K upper bound, growth with BT below log2 BT
    prev = -1
    for BT in (10, 30, 100):
        c, K = c_star(BT)
        assert c > prev and c < np.log2(BT), (BT, c)
        assert c_sym(K, eta_bank(BT / K)[0]) <= c + 1e-9 <= np.log2(K) + 1e-9
        prev = c
    # envelope at eps = 0 is the zero-error staircase
    I = np.linspace(0, 12, 601)
    for q in (2, 3, 4):
        assert np.all(envelope(I, q, 0.0, 10) == np.minimum(10, np.floor(I / np.log2(q) + 1e-12)))
    print("capacity.self_test: all checks passed")


if __name__ == "__main__":
    self_test()
    for BT in (10, 30, 100):
        print(BT, c_star(BT))
