"""Every quantitative claim in aop-extradim.tex matched against an independent
closed form where one exists and against results.json otherwise; every
decimal in the body must be accounted for. Exit code 1 on any mismatch."""
import json, os, re, sys, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "aop-extradim.tex")
if not os.path.isfile(TEX):
    sys.exit("numcheck.py needs the article source: put aop-extradim.tex at the "
             "repository root or pass its path as an argument.")
raw = open(TEX).read()
body = "\n".join(l for l in raw.split("\n") if not l.lstrip().startswith("%"))
body = body[body.index("\\begin{abstract}"):body.index("\\section*{Notation}")]
flat = re.sub(r"\s+", " ", body)
R = json.load(open(os.path.join(HERE, "results.json")))
fail, seen = [], set()


def claim(name, value, fmt="%.4f", tol=None):
    s = fmt % value
    seen.add(s)
    if s not in flat:
        fail.append("%s: %s absent from the text" % (name, s))


def agree(name, a, b, tol=5e-5):
    if abs(a - b) > tol:
        fail.append("%s: independent %.6f vs numerics %.6f" % (name, a, b))


def h2(e):
    return 0.0 if e <= 0 or e >= 1 else -e * np.log2(e) - (1 - e) * np.log2(1 - e)


# ---------------------------------------------------------------- closed forms
for q in (2, 3, 4):
    claim("window lo q=%d" % q, 3 * np.log2(q))
    claim("window hi q=%d" % q, 4 * np.log2(q))
for f in (0.99, 0.95, 0.90):
    claim("CMI budget %.2f" % f, -np.log2(f))
for q, want in ((2, 10), (3, 6), (4, 5)):
    if int(np.floor(10 / np.log2(q) + 1e-12)) != want:
        fail.append("ten-bit record at q=%d" % q)
if "ten binary, six ternary or five quaternary" not in flat:
    fail.append("ten-bit record sentence absent")
# multiplicities r_3(s), s = 1..5, by brute-force enumeration
cnt = {}
for k in itertools.product(range(-3, 4), repeat=3):
    s = sum(x * x for x in k)
    cnt[s] = cnt.get(s, 0) + 1
r3 = [cnt[s] for s in range(1, 6)]
if r3 != R["r3"] or "$6$, $12$, $8$, $6$ and $24$" not in flat:
    fail.append("r_3 multiplicities %s" % r3)
claim("sigma_E R", 1 / (5 * np.sqrt(2)))
# four-qubit basis dependence at theta = pi/6
th = np.pi / 6
for v in (np.cos(th) ** 2, np.sin(th) ** 2, 0.5, np.cos(th) * np.sin(th), h2(np.sin(th) ** 2)):
    claim("four-qubit", v)
# X-R-U: closed forms at the ends of the family and the guarantee
for name, t, lam, Iv in (("pi4 lam0", np.pi / 4, 0, 2.0), ("pi4 lampi2", np.pi / 4, np.pi / 2, 1.0)):
    claim("I " + name, Iv)
    claim("guarantee " + name, 2 ** -Iv)
agree("pi6 lam0 F", np.cos(np.pi / 6) ** 6 + np.sin(np.pi / 6) ** 6, R["xru"]["pi6_F_lam0"])
agree("pi6 lampi2 F", np.cos(np.pi / 6) ** 4 + np.sin(np.pi / 6) ** 4, R["xru"]["pi6_F_lampi2"])
for key in ("pi6_F_lam0", "pi6_F_lampi2", "pi6_G_lam0", "pi6_G_lampi2", "pi4_F_lampi4",
            "pi4_G_lampi4", "pi4_Fpetz_lampi4", "max_gap_pi4", "max_gap_pi6"):
    claim(key, R["xru"][key])
agree("pi6 guarantee lam pi/2", 2 ** -(h2(0.25)), R["xru"]["pi6_G_lampi2"])
# Kaluza-Klein emitter family: closed forms
claim("chi_src", np.log2(6))
for d, F in zip(range(4), (1 / 6, 8 / 36, 1 / 2, 1.0)):
    agree("KK F d=%d" % d, F, R["kk"]["F_p0"][d])
    claim("KK F d=%d" % d, F)
for g in R["kk"]["G_p0"]:
    claim("KK guarantee", g)
for v in R["kk"]["F_p01"][1:] + R["kk"]["G_p01"][1:]:
    claim("KK gamma=0.1", v)
for key in ("conf_F_p0", "conf_G_p0", "conf_chi_p0"):
    claim(key, R["kk"][key])
claim("three-label capacity", 3 * np.log2(3))
dist = R["kk"]["distinct"]
if (dist["3"], dist["2"], dist["1"], R["kk"]["distinct_conf"]) != (32, 8, 2, 4):
    fail.append("distinct records %s" % dist)
if R["kk"]["classical_distinct"] != 1:
    fail.append("classical label record distinct %s" % R["kk"]["classical_distinct"])
if ("keeps the $32$ apart, one of two labels merges them into $8$ and one of a single label into $2$; "
        "the confined detector merges them into $4$") not in flat or "a classical label record into $1$" not in flat:
    fail.append("distinct-record sentence absent")
# classical label records and the click record of the confined detector
agree("classical label record F", 1 / 6, R["kk"]["classical_F"])
agree("classical label record chi", 0.0, R["kk"]["classical_chi"])
if not R["kk"]["conf_best_formula"] or "$1/6+(1-2\\eta)Q/18$" not in flat:
    fail.append("best preparation for the click record")
claim("click record Q=0.5", R["kk"]["conf_Q05_F"])
claim("six-mode bits", R["kk"]["six_mode_bits"])
claim("ternary bits", R["kk"]["ternary_bits"])
# recorded dimension of the zero mode at finite switching, Eq. (drec0)
from scipy.special import erf as _erf
_dl = lambda x: np.exp(-x ** 2) / (np.exp(-x ** 2) + np.sqrt(np.pi) * x * (1 + _erf(x)))
agree("drec0 at OmT=1.5", 3 - _dl(1.5), R["drec0"]["drec_OmT1.5"])
claim("drec0 at OmT=1.5", 3 - _dl(1.5))
if "%.1f" % (1e4 * _dl(2.5)) != "2.2" or "$2.2\\times10^{-4}$ at $\\Omega T=2.5$" not in flat:
    fail.append("drec0 deficit at OmT = 2.5")
seen.add("2.2")
if not (_dl(5.0) < 1e-12 and "below $10^{-12}$ from $\\Omega T=5$ on" in flat):
    fail.append("drec0 deficit at OmT = 5")
# emitter profile: closed forms (2/3)(sum cos)^2 on the line y1 = y2 = 0
agree("profile max", 6.0, R["profile"]["ref_max"])
agree("profile flat", 3.0, R["profile"]["r2_value"])
agree("profile confined max", 8 / 3, R["profile"]["conf_max"])
for v in (6.0, 3.0, 8 / 3, R["profile"]["r3p_max"]):
    claim("profile", v)
if abs(R["profile"]["ref_peak_y3"] - 0.5) > 1e-3 or abs(R["profile"]["conf_peak_y3"]) > 1e-3:
    fail.append("profile peak positions")

# ---------------------------------------------------------------- numerics
for n, w in (("1", "0.8"), ("1", "1.5"), ("2", "1.5"), ("3", "1.5")):
    claim("ratio n=%s at %s" % (n, w), R["ratio"][n][w])
for n in ("1", "2", "3"):
    claim("secant d_rec n=%s" % n, R["d_eff_secant_2_3"][n])
claim("Pmax", R["Pmax"])
if R["P0_at_1"] != 4.94e-4 or "$P_{0}=4.94\\times10^{-4}$" not in flat:
    fail.append("P0 at Omega R = 1")
claim("c BT100", R["capacity"]["c_BT100"])
claim("c BT1000", R["capacity"]["c_BT1000"])
claim("Fano bound BT100", R["capacity"]["fano_BT100"])
if (R["capacity"]["K_BT100"], R["capacity"]["K_BT1000"]) != (49, 489) or \
        "reached with $49$ detectors" not in flat or "with $489$ detectors" not in flat:
    fail.append("optimal detector counts %s" % R["capacity"])
for q in ("2", "3", "4"):
    claim("BT window q=%s" % q, R["BT_for_window"][q], "%.1f")
if [R["fig3b"]["0.05"], R["fig3b"]["0.10"]] != [[7, 3, 1], [5, 2, 0]]:
    fail.append("Fig 3(b) numbers %s" % R["fig3b"])
for k, key in (("det", "Cstar_det"), ("rec", "Cstar_rec")):
    txt = "$%d$, $%d$ and $%d$" % tuple(R["fig3c"][key][n] for n in "123")
    if txt.replace("$", "") not in flat.replace("$", ""):
        fail.append("Fig 3(c) %s runs %s" % (k, txt))
sens = R["sensitivity"]
for v, f in ((sens["excess_needed"]["10000"], "%.2f"), (sens["excess_needed"]["1000000"], "%.3f"),
             (sens["excess_needed"]["100000000"], "%.4f")):
    claim("excess needed", v, f)
for n in "123":
    claim("Rmin n=%s" % n, sens["Omega0_Rmin"]["1000000"][n], "%.2f")
det = R["detection"]
for n in "123":
    claim("edge det n=%s" % n, det["Omega_c_det"][n], "%.2f")
    claim("edge rec n=%s" % n, det["Omega_c_rec"][n], "%.2f")
for key in ("Cstar_1.0", "Cstar_1.5", "Cstar0_1.5", "count_bits_1.5"):
    txt = "%d, %d and %d" % tuple(det[key][n] for n in "123")
    txt2 = "%d, %d, %d" % tuple(det[key][n] for n in "123")
    plain = flat.replace("$", "")
    if txt not in plain and txt2 not in plain:
        fail.append("detection %s: %s" % (key, txt))
lo, mid, hi = R["brackets"]["1_1.5"]
if "$%d\\le\\nu^{\\ast}\\le%d$" % (lo, hi) not in flat or "around the exact value" not in flat:
    fail.append("bracket sentence %s" % R["brackets"]["1_1.5"])
# Fig. 5(d) crossings, recomputed from the stored response
sys.path.insert(0, HERE)
import field as fd
d6 = np.load(os.path.join(HERE, "data_fig5.npz"))
Om = d6["Om"]
g2, pf = R["params"]["g2"], R["params"]["pf"]
cross = {}
for a, b in ((1, 2), (2, 3), (0, 1)):
    D = fd.tv_binom(1000, fd.noisy(g2 * d6["F%d" % a], pf), fd.noisy(g2 * d6["F%d" % b], pf))
    j = np.nonzero(D >= 0.9)[0]
    cross[(a, b)] = Om[j[0]] if len(j) else np.inf
if not (abs(cross[(2, 3)] - 2.0) < 0.1 and abs(cross[(1, 2)] - 2.4) < 0.1 and cross[(0, 1)] > 3.0):
    fail.append("Fig 5(d) crossings %s" % cross)

# ---------------------------------------------------------------- comparison (Fig. 8)
cmp_ = R["comparison"]
for n in "123":
    claim("record edge n=%s" % n, cmp_["edge_rec"][n], "%.2f")
claim("simulation agreement", cmp_["mc_max_dev"])
claim("decode-then-prepare gamma=0", cmp_["dp_single_g0"]["3"])
claim("decode-then-prepare gamma=0.1", cmp_["dp_single_g01"]["3"])
agree("decode-then-prepare closed form 4/9", 4.0 / 9.0, cmp_["dp_single_g0"]["3"])
d9 = np.load(os.path.join(HERE, "data_fig8.npz"))
claim("confined disadvantage", -float(d9["adv_c"].min()))
if cmp_["copies_cross_g01"] != 10 or "needs $10$ runs" not in flat:
    fail.append("copies crossover %s" % cmp_["copies_cross_g01"])
if {k: v for k, v in cmp_["edge_resp"].items()} != {k: v for k, v in det["Omega_c_det"].items()}:
    fail.append("response-alone edges %s differ from the indistinguishability edges %s"
                % (cmp_["edge_resp"], det["Omega_c_det"]))

# ---------------------------------------------------------------- record format
Mc = np.load(os.path.join(HERE, "data_fig6.npz"))
mmax = max(np.nanmax(Mc["Mcount%d" % n]) for n in (1, 2, 3))
c27 = int(np.ceil(np.log2(R["params"]["Nmax"] + 1)))
if not (c27 == 27 and mmax <= 27 and "\\rceil=27$ bits anywhere on the map" in flat
        and "at most $27$ bits for $10^{8}$ runs" in flat):
    fail.append("click-count record size: bound %d, map maximum %s" % (c27, mmax))

# histogram of K + 1 outcomes over nu runs: the sufficient statistic of a
# bank of K detectors; one detector gives the click count
from math import comb as _comb


def hist_bits(nu, K):
    c = _comb(nu + K, K)
    return c.bit_length() - (1 if c & (c - 1) == 0 else 0)


if hist_bits(R["params"]["Nmax"], 1) != c27 or hist_bits(R["params"]["Nmax"], R["capacity"]["K_BT100"]) != 1094 \
        or "comes to $1094$ bits for the best bank at $T\\Delta E=100$, with $49$ detectors" not in flat:
    fail.append("histogram record size %d" % hist_bits(R["params"]["Nmax"], R["capacity"]["K_BT100"]))


def sci(name, value, mant_digits, text_value=None):
    """A number written as m\\times10^{e} in the text, mantissa recorded as seen."""
    e = int(np.floor(np.log10(abs(value))))
    m = ("%%.%df" % mant_digits) % (value / 10.0 ** e)
    s = "%s\\times10^{%d}" % (m, e)
    seen.add(m)
    if s not in flat:
        fail.append("%s: %s absent from the text" % (name, s))


# ---------------------------------------------------------------- physical efficiency
from scipy import integrate as _int
Tq, g2q, eta_q = 5.0, R["params"]["g2"], R["params"]["pf"]
def qmax(Om):
    J1 = _int.quad(lambda w: np.sqrt(max(w * w - 1.0, 0.0)) * np.exp(-((w - Om) * Tq) ** 2),
                   1.0, Om + 12.0 / Tq, limit=400, points=[Om])[0]
    return g2q * Tq ** 2 / (2 * np.pi) * 6 * J1
Qp = R["Q_phys"]
for om, key in ((1.5, "Q_1.5"), (3.0, "Q_3.0")):
    if abs(qmax(om) / Qp[key] - 1) > 2e-3:
        fail.append("Q bound at Omega R = %s: quadrature %.4g vs numerics %.4g" % (om, qmax(om), Qp[key]))
    sci("Q bound " + key, Qp[key], 2)
gain = (1 - 2 * eta_q) * qmax(3.0) / 18.0
if abs(gain - Qp["gain_max"]) > 0.5e-5:
    fail.append("fidelity gain %.3g vs %.3g" % (gain, Qp["gain_max"]))
sci("fidelity gain", Qp["gain_max"], 1)
sci("chi_rec physical", Qp["chi_rec_1.5"], 1)
agree("best preparation at physical Q", 1 / 6 + (1 - 2 * eta_q) * Qp["Q_1.5"] / 18, Qp["F_best_1.5"], 1e-6)

# ---------------------------------------------------------------- best coherent recovery
for key in ("3_g0.1", "2_g0.1"):
    claim("best recovery " + key, R["opt_labels"][key])
agree("best recovery noiseless, three labels", 1.0, R["opt_labels"]["3_g0.0"], 1e-6)
agree("best recovery noiseless, two labels", 0.5, R["opt_labels"]["2_g0.0"], 1e-6)
if R["comparison"]["opt_single_g01"] != {"2": R["opt_labels"]["2_g0.1"], "3": R["opt_labels"]["3_g0.1"]}:
    fail.append("Fig. 8 best recovery differs from numerics")

# ---------------------------------------------------------------- coupling sets
cr, rc_ = R["coupling_ranks"], R["coupling_recon"]
lat = [cr[s]["lattice"] for s in "12345"]
mp1 = [cr[s]["multipole"][1] for s in "12345"]
mp2 = [cr[s]["multipole"][2] for s in "12345"]
# independent closed forms: lattice rank = classes of labels modulo 2,
# generic rank = min(A, r), one point rank 1
cls = []
for s in range(1, 6):
    ks = [k for k in itertools.product(range(-3, 4), repeat=3) if sum(x * x for x in k) == s]
    cls.append(len({tuple(x % 2 for x in k) for k in ks}))
if lat != cls:
    fail.append("lattice ranks %s vs classes modulo 2 %s" % (lat, cls))
for s, r in zip("12345", r3):
    if cr[s]["generic"] != [min(A, r) for A in range(1, 31)] or cr[s]["one_point"] != 1:
        fail.append("generic or one-point ranks at level %s" % s)
for vals, txt in ((lat, "lattice reach $%d$, $%d$, $%d$, $%d$ and $%d$ modes"),
                  (mp2, "through the second $%d$, $%d$, $%d$, $%d$ and $%d$")):
    if txt % tuple(vals) not in flat:
        fail.append("coupling ranks %s" % (txt % tuple(vals)))
if set(mp1) != {4} or "reach $4$ modes of every level" not in flat:
    fail.append("first-derivative ranks %s" % mp1)
rows = {"Any number at one point": ([1] * 5, rc_["one_point"][1]),
        "Eight points of the half-period lattice": (lat, rc_["lattice"][0]),
        "$\\Phi$ and its first derivatives": (mp1, rc_["multipole"][3]),
        "$\\Phi$ and its derivatives through second order": (mp2, rc_["multipole"][5]),
        "Four generic points": ([4] * 5, rc_["points"][3]),
        "Six generic points": ([6] * 5, rc_["points"][5])}
for lab, (rk, rec) in rows.items():
    cells = " & ".join("$%d$" % v for v in rk)
    row = "%s & %s & & $%.4f$ & $%.4f$" % (lab, cells, rec["F_univ"], rec["F_opt"])
    seen.update({"%.4f" % rec["F_univ"], "%.4f" % rec["F_opt"]})
    if row not in flat:
        fail.append("coupling table row :: %s" % row)
if rc_["multipole"][5]["rank"] != 6 or rc_["points"][5]["rank"] != 6:
    fail.append("full first level for six couplings")
for name, v in (("single generic point", rc_["points"][0]["F_univ"]),
                ("four generic points", rc_["points"][3]["F_univ"]),
                ("first derivatives", rc_["multipole"][3]["F_univ"]),
                ("fifth coupling", rc_["multipole"][4]["F_univ"]),
                ("lattice", rc_["lattice"][0]["F_univ"])):
    claim("coupling " + name, v)
agree("one point equals the confined detector at Q = 1", rc_["one_point"][0]["F_univ"], R["kk"]["conf_F_p0"])
agree("lattice closed form 4/9", 4.0 / 9.0, rc_["lattice"][0]["F_univ"])
gap = max(r_["F_opt"] - r_["F_univ"] for v_ in rc_.values() for r_ in v_)
claim("largest gain of the best recovery", gap)
if any(r_["F_opt"] < r_["F_univ"] - 1e-9 for v_ in rc_.values() for r_ in v_):
    fail.append("best recovery below the universal map")

# ---------------------------------------------------------------- coverage
# every decimal in the body must be a verified claim or a stated parameter
PARAMS = {"0.1", "0.9", "0.05", "0.10", "0.8", "1.2", "1.5", "0.2", "0.5", "0.95",
          "0.99", "0.90", "0.0", "1.0", "2.0", "3.0", "1.3",
          "3.5",                     # g^2 = 3.5e-4, a stated parameter
          "4.94", "2.4",             # checked above: P0 and the Fig. 5(d) crossing
          "0.80", "0.62", "0.19",    # figure and column widths
          "0.20", "0.11", "0.16", "0.85",
          "2.5"}                     # Omega T = 2.5, a stated evaluation point
for m in re.finditer(r"(?<![\w.])(\d+\.\d+)(?![\w.])", flat):
    s = m.group(1)
    if s not in seen and s not in PARAMS:
        ctx = flat[max(0, m.start() - 40):m.end() + 20]
        fail.append("unverified number %s :: ...%s" % (s, ctx))
print("numcheck: %d claims matched, %d failures" % (len(seen), len(fail)))
for f in fail:
    print("  FAIL", f)
sys.exit(1 if fail else 0)
