#!/usr/bin/env python3
"""
Standalone read-only rigorous interval-arithmetic verifier (Python mpmath.iv)
for the 21 strictly hyperbolic cubic limit cycles witness (data/witness.json).

Strict interval & proof-hygiene policy:
  - All interval inequalities use explicit outward-rounded endpoint extraction
    (.a/.b via _mpi_); NEVER bool(x > y) on mpmath.iv objects.
  - Zero float() or non-directed scalar rounding in any panel endpoint,
    envelope, Lipschitz/Gronwall constant, norm, or Lean threshold comparison.
    Approximate float/scalar guesses (root seeds, Newton/Krawczyk centers,
    preconditioner matrices Y) are untrusted hints validated exclusively by
    rigorous outward-rounded interval contraction.
  - All rational inputs and panel partitions use exact fractions.Fraction
    arithmetic converted to exact outward-rounded mpmath.iv intervals.
  - Rotation cycles (#00..#19, including far-outer #18, #19):
      * 4 exact rational arctan charts (zero trig) with exact rational seam
        identity H^(c)(s, +1) == H^((c+1) mod 4)(s, -1) verified over Q[s].
      * Exact dyadic/rational panel partition on [-1, 1] per chart with strict
        interior Interval Newton contraction N(S_k) subset int(S_k) and strict
        radial derivative sign on EVERY panel.
      * Adjacent-panel gluing at EVERY interior panel boundary t_{k+1} and
        4-chart gluing at all 4 seams t = +1 <-> t = -1 via strictly monotone
        contracting uniqueness boxes -> proves a single globally defined,
        C^omega, 2*pi-periodic radial branch r_i(h, theta) for every rotation.
      * Branch-identity gluing tying h_lo, h_hi, h_mid evaluations to the
        bracket-wide tube [h_lo, h_hi] at (chart=0, t=0).
  - Single-well oscillation (#20):
      * Parametrized 2D Krawczyk contraction directly over each FULL energy
        sub-interval H_sub = [h_m, h_{m+1}] (no endpoint-hull shortcut!) with
        strict interior containment K(B; H_sub) subset int(B) AND explicit
        operator norm ||I - Y * DG(B)||_inf < 1.
      * Sub-interval turning-point gluing at every energy interface h_{m+1}
        plus endpoint-to-sub-interval gluing -> globally continuous unique
        C^omega turning-point curves (theta_L(h), r_L(h)), (theta_R(h), r_R(h)).
      * Exact dyadic rational cutpoints and interior panel grid with strict
        panel-to-panel gluing on both r_+(h, theta) and r_-(h, theta) and
        gluing to the singularity-free r-variable end caps.
      * Complete time-domain Gronwall + tube-invariance + 2D return-window
        transversality + first-return uniqueness + variational Gronwall +
        explicit perturbed return-time derivative tau_gamma'(h) remainder bound.
"""

import argparse
import json
import math
import os
import re
import time
from fractions import Fraction

try:
    import mpmath as mp
    from mpmath import iv
except ImportError:
    mp = None
    iv = None

# Working precision: 256 bits (~77 decimal digits) for mpmath.iv
IV_PREC = 256
D_TAYLOR = 18  # Even degree D=18 -> O(rho^19) rigorous Taylor quadrature


def set_prec(prec=IV_PREC):
    iv.prec = prec
    mp.mp.prec = prec + 64


# ---------------------------------------------------------------------------
# Strict outward-rounded endpoint helpers (NEVER use bool(a > b) on ivmpf!)
# ---------------------------------------------------------------------------
def lo(x):
    return mp.mpf(x._mpi_[0])


def hi(x):
    return mp.mpf(x._mpi_[1])


def iv_pt(v):
    return iv.mpf(v)


def iv_pair(a, b):
    assert a <= b, f"Invalid interval [{a}, {b}]"
    return iv.mpf([a, b])


def iv_rat(frac):
    return iv.mpf(frac.numerator) / iv.mpf(frac.denominator)


def iv_pos(x):
    return lo(x) > 0


def iv_neg(x):
    return hi(x) < 0


def iv_contains_zero(x):
    return lo(x) <= 0 and hi(x) >= 0


def iv_subset(inner, outer):
    return lo(inner) >= lo(outer) and hi(inner) <= hi(outer)


def iv_strict_subset(inner, outer):
    return lo(inner) > lo(outer) and hi(inner) < hi(outer)


def iv_mag(x):
    a, b = abs(lo(x)), abs(hi(x))
    return a if a >= b else b


def iv_mig(x):
    a, b = lo(x), hi(x)
    if a <= 0 and b >= 0:
        return mp.mpf(0)
    aa, bb = abs(a), abs(b)
    return aa if aa <= bb else bb


def iv_width(x):
    """Rigorous outward-rounded upper bound on hi(x) - lo(x)."""
    return hi(iv_pt(hi(x)) - iv_pt(lo(x)))


def iv_mid(x):
    """Untrusted scalar midpoint hint (clamped inside [lo(x), hi(x)])."""
    a, b = lo(x), hi(x)
    m = mp.mpf("0.5") * (a + b)
    if m < a:
        return a
    if m > b:
        return b
    return m


def iv_hull(x, y):
    a = lo(x) if lo(x) <= lo(y) else lo(y)
    b = hi(x) if hi(x) >= hi(y) else hi(y)
    return iv_pair(a, b)


def iv_from_center_radius(c, rad):
    """Outward-rounded interval [c - rad, c + rad]."""
    c_iv = iv_pt(c)
    r_iv = iv_pt(rad)
    return iv_pair(lo(c_iv - r_iv), hi(c_iv + r_iv))


def iv_pad_box(box, rad):
    """Outward-rounded inflation of box by rad >= 0 on each side."""
    r_iv = iv_pt(rad)
    return iv_pair(lo(iv_pt(lo(box)) - r_iv), hi(iv_pt(hi(box)) + r_iv))


def iv_abs(x):
    if lo(x) >= 0:
        return x
    if hi(x) <= 0:
        return -x
    return iv_pair(mp.mpf(0), iv_mag(x))


def snap_dyadic_frac(val_f, bits=30):
    """Snap an untrusted float proposal to an exact dyadic Fraction k / 2^bits."""
    scale = 1 << bits
    return Fraction(int(round(val_f * scale)), scale)


# ---------------------------------------------------------------------------
# Exact rational polynomial algebra & JSON/Lean verification
# ---------------------------------------------------------------------------
def load_poly_q(terms):
    poly = {}
    for t in terms:
        i, j = int(t["i"]), int(t["j"])
        f = Fraction(t["coeff"])
        assert str(f.numerator) == str(t["num"]), f"num mismatch at ({i},{j})"
        assert str(f.denominator) == str(t["den"]), f"den mismatch at ({i},{j})"
        if f != 0:
            poly[(i, j)] = f
    return poly


def poly_dx_q(p):
    return {(i - 1, j): c * i for (i, j), c in p.items() if i > 0}


def poly_dy_q(p):
    return {(i, j - 1): c * j for (i, j), c in p.items() if j > 0}


def poly_add_q(a, b):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def poly_mul_q(a, b):
    out = {}
    for (i1, j1), c1 in a.items():
        for (i2, j2), c2 in b.items():
            k = (i1 + i2, j1 + j2)
            out[k] = out.get(k, Fraction(0)) + c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def verify_exact_json_algebra(w):
    H = load_poly_q(w["H_terms"])
    Psi = load_poly_q(w["Psi_terms"])
    P_vf = load_poly_q(w["P_vf_terms"])
    Q_vf = load_poly_q(w["Q_vf_terms"])
    gamma = Fraction(w["gamma_q"])
    assert gamma == Fraction(1, 10 ** int(w["gamma_exp_k"]))
    assert max(i + j for i, j in H) == 4
    assert max(i + j for i, j in Psi) == 2
    assert max(i + j for i, j in P_vf) == 3
    assert max(i + j for i, j in Q_vf) == 3

    Hx = poly_dx_q(H)
    Hy = poly_dy_q(H)
    P_exp = poly_add_q({k: -v for k, v in Hy.items()}, poly_mul_q({(1, 0): gamma}, Psi))
    Q_exp = poly_add_q(Hx, poly_mul_q({(0, 1): gamma}, Psi))
    assert P_exp == P_vf, "P_vf != -H_y + gamma*x*Psi"
    assert Q_exp == Q_vf, "Q_vf != H_x + gamma*y*Psi"

    # Polar energy identity: H_x * P_vf + H_y * Q_vf = gamma * Psi * (x H_x + y H_y)
    lhs = poly_add_q(poly_mul_q(Hx, P_vf), poly_mul_q(Hy, Q_vf))
    xHx_yHy = poly_add_q(poly_mul_q({(1, 0): Fraction(1)}, Hx), poly_mul_q({(0, 1): Fraction(1)}, Hy))
    rhs = poly_mul_q({(0, 0): gamma}, poly_mul_q(Psi, xHx_yHy))
    assert lhs == rhs, "Polar energy identity failed"

    # Disjointness & ordering of brackets per branch + rational budget checks
    brackets = w["brackets"]
    assert len(brackets) == 21
    by_kind = {}
    for b in brackets:
        h_lo = Fraction(b["h_lo"])
        h_hi = Fraction(b["h_hi"])
        assert h_lo < h_hi, f"Bracket {b['id']} inverted"
        assert str(h_lo.numerator) == b["h_lo_num"] and str(h_lo.denominator) == b["h_lo_den"]
        assert str(h_hi.numerator) == b["h_hi_num"] and str(h_hi.denominator) == b["h_hi_den"]
        bq = b["budget_q"]
        eps_lb = Fraction(bq["eps_c0_lb"])
        del_lb = Fraction(bq["delta_c1_lb"])
        c0_ub = Fraction(bq["c_rem_0_ub"])
        c1_ub = Fraction(bq["c_rem_1_ub"])
        gt_lb = Fraction(bq["gamma_tube_lb"])
        assert c0_ub * gamma * 10 < eps_lb, f"C0 budget failed on #{b['id']}"
        assert c1_ub * gamma * 10 < del_lb, f"C1 budget failed on #{b['id']}"
        assert gamma <= gt_lb, f"Tube budget failed on #{b['id']}"
        by_kind.setdefault(b["kind"], []).append((h_lo, h_hi, b["id"]))

    assert len(by_kind["inner_rotation"]) == 9
    assert len(by_kind["outer_rotation"]) == 9
    assert len(by_kind["far_outer_rotation"]) == 2
    assert len(by_kind["single_well"]) == 1
    for grp in [
        by_kind["inner_rotation"],
        by_kind["outer_rotation"] + by_kind["far_outer_rotation"],
    ]:
        grp_s = sorted(grp, key=lambda z: z[0])
        for a, b in zip(grp_s, grp_s[1:]):
            assert a[1] < b[0], f"Overlapping brackets #{a[2]} and #{b[2]}"

    return H, Psi, P_vf, Q_vf, gamma


def verify_lean_match(w, lean_witness_path):
    src = open(lean_witness_path, "r", encoding="utf-8").read()

    def parse_poly_def(def_name):
        m = re.search(rf"def\s+{def_name}\s*:\s*Poly2Q\s*:=\s*\[(.*?)\]", src, re.S)
        assert m is not None, f"Missing Lean definition {def_name}"
        body = m.group(1)
        items = re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+)\s*\)", body)
        poly = {}
        for i_s, j_s, n_s, d_s in items:
            poly[(int(i_s), int(j_s))] = Fraction(int(n_s), int(d_s))
        return poly

    for json_key, lean_name in [
        ("H_terms", "H_poly"),
        ("Psi_terms", "Psi_poly"),
        ("P_vf_terms", "P_vf_poly"),
        ("Q_vf_terms", "Q_vf_poly"),
    ]:
        jp = load_poly_q(w[json_key])
        lp = parse_poly_def(lean_name)
        assert jp == lp, f"Lean <-> JSON mismatch in {lean_name}: {len(jp)} vs {len(lp)} terms"

    m_g = re.search(r"def\s+gammaQ\s*:\s*Q\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+)", src)
    assert m_g is not None, "Missing gammaQ in Lean"
    assert Fraction(int(m_g.group(1)), int(m_g.group(2))) == Fraction(w["gamma_q"])

    m_b = re.search(r"def\s+brackets\s*:\s*List\s+BracketCert\s*:=\s*\[(.*?)\n\]", src, re.S)
    assert m_b is not None, "Missing brackets list in Lean"
    rows = re.findall(
        r"\{\s*id\s*:=\s*(\d+),\s*kind\s*:=\s*BranchKind\.(\w+),\s*"
        r"hLo\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"hHi\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"epsC0Lb\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"deltaC1Lb\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"cRem0Ub\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"cRem1Ub\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+),\s*"
        r"gammaTubeLb\s*:=\s*q\s*\(?\s*(-?\d+)\s*\)?\s+(\d+)\s*\}",
        m_b.group(1),
    )
    assert len(rows) == 21, f"Expected 21 Lean brackets, found {len(rows)}"
    kind_map = {
        "inner_rotation": "innerRotation",
        "outer_rotation": "outerRotation",
        "far_outer_rotation": "farOuterRotation",
        "single_well": "singleWell",
    }
    for b, r in zip(w["brackets"], rows):
        assert int(r[0]) == b["id"]
        assert r[1] == kind_map[b["kind"]]
        assert Fraction(int(r[2]), int(r[3])) == Fraction(b["h_lo"])
        assert Fraction(int(r[4]), int(r[5])) == Fraction(b["h_hi"])
        bq = b["budget_q"]
        assert Fraction(int(r[6]), int(r[7])) == Fraction(bq["eps_c0_lb"])
        assert Fraction(int(r[8]), int(r[9])) == Fraction(bq["delta_c1_lb"])
        assert Fraction(int(r[10]), int(r[11])) == Fraction(bq["c_rem_0_ub"])
        assert Fraction(int(r[12]), int(r[13])) == Fraction(bq["c_rem_1_ub"])
        assert Fraction(int(r[14]), int(r[15])) == Fraction(bq["gamma_tube_lb"])
    print("  [PASS] Lean <-> JSON exact rational match: H(15), Psi(6), P_vf(10), Q_vf(10), gamma, 21 brackets & 105 budgets identical.")


# ---------------------------------------------------------------------------
# Polar & Cartesian polynomial evaluators (mpmath.iv + untrusted hint helpers)
# ---------------------------------------------------------------------------
class Poly2Iv:
    def __init__(self, poly_q):
        self.terms = [(i, j, iv_rat(c)) for (i, j), c in poly_q.items()]
        # Untrusted float coefficients used ONLY for initial root-seed proposals
        self.terms_f = [(i, j, float(c)) for (i, j), c in poly_q.items()]
        self.deg = max((i + j for i, j, _ in self.terms), default=0)

    def eval_xy(self, x, y):
        xp = [iv_pt(1)]
        yp = [iv_pt(1)]
        for _ in range(self.deg):
            xp.append(xp[-1] * x)
            yp.append(yp[-1] * y)
        acc = iv_pt(0)
        for i, j, c in self.terms:
            acc = acc + c * xp[i] * yp[j]
        return acc

    def eval_polar_jet(self, r, th):
        """Return (F, F_r, F_rr, F_th, F_rth) in outward-rounded mpmath.iv."""
        ct = iv.cos(th)
        st = iv.sin(th)
        cp = [iv_pt(1)]
        sp = [iv_pt(1)]
        for _ in range(self.deg):
            cp.append(cp[-1] * ct)
            sp.append(sp[-1] * st)
        ak = [iv_pt(0)] * (self.deg + 1)
        ak_th = [iv_pt(0)] * (self.deg + 1)
        for i, j, c in self.terms:
            k = i + j
            ak[k] = ak[k] + c * cp[i] * sp[j]
            dt = iv_pt(0)
            if i > 0:
                dt = dt - iv_pt(i) * cp[i - 1] * sp[j + 1]
            if j > 0:
                dt = dt + iv_pt(j) * cp[i + 1] * sp[j - 1]
            ak_th[k] = ak_th[k] + c * dt

        f = ak[self.deg]
        fr = iv_pt(0)
        frr = iv_pt(0)
        fth = ak_th[self.deg]
        frth = iv_pt(0)
        for k in range(self.deg - 1, -1, -1):
            frr = frr * r + iv_pt(2) * fr
            fr = fr * r + f
            f = f * r + ak[k]
            frth = frth * r + fth
            fth = fth * r + ak_th[k]
        return (f, fr, frr, fth, frth)

    def eval_radial_f(self, th_f):
        """Untrusted float radial polynomial evaluator for root-seed hints only."""
        ct, st = math.cos(th_f), math.sin(th_f)
        ak = [0.0] * (self.deg + 1)
        for i, j, c in self.terms_f:
            ak[i + j] += c * (ct ** i) * (st ** j)
        return ak


def build_p_radial_q(psi_q):
    """P(x, y) = (x^2 + y^2) * Psi(x, y) = r^2 * Psi(r cos th, r sin th)."""
    r2 = {(2, 0): Fraction(1), (0, 2): Fraction(1)}
    return poly_mul_q(r2, psi_q)


# ---------------------------------------------------------------------------
# 1. Global Radial Convexity Certification (100% outward-rounded intervals)
# ---------------------------------------------------------------------------
def verify_convexity(w, H_iv):
    r_a_q = Fraction(w["valley_annulus_q"][0])
    r_b_q = Fraction(w["valley_annulus_q"][1])
    c_min_lb_q = Fraction(w["c_min_convexity_lb_q"])
    r_a = iv_rat(r_a_q)
    r_b = iv_rat(r_b_q)
    r_box = iv_pair(lo(r_a), hi(r_b))

    n_th = 1024
    two_pi = iv_pt(2) * iv.pi
    n_th_iv = iv_pt(n_th)
    min_hrr = None
    max_hr_a = None
    min_hr_b = None
    for k in range(n_th):
        # Rigorous outward-rounded covering of [0, 2*pi]: t0_k <= 2*pi*k/n <= t1_{k-1}
        t0 = lo((two_pi * iv_pt(k)) / n_th_iv)
        t1 = hi(two_pi) if k + 1 == n_th else hi((two_pi * iv_pt(k + 1)) / n_th_iv)
        th = iv_pair(t0, t1)
        _, _, hrr, _, _ = H_iv.eval_polar_jet(r_box, th)
        _, hr_a, _, _, _ = H_iv.eval_polar_jet(r_a, th)
        _, hr_b, _, _, _ = H_iv.eval_polar_jet(r_b, th)
        assert iv_pos(hrr), f"H_rr failed positivity on panel {k}: [{lo(hrr)}, {hi(hrr)}]"
        assert iv_neg(hr_a), f"H_r(r_a) not negative on panel {k}"
        assert iv_pos(hr_b), f"H_r(r_b) not positive on panel {k}"
        min_hrr = lo(hrr) if min_hrr is None else min(min_hrr, lo(hrr))
        max_hr_a = hi(hr_a) if max_hr_a is None else max(max_hr_a, hi(hr_a))
        min_hr_b = lo(hr_b) if min_hr_b is None else min(min_hr_b, lo(hr_b))

    assert min_hrr >= hi(iv_rat(c_min_lb_q)), f"min H_rr={min_hrr} < {c_min_lb_q}"
    print(
        f"  [PASS] Global radial convexity on r in [{float(r_a_q):.3f}, {float(r_b_q):.3f}] x [0, 2pi]: "
        f"H_rr >= {float(min_hrr):.6f} >= {float(c_min_lb_q):.3f}, "
        f"H_r(r_a) <= {float(max_hr_a):.4f} < 0 < {float(min_hr_b):.4f} <= H_r(r_b)."
    )


# ---------------------------------------------------------------------------
# 2. Exact Rational Arctan Charts, Panel & 4-Chart Gluing, Taylor Quadrature
# ---------------------------------------------------------------------------
class ChartPolyIv:
    """Bivariate polynomial in (s, t) grouped by s-degree d: by_s[d] = [c_{d,0}, c_{d,1}, ...]."""

    def __init__(self, poly_q, chart, mul_s2=False):
        max_d = max((i + j for i, j in poly_q), default=0) + (2 if mul_s2 else 0)
        by_s_q = [{} for _ in range(max_d + 1)]
        for (i, j), c in poly_q.items():
            d = i + j + (2 if mul_s2 else 0)
            if chart == 0:
                sgn, td = 1, j
            elif chart == 1:
                sgn, td = (-1 if (i & 1) else 1), i
            elif chart == 2:
                sgn, td = (-1 if ((i + j) & 1) else 1), j
            elif chart == 3:
                sgn, td = (-1 if (j & 1) else 1), i
            else:
                raise ValueError(chart)
            by_s_q[d][td] = by_s_q[d].get(td, Fraction(0)) + (c if sgn == 1 else -c)
        self.deg = max_d
        self.by_s_q = by_s_q
        self.by_s = []
        for d in range(max_d + 1):
            if not by_s_q[d]:
                self.by_s.append([iv_pt(0)])
            else:
                mt = max(by_s_q[d])
                self.by_s.append([iv_rat(by_s_q[d].get(k, Fraction(0))) for k in range(mt + 1)])

    def eval_at_t_q(self, t_val_q):
        """Exact polynomial in s over Q obtained by substituting t = t_val_q."""
        out = {}
        for d, td_dict in enumerate(self.by_s_q):
            acc = Fraction(0)
            for td, coeff in td_dict.items():
                acc += coeff * (t_val_q ** td)
            if acc != 0:
                out[d] = acc
        return out

    def eval_s_jet1(self, s, t):
        """Return (val, d/ds, d/dt) at (s, t) in outward-rounded mpmath.iv."""
        a = []
        at = []
        for coeffs in self.by_s:
            v = coeffs[-1]
            vt = iv_pt(0)
            for k in range(len(coeffs) - 2, -1, -1):
                vt = vt * t + v
                v = v * t + coeffs[k]
            a.append(v)
            at.append(vt)
        val = a[self.deg]
        ds = iv_pt(0)
        dt = at[self.deg]
        for d in range(self.deg - 1, -1, -1):
            ds = ds * s + val
            val = val * s + a[d]
            dt = dt * s + at[d]
        return val, ds, dt


def verify_chart_seam_algebra(h_charts):
    """Exact Q[s] identity: H^(c)(s, +1) == H^((c+1) mod 4)(s, -1) for all c in {0,1,2,3}."""
    for c in range(4):
        p_right = h_charts[c].eval_at_t_q(Fraction(1))
        p_left = h_charts[(c + 1) % 4].eval_at_t_q(Fraction(-1))
        assert p_right == p_left, f"Chart seam algebra mismatch at chart {c} -> {(c + 1) % 4}"


def poly_shift_jet(coeffs, t0, D):
    """Exact Taylor shift p(t0 + tau) truncated to degree D."""
    res = [iv_pt(0)] * (D + 1)
    max_k = 0
    for c in reversed(coeffs):
        new_max = min(max_k + 1, D)
        for k in range(new_max, 0, -1):
            res[k] = res[k] * t0 + res[k - 1]
        res[0] = res[0] * t0 + c
        max_k = new_max
    return res


def jet_mul(a, b, D):
    out = [iv_pt(0)] * (D + 1)
    for i in range(D + 1):
        ai = a[i]
        if lo(ai) == 0 and hi(ai) == 0:
            continue
        for j in range(D + 1 - i):
            out[i + j] = out[i + j] + ai * b[j]
    return out


def jet_div(a, b, D):
    if iv_contains_zero(b[0]):
        return None
    inv_b0 = iv_pt(1) / b[0]
    c = [iv_pt(0)] * (D + 1)
    for k in range(D + 1):
        s = a[k]
        for j in range(1, k + 1):
            s = s - b[j] * c[k - j]
        c[k] = s * inv_b0
    return c


def compute_chart_jets(h_chart, q_chart, t0, s0, D, need_val=True, need_deriv=True):
    dh = h_chart.deg
    dq = q_chart.deg
    a_jets = [poly_shift_jet(h_chart.by_s[d], t0, D) for d in range(dh + 1)]
    q_jets = [poly_shift_jet(q_chart.by_s[d], t0, D) for d in range(dq + 1)]
    md = max(dh, dq)
    s_pows = [[iv_pt(0)] * (D + 1) for _ in range(md + 1)]
    s_pows[0][0] = iv_pt(1)
    s_pows[1][0] = s0
    for d in range(2, md + 1):
        s_pows[d][0] = s_pows[d - 1][0] * s0

    hs0 = iv_pt(0)
    for d in range(1, dh + 1):
        hs0 = hs0 + iv_pt(d) * a_jets[d][0] * s_pows[d - 1][0]
    if iv_contains_zero(hs0):
        return None
    inv_hs0 = iv_pt(1) / hs0

    for k in range(1, D + 1):
        for d in range(2, dh + 1):
            acc = iv_pt(0)
            for j in range(k + 1):
                acc = acc + s_pows[d - 1][k - j] * s_pows[1][j]
            s_pows[d][k] = acc
        rhs = iv_pt(0)
        for d in range(dh + 1):
            for j in range(k + 1):
                rhs = rhs + a_jets[d][j] * s_pows[d][k - j]
        sk = (-rhs) * inv_hs0
        s_pows[1][k] = sk
        for d in range(2, md + 1):
            s_pows[d][k] = s_pows[d][k] + iv_pt(d) * s_pows[d - 1][0] * sk

    q_jet = None
    if need_val:
        q_jet = [iv_pt(0)] * (D + 1)
        for d in range(dq + 1):
            prod = jet_mul(q_jets[d], s_pows[d], D)
            for k in range(D + 1):
                q_jet[k] = q_jet[k] + prod[k]

    hs_jet = None
    qs_jet = None
    if need_deriv:
        qs_jet = [iv_pt(0)] * (D + 1)
        for d in range(1, dq + 1):
            prod = jet_mul(q_jets[d], s_pows[d - 1], D)
            df = iv_pt(d)
            for k in range(D + 1):
                qs_jet[k] = qs_jet[k] + df * prod[k]

        hs_jet = [iv_pt(0)] * (D + 1)
        for d in range(1, dh + 1):
            prod = jet_mul(a_jets[d], s_pows[d - 1], D)
            df = iv_pt(d)
            for k in range(D + 1):
                hs_jet[k] = hs_jet[k] + df * prod[k]

    return hs_jet, q_jet, qs_jet


def find_branch_radius_f(H_iv, th_f, h_f, outer):
    """Untrusted float root-seed proposal validated strictly by Interval Newton."""
    ak = H_iv.eval_radial_f(th_f)
    rs = 1.0
    for _ in range(25):
        hr = ak[1] + rs * (2 * ak[2] + rs * (3 * ak[3] + rs * 4 * ak[4]))
        hrr = 2 * ak[2] + rs * (6 * ak[3] + rs * 12 * ak[4])
        rs -= hr / hrr
    if outer:
        a = rs
        b = max(2.5, (abs(h_f) / max(ak[4], 0.5)) ** 0.25 * 2.5 + 3.0)
        while ak[0] + b * (ak[1] + b * (ak[2] + b * (ak[3] + b * ak[4]))) < h_f:
            b *= 2.0
        for _ in range(60):
            m = 0.5 * (a + b)
            v = ak[0] + m * (ak[1] + m * (ak[2] + m * (ak[3] + m * ak[4])))
            if v < h_f:
                a = m
            else:
                b = m
        return 0.5 * (a + b)
    else:
        a, b = 0.0, rs
        for _ in range(60):
            m = 0.5 * (a + b)
            v = ak[0] + m * (ak[1] + m * (ak[2] + m * (ak[3] + m * ak[4])))
            if v > h_f:
                a = m
            else:
                b = m
        return 0.5 * (a + b)


def verify_chart_gluing(h_chart, h_iv, t_pt_iv, s_left, s_right, outer, label="gluing"):
    """
    Certify that two adjacent branch enclosures s_left, s_right meeting at t = t_pt_iv
    enclose the EXACT SAME unique root s(t_pt; h) for every h in h_iv:
      1. Construct U containing both s_left and s_right (with minimal outward pad if needed).
      2. Certify U > 0 and strict sign of dH/ds(U, t_pt) matching outer/inner.
      3. Certify strict interior Interval Newton contraction N(U, t_pt) subset int(U).
    By Interval Newton + monotonicity, U contains a UNIQUE root of H(., t_pt) = h
    for every h in h_iv; since both s_left(t_pt; h) and s_right(t_pt; h) lie in U,
    they are identical!
    """
    u_base = iv_hull(s_left, s_right)
    w_u = iv_width(u_base)
    scale_floor = hi(iv_pt(max(iv_mag(u_base), mp.mpf(1))) * iv_rat(Fraction(1, 10 ** 40)))

    def try_box(u_box, c_pt):
        if not iv_pos(u_box):
            return False
        assert iv_subset(s_left, u_box) and iv_subset(s_right, u_box)
        df = h_chart.eval_s_jet1(u_box, t_pt_iv)[1]
        if outer and not iv_pos(df):
            return False
        if (not outer) and not iv_neg(df):
            return False
        assert lo(u_box) <= c_pt <= hi(u_box)
        fc = h_chart.eval_s_jet1(iv_pt(c_pt), t_pt_iv)[0] - h_iv
        n_iv = iv_pt(c_pt) - fc / df
        return iv_strict_subset(n_iv, u_box)

    # Fast path: try u_base directly with midpoint before any scalar polishing
    if try_box(u_base, iv_mid(u_base)):
        return u_base

    # Fallback: polish an untrusted center point c_guess inside u_base and try mild outward pads
    hm = iv_mid(h_iv)
    c_guess = iv_mid(u_base)
    for _ in range(8):
        fv, dfv, _ = h_chart.eval_s_jet1(iv_pt(c_guess), t_pt_iv)
        dfm = iv_mid(dfv)
        if abs(dfm) < mp.mpf("1e-30"):
            break
        step = (iv_mid(fv) - hm) / dfm
        c_next = c_guess - step
        if lo(u_base) <= c_next <= hi(u_base):
            c_guess = c_next
        else:
            break
        if abs(step) < mp.mpf("1e-70"):
            break

    for pf in [Fraction(0), Fraction(1, 64), Fraction(1, 16), Fraction(1, 4), Fraction(1), Fraction(4)]:
        if pf == 0:
            u_box = u_base
        else:
            pad_r = max(hi(iv_pt(w_u) * iv_rat(pf)), scale_floor)
            u_box = iv_pad_box(u_base, pad_r)
        c = c_guess if (lo(u_box) <= c_guess <= hi(u_box)) else iv_mid(u_box)
        if try_box(u_box, c):
            return u_box
    raise AssertionError(f"Failed rigorous 1D chart gluing ({label}): left={s_left}, right={s_right}")


def enclose_s_on_panel(h_chart, h_iv, t0_q, t1_q, s_hint, outer):
    """
    Certify unique C^omega root branch s(t; h) on exact rational panel [t0_q, t1_q]:
      - Strict interior Interval Newton contraction N(S_mid) subset int(S_mid) at tm_q.
      - Strict interior Interval Newton contraction N(S_box) subset int(S_box) over [t0_q, t1_q].
      - Strict positivity S_box > 0 and strict sign of dH/ds(S_box, [t0_q, t1_q]).
    """
    t0_iv = iv_rat(t0_q)
    t1_iv = iv_rat(t1_q)
    t_box = iv_pair(lo(t0_iv), hi(t1_iv))
    tm_q = (t0_q + t1_q) / 2
    tm_iv = iv_rat(tm_q)
    hm = iv_mid(h_iv)

    # Untrusted scalar Newton polish for center hint sm
    sm = mp.mpf(s_hint)
    for _ in range(16):
        fv, dfv, _ = h_chart.eval_s_jet1(iv_pt(sm), tm_iv)
        f = iv_mid(fv) - hm
        df = iv_mid(dfv)
        if abs(df) < mp.mpf("1e-30"):
            return None
        step = f / df
        sm = sm - step
        if abs(step) < mp.mpf("1e-70"):
            break

    # Rigorous Interval Newton for s(tm_q; h_iv) with strict interior contraction
    _, hs_m, ht_m = h_chart.eval_s_jet1(iv_pt(sm), tm_iv)
    if iv_contains_zero(hs_m):
        return None
    rad_h = hi(iv_pt(iv_width(h_iv)) / iv_pt(iv_mig(hs_m)))
    rad_init = max(hi(iv_pt(rad_h) * iv_pt(2)), mp.mpf("1e-65"))
    s_mid_iv = iv_from_center_radius(sm, rad_init)
    verified_mid = False
    for _ in range(10):
        c = iv_mid(s_mid_iv)
        fc = h_chart.eval_s_jet1(iv_pt(c), tm_iv)[0] - h_iv
        df = h_chart.eval_s_jet1(s_mid_iv, tm_iv)[1]
        if iv_contains_zero(df):
            return None
        if outer and not iv_pos(df):
            return None
        if (not outer) and not iv_neg(df):
            return None
        n_iv = iv_pt(c) - fc / df
        if iv_strict_subset(n_iv, s_mid_iv) and iv_pos(s_mid_iv):
            s_mid_iv = n_iv
            verified_mid = True
            # Optional single refinement step preserving strict contraction
            c2 = iv_mid(s_mid_iv)
            fc2 = h_chart.eval_s_jet1(iv_pt(c2), tm_iv)[0] - h_iv
            df2 = h_chart.eval_s_jet1(s_mid_iv, tm_iv)[1]
            if not iv_contains_zero(df2):
                n2 = iv_pt(c2) - fc2 / df2
                if iv_strict_subset(n2, s_mid_iv) and iv_pos(n2):
                    s_mid_iv = n2
            break
        w_next = hi(iv_pt(max(iv_width(s_mid_iv), iv_width(n_iv))) * iv_pt(2))
        s_mid_iv = iv_from_center_radius(c, w_next)
    if not verified_mid:
        return None

    # Rigorous Interval Newton for s([t0_q, t1_q]; h_iv) with strict interior contraction
    w_t = iv_width(t_box)
    slope_est = hi(iv_pt(iv_mag(ht_m)) / iv_pt(iv_mig(hs_m)))
    r_box_init = max(
        hi((iv_pt(slope_est) * iv_pt(w_t) + iv_pt(iv_width(s_mid_iv))) * iv_pt(2)),
        mp.mpf("1e-70"),
    )
    s_box = iv_from_center_radius(iv_mid(s_mid_iv), r_box_init)
    verified_box = False
    min_hs = mp.mpf(0)
    for _ in range(10):
        c = iv_mid(s_box)
        fc = h_chart.eval_s_jet1(iv_pt(c), t_box)[0] - h_iv
        df = h_chart.eval_s_jet1(s_box, t_box)[1]
        if iv_contains_zero(df):
            return None
        if outer and not iv_pos(df):
            return None
        if (not outer) and not iv_neg(df):
            return None
        n_iv = iv_pt(c) - fc / df
        if iv_strict_subset(n_iv, s_box) and iv_pos(s_box):
            s_box = n_iv
            df_tight = h_chart.eval_s_jet1(s_box, t_box)[1]
            if outer and not iv_pos(df_tight):
                return None
            if (not outer) and not iv_neg(df_tight):
                return None
            min_hs = iv_mig(df_tight)
            verified_box = True
            break
        w_next = hi(iv_pt(max(iv_width(s_box), iv_width(n_iv))) * iv_pt(2))
        s_box = iv_from_center_radius(c, w_next)
    if not verified_box:
        return None
    return s_mid_iv, s_box, min_hs


def certify_rotation_taylor(
    h_charts, q_charts, H_iv, h_iv, outer, n_per_chart, rtol_v, rtol_d,
    D=D_TAYLOR, need_val=True, need_deriv=True
):
    """
    Certify rotation branch across all 4 rational arctan charts with:
      - Exact Fraction panel partition of [-1, 1] per chart
      - Strict interior Interval Newton contraction + strict sign of H_s on every panel
      - Exhaustive adjacent-panel gluing at EVERY interior panel boundary
      - Exhaustive 4-chart gluing at all 4 seams t = +1 <-> t = -1 -> global 2*pi-periodicity
      - Degree-D Taylor-jet quadrature with outward-rounded Lagrange remainder
    """
    total_val = iv_pt(0)
    total_deriv = iv_pt(0)
    min_abs_hr = None
    r_min = None
    r_max = None
    panels = 0
    hm_f = float(iv_mid(h_iv))
    half_iv = iv_rat(Fraction(1, 2))
    chart_panels = [[] for _ in range(4)]

    for chart in range(4):
        hc = h_charts[chart]
        qc = q_charts[chart]
        stack = []
        for i in range(n_per_chart):
            t0_q = Fraction(-1) + Fraction(2 * i, n_per_chart)
            t1_q = Fraction(1) if i + 1 == n_per_chart else Fraction(-1) + Fraction(2 * (i + 1), n_per_chart)
            stack.append((t0_q, t1_q))

        while stack:
            t0_q, t1_q = stack.pop()
            panels += 1
            assert panels <= 20000, "Too many panels in rotation integrator"
            t0_iv = iv_rat(t0_q)
            t1_iv = iv_rat(t1_q)
            t_box = iv_pair(lo(t0_iv), hi(t1_iv))
            tm_q = (t0_q + t1_q) / 2
            tm_iv = iv_rat(tm_q)

            # Untrusted float seed proposal for s(tm_q; h_iv)
            tm_f = float(tm_q)
            th_f = chart * (0.5 * math.pi) + math.atan(tm_f)
            r_f = find_branch_radius_f(H_iv, th_f, hm_f, outer)
            s_hint = r_f / math.sqrt(1.0 + tm_f * tm_f)

            enc = enclose_s_on_panel(hc, h_iv, t0_q, t1_q, s_hint, outer)
            if enc is None:
                assert (t1_q - t0_q) > Fraction(1, 10 ** 7), "Failed to enclose s on tiny panel"
                stack.append((t0_q, tm_q))
                stack.append((tm_q, t1_q))
                continue
            s_mid_iv, s_box, hs_min = enc

            if need_val or need_deriv:
                mid_j = compute_chart_jets(hc, qc, tm_iv, s_mid_iv, D, need_val, need_deriv)
                box_j = compute_chart_jets(hc, qc, t_box, s_box, D, need_val, need_deriv)
                if mid_j is None or box_j is None:
                    assert (t1_q - t0_q) > Fraction(1, 10 ** 7), "Failed chart jets on tiny panel"
                    stack.append((t0_q, tm_q))
                    stack.append((tm_q, t1_q))
                    continue
                hs_m, q_m, qs_m = mid_j
                hs_b, q_b, qs_b = box_j
                d_m = jet_div(qs_m, hs_m, D) if need_deriv else None
                d_b = jet_div(qs_b, hs_b, D) if need_deriv else None
                if need_deriv and (d_m is None or d_b is None):
                    assert (t1_q - t0_q) > Fraction(1, 10 ** 7), "Failed jet_div on tiny panel"
                    stack.append((t0_q, tm_q))
                    stack.append((tm_q, t1_q))
                    continue

                rho = (t1_iv - t0_iv) * half_iv
                rho2 = rho * rho
                rpow = rho
                pan_v = iv_pt(0)
                pan_d = iv_pt(0)
                for m in range(D // 2):
                    k = 2 * m
                    wt = (iv_pt(2) * rpow) / iv_pt(k + 1)
                    if need_val:
                        pan_v = pan_v + wt * q_m[k]
                    if need_deriv:
                        pan_d = pan_d + wt * d_m[k]
                    rpow = rpow * rho2
                rem_wt = (iv_pt(2) * rpow) / iv_pt(D + 1)
                rem_v = rem_wt * q_b[D] if need_val else iv_pt(0)
                rem_d = rem_wt * d_b[D] if need_deriv else iv_pt(0)

                if (
                    (need_val and iv_width(rem_v) > rtol_v)
                    or (need_deriv and iv_width(rem_d) > rtol_d)
                ) and (t1_q - t0_q) > Fraction(1, 10 ** 6):
                    stack.append((t0_q, tm_q))
                    stack.append((tm_q, t1_q))
                    continue

                if need_val:
                    total_val = total_val + pan_v + rem_v
                if need_deriv:
                    total_deriv = total_deriv + pan_d + rem_d

            chart_panels[chart].append((t0_q, t1_q, s_box))

            sec_t = iv.sqrt(iv_pt(1) + t_box * t_box)
            hr_min = lo(iv_pt(hs_min) / sec_t)
            min_abs_hr = hr_min if min_abs_hr is None else min(min_abs_hr, hr_min)
            r_box = s_box * sec_t
            r_min = lo(r_box) if r_min is None else min(r_min, lo(r_box))
            r_max = hi(r_box) if r_max is None else max(r_max, hi(r_box))

    # Obligation 1: Exact gap-free tiling + adjacent-panel gluing on every chart
    panel_gluings = 0
    s_anchor_t0 = None
    for chart in range(4):
        plist = sorted(chart_panels[chart], key=lambda item: item[0])
        chart_panels[chart] = plist
        assert len(plist) >= 1
        assert plist[0][0] == Fraction(-1), f"Chart {chart} does not start at -1"
        assert plist[-1][1] == Fraction(1), f"Chart {chart} does not end at +1"
        for k in range(len(plist) - 1):
            t0_a, t1_a, s_a = plist[k]
            t0_b, t1_b, s_b = plist[k + 1]
            assert t1_a == t0_b, f"Gap between panels {k} and {k+1} on chart {chart}: {t1_a} != {t0_b}"
            verify_chart_gluing(h_charts[chart], h_iv, iv_rat(t1_a), s_a, s_b, outer, f"c{chart}:p{k}")
            panel_gluings += 1
            if chart == 0 and t1_a == Fraction(0):
                s_anchor_t0 = iv_hull(s_a, s_b)
        if chart == 0 and s_anchor_t0 is None:
            for t0_a, t1_a, s_a in plist:
                if t0_a <= Fraction(0) <= t1_a:
                    s_anchor_t0 = s_a
                    break
    assert s_anchor_t0 is not None, "Missing chart-0 t=0 anchor panel"

    # Obligation 1: Inter-chart 4-seam gluing (global 2*pi-periodicity on S^1)
    for chart in range(4):
        nxt = (chart + 1) % 4
        s_end = chart_panels[chart][-1][2]
        s_beg = chart_panels[nxt][0][2]
        verify_chart_gluing(h_charts[chart], h_iv, iv_rat(Fraction(1)), s_end, s_beg, outer, f"seam{chart}->{nxt}(+1)")
        verify_chart_gluing(h_charts[nxt], h_iv, iv_rat(Fraction(-1)), s_end, s_beg, outer, f"seam{chart}->{nxt}(-1)")

    return {
        "val": total_val,
        "deriv": total_deriv,
        "min_abs_hr": min_abs_hr,
        "r_min": r_min,
        "r_max": r_max,
        "panels": panels,
        "panel_gluings": panel_gluings,
        "s_anchor_t0": s_anchor_t0,
    }


def bound_rot_tube(H_iv, P_iv, r_lo, r_hi, n_theta=64):
    """Outward-rounded polar bounds [M_P, M_Pr, M_Prr, M_Hr, M_Hrr] on [r_lo, r_hi] x [0, 2*pi]."""
    r_box = iv_pair(r_lo, r_hi)
    two_pi = iv_pt(2) * iv.pi
    n_iv = iv_pt(n_theta)
    b = [mp.mpf(0)] * 5
    for i in range(n_theta):
        t0 = lo((two_pi * iv_pt(i)) / n_iv)
        t1 = hi(two_pi) if i + 1 == n_theta else hi((two_pi * iv_pt(i + 1)) / n_iv)
        th = iv_pair(t0, t1)
        jh = H_iv.eval_polar_jet(r_box, th)
        jp = P_iv.eval_polar_jet(r_box, th)
        vals = [iv_mag(jp[0]), iv_mag(jp[1]), iv_mag(jp[2]), iv_mag(jh[1]), iv_mag(jh[2])]
        for k in range(5):
            if vals[k] > b[k]:
                b[k] = vals[k]
    return b


def verify_rotation_cycle(w, b, h_charts, q_charts, H_iv, P_iv, gamma_q):
    cid = b["id"]
    kind = b["kind"]
    outer = kind != "inner_rotation"
    h_lo_q = Fraction(b["h_lo"])
    h_hi_q = Fraction(b["h_hi"])
    h_mid_q = (h_lo_q + h_hi_q) / 2
    h_lo_iv = iv_rat(h_lo_q)
    h_hi_iv = iv_rat(h_hi_q)
    h_mid_iv = iv_rat(h_mid_q)
    h_br_iv = iv_pair(lo(h_lo_iv), hi(h_hi_iv))

    bq = b["budget_q"]
    eps_lb = hi(iv_rat(Fraction(bq["eps_c0_lb"])))
    del_lb = hi(iv_rat(Fraction(bq["delta_c1_lb"])))
    c0_ub = lo(iv_rat(Fraction(bq["c_rem_0_ub"])))
    c1_ub = lo(iv_rat(Fraction(bq["c_rem_1_ub"])))
    gt_lb = hi(iv_rat(Fraction(bq["gamma_tube_lb"])))
    gamma_iv = iv_rat(gamma_q)

    n_ch = 16 if kind == "far_outer_rotation" else 32
    # Refinement tolerances only (soundness does not depend on rtol)
    rtol_v = max(min(hi(iv_pt(eps_lb) * iv_rat(Fraction(1, 1000))), mp.mpf("1e-18")), mp.mpf("1e-40"))
    rtol_d = max(min(hi(iv_pt(del_lb) * iv_rat(Fraction(1, 1000))), mp.mpf("1e-14")), mp.mpf("1e-34"))
    big_tol = mp.mpf("1e20")

    c_lo = certify_rotation_taylor(h_charts, q_charts, H_iv, h_lo_iv, outer, n_ch, rtol_v, big_tol, need_val=True, need_deriv=False)
    c_hi = certify_rotation_taylor(h_charts, q_charts, H_iv, h_hi_iv, outer, n_ch, rtol_v, big_tol, need_val=True, need_deriv=False)
    opp = (iv_neg(c_lo["val"]) and iv_pos(c_hi["val"])) or (iv_pos(c_lo["val"]) and iv_neg(c_hi["val"]))
    assert opp, f"Cycle #{cid} failed opposite sign: lo={c_lo['val']} hi={c_hi['val']}"
    eps_c0 = min(iv_mig(c_lo["val"]), iv_mig(c_hi["val"]))

    c_mid = certify_rotation_taylor(h_charts, q_charts, H_iv, h_mid_iv, outer, n_ch, big_tol, rtol_d, need_val=False, need_deriv=True)
    # Full-bracket global branch certification + panel & 4-chart gluing over [h_lo, h_hi]
    c_br = certify_rotation_taylor(h_charts, q_charts, H_iv, h_br_iv, outer, 128, big_tol, big_tol, need_val=False, need_deriv=False)

    # Glue point evaluations (h_lo, h_hi, h_mid) to the bracket-wide branch at (chart=0, t=0)
    t_zero_iv = iv_rat(Fraction(0))
    verify_chart_gluing(h_charts[0], h_lo_iv, t_zero_iv, c_lo["s_anchor_t0"], c_br["s_anchor_t0"], outer, f"#{cid}:lo-br")
    verify_chart_gluing(h_charts[0], h_hi_iv, t_zero_iv, c_hi["s_anchor_t0"], c_br["s_anchor_t0"], outer, f"#{cid}:hi-br")
    verify_chart_gluing(h_charts[0], h_mid_iv, t_zero_iv, c_mid["s_anchor_t0"], c_br["s_anchor_t0"], outer, f"#{cid}:mid-br")

    m_hr_base = c_br["min_abs_hr"]
    r_min_all = c_br["r_min"]
    r_max_all = c_br["r_max"]

    # Rigorous Gronwall tube bounds (100% outward-rounded iv arithmetic)
    two_pi_iv = iv_pt(2) * iv.pi
    two_pi2_iv = two_pi_iv * iv.pi
    eight_pi2_iv = iv_pt(4) * two_pi2_iv
    half_iv = iv_rat(Fraction(1, 2))
    qtr_iv = iv_rat(Fraction(1, 4))

    m_hr_safe = lo(iv_pt(m_hr_base) * half_iv)
    r_pad = min(lo(iv_rat(Fraction(1, 20))), lo(iv_pt(r_min_all) * qtr_iv))
    r_tube_lo = max(lo(iv_pt(r_min_all) - iv_pt(r_pad)), hi(iv_rat(Fraction(1, 100))))
    r_tube_hi = hi(iv_pt(r_max_all) + iv_pt(r_pad))
    m_p, m_pr, m_prr, _, m_hrr = bound_rot_tube(H_iv, P_iv, r_tube_lo, r_tube_hi, 64)

    m_hr_safe_iv = iv_pt(m_hr_safe)
    m_hrr_iv = iv_pt(m_hrr)
    m_p_iv = iv_pt(m_p)
    m_pr_iv = iv_pt(m_pr)
    m_prr_iv = iv_pt(m_prr)

    d1 = lo((m_hr_safe_iv * m_hr_safe_iv) / (iv_pt(2) * iv_pt(max(m_hrr, mp.mpf(1)))))
    d2 = lo(iv_pt(r_pad) * m_hr_safe_iv)
    delta_h = min(d1, d2)
    eps_floor = hi(iv_rat(Fraction(1, 10 ** 20)))
    g_tube_1 = lo(iv_pt(delta_h) / (two_pi_iv * iv_pt(max(m_p, eps_floor))))

    m_gh = hi(m_pr_iv / m_hr_safe_iv)
    m_gh_iv = iv_pt(m_gh)
    m_ghh = hi(
        m_prr_iv / (m_hr_safe_iv * m_hr_safe_iv)
        + (m_pr_iv * m_hrr_iv) / (m_hr_safe_iv * m_hr_safe_iv * m_hr_safe_iv)
    )
    m_ghh_iv = iv_pt(m_ghh)

    # Bracket-wide C1 hyperbolicity via MVT
    b2_mvt = hi(two_pi_iv * m_ghh_iv)
    half_w = hi((iv_pt(hi(h_br_iv)) - iv_pt(lo(h_br_iv))) * half_iv)
    mvt_rad = hi(iv_pt(b2_mvt) * iv_pt(half_w))
    deriv_bracket = c_mid["deriv"] + iv_pair(-mvt_rad, mvt_rad)
    assert not iv_contains_zero(deriv_bracket), f"Cycle #{cid} failed C1 hyperbolicity: {deriv_bracket}"
    delta_c1 = iv_mig(deriv_bracket)

    g_tube_2 = lo(half_iv / (two_pi_iv * iv_pt(max(m_gh, eps_floor))))
    gamma_tube = min(g_tube_1, g_tube_2)

    c_rem_0 = hi(two_pi2_iv * m_p_iv * m_gh_iv)
    c_rem_1 = hi(eight_pi2_iv * m_gh_iv * m_gh_iv + two_pi2_iv * m_p_iv * m_ghh_iv)

    # Verify strict transfer inequalities at gamma = 10^-41 AND exact Lean budget match
    assert hi(iv_pt(c_rem_0) * gamma_iv * iv_pt(10)) < eps_c0, f"Cycle #{cid} C0 transfer failed"
    assert hi(iv_pt(c_rem_1) * gamma_iv * iv_pt(10)) < delta_c1, f"Cycle #{cid} C1 transfer failed"
    assert hi(gamma_iv) <= gamma_tube, f"Cycle #{cid} tube bound failed"

    assert eps_c0 >= eps_lb, f"Cycle #{cid}: eps_c0={float(eps_c0):.4e} < Lean lb {float(eps_lb):.4e}"
    assert delta_c1 >= del_lb, f"Cycle #{cid}: delta_c1={float(delta_c1):.4e} < Lean lb {float(del_lb):.4e}"
    assert c_rem_0 <= c0_ub, f"Cycle #{cid}: c_rem_0={float(c_rem_0):.4e} > Lean ub {float(c0_ub):.4e}"
    assert c_rem_1 <= c1_ub, f"Cycle #{cid}: c_rem_1={float(c_rem_1):.4e} > Lean ub {float(c1_ub):.4e}"
    assert gamma_tube >= gt_lb, f"Cycle #{cid}: gamma_tube={float(gamma_tube):.4e} < Lean lb {float(gt_lb):.4e}"

    panels = c_lo["panels"] + c_hi["panels"] + c_mid["panels"] + c_br["panels"]
    gluings = c_lo["panel_gluings"] + c_hi["panel_gluings"] + c_mid["panel_gluings"] + c_br["panel_gluings"]
    print(
        f"  [PASS] #{cid:02d} {kind:18s} | eps={float(eps_c0):.3e} del'={float(delta_c1):.3e} | "
        f"C0={float(c_rem_0):.2e} C1={float(c_rem_1):.2e} | panels={panels} glued={gluings}+4seams"
    )
    dh_act = two_pi_iv * gamma_iv * m_p_iv
    h_tube_lo = lo(h_lo_iv - dh_act)
    h_tube_hi = hi(h_hi_iv + dh_act)
    return {"id": cid, "kind": kind, "h_lo": h_tube_lo, "h_hi": h_tube_hi, "hr_sign": 1 if outer else -1}


# ---------------------------------------------------------------------------
# 3. Single-Well Oscillation Verifier (#20):
#    Parametrized 2D Krawczyk + Gluing + r-Caps + Time-Domain Gronwall/tau'(h)
# ---------------------------------------------------------------------------
def verify_2d_krawczyk_box(H_iv, h_iv, th_box, r_box):
    """
    Validate a candidate 2D box B = (th_box, r_box) via Parametrized 2D Krawczyk
    for G(r, th; h) = (H(r, th) - h, H_r(r, th)) = (0, 0) uniformly over h in h_iv:
      1. Build untrusted approximate preconditioner Y ~ DG(rc, tc)^{-1}.
      2. Evaluate K(B; h_iv) = x_c - Y G(x_c; h_iv) + (I - Y DG(B))(B - x_c) in iv.
      3. Certify strictly: K_r subset int(r_box), K_th subset int(th_box), AND
         ||I - Y DG(B)||_inf < 1.
    Returns (kt, kr, norm_inf) on success, or None.
    """
    rc = iv_mid(r_box)
    tc = iv_mid(th_box)
    _, hr0, hrr0, hth0, hrth0 = H_iv.eval_polar_jet(iv_pt(rc), iv_pt(tc))
    a, b, c, d = iv_mid(hr0), iv_mid(hth0), iv_mid(hrr0), iv_mid(hrth0)
    det = a * d - b * c
    if abs(det) < mp.mpf("1e-30"):
        return None
    y00, y01 = iv_pt(d / det), iv_pt(-b / det)
    y10, y11 = iv_pt(-c / det), iv_pt(a / det)

    fc0, fc1, _, _, _ = H_iv.eval_polar_jet(iv_pt(rc), iv_pt(tc))
    fc0 = fc0 - h_iv
    _, j00, j10, j01, j11 = H_iv.eval_polar_jet(r_box, th_box)
    m00 = iv_pt(1) - (y00 * j00 + y01 * j10)
    m01 = -(y00 * j01 + y01 * j11)
    m10 = -(y10 * j00 + y11 * j10)
    m11 = iv_pt(1) - (y10 * j01 + y11 * j11)
    norm_inf = max(
        hi(iv_pt(iv_mag(m00)) + iv_pt(iv_mag(m01))),
        hi(iv_pt(iv_mag(m10)) + iv_pt(iv_mag(m11))),
    )
    dr_b = r_box - iv_pt(rc)
    dt_b = th_box - iv_pt(tc)
    kr = iv_pt(rc) - (y00 * fc0 + y01 * fc1) + (m00 * dr_b + m01 * dt_b)
    kt = iv_pt(tc) - (y10 * fc0 + y11 * fc1) + (m10 * dr_b + m11 * dt_b)
    if iv_strict_subset(kr, r_box) and iv_strict_subset(kt, th_box) and norm_inf < mp.mpf(1):
        return kt, kr, norm_inf
    return None


def enclose_turning_point_interval_h(H_iv, h_iv, th_hint, r_hint=1.15):
    """
    Rigorous Parametrized 2D Krawczyk enclosure of (theta(h), r(h)) solving
    H(r, theta) = h, H_r(r, theta) = 0 simultaneously for EVERY h in the full
    energy interval h_iv (NO endpoint-hull shortcut!).
    Certifies strict interior containment K(B; h_iv) subset int(B) AND
    ||I - Y DG(B)||_inf < 1.
    """
    r = mp.mpf(r_hint)
    th = mp.mpf(th_hint)
    hm = iv_mid(h_iv)
    for _ in range(20):
        f, hr, hrr, hth, hrth = H_iv.eval_polar_jet(iv_pt(r), iv_pt(th))
        f0 = iv_mid(f) - hm
        f1 = iv_mid(hr)
        a, b, c, d = iv_mid(hr), iv_mid(hth), iv_mid(hrr), iv_mid(hrth)
        det = a * d - b * c
        dr = (d * f0 - b * f1) / det
        dt = (-c * f0 + a * f1) / det
        r -= dr
        th -= dt
        if abs(dr) + abs(dt) < mp.mpf("1e-30"):
            break

    _, hr0, hrr0, hth0, hrth0 = H_iv.eval_polar_jet(iv_pt(r), iv_pt(th))
    a, b, c, d = iv_mid(hr0), iv_mid(hth0), iv_mid(hrr0), iv_mid(hrth0)
    det = a * d - b * c
    y00_m, y10_m = iv_pt(d / det), iv_pt(-c / det)

    hw = hi(iv_pt(iv_width(h_iv)) * iv_rat(Fraction(1, 2)))
    rad_r = max(hi(iv_pt(iv_mag(y00_m)) * iv_pt(hw) * iv_pt(4)), mp.mpf("1e-26"))
    rad_t = max(hi(iv_pt(iv_mag(y10_m)) * iv_pt(hw) * iv_pt(4)), mp.mpf("1e-26"))
    r_box = iv_from_center_radius(r, rad_r)
    th_box = iv_from_center_radius(th, rad_t)

    for _ in range(12):
        res = verify_2d_krawczyk_box(H_iv, h_iv, th_box, r_box)
        if res is not None:
            kt, kr, _ = res
            return kt, kr
        rad_r = hi(iv_pt(rad_r) * iv_pt(2))
        rad_t = hi(iv_pt(rad_t) * iv_pt(2))
        r_box = iv_from_center_radius(r, rad_r)
        th_box = iv_from_center_radius(th, rad_t)
    raise AssertionError("Failed Parametrized 2D Krawczyk turning-point enclosure")


def verify_2d_turning_point_gluing(H_iv, h_pt_iv, th_a, r_a, th_b, r_b, label="tp_glue"):
    """
    Certify at an energy interface h = h_pt_iv that two 2D turning-point boxes
    (th_a, r_a) and (th_b, r_b) lie inside a single 2D Krawczyk uniqueness box U
    satisfying K(U; h_pt) subset int(U) and ||I - Y DG(U)||_inf < 1 -> unique match!
    """
    u_th0 = iv_hull(th_a, th_b)
    u_r0 = iv_hull(r_a, r_b)
    wt = iv_width(u_th0)
    wr = iv_width(u_r0)
    floor_r = mp.mpf("1e-26")
    for pf in [Fraction(0), Fraction(1, 16), Fraction(1, 4), Fraction(1), Fraction(4)]:
        if pf == 0:
            u_th, u_r = u_th0, u_r0
        else:
            u_th = iv_pad_box(u_th0, max(hi(iv_pt(wt) * iv_rat(pf)), floor_r))
            u_r = iv_pad_box(u_r0, max(hi(iv_pt(wr) * iv_rat(pf)), floor_r))
        assert iv_subset(th_a, u_th) and iv_subset(th_b, u_th)
        assert iv_subset(r_a, u_r) and iv_subset(r_b, u_r)
        if verify_2d_krawczyk_box(H_iv, h_pt_iv, u_th, u_r) is not None:
            return u_th, u_r
    raise AssertionError(f"Failed 2D turning-point gluing ({label})")


def verify_polar_r_gluing(H_iv, h_iv, th_pt_iv, r_left, r_right, outer, label="osc_r_glue"):
    """
    Certify at theta = th_pt_iv that two adjacent polar radial branch enclosures
    r_left and r_right lie in a single strictly monotone contracting uniqueness box U.
    """
    u_base = iv_hull(r_left, r_right)
    w_u = iv_width(u_base)
    floor_r = mp.mpf("1e-26")

    def try_box(u_box, c_pt):
        if not iv_pos(u_box):
            return False
        assert iv_subset(r_left, u_box) and iv_subset(r_right, u_box)
        df = H_iv.eval_polar_jet(u_box, th_pt_iv)[1]
        if outer and not iv_pos(df):
            return False
        if (not outer) and not iv_neg(df):
            return False
        assert lo(u_box) <= c_pt <= hi(u_box)
        fc = H_iv.eval_polar_jet(iv_pt(c_pt), th_pt_iv)[0] - h_iv
        n_iv = iv_pt(c_pt) - fc / df
        return iv_strict_subset(n_iv, u_box)

    if try_box(u_base, iv_mid(u_base)):
        return u_base

    hm = iv_mid(h_iv)
    c_guess = iv_mid(u_base)
    for _ in range(8):
        fv, hrv, _, _, _ = H_iv.eval_polar_jet(iv_pt(c_guess), th_pt_iv)
        dfm = iv_mid(hrv)
        if abs(dfm) < mp.mpf("1e-30"):
            break
        step = (iv_mid(fv) - hm) / dfm
        c_next = c_guess - step
        if lo(u_base) <= c_next <= hi(u_base):
            c_guess = c_next
        else:
            break
        if abs(step) < mp.mpf("1e-30"):
            break

    for pf in [Fraction(0), Fraction(1, 16), Fraction(1, 4), Fraction(1), Fraction(4)]:
        if pf == 0:
            u_box = u_base
        else:
            u_box = iv_pad_box(u_base, max(hi(iv_pt(w_u) * iv_rat(pf)), floor_r))
        c = c_guess if (lo(u_box) <= c_guess <= hi(u_box)) else iv_mid(u_box)
        if try_box(u_box, c):
            return u_box
    raise AssertionError(f"Failed polar radial branch gluing ({label})")


def enclose_r_branch_osc(H_iv, h_iv, th_iv, outer):
    """
    Certify unique C^omega polar branch r(th; h) on th_iv x h_iv via strict
    interior Interval Newton contraction N(R) subset int(R) with strict H_r sign.
    """
    tf = float(iv_mid(th_iv))
    hf = float(iv_mid(h_iv))
    ak = H_iv.eval_radial_f(tf)
    rs = 1.15
    for _ in range(25):
        hr = ak[1] + rs * (2 * ak[2] + rs * (3 * ak[3] + rs * 4 * ak[4]))
        hrr = 2 * ak[2] + rs * (6 * ak[3] + rs * 12 * ak[4])
        rs -= hr / hrr
    if outer:
        a, b = rs, 2.5
        for _ in range(55):
            m = 0.5 * (a + b)
            v = ak[0] + m * (ak[1] + m * (ak[2] + m * (ak[3] + m * ak[4])))
            if v < hf:
                a = m
            else:
                b = m
        rf = 0.5 * (a + b)
    else:
        a, b = 0.2, rs
        for _ in range(55):
            m = 0.5 * (a + b)
            v = ak[0] + m * (ak[1] + m * (ak[2] + m * (ak[3] + m * ak[4])))
            if v > hf:
                a = m
            else:
                b = m
        rf = 0.5 * (a + b)

    # Untrusted scalar midpoint polish
    tm = iv_mid(th_iv)
    hm = iv_mid(h_iv)
    rm = mp.mpf(rf)
    for _ in range(14):
        fv, hrv, _, _, _ = H_iv.eval_polar_jet(iv_pt(rm), iv_pt(tm))
        step = (iv_mid(fv) - hm) / iv_mid(hrv)
        rm = rm - step
        if abs(step) < mp.mpf("1e-28"):
            break

    _, hr_m, _, hth_m, _ = H_iv.eval_polar_jet(iv_pt(rm), iv_pt(tm))
    assert not iv_contains_zero(hr_m), f"H_r contains 0 at polished rm={float(rm)} th={tf}"
    slope = hi(iv_pt(iv_mag(hth_m)) / iv_pt(iv_mig(hr_m)))
    rad0 = max(
        hi((iv_pt(slope) * iv_pt(iv_width(th_iv)) + iv_pt(iv_width(h_iv)) / iv_pt(iv_mig(hr_m))) * iv_pt(2)),
        mp.mpf("1e-26"),
    )
    r_box = iv_from_center_radius(rm, rad0)
    for _ in range(16):
        c = iv_mid(r_box)
        f_cm = H_iv.eval_polar_jet(iv_pt(c), iv_pt(tm))[0]
        hth_c = H_iv.eval_polar_jet(iv_pt(c), th_iv)[3]
        fc = f_cm + hth_c * (th_iv - iv_pt(tm)) - h_iv
        df = H_iv.eval_polar_jet(r_box, th_iv)[1]
        if iv_contains_zero(df):
            r_box = iv_from_center_radius(rm, hi(iv_pt(iv_width(r_box)) * iv_rat(Fraction(1, 4))))
            continue
        if outer and not iv_pos(df):
            raise AssertionError("Outer branch H_r not positive")
        if (not outer) and not iv_neg(df):
            raise AssertionError("Inner branch H_r not negative")
        n_iv = iv_pt(c) - fc / df
        if iv_strict_subset(n_iv, r_box) and iv_pos(r_box):
            df_tight = H_iv.eval_polar_jet(n_iv, th_iv)[1]
            assert (iv_pos(df_tight) if outer else iv_neg(df_tight))
            return n_iv, df_tight
        w_next = hi(iv_pt(max(iv_width(r_box), iv_width(n_iv))) * iv_pt(2))
        r_box = iv_from_center_radius(c, w_next)
    raise AssertionError(f"Failed to enclose oscillation r branch at th={tf:.6f}")


def build_exact_cosine_grid_q(a_cut_q, b_cut_q, n_int):
    """
    Build a strictly increasing exact dyadic rational partition [a_cut_q, ..., b_cut_q].
    Float cosine grading is used ONLY as an untrusted node proposal snapped to exact Fraction.
    """
    af, bf = float(a_cut_q), float(b_cut_q)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid_q = [a_cut_q]
    for i in range(1, n_int):
        u = -0.5 * math.pi + math.pi * i / n_int
        p_q = snap_dyadic_frac(midf + halff * math.sin(u), bits=30)
        if p_q > grid_q[-1] and p_q < b_cut_q:
            grid_q.append(p_q)
    grid_q.append(b_cut_q)
    for k in range(len(grid_q) - 1):
        assert grid_q[k] < grid_q[k + 1]
    return grid_q


def choose_exact_cutpoints_q(tl_iv, tr_iv, delta_cut_q):
    """Choose exact dyadic rational cutpoints a_cut_q > hi(tl_iv) and b_cut_q < lo(tr_iv)."""
    a_hint = float(hi(tl_iv + iv_rat(delta_cut_q)))
    b_hint = float(lo(tr_iv - iv_rat(delta_cut_q)))
    a_cut_q = snap_dyadic_frac(a_hint, bits=30)
    b_cut_q = snap_dyadic_frac(b_hint, bits=30)
    step_q = Fraction(1, 1 << 24)
    while not (lo(iv_rat(a_cut_q)) > hi(tl_iv)):
        a_cut_q += step_q
    while not (hi(iv_rat(b_cut_q)) < lo(tr_iv)):
        b_cut_q -= step_q
    assert a_cut_q < b_cut_q
    return a_cut_q, b_cut_q


def enclose_osc_value(H_iv, P_iv, h_iv, tl_hint, tr_hint, delta_cut_q=Fraction(1, 20000), n_int=2048):
    """
    Rigorous enclosure of L(h) = int_{theta_L}^{theta_R} (P(r_+, th) - P(r_-, th)) dth
    with Parametrized 2D Krawczyk turning points, exact dyadic grid, and full
    panel-to-panel & end-cap radial branch gluing.
    """
    tl_iv, rl_iv = enclose_turning_point_interval_h(H_iv, h_iv, tl_hint)
    tr_iv, rr_iv = enclose_turning_point_interval_h(H_iv, h_iv, tr_hint)
    a_cut_q, b_cut_q = choose_exact_cutpoints_q(tl_iv, tr_iv, delta_cut_q)
    a_cut_iv = iv_rat(a_cut_q)
    b_cut_iv = iv_rat(b_cut_q)

    # Left cap: H_rr > 0, H_th < 0 => dr_+/dth > 0, dr_-/dth < 0, so r_-, r_+ in [r_-(a_cut), r_+(a_cut)]
    rp_a, _ = enclose_r_branch_osc(H_iv, h_iv, a_cut_iv, True)
    rm_a, _ = enclose_r_branch_osc(H_iv, h_iv, a_cut_iv, False)
    cap_l_th = iv_pair(lo(tl_iv), hi(a_cut_iv))
    r_cap_l = iv_hull(iv_hull(rl_iv, rm_a), rp_a)
    jh_l = H_iv.eval_polar_jet(r_cap_l, cap_l_th)
    assert iv_pos(jh_l[2]) and iv_neg(jh_l[3]), "Left cap monotonicity failed"
    jp_l = P_iv.eval_polar_jet(r_cap_l, cap_l_th)
    w_l = iv_pair(mp.mpf(0), hi(a_cut_iv - iv_pt(lo(tl_iv))))
    dr_l = iv_pair(mp.mpf(0), hi(iv_pt(hi(rp_a)) - iv_pt(lo(rm_a))))
    val_cap_l = w_l * dr_l * jp_l[1]

    # Right cap: H_rr > 0, H_th > 0 => dr_+/dth < 0, dr_-/dth > 0, so r_-, r_+ in [r_-(b_cut), r_+(b_cut)]
    rp_b, _ = enclose_r_branch_osc(H_iv, h_iv, b_cut_iv, True)
    rm_b, _ = enclose_r_branch_osc(H_iv, h_iv, b_cut_iv, False)
    cap_r_th = iv_pair(lo(b_cut_iv), hi(tr_iv))
    r_cap_r = iv_hull(iv_hull(rr_iv, rm_b), rp_b)
    jh_r = H_iv.eval_polar_jet(r_cap_r, cap_r_th)
    assert iv_pos(jh_r[2]) and iv_pos(jh_r[3]), "Right cap monotonicity failed"
    jp_r = P_iv.eval_polar_jet(r_cap_r, cap_r_th)
    w_r = iv_pair(mp.mpf(0), hi(iv_pt(hi(tr_iv)) - b_cut_iv))
    dr_r = iv_pair(mp.mpf(0), hi(iv_pt(hi(rp_b)) - iv_pt(lo(rm_b))))
    val_cap_r = w_r * dr_r * jp_r[1]

    grid_q = build_exact_cosine_grid_q(a_cut_q, b_cut_q, n_int)
    qtr_iv = iv_rat(Fraction(1, 4))
    total = val_cap_l + val_cap_r
    prev_rp = rp_a
    prev_rm = rm_a
    for idx, (t0_q, t1_q) in enumerate(zip(grid_q, grid_q[1:])):
        t0_iv = iv_rat(t0_q)
        t1_iv = iv_rat(t1_q)
        th_pan = iv_pair(lo(t0_iv), hi(t1_iv))
        tm_q = (t0_q + t1_q) / 2
        tm_iv = iv_rat(tm_q)
        w = t1_iv - t0_iv

        rp_m, hrp_m = enclose_r_branch_osc(H_iv, h_iv, tm_iv, True)
        rm_m, hrm_m = enclose_r_branch_osc(H_iv, h_iv, tm_iv, False)
        jp_pm = P_iv.eval_polar_jet(rp_m, tm_iv)
        jp_mm = P_iv.eval_polar_jet(rm_m, tm_iv)
        jh_pm = H_iv.eval_polar_jet(rp_m, tm_iv)
        jh_mm = H_iv.eval_polar_jet(rm_m, tm_iv)
        f_mid = jp_pm[0] - jp_mm[0]
        df_mid = (jp_pm[3] - jp_pm[1] * (jh_pm[3] / hrp_m)) - (jp_mm[3] - jp_mm[1] * (jh_mm[3] / hrm_m))

        rp_b_pan, hrp_b = enclose_r_branch_osc(H_iv, h_iv, th_pan, True)
        rm_b_pan, hrm_b = enclose_r_branch_osc(H_iv, h_iv, th_pan, False)

        # Glue previous interface (cap at idx=0, previous panel for idx>0) + midpoint consistency
        verify_polar_r_gluing(H_iv, h_iv, t0_iv, prev_rp, rp_b_pan, True, f"val+:{idx}")
        verify_polar_r_gluing(H_iv, h_iv, t0_iv, prev_rm, rm_b_pan, False, f"val-:{idx}")
        if not iv_subset(rp_m, rp_b_pan):
            verify_polar_r_gluing(H_iv, h_iv, tm_iv, rp_m, rp_b_pan, True, f"valm+:{idx}")
        if not iv_subset(rm_m, rm_b_pan):
            verify_polar_r_gluing(H_iv, h_iv, tm_iv, rm_m, rm_b_pan, False, f"valm-:{idx}")
        prev_rp, prev_rm = rp_b_pan, rm_b_pan

        jp_pb = P_iv.eval_polar_jet(rp_b_pan, th_pan)
        jp_mb = P_iv.eval_polar_jet(rm_b_pan, th_pan)
        jh_pb = H_iv.eval_polar_jet(rp_b_pan, th_pan)
        jh_mb = H_iv.eval_polar_jet(rm_b_pan, th_pan)
        df_box = (jp_pb[3] - jp_pb[1] * (jh_pb[3] / hrp_b)) - (jp_mb[3] - jp_mb[1] * (jh_mb[3] / hrm_b))

        err_rad = hi((w * w * qtr_iv) * iv_pt(iv_mag(df_box - df_mid)))
        total = total + w * f_mid + iv_pair(-err_rad, err_rad)

    # Glue last interior panel to right end cap at b_cut_q
    verify_polar_r_gluing(H_iv, h_iv, b_cut_iv, prev_rp, rp_b, True, "val+:rcap")
    verify_polar_r_gluing(H_iv, h_iv, b_cut_iv, prev_rm, rm_b, False, "val-:rcap")
    return total, tl_iv, rl_iv, tr_iv, rr_iv


def enclose_osc_deriv_wide(H_iv, P_iv, h_iv, tl_hint, tr_hint, delta_cut_q=Fraction(1, 500), n_int=1024):
    """
    Rigorous enclosure of L'(h_iv) over a FULL energy sub-interval h_iv = [h_a, h_b]:
      - Parametrized 2D Krawczyk turning-point enclosures directly over h_iv (NO endpoint-hull!).
      - Singularity-free r-variable end caps with exact convexity/monotonicity certification.
      - Exact dyadic rational interior grid with full panel-to-panel & cap gluing on r_+ and r_-.
    """
    tl_iv, rl_iv = enclose_turning_point_interval_h(H_iv, h_iv, tl_hint)
    tr_iv, rr_iv = enclose_turning_point_interval_h(H_iv, h_iv, tr_hint)
    a_cut_q, b_cut_q = choose_exact_cutpoints_q(tl_iv, tr_iv, delta_cut_q)
    a_cut_iv = iv_rat(a_cut_q)
    b_cut_iv = iv_rat(b_cut_q)

    # Left cap: int_{r_-(a_cut)}^{r_+(a_cut)} (P_r / |H_theta|) dr
    rp_a, _ = enclose_r_branch_osc(H_iv, h_iv, a_cut_iv, True)
    rm_a, _ = enclose_r_branch_osc(H_iv, h_iv, a_cut_iv, False)
    cap_l_th = iv_pair(lo(tl_iv), hi(a_cut_iv))
    r_cap_l = iv_hull(iv_hull(rl_iv, rm_a), rp_a)
    jh_l = H_iv.eval_polar_jet(r_cap_l, cap_l_th)
    jp_l = P_iv.eval_polar_jet(r_cap_l, cap_l_th)
    assert iv_pos(jh_l[2]) and iv_neg(jh_l[3]), "Left cap H_rr > 0, H_th < 0 failed"
    d_cap_l = (rp_a - rm_a) * (jp_l[1] / iv_abs(jh_l[3]))

    # Right cap: int_{r_-(b_cut)}^{r_+(b_cut)} (P_r / |H_theta|) dr
    rp_b, _ = enclose_r_branch_osc(H_iv, h_iv, b_cut_iv, True)
    rm_b, _ = enclose_r_branch_osc(H_iv, h_iv, b_cut_iv, False)
    cap_r_th = iv_pair(lo(b_cut_iv), hi(tr_iv))
    r_cap_r = iv_hull(iv_hull(rr_iv, rm_b), rp_b)
    jh_r = H_iv.eval_polar_jet(r_cap_r, cap_r_th)
    jp_r = P_iv.eval_polar_jet(r_cap_r, cap_r_th)
    assert iv_pos(jh_r[2]) and iv_pos(jh_r[3]), "Right cap H_rr > 0, H_th > 0 failed"
    d_cap_r = (rp_b - rm_b) * (jp_r[1] / iv_abs(jh_r[3]))

    grid_q = build_exact_cosine_grid_q(a_cut_q, b_cut_q, n_int)
    total = d_cap_l + d_cap_r
    r_min_osc = min(lo(r_cap_l), lo(r_cap_r))
    r_max_osc = max(hi(r_cap_l), hi(r_cap_r))
    prev_rp = rp_a
    prev_rm = rm_a
    for idx, (t0_q, t1_q) in enumerate(zip(grid_q, grid_q[1:])):
        t0_iv = iv_rat(t0_q)
        t1_iv = iv_rat(t1_q)
        th_pan = iv_pair(lo(t0_iv), hi(t1_iv))
        w = t1_iv - t0_iv
        rp, hrp = enclose_r_branch_osc(H_iv, h_iv, th_pan, True)
        rm, hrm = enclose_r_branch_osc(H_iv, h_iv, th_pan, False)
        verify_polar_r_gluing(H_iv, h_iv, t0_iv, prev_rp, rp, True, f"der+:{idx}")
        verify_polar_r_gluing(H_iv, h_iv, t0_iv, prev_rm, rm, False, f"der-:{idx}")
        prev_rp, prev_rm = rp, rm
        r_min_osc = min(r_min_osc, lo(rm))
        r_max_osc = max(r_max_osc, hi(rp))
        prp = P_iv.eval_polar_jet(rp, th_pan)[1]
        prm = P_iv.eval_polar_jet(rm, th_pan)[1]
        total = total + (prp / hrp - prm / hrm) * w

    # Glue last interior panel to right end cap at b_cut_q
    verify_polar_r_gluing(H_iv, h_iv, b_cut_iv, prev_rp, rp_b, True, "der+:rcap")
    verify_polar_r_gluing(H_iv, h_iv, b_cut_iv, prev_rm, rm_b, False, "der-:rcap")
    return total, r_min_osc, r_max_osc, tl_iv, rl_iv, tr_iv, rr_iv


def bound_osc_c0_c1(
    H_q, Psi_q, r_box_lo, r_box_hi, th_box_lo, th_box_hi,
    r_win_lo, r_win_hi, m_hr_sec, rho_win, delta_tube, alpha_sec_lo,
    tau_min, tau_max
):
    """
    Complete, self-contained time-domain Gronwall, tube-invariance, 2D return-window
    transversality, first-return uniqueness, and variational C1 transfer with explicit
    perturbed return-time derivative tau_gamma'(h) bound (all in outward-rounded iv).
    """
    hx = poly_dx_q(H_q)
    hy = poly_dy_q(H_q)
    x_q = {(1, 0): Fraction(1)}
    y_q = {(0, 1): Fraction(1)}
    x0_1 = {k: -v for k, v in hy.items()}
    x0_2 = hx
    x1_1 = poly_mul_q(x_q, Psi_q)
    x1_2 = poly_mul_q(y_q, Psi_q)
    q_poly = poly_mul_q(Psi_q, poly_add_q(poly_mul_q(x_q, hx), poly_mul_q(y_q, hy)))

    x0_iv = [Poly2Iv(x0_1), Poly2Iv(x0_2)]
    dx0 = [Poly2Iv(poly_dx_q(x0_1)), Poly2Iv(poly_dy_q(x0_1)), Poly2Iv(poly_dx_q(x0_2)), Poly2Iv(poly_dy_q(x0_2))]
    d2x0 = [
        Poly2Iv(poly_dx_q(poly_dx_q(x0_1))),
        Poly2Iv(poly_dx_q(poly_dy_q(x0_1))),
        Poly2Iv(poly_dy_q(poly_dy_q(x0_1))),
        Poly2Iv(poly_dx_q(poly_dx_q(x0_2))),
        Poly2Iv(poly_dx_q(poly_dy_q(x0_2))),
        Poly2Iv(poly_dy_q(poly_dy_q(x0_2))),
    ]
    x1_iv = [Poly2Iv(x1_1), Poly2Iv(x1_2)]
    dx1 = [Poly2Iv(poly_dx_q(x1_1)), Poly2Iv(poly_dy_q(x1_1)), Poly2Iv(poly_dx_q(x1_2)), Poly2Iv(poly_dy_q(x1_2))]
    q_iv = Poly2Iv(q_poly)
    dq = [Poly2Iv(poly_dx_q(q_poly)), Poly2Iv(poly_dy_q(q_poly))]
    d2q = [Poly2Iv(poly_dx_q(poly_dx_q(q_poly))), Poly2Iv(poly_dx_q(poly_dy_q(q_poly))), Poly2Iv(poly_dy_q(poly_dy_q(q_poly)))]

    nr, nt = 8, 24
    r_lo_iv, r_hi_iv = iv_pt(r_box_lo), iv_pt(r_box_hi)
    th_lo_iv, th_hi_iv = iv_pt(th_box_lo), iv_pt(th_box_hi)
    dr_iv = (r_hi_iv - r_lo_iv) / iv_pt(nr)
    dt_iv = (th_hi_iv - th_lo_iv) / iv_pt(nt)
    m_x0 = l_x0 = m_d2x0 = m_x1 = l_x1 = m_q = l_q = m_d2q = mp.mpf(0)
    for ir in range(nr):
        ra = lo(r_lo_iv + iv_pt(ir) * dr_iv)
        rb = r_box_hi if ir + 1 == nr else hi(r_lo_iv + iv_pt(ir + 1) * dr_iv)
        rb_iv = iv_pair(ra, rb)
        for it in range(nt):
            ta = lo(th_lo_iv + iv_pt(it) * dt_iv)
            tb = th_box_hi if it + 1 == nt else hi(th_lo_iv + iv_pt(it + 1) * dt_iv)
            tb_iv = iv_pair(ta, tb)
            xb = rb_iv * iv.cos(tb_iv)
            yb = rb_iv * iv.sin(tb_iv)

            vx0 = hi(iv_pt(iv_mag(x0_iv[0].eval_xy(xb, yb))) + iv_pt(iv_mag(x0_iv[1].eval_xy(xb, yb))))
            m_x0 = max(m_x0, vx0)
            s_dx0 = sum((iv_pt(iv_mag(p.eval_xy(xb, yb))) ** 2 for p in dx0), iv_pt(0))
            l_x0 = max(l_x0, hi(iv.sqrt(s_dx0)))
            d2_0 = hi(
                iv_pt(iv_mag(d2x0[0].eval_xy(xb, yb)))
                + iv_pt(2) * iv_pt(iv_mag(d2x0[1].eval_xy(xb, yb)))
                + iv_pt(iv_mag(d2x0[2].eval_xy(xb, yb)))
                + iv_pt(iv_mag(d2x0[3].eval_xy(xb, yb)))
                + iv_pt(2) * iv_pt(iv_mag(d2x0[4].eval_xy(xb, yb)))
                + iv_pt(iv_mag(d2x0[5].eval_xy(xb, yb)))
            )
            m_d2x0 = max(m_d2x0, d2_0)

            vx1 = hi(iv_pt(iv_mag(x1_iv[0].eval_xy(xb, yb))) + iv_pt(iv_mag(x1_iv[1].eval_xy(xb, yb))))
            m_x1 = max(m_x1, vx1)
            s_dx1 = sum((iv_pt(iv_mag(p.eval_xy(xb, yb))) ** 2 for p in dx1), iv_pt(0))
            l_x1 = max(l_x1, hi(iv.sqrt(s_dx1)))

            m_q = max(m_q, iv_mag(q_iv.eval_xy(xb, yb)))
            gq = hi(iv.sqrt(iv_pt(iv_mag(dq[0].eval_xy(xb, yb))) ** 2 + iv_pt(iv_mag(dq[1].eval_xy(xb, yb))) ** 2))
            l_q = max(l_q, gq)
            hq = hi(
                iv_pt(iv_mag(d2q[0].eval_xy(xb, yb)))
                + iv_pt(2) * iv_pt(iv_mag(d2q[1].eval_xy(xb, yb)))
                + iv_pt(iv_mag(d2q[2].eval_xy(xb, yb)))
            )
            m_d2q = max(m_d2q, hq)

    assert l_x0 > 0 and m_x0 > 0 and m_x1 > 0 and l_x1 > 0

    # Uniform angular speed lower bound on return window W_sec (identical for X_0 and X_gamma!)
    omega_min = lo(iv_pt(m_hr_sec) / iv_pt(r_win_hi))
    assert omega_min > 0
    # Return-time window half-width delta_tau keeping Z_0([tau_0 - delta_tau, tau_0 + delta_tau])
    # in the inner half of B(Z_0(0, h), rho_win) subset W_sec, and strictly separated from t = 0
    delta_tau = min(
        lo(iv_pt(tau_max) * iv_rat(Fraction(5, 100))),
        lo(iv_pt(rho_win) / (iv_pt(2) * iv_pt(m_x0))),
    )
    assert delta_tau > 0
    assert delta_tau < lo(iv_pt(tau_min) * iv_rat(Fraction(1, 4))), "Return window overlaps t = 0"

    t_max = hi(iv_pt(tau_max) + iv_pt(delta_tau))
    e0_iv = iv.exp(iv_pt(l_x0) * iv_pt(t_max))
    e0 = hi(e0_iv)
    e0_m1 = hi(e0_iv - iv_pt(1))
    l_plus = hi(iv_pt(l_x0) + iv_pt(1))
    e1_iv = iv.exp(iv_pt(l_plus) * iv_pt(t_max))
    e1 = hi(e1_iv)
    e1_m1 = hi(e1_iv - iv_pt(1))

    # C0 trajectory & return-time Gronwall bounds
    k_z = hi((iv_pt(m_x1) / iv_pt(l_x0)) * iv_pt(e0_m1))
    denom_sec = lo(iv_pt(r_win_lo) * iv_pt(omega_min))
    assert denom_sec > 0
    k_tau = hi(iv_pt(k_z) / iv_pt(denom_sec))
    c_rem_0 = hi(iv_pt(tau_max) * iv_pt(l_q) * iv_pt(k_z) + iv_pt(m_q) * iv_pt(k_tau))

    # First-variational Gronwall bounds: W_0, W_gamma, and Delta W = W_gamma - W_0
    k_w0 = hi(iv_pt(e0) / iv_pt(m_hr_sec))
    k_wg = hi(iv_pt(e1) / iv_pt(m_hr_sec))
    k_w1 = hi(((iv_pt(m_d2x0) * iv_pt(k_z) + iv_pt(l_x1)) * iv_pt(k_w0) / iv_pt(l_plus)) * iv_pt(e1_m1))

    # Exact unperturbed & perturbed return-time derivative bounds |tau_0'(h)| and |tau_gamma'(h) - tau_0'(h)|
    k_tau0_p = hi(iv_pt(k_w0) / iv_pt(denom_sec))
    k_dz = hi((iv_pt(m_x0) + iv_pt(1)) * iv_pt(k_tau) + iv_pt(k_z))
    k_dw = hi(iv_pt(k_w1) + iv_pt(l_x0) * iv_pt(k_w0) * iv_pt(k_tau))
    r_win_lo_iv = iv_pt(r_win_lo)
    k_da = hi(iv_pt(k_dw) / r_win_lo_iv + (iv_pt(k_dz) * iv_pt(k_w0)) / (r_win_lo_iv * r_win_lo_iv))
    l_dth = hi(iv_pt(m_x0) / (r_win_lo_iv * r_win_lo_iv) + iv_pt(l_x0) / r_win_lo_iv)
    k_db = hi(iv_pt(l_dth) * iv_pt(k_dz))
    k_tau_p = hi((iv_pt(k_da) + iv_pt(k_tau0_p) * iv_pt(k_db)) / iv_pt(omega_min))

    # Complete 4-term C1 remainder bound (interior diff + end-interval + tau' diff + boundary integrand diff)
    term_int = iv_pt(tau_max) * (iv_pt(l_q) * iv_pt(k_w1) + iv_pt(m_d2q) * iv_pt(k_z) * iv_pt(k_w0))
    term_bdry = (
        iv_pt(k_tau) * iv_pt(l_q) * iv_pt(k_wg)
        + iv_pt(m_q) * iv_pt(k_tau_p)
        + iv_pt(l_q) * iv_pt(k_dz) * iv_pt(k_tau0_p)
    )
    c_rem_1 = hi(term_int + term_bdry)

    # All 5 tube-invariance, return-window, first-return, and variational validity bounds
    r_allow = min(delta_tube, lo(iv_pt(rho_win) * iv_rat(Fraction(1, 2))))
    g1 = lo(iv_pt(r_allow) / (iv_pt(2) * iv_pt(k_z)))
    g2 = lo(iv_pt(delta_tau) / (iv_pt(2) * iv_pt(k_tau)))
    g3 = lo(iv_rat(Fraction(1, 2)) / iv_pt(l_x1))
    g4 = lo(iv_rat(Fraction(1, 2)) / iv_pt(m_x1))
    ang_gap = min(alpha_sec_lo, lo(iv_pt(omega_min) * iv_pt(delta_tau)))
    g5 = lo((iv_pt(r_box_lo) * iv_pt(ang_gap)) / (iv_pt(2) * iv_pt(k_z)))
    gamma_tube = min(g1, g2, g3, g4, g5)
    return c_rem_0, c_rem_1, gamma_tube, m_q, t_max


def verify_oscillation_cycle(w, b, H_q, Psi_q, H_iv, P_iv, gamma_q):
    old_prec = iv.prec
    set_prec(128)
    H_iv = Poly2Iv(H_q)
    P_iv = Poly2Iv(build_p_radial_q(Psi_q))
    cid = b["id"]
    h_lo_q = Fraction(b["h_lo"])
    h_hi_q = Fraction(b["h_hi"])
    h_lo_iv = iv_rat(h_lo_q)
    h_hi_iv = iv_rat(h_hi_q)
    th_w_iv = iv_rat(Fraction(b["well_section_theta_q"]))
    hints = b["turning_hints"]

    # 1. C0 opposite-sign endpoint check with Parametrized 2D Krawczyk & interior/cap gluing
    l_lo, tl_lo, rl_lo, tr_lo, rr_lo = enclose_osc_value(
        H_iv, P_iv, h_lo_iv, hints["theta_l_lo"], hints["theta_r_lo"], Fraction(1, 20000), 2048
    )
    l_hi, tl_hi, rl_hi, tr_hi, rr_hi = enclose_osc_value(
        H_iv, P_iv, h_hi_iv, hints["theta_l_hi"], hints["theta_r_hi"], Fraction(1, 20000), 2048
    )
    assert iv_neg(l_lo) and iv_pos(l_hi), f"Oscillation #{cid} opposite sign failed: lo={l_lo} hi={l_hi}"
    eps_c0 = min(iv_mig(l_lo), iv_mig(l_hi))

    # 2. Bracket-wide C1 hyperbolicity L'([h_lo, h_hi]) across 8 exact rational sub-intervals
    #    with Parametrized 2D Krawczyk over each FULL sub-interval AND inter-sub-interval gluing!
    m_sub = 8
    d_hull = None
    r_osc_lo = None
    r_osc_hi = None
    th_osc_lo = None
    th_osc_hi = None
    sub_tp_l = []
    sub_tp_r = []
    for s in range(m_sub):
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * Fraction(s, m_sub)
        hb_q = h_hi_q if s + 1 == m_sub else h_lo_q + (h_hi_q - h_lo_q) * Fraction(s + 1, m_sub)
        sub_h = iv_pair(lo(iv_rat(ha_q)), hi(iv_rat(hb_q)))
        ds, rmin_s, rmax_s, tl_s, rl_s, tr_s, rr_s = enclose_osc_deriv_wide(
            H_iv, P_iv, sub_h, hints["theta_l_lo"], hints["theta_r_lo"], Fraction(1, 500), 1024
        )
        assert iv_pos(ds), f"Oscillation #{cid} sub {s} L' not positive: {ds}"
        d_hull = ds if d_hull is None else iv_hull(d_hull, ds)
        r_osc_lo = rmin_s if r_osc_lo is None else min(r_osc_lo, rmin_s)
        r_osc_hi = rmax_s if r_osc_hi is None else max(r_osc_hi, rmax_s)
        th_osc_lo = lo(tl_s) if th_osc_lo is None else min(th_osc_lo, lo(tl_s))
        th_osc_hi = hi(tr_s) if th_osc_hi is None else max(th_osc_hi, hi(tr_s))
        sub_tp_l.append((ha_q, hb_q, tl_s, rl_s))
        sub_tp_r.append((ha_q, hb_q, tr_s, rr_s))

    # Obligation 2: Glue turning-point curves across every energy interface h_m + endpoints
    verify_2d_turning_point_gluing(H_iv, h_lo_iv, tl_lo, rl_lo, sub_tp_l[0][2], sub_tp_l[0][3], "tpL:lo")
    verify_2d_turning_point_gluing(H_iv, h_lo_iv, tr_lo, rr_lo, sub_tp_r[0][2], sub_tp_r[0][3], "tpR:lo")
    verify_2d_turning_point_gluing(H_iv, h_hi_iv, tl_hi, rl_hi, sub_tp_l[-1][2], sub_tp_l[-1][3], "tpL:hi")
    verify_2d_turning_point_gluing(H_iv, h_hi_iv, tr_hi, rr_hi, sub_tp_r[-1][2], sub_tp_r[-1][3], "tpR:hi")
    for s in range(m_sub - 1):
        h_if_iv = iv_rat(sub_tp_l[s][1])
        assert sub_tp_l[s][1] == sub_tp_l[s + 1][0]
        verify_2d_turning_point_gluing(
            H_iv, h_if_iv, sub_tp_l[s][2], sub_tp_l[s][3], sub_tp_l[s + 1][2], sub_tp_l[s + 1][3], f"tpL:{s}->{s+1}"
        )
        verify_2d_turning_point_gluing(
            H_iv, h_if_iv, sub_tp_r[s][2], sub_tp_r[s][3], sub_tp_r[s + 1][2], sub_tp_r[s + 1][3], f"tpR:{s}->{s+1}"
        )
    delta_c1 = iv_mig(d_hull)

    # 3. Rigorous unperturbed period enclosure tau(h) = (1/2) L'_{Psi=1}(h) over [h_lo, h_hi]
    p_one_iv = Poly2Iv({(2, 0): Fraction(1), (0, 2): Fraction(1)})
    half_iv = iv_rat(Fraction(1, 2))
    tau_min = None
    tau_max = mp.mpf(0)
    for s in range(4):
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * Fraction(s, 4)
        hb_q = h_hi_q if s == 3 else h_lo_q + (h_hi_q - h_lo_q) * Fraction(s + 1, 4)
        sub_h = iv_pair(lo(iv_rat(ha_q)), hi(iv_rat(hb_q)))
        dt, _, _, _, _, _, _ = enclose_osc_deriv_wide(
            H_iv, p_one_iv, sub_h, hints["theta_l_lo"], hints["theta_r_lo"], Fraction(3, 500), 384
        )
        tau_sub = dt * half_iv
        assert iv_pos(tau_sub), f"Oscillation #{cid} period not positive"
        tau_min = lo(tau_sub) if tau_min is None else min(tau_min, lo(tau_sub))
        tau_max = max(tau_max, hi(tau_sub))

    # 4. 2D return-window transversality & inner-branch separation on W_sec around Sigma_20
    h_br_iv = iv_pair(lo(h_lo_iv), hi(h_hi_iv))
    rp_sec, _ = enclose_r_branch_osc(H_iv, h_br_iv, th_w_iv, True)
    rho_sec_iv = iv_rat(Fraction(1, 100))
    alpha_sec_iv = iv_rat(Fraction(1, 100))
    r_win_lo = lo(iv_pt(lo(rp_sec)) - rho_sec_iv)
    r_win_hi = hi(iv_pt(hi(rp_sec)) + rho_sec_iv)
    th_win_lo = lo(th_w_iv - alpha_sec_iv)
    th_win_hi = hi(th_w_iv + alpha_sec_iv)
    w_sec_r = iv_pair(r_win_lo, r_win_hi)
    w_sec_th = iv_pair(th_win_lo, th_win_hi)
    m_hr_sec = lo(H_iv.eval_polar_jet(w_sec_r, w_sec_th)[1])
    assert m_hr_sec > 0, "2D return window W_sec H_r not strictly positive"
    rho_win = min(lo(rho_sec_iv), lo(iv_pt(lo(rp_sec)) * iv.sin(alpha_sec_iv)))
    assert rho_win > 0
    # Certify inner branch inside [th_sec - alpha_sec, th_sec + alpha_sec] is strictly outside W_sec
    rm_win, _ = enclose_r_branch_osc(H_iv, h_br_iv, w_sec_th, False)
    assert hi(rm_win) < lo(iv_pt(r_win_lo) - iv_pt(rho_win)), "Inner branch not separated from W_sec"

    # 5. Compact tube U_20 + ball-containment check + complete time-domain C0/C1 Gronwall bounds
    pad_b_iv = iv_rat(Fraction(4, 100))
    r_box_lo = max(lo(iv_pt(r_osc_lo) - pad_b_iv), hi(iv_rat(Fraction(1, 10))))
    r_box_hi = hi(iv_pt(r_osc_hi) + pad_b_iv)
    th_box_lo = lo(iv_pt(th_osc_lo) - pad_b_iv)
    th_box_hi = hi(iv_pt(th_osc_hi) + pad_b_iv)
    assert r_box_lo <= r_win_lo and r_win_hi <= r_box_hi
    assert th_box_lo <= th_win_lo and th_win_hi <= th_box_hi
    delta_tube = min(lo(pad_b_iv), lo(iv_pt(r_osc_lo) * iv.sin(pad_b_iv)))
    assert delta_tube > 0

    c_rem_0, c_rem_1, gamma_tube, m_q, t_max = bound_osc_c0_c1(
        H_q, Psi_q, r_box_lo, r_box_hi, th_box_lo, th_box_hi,
        r_win_lo, r_win_hi, m_hr_sec, rho_win, delta_tube, lo(alpha_sec_iv),
        tau_min, tau_max
    )

    bq = b["budget_q"]
    eps_lb = hi(iv_rat(Fraction(bq["eps_c0_lb"])))
    del_lb = hi(iv_rat(Fraction(bq["delta_c1_lb"])))
    c0_ub = lo(iv_rat(Fraction(bq["c_rem_0_ub"])))
    c1_ub = lo(iv_rat(Fraction(bq["c_rem_1_ub"])))
    gt_lb = hi(iv_rat(Fraction(bq["gamma_tube_lb"])))
    gamma_iv = iv_rat(gamma_q)

    assert hi(iv_pt(c_rem_0) * gamma_iv * iv_pt(10)) < eps_c0, f"Osc #{cid} C0 transfer failed"
    assert hi(iv_pt(c_rem_1) * gamma_iv * iv_pt(10)) < delta_c1, f"Osc #{cid} C1 transfer failed"
    assert hi(gamma_iv) <= gamma_tube, f"Osc #{cid} tube bound failed"

    assert eps_c0 >= eps_lb, f"Osc #{cid}: eps_c0={float(eps_c0):.4e} < Lean lb {float(eps_lb):.4e}"
    assert delta_c1 >= del_lb, f"Osc #{cid}: delta_c1={float(delta_c1):.4e} < Lean lb {float(del_lb):.4e}"
    assert c_rem_0 <= c0_ub, f"Osc #{cid}: c_rem_0={float(c_rem_0):.4e} > Lean ub {float(c0_ub):.4e}"
    assert c_rem_1 <= c1_ub, f"Osc #{cid}: c_rem_1={float(c_rem_1):.4e} > Lean ub {float(c1_ub):.4e}"
    assert gamma_tube >= gt_lb, f"Osc #{cid}: gamma_tube={float(gamma_tube):.4e} < Lean lb {float(gt_lb):.4e}"

    print(
        f"  [PASS] #{cid:02d} single_well        | eps={float(eps_c0):.3e} del'={float(delta_c1):.3e} | "
        f"tau in [{float(tau_min):.4f},{float(tau_max):.4f}] C0={float(c_rem_0):.2e} C1={float(c_rem_1):.2e} "
        f"| 2D-Krawczyk+glued"
    )
    dh_act = iv_pt(t_max) * gamma_iv * iv_pt(m_q)
    h_tube_lo = lo(h_lo_iv - dh_act)
    h_tube_hi = hi(h_hi_iv + dh_act)
    set_prec(old_prec)
    return {"id": cid, "kind": "single_well", "h_lo": h_tube_lo, "h_hi": h_tube_hi, "hr_sign": 0}


def export_tubes_json(tubes, out_path):
    """Export outward-padded perturbed energy tubes with round-trip interval soundness check."""
    rows = []
    pad_scale = iv_rat(Fraction(1, 10 ** 25))
    for t in tubes:
        mag_t = max(abs(t["h_lo"]), abs(t["h_hi"]), mp.mpf(1))
        pad = hi(iv_pt(mag_t) * pad_scale)
        lo_out = lo(iv_pt(t["h_lo"]) - iv_pt(pad))
        hi_out = hi(iv_pt(t["h_hi"]) + iv_pt(pad))
        s_lo = mp.nstr(lo_out, 45)
        s_hi = mp.nstr(hi_out, 45)
        assert lo(iv.mpf(s_lo)) <= t["h_lo"], "Serialized lower tube bound not conservative"
        assert hi(iv.mpf(s_hi)) >= t["h_hi"], "Serialized upper tube bound not conservative"
        rows.append({
            "id": t["id"],
            "kind": t["kind"],
            "h_lo": s_lo,
            "h_hi": s_hi,
            "hr_sign": t["hr_sign"],
        })
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(rows, f, indent=2, ensure_ascii=True)
        f.write("\n")


def verify_pairwise_disjointness_2d(tubes):
    n = len(tubes)
    assert n == 21, f"Expected 21 certified tubes for disjointness audit, got {n}"
    ids = sorted(t["id"] for t in tubes)
    assert ids == list(range(21)), f"Missing cycle IDs in tubes: {ids}"
    total_pairs = n * (n - 1) // 2
    energy_sep = 0
    branch_sep = 0
    for a in range(n):
        for b in range(a + 1, n):
            ta, tb = tubes[a], tubes[b]
            e_disj = (ta["h_hi"] < tb["h_lo"]) or (tb["h_hi"] < ta["h_lo"])
            b_disj = (ta["hr_sign"] != 0) and (tb["hr_sign"] != 0) and (ta["hr_sign"] == -tb["hr_sign"])
            assert e_disj or b_disj, f"Pair (#{ta['id']}, #{tb['id']}) NOT separated in R^2!"
            if e_disj:
                energy_sep += 1
            else:
                branch_sep += 1
    print(
        f"  [PASS] Global 2D pairwise disjointness: {total_pairs} / {total_pairs} unordered pairs "
        f"strictly disjoint ({energy_sep} energy-separated, {branch_sep} opposite-Hr-branch-separated)."
    )


def main():
    ap = argparse.ArgumentParser(description="Rigorous mpmath.iv verifier for 21 hyperbolic cubic limit cycles")
    ap.add_argument("--witness", default="data/witness.json")
    ap.add_argument("--lean", default="lean/Cubic21/Witness.lean")
    ap.add_argument("--skip-lean", action="store_true")
    ap.add_argument("--skip-convexity", action="store_true")
    ap.add_argument("--cycles", default=None, help="Comma-separated cycle IDs (0..20)")
    ap.add_argument("--chunk", default=None, help="Chunk index/total, e.g. 0/4")
    ap.add_argument("--export-tubes", default=None, help="Export certified perturbed energy tubes to JSON")
    ap.add_argument("--check-disjoint", default=None, help="Directory of exported tube JSONs for 210/210 audit")
    ap.add_argument("--prec", type=int, default=IV_PREC)
    args = ap.parse_args()

    set_prec(args.prec)
    t0 = time.time()
    w = json.load(open(args.witness, "r", encoding="ascii"))
    print(f"=== Python mpmath.iv Verifier (prec={args.prec} bits, D={D_TAYLOR}) ===")
    H_q, Psi_q, _, _, gamma_q = verify_exact_json_algebra(w)
    print("  [PASS] Exact rational algebra, deg=3, polar identity, bracket disjointness & 21x3 budgets.")

    if not args.skip_lean and os.path.exists(args.lean):
        verify_lean_match(w, args.lean)

    if args.check_disjoint is not None:
        tubes = []
        for root, _, files in os.walk(args.check_disjoint):
            for fn in sorted(files):
                if fn.endswith(".json"):
                    for row in json.load(open(os.path.join(root, fn), "r", encoding="ascii")):
                        tubes.append({
                            "id": int(row["id"]),
                            "kind": row["kind"],
                            "h_lo": lo(iv.mpf(row["h_lo"])),
                            "h_hi": hi(iv.mpf(row["h_hi"])),
                            "hr_sign": int(row["hr_sign"]),
                        })
        verify_pairwise_disjointness_2d(tubes)
        print(f"=== GLOBAL 210/210 DISJOINTNESS AUDIT PASSED IN {time.time() - t0:.2f}s ===")
        return

    H_iv = Poly2Iv(H_q)
    P_iv = Poly2Iv(build_p_radial_q(Psi_q))

    if not args.skip_convexity:
        verify_convexity(w, H_iv)

    h_charts = [ChartPolyIv(H_q, c, mul_s2=False) for c in range(4)]
    q_charts = [ChartPolyIv(Psi_q, c, mul_s2=True) for c in range(4)]
    verify_chart_seam_algebra(h_charts)
    print("  [PASS] Exact Q[s] 4-chart seam identity H^(c)(s, +1) == H^((c+1) mod 4)(s, -1) verified.")

    all_ids = list(range(len(w["brackets"])))
    if args.cycles is not None:
        sel = [int(x.strip()) for x in args.cycles.split(",") if x.strip()]
    elif args.chunk is not None:
        idx_s, tot_s = args.chunk.split("/")
        idx, tot = int(idx_s), int(tot_s)
        sel = [i for i in all_ids if i % tot == idx]
    else:
        sel = all_ids

    tubes = []
    for cid in sel:
        b = w["brackets"][cid]
        if b["kind"] == "single_well":
            tubes.append(verify_oscillation_cycle(w, b, H_q, Psi_q, H_iv, P_iv, gamma_q))
        else:
            tubes.append(verify_rotation_cycle(w, b, h_charts, q_charts, H_iv, P_iv, gamma_q))

    if args.export_tubes is not None:
        export_tubes_json(tubes, args.export_tubes)
    if len(tubes) == len(all_ids):
        verify_pairwise_disjointness_2d(tubes)

    print(f"=== ALL {len(sel)} SELECTED CYCLES PASSED IN {time.time() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
