#!/usr/bin/env python3
"""
Standalone read-only rigorous interval-arithmetic verifier (Python mpmath.iv)
for the 21 strictly hyperbolic cubic limit cycles witness (data/witness.json).

Strict interval policy:
  - All interval inequalities use explicit endpoint extraction (.a/.b via _mpi_)
    NEVER bool(x > y) on mpmath.iv objects.
  - All rational inputs are converted via exact numerator / denominator division
    in outward-rounded mpmath.iv arithmetic.
  - Rotation cycles (#00..#19) use the 4 exact rational arctan charts (zero trig)
    with degree-16 Taylor-jet quadrature, interval Newton branch enclosure,
    MVT/direct bracket-wide C1 hyperbolicity, and explicit C0/C1 Gronwall bounds.
  - Single-well oscillation (#20) uses 2D Krawczyk turning-point enclosure,
    singularity-free r-variable end caps + cosine-graded interior panels for
    L(h), L'([h_lo, h_hi]), and exact period tau(h) = (1/2) L'_{Psi=1}(h),
    plus time-parameterized C0/C1 Gronwall + variational transfer bounds.
"""

import argparse
import json
import math
import os
import re
import sys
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
# Strict endpoint helpers (NEVER use bool(a > b) on ivmpf!)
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
    return hi(x) - lo(x)


def iv_mid(x):
    return mp.mpf("0.5") * (lo(x) + hi(x))


def iv_hull(x, y):
    a = lo(x) if lo(x) <= lo(y) else lo(y)
    b = hi(x) if hi(x) >= hi(y) else hi(y)
    return iv_pair(a, b)


def iv_from_center_radius(c, rad):
    return iv_pair(c - rad, c + rad)


def iv_abs(x):
    if lo(x) >= 0:
        return x
    if hi(x) <= 0:
        return -x
    return iv_pair(mp.mpf(0), iv_mag(x))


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
    # Check inner strictly ordered, outer + far_outer strictly ordered!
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

    # Verify all 21 brackets and their budget_q rationals in Lean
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
# Polar & Cartesian polynomial evaluators (mpmath.iv + float helpers)
# ---------------------------------------------------------------------------
class Poly2Iv:
    def __init__(self, poly_q):
        self.terms = [(i, j, iv_rat(c)) for (i, j), c in poly_q.items()]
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
        """Return (F, F_r, F_rr, F_th, F_rth) in mpmath.iv at (r, th)."""
        ct = iv.cos(th)
        st = iv.sin(th)
        cp = [iv_pt(1)]
        sp = [iv_pt(1)]
        for _ in range(self.deg):
            cp.append(cp[-1] * ct)
            sp.append(sp[-1] * st)
        # Homogeneous coefficients a_k(th) and a_k'(th)
        ak = [iv_pt(0)] * (self.deg + 1)
        ak_th = [iv_pt(0)] * (self.deg + 1)
        for i, j, c in self.terms:
            k = i + j
            ak[k] = ak[k] + c * cp[i] * sp[j]
            # d/dth (c^i s^j) = -i c^{i-1} s^{j+1} + j c^{i+1} s^{j-1}
            dt = iv_pt(0)
            if i > 0:
                dt = dt - iv_pt(i) * cp[i - 1] * sp[j + 1]
            if j > 0:
                dt = dt + iv_pt(j) * cp[i + 1] * sp[j - 1]
            ak_th[k] = ak_th[k] + c * dt

        # Horner evaluation in r for F, F_r, F_rr, F_th, F_rth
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
        ct, st = math.cos(th_f), math.sin(th_f)
        ak = [0.0] * (self.deg + 1)
        for i, j, c in self.terms_f:
            ak[i + j] += c * (ct ** i) * (st ** j)
        return ak


def build_p_radial_q(psi_q):
    """P(x, y) = (x^2 + y^2) * Psi(x, y), which in polar is r^2 * Psi(r cos th, r sin th)."""
    r2 = {(2, 0): Fraction(1), (0, 2): Fraction(1)}
    return poly_mul_q(r2, psi_q)


# ---------------------------------------------------------------------------
# 1. Global Radial Convexity Certification
# ---------------------------------------------------------------------------
def verify_convexity(w, H_iv):
    r_a_q = Fraction(w["valley_annulus_q"][0])
    r_b_q = Fraction(w["valley_annulus_q"][1])
    c_min_lb = Fraction(w["c_min_convexity_lb_q"])
    r_a = iv_rat(r_a_q)
    r_b = iv_rat(r_b_q)
    r_box = iv_pair(lo(r_a), hi(r_b))

    n_th = 1024
    two_pi = iv_pt(2) * iv.pi
    step = hi(two_pi) / mp.mpf(n_th)
    min_hrr = None
    max_hr_a = None
    min_hr_b = None
    for k in range(n_th):
        t0 = mp.mpf(k) * step
        t1 = hi(two_pi) if k + 1 == n_th else mp.mpf(k + 1) * step
        if t0 > hi(two_pi):
            t0 = hi(two_pi)
        th = iv_pair(t0, t1)
        _, _, hrr, _, _ = H_iv.eval_polar_jet(r_box, th)
        _, hr_a, _, _, _ = H_iv.eval_polar_jet(r_a, th)
        _, hr_b, _, _, _ = H_iv.eval_polar_jet(r_b, th)
        assert lo(hrr) > 0, f"H_rr failed positivity on panel {k}: [{lo(hrr)}, {hi(hrr)}]"
        assert iv_neg(hr_a), f"H_r(r_a) not negative on panel {k}"
        assert iv_pos(hr_b), f"H_r(r_b) not positive on panel {k}"
        min_hrr = lo(hrr) if min_hrr is None else min(min_hrr, lo(hrr))
        max_hr_a = hi(hr_a) if max_hr_a is None else max(max_hr_a, hi(hr_a))
        min_hr_b = lo(hr_b) if min_hr_b is None else min(min_hr_b, lo(hr_b))

    assert min_hrr >= hi(iv_rat(c_min_lb)), f"min H_rr={min_hrr} < {c_min_lb}"
    print(
        f"  [PASS] Global radial convexity on r in [{float(r_a_q):.3f}, {float(r_b_q):.3f}] x [0, 2pi]: "
        f"H_rr >= {float(min_hrr):.6f} >= {float(c_min_lb):.3f}, "
        f"H_r(r_a) <= {float(max_hr_a):.4f} < 0 < {float(min_hr_b):.4f} <= H_r(r_b)."
    )


# ---------------------------------------------------------------------------
# 2. Exact Rational Arctan Charts & Degree-16 Taylor-Jet Rotation Verifier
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
        self.by_s = []
        for d in range(max_d + 1):
            if not by_s_q[d]:
                self.by_s.append([iv_pt(0)])
            else:
                mt = max(by_s_q[d])
                self.by_s.append([iv_rat(by_s_q[d].get(k, Fraction(0))) for k in range(mt + 1)])

    def eval_s_jet1(self, s, t):
        """Return (val, d/ds, d/dt) at (s, t) in mpmath.iv."""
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
    ak = H_iv.eval_radial_f(th_f)
    # Find valley r* by Newton from 1.0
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


def enclose_s_on_panel(h_chart, h_iv, t0, t1, s_hint, outer):
    t_box = iv_pair(t0, t1)
    tm = mp.mpf("0.5") * (t0 + t1)
    tm_iv = iv_pt(tm)
    hm = iv_mid(h_iv)

    # Polish scalar s_mid in mp.mpf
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

    # Rigorous interval Newton for s(tm; h_iv)
    fv_m, hs_m, ht_m = h_chart.eval_s_jet1(iv_pt(sm), tm_iv)
    if iv_contains_zero(hs_m):
        return None
    rad_h = iv_width(h_iv) / iv_mig(hs_m)
    rad_init = max(rad_h * mp.mpf(2), mp.mpf("1e-65"))
    s_mid_iv = iv_from_center_radius(sm, rad_init)
    verified_mid = False
    for _ in range(10):
        c = iv_mid(s_mid_iv)
        fc = h_chart.eval_s_jet1(iv_pt(c), tm_iv)[0] - h_iv
        df = h_chart.eval_s_jet1(s_mid_iv, tm_iv)[1]
        if iv_contains_zero(df):
            return None
        n_iv = iv_pt(c) - fc / df
        if iv_subset(n_iv, s_mid_iv):
            s_mid_iv = n_iv
            verified_mid = True
            # Refine once
            c2 = iv_mid(s_mid_iv)
            fc2 = h_chart.eval_s_jet1(iv_pt(c2), tm_iv)[0] - h_iv
            df2 = h_chart.eval_s_jet1(s_mid_iv, tm_iv)[1]
            if not iv_contains_zero(df2):
                n2 = iv_pt(c2) - fc2 / df2
                if iv_subset(n2, s_mid_iv):
                    s_mid_iv = n2
            break
        s_mid_iv = iv_from_center_radius(c, max(iv_width(s_mid_iv), iv_width(n_iv)) * mp.mpf(2))
    if not verified_mid:
        return None

    # Rigorous interval Newton for s(t_box; h_iv)
    w_t = t1 - t0
    slope_est = iv_mag(ht_m) / iv_mig(hs_m)
    r_box_init = max((slope_est * w_t + iv_width(s_mid_iv)) * mp.mpf(2), mp.mpf("1e-70"))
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
        if iv_subset(n_iv, s_box):
            s_box = n_iv
            df_tight = h_chart.eval_s_jet1(s_box, t_box)[1]
            min_hs = iv_mig(df_tight)
            verified_box = True
            break
        s_box = iv_from_center_radius(c, max(iv_width(s_box), iv_width(n_iv)) * mp.mpf(2))
    if not verified_box:
        return None
    return s_mid_iv, s_box, min_hs


def certify_rotation_taylor(
    h_charts, q_charts, H_iv, h_iv, outer, n_per_chart, rtol_v, rtol_d,
    D=D_TAYLOR, need_val=True, need_deriv=True
):
    total_val = iv_pt(0)
    total_deriv = iv_pt(0)
    min_abs_hr = None
    r_min = None
    r_max = None
    panels = 0
    hm_f = float(iv_mid(h_iv))

    for chart in range(4):
        hc = h_charts[chart]
        qc = q_charts[chart]
        stack = []
        for i in range(n_per_chart):
            t0 = mp.mpf(-1) + mp.mpf(2 * i) / mp.mpf(n_per_chart)
            t1 = mp.mpf(1) if i + 1 == n_per_chart else mp.mpf(-1) + mp.mpf(2 * (i + 1)) / mp.mpf(n_per_chart)
            stack.append((t0, t1))

        while stack:
            t0, t1 = stack.pop()
            panels += 1
            assert panels <= 20000, "Too many panels in rotation integrator"
            t_box = iv_pair(t0, t1)
            tm = mp.mpf("0.5") * (t0 + t1)
            tm_f = float(tm)
            th_f = chart * (0.5 * math.pi) + math.atan(tm_f)
            r_f = find_branch_radius_f(H_iv, th_f, hm_f, outer)
            s_hint = r_f / math.sqrt(1.0 + tm_f * tm_f)

            enc = enclose_s_on_panel(hc, h_iv, t0, t1, s_hint, outer)
            if enc is None:
                assert (t1 - t0) > mp.mpf("1e-7"), "Failed to enclose s on tiny panel"
                stack.append((t0, tm))
                stack.append((tm, t1))
                continue
            s_mid_iv, s_box, hs_min = enc

            if need_val or need_deriv:
                mid_j = compute_chart_jets(hc, qc, iv_pt(tm), s_mid_iv, D, need_val, need_deriv)
                box_j = compute_chart_jets(hc, qc, t_box, s_box, D, need_val, need_deriv)
                if mid_j is None or box_j is None:
                    assert (t1 - t0) > mp.mpf("1e-7"), "Failed chart jets on tiny panel"
                    stack.append((t0, tm))
                    stack.append((tm, t1))
                    continue
                hs_m, q_m, qs_m = mid_j
                hs_b, q_b, qs_b = box_j
                d_m = jet_div(qs_m, hs_m, D) if need_deriv else None
                d_b = jet_div(qs_b, hs_b, D) if need_deriv else None
                if need_deriv and (d_m is None or d_b is None):
                    assert (t1 - t0) > mp.mpf("1e-7"), "Failed jet_div on tiny panel"
                    stack.append((t0, tm))
                    stack.append((tm, t1))
                    continue

                rho = (iv_pt(t1) - iv_pt(t0)) * iv_pt("0.5")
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
                ) and (t1 - t0) > mp.mpf("1e-6"):
                    stack.append((t0, tm))
                    stack.append((tm, t1))
                    continue

                if need_val:
                    total_val = total_val + pan_v + rem_v
                if need_deriv:
                    total_deriv = total_deriv + pan_d + rem_d

            sec_t = iv.sqrt(iv_pt(1) + t_box * t_box)
            hr_min = lo(iv_pt(hs_min) / sec_t)
            min_abs_hr = hr_min if min_abs_hr is None else min(min_abs_hr, hr_min)
            r_box = s_box * sec_t
            r_min = lo(r_box) if r_min is None else min(r_min, lo(r_box))
            r_max = hi(r_box) if r_max is None else max(r_max, hi(r_box))

    return {
        "val": total_val,
        "deriv": total_deriv,
        "min_abs_hr": min_abs_hr,
        "r_min": r_min,
        "r_max": r_max,
        "panels": panels,
    }


def bound_rot_tube(H_iv, P_iv, r_lo, r_hi, n_theta=32):
    r_box = iv_pair(r_lo, r_hi)
    two_pi_hi = hi(iv_pt(2) * iv.pi)
    step = two_pi_hi / mp.mpf(n_theta)
    b = [mp.mpf(0)] * 5  # [M_P, M_Pr, M_Prr, M_Hr, M_Hrr]
    for i in range(n_theta):
        t0 = mp.mpf(i) * step
        t1 = two_pi_hi if i + 1 == n_theta else mp.mpf(i + 1) * step
        if t0 > two_pi_hi:
            t0 = two_pi_hi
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
    rtol_v = max(min(eps_lb * mp.mpf("1e-3"), mp.mpf("1e-18")), mp.mpf("1e-40"))
    rtol_d = max(min(del_lb * mp.mpf("1e-3"), mp.mpf("1e-14")), mp.mpf("1e-34"))

    c_lo = certify_rotation_taylor(h_charts, q_charts, H_iv, h_lo_iv, outer, n_ch, rtol_v, mp.mpf("1e20"), need_val=True, need_deriv=False)
    c_hi = certify_rotation_taylor(h_charts, q_charts, H_iv, h_hi_iv, outer, n_ch, rtol_v, mp.mpf("1e20"), need_val=True, need_deriv=False)
    opp = (iv_neg(c_lo["val"]) and iv_pos(c_hi["val"])) or (iv_pos(c_lo["val"]) and iv_neg(c_hi["val"]))
    assert opp, f"Cycle #{cid} failed opposite sign: lo={c_lo['val']} hi={c_hi['val']}"
    eps_c0 = min(iv_mig(c_lo["val"]), iv_mig(c_hi["val"]))

    c_mid = certify_rotation_taylor(h_charts, q_charts, H_iv, h_mid_iv, outer, n_ch, mp.mpf("1e20"), rtol_d, need_val=False, need_deriv=True)
    # Fine envelope over entire bracket [h_lo, h_hi] (no jets needed!)
    c_br = certify_rotation_taylor(h_charts, q_charts, H_iv, h_br_iv, outer, 128, mp.mpf("1e20"), mp.mpf("1e20"), need_val=False, need_deriv=False)

    m_hr_base = c_br["min_abs_hr"]
    r_min_all = c_br["r_min"]
    r_max_all = c_br["r_max"]

    # Rigorous Gronwall tube bounds (all arithmetic in outward-rounded iv!)
    two_pi_iv = iv_pt(2) * iv.pi
    two_pi2_iv = two_pi_iv * iv.pi
    eight_pi2_iv = iv_pt(4) * two_pi2_iv

    m_hr_safe = lo(iv_pt(m_hr_base) * iv_pt("0.5"))
    r_pad = min(mp.mpf("0.05"), lo(iv_pt(r_min_all) * iv_pt("0.25")))
    r_tube_lo = max(lo(iv_pt(r_min_all) - iv_pt(r_pad)), mp.mpf("0.01"))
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
    g_tube_1 = lo(iv_pt(delta_h) / (two_pi_iv * iv_pt(max(m_p, mp.mpf("1e-20")))))

    m_gh = hi(m_pr_iv / m_hr_safe_iv)
    m_gh_iv = iv_pt(m_gh)
    m_ghh = hi(
        m_prr_iv / (m_hr_safe_iv * m_hr_safe_iv)
        + (m_pr_iv * m_hrr_iv) / (m_hr_safe_iv * m_hr_safe_iv * m_hr_safe_iv)
    )
    m_ghh_iv = iv_pt(m_ghh)

    # Bracket-wide C1 hyperbolicity via MVT
    b2_mvt = hi(two_pi_iv * m_ghh_iv)
    half_w = hi((iv_pt(hi(h_br_iv)) - iv_pt(lo(h_br_iv))) * iv_pt("0.5"))
    mvt_rad = hi(iv_pt(b2_mvt) * iv_pt(half_w))
    deriv_bracket = c_mid["deriv"] + iv_pair(-mvt_rad, mvt_rad)
    assert not iv_contains_zero(deriv_bracket), f"Cycle #{cid} failed C1 hyperbolicity: {deriv_bracket}"
    delta_c1 = iv_mig(deriv_bracket)

    g_tube_2 = lo(iv_pt("0.5") / (two_pi_iv * iv_pt(max(m_gh, mp.mpf("1e-20")))))
    gamma_tube = min(g_tube_1, g_tube_2)

    c_rem_0 = hi(two_pi2_iv * m_p_iv * m_gh_iv)
    c_rem_1 = hi(eight_pi2_iv * m_gh_iv * m_gh_iv + two_pi2_iv * m_p_iv * m_ghh_iv)

    # Verify strict transfer inequalities at gamma = 10^-41 AND conservative Lean budget consistency!
    assert hi(iv_pt(c_rem_0) * gamma_iv * iv_pt(10)) < eps_c0, f"Cycle #{cid} C0 transfer failed"
    assert hi(iv_pt(c_rem_1) * gamma_iv * iv_pt(10)) < delta_c1, f"Cycle #{cid} C1 transfer failed"
    assert hi(gamma_iv) <= gamma_tube, f"Cycle #{cid} tube bound failed"

    assert eps_c0 >= eps_lb, f"Cycle #{cid}: eps_c0={float(eps_c0):.4e} < Lean lb {float(eps_lb):.4e}"
    assert delta_c1 >= del_lb, f"Cycle #{cid}: delta_c1={float(delta_c1):.4e} < Lean lb {float(del_lb):.4e}"
    assert c_rem_0 <= c0_ub, f"Cycle #{cid}: c_rem_0={float(c_rem_0):.4e} > Lean ub {float(c0_ub):.4e}"
    assert c_rem_1 <= c1_ub, f"Cycle #{cid}: c_rem_1={float(c_rem_1):.4e} > Lean ub {float(c1_ub):.4e}"
    assert gamma_tube >= gt_lb, f"Cycle #{cid}: gamma_tube={float(gamma_tube):.4e} < Lean lb {float(gt_lb):.4e}"

    panels = c_lo["panels"] + c_hi["panels"] + c_mid["panels"] + c_br["panels"]
    print(
        f"  [PASS] #{cid:02d} {kind:18s} | eps={float(eps_c0):.3e} del'={float(delta_c1):.3e} | "
        f"C0={float(c_rem_0):.2e} C1={float(c_rem_1):.2e} | panels={panels}"
    )
    dh_act = two_pi_iv * gamma_iv * m_p_iv
    h_tube_lo = lo(h_lo_iv - dh_act)
    h_tube_hi = hi(h_hi_iv + dh_act)
    return {"id": cid, "kind": kind, "h_lo": h_tube_lo, "h_hi": h_tube_hi, "hr_sign": 1 if outer else -1}


# ---------------------------------------------------------------------------
# 3. Single-Well Oscillation Verifier (#20): 2D Krawczyk + r-Caps + Gronwall
# ---------------------------------------------------------------------------
def enclose_turning_point(H_iv, h_iv, th_hint, r_hint=1.15):
    """Rigorous 2D Krawczyk enclosure of H(r, th) = h, H_r(r, th) = 0."""
    r = mp.mpf(r_hint)
    th = mp.mpf(th_hint)
    hm = iv_mid(h_iv)
    for _ in range(18):
        f, hr, hrr, hth, hrth = H_iv.eval_polar_jet(iv_pt(r), iv_pt(th))
        f0 = iv_mid(f) - hm
        f1 = iv_mid(hr)
        a, b, c, d = iv_mid(hr), iv_mid(hth), iv_mid(hrr), iv_mid(hrth)
        det = a * d - b * c
        dr = (d * f0 - b * f1) / det
        dt = (-c * f0 + a * f1) / det
        r -= dr
        th -= dt
        if abs(dr) + abs(dt) < mp.mpf("1e-28"):
            break

    # Approximate inverse Jacobian Y at (r, th)
    _, hr0, hrr0, hth0, hrth0 = H_iv.eval_polar_jet(iv_pt(r), iv_pt(th))
    a, b, c, d = iv_mid(hr0), iv_mid(hth0), iv_mid(hrr0), iv_mid(hrth0)
    det = a * d - b * c
    y00, y01 = iv_pt(d / det), iv_pt(-b / det)
    y10, y11 = iv_pt(-c / det), iv_pt(a / det)

    rad = max(iv_width(h_iv) * mp.mpf(20), mp.mpf("1e-26"))
    r_box = iv_from_center_radius(r, rad)
    th_box = iv_from_center_radius(th, rad)
    for _ in range(10):
        rc = iv_mid(r_box)
        tc = iv_mid(th_box)
        fc0, fc1, _, _, _ = H_iv.eval_polar_jet(iv_pt(rc), iv_pt(tc))
        fc0 = fc0 - h_iv
        _, j00, j10, j01, j11 = H_iv.eval_polar_jet(r_box, th_box)
        # M = I - Y * J
        m00 = iv_pt(1) - (y00 * j00 + y01 * j10)
        m01 = -(y00 * j01 + y01 * j11)
        m10 = -(y10 * j00 + y11 * j10)
        m11 = iv_pt(1) - (y10 * j01 + y11 * j11)
        dr_b = r_box - iv_pt(rc)
        dt_b = th_box - iv_pt(tc)
        kr = iv_pt(rc) - (y00 * fc0 + y01 * fc1) + (m00 * dr_b + m01 * dt_b)
        kt = iv_pt(tc) - (y10 * fc0 + y11 * fc1) + (m10 * dr_b + m11 * dt_b)
        if iv_subset(kr, r_box) and iv_subset(kt, th_box):
            return kt, kr
        rad = max(iv_width(kr), iv_width(kt), rad) * mp.mpf(2)
        r_box = iv_from_center_radius(rc, rad)
        th_box = iv_from_center_radius(tc, rad)
    raise AssertionError("Failed 2D Krawczyk turning-point enclosure")


def enclose_r_branch_osc(H_iv, h_iv, th_iv, outer):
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

    # Polish scalar rm in mp.mpf at midpoint of th_iv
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
    slope = iv_mag(hth_m) / iv_mig(hr_m)
    rad0 = max((slope * iv_width(th_iv) + iv_width(h_iv) / iv_mig(hr_m)) * mp.mpf(2), mp.mpf("1e-26"))
    r_box = iv_from_center_radius(rm, rad0)
    for _ in range(16):
        c = iv_mid(r_box)
        f_cm = H_iv.eval_polar_jet(iv_pt(c), iv_pt(tm))[0]
        hth_c = H_iv.eval_polar_jet(iv_pt(c), th_iv)[3]
        fc = f_cm + hth_c * (th_iv - iv_pt(tm)) - h_iv
        df = H_iv.eval_polar_jet(r_box, th_iv)[1]
        if iv_contains_zero(df):
            r_box = iv_from_center_radius(rm, iv_width(r_box) * mp.mpf("0.25"))
            continue
        if outer and not iv_pos(df):
            raise AssertionError("Outer branch H_r not positive")
        if (not outer) and not iv_neg(df):
            raise AssertionError("Inner branch H_r not negative")
        n_iv = iv_pt(c) - fc / df
        if iv_subset(n_iv, r_box):
            return n_iv, H_iv.eval_polar_jet(n_iv, th_iv)[1]
        r_box = iv_from_center_radius(c, max(iv_width(r_box), iv_width(n_iv)) * mp.mpf(2))
    raise AssertionError(f"Failed to enclose oscillation r branch at th={tf:.6f}")


def enclose_osc_value(H_iv, P_iv, h_iv, tl_hint, tr_hint, delta_cut=1e-4, n_int=512):
    """Rigorous enclosure of L(h) = int_{tl}^{tr} (P(r_+, th) - P(r_-, th)) dth at point h."""
    tl_iv, rl_iv = enclose_turning_point(H_iv, h_iv, tl_hint)
    tr_iv, rr_iv = enclose_turning_point(H_iv, h_iv, tr_hint)
    a_cut = hi(tl_iv) + mp.mpf(delta_cut)
    b_cut = lo(tr_iv) - mp.mpf(delta_cut)
    assert b_cut > a_cut

    # Left cap: |P(r_+) - P(r_-)| <= (r_+(a) - r_-(a)) * P_r(r_cap, th_cap), width <= a_cut - tl_iv.a
    rp_a, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(a_cut), True)
    rm_a, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(a_cut), False)
    cap_l_th = iv_pair(lo(tl_iv), a_cut)
    r_cap_l = iv_hull(iv_hull(rl_iv, rm_a), rp_a)
    jh_l = H_iv.eval_polar_jet(r_cap_l, cap_l_th)
    assert iv_pos(jh_l[2]) and iv_neg(jh_l[3]), "Left cap monotonicity failed"
    jp_l = P_iv.eval_polar_jet(r_cap_l, cap_l_th)
    w_l = iv_pair(mp.mpf(0), a_cut - lo(tl_iv))
    val_cap_l = w_l * iv_pair(mp.mpf(0), hi(rp_a) - lo(rm_a)) * jp_l[1]

    # Right cap
    rp_b, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(b_cut), True)
    rm_b, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(b_cut), False)
    cap_r_th = iv_pair(b_cut, hi(tr_iv))
    r_cap_r = iv_hull(iv_hull(rr_iv, rm_b), rp_b)
    jh_r = H_iv.eval_polar_jet(r_cap_r, cap_r_th)
    assert iv_pos(jh_r[2]) and iv_pos(jh_r[3]), "Right cap monotonicity failed"
    jp_r = P_iv.eval_polar_jet(r_cap_r, cap_r_th)
    w_r = iv_pair(mp.mpf(0), hi(tr_iv) - b_cut)
    val_cap_r = w_r * iv_pair(mp.mpf(0), hi(rp_b) - lo(rm_b)) * jp_r[1]

    # Interior [a_cut, b_cut] with cosine-graded panels + midpoint-slope enclosure!
    af, bf = float(a_cut), float(b_cut)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid = [a_cut]
    for i in range(1, n_int):
        u = -0.5 * math.pi + math.pi * i / n_int
        p = mp.mpf(midf + halff * math.sin(u))
        if p > grid[-1] and p < b_cut:
            grid.append(p)
    grid.append(b_cut)

    total = val_cap_l + val_cap_r
    for t0, t1 in zip(grid, grid[1:]):
        th_pan = iv_pair(t0, t1)
        tm = mp.mpf("0.5") * (t0 + t1)
        tm_iv = iv_pt(tm)
        w = iv_pt(t1) - iv_pt(t0)
        # Midpoint value + 2nd-order linear-term cancellation:
        # int_{t0}^{t1} f(t) dt = w * f(tm) + int_{-w/2}^{w/2} (f'(xi) * tau) dtau
        # Wait: simpler and 100% rigorous: for f(t) = f(tm) + f'(xi)(t - tm),
        # int_{t0}^{t1} f(t) dt = w*f(tm) + (w^2 / 4) * [-1, 1] * f'([t0, t1])!
        # Let's check: |int_{-w/2}^{w/2} (f'(xi) - f'(tm)) tau dtau| <= (w^2 / 4) * width(f'([t0, t1]))!
        # Even better: int_{-w/2}^{w/2} f'(tm) tau dtau = 0, so
        # int_{t0}^{t1} f(t) dt in w*f(tm) + (w^2 / 4) * (f'([t0, t1]) - f'(tm)) * [-1, 1]?!
        # Wait: let's prove exact enclosure: let g(tau) = f(tm + tau) - f(tm) - f'(tm)*tau.
        # By MVT, g(tau) = (f'(xi) - f'(tm)) * tau with xi in [t0, t1].
        # Thus |g(tau)| <= max(|f'([t0, t1]) - f'(tm)|) * |tau|.
        # Integrating |tau| over [-w/2, w/2] gives 2 * (1/2) * (w/2)^2 = w^2 / 4!
        # YES! So int_{t0}^{t1} f(t) dt in w*f(tm) + [-1, 1] * (w^2 / 4) * mag(f'([t0, t1]) - f'(tm))!
        rp_m, hrp_m = enclose_r_branch_osc(H_iv, h_iv, tm_iv, True)
        rm_m, hrm_m = enclose_r_branch_osc(H_iv, h_iv, tm_iv, False)
        jp_pm = P_iv.eval_polar_jet(rp_m, tm_iv)
        jp_mm = P_iv.eval_polar_jet(rm_m, tm_iv)
        jh_pm = H_iv.eval_polar_jet(rp_m, tm_iv)
        jh_mm = H_iv.eval_polar_jet(rm_m, tm_iv)
        f_mid = jp_pm[0] - jp_mm[0]
        # d/dth P(r(th), th) = P_th - P_r * (H_th / H_r)
        df_mid = (jp_pm[3] - jp_pm[1] * (jh_pm[3] / hrp_m)) - (jp_mm[3] - jp_mm[1] * (jh_mm[3] / hrm_m))

        rp_b, hrp_b = enclose_r_branch_osc(H_iv, h_iv, th_pan, True)
        rm_b, hrm_b = enclose_r_branch_osc(H_iv, h_iv, th_pan, False)
        jp_pb = P_iv.eval_polar_jet(rp_b, th_pan)
        jp_mb = P_iv.eval_polar_jet(rm_b, th_pan)
        jh_pb = H_iv.eval_polar_jet(rp_b, th_pan)
        jh_mb = H_iv.eval_polar_jet(rm_b, th_pan)
        df_box = (jp_pb[3] - jp_pb[1] * (jh_pb[3] / hrp_b)) - (jp_mb[3] - jp_mb[1] * (jh_mb[3] / hrm_b))

        err_rad = hi((w * w * iv_pt("0.25")) * iv_pt(iv_mag(df_box - df_mid)))
        total = total + w * f_mid + iv_pair(-err_rad, err_rad)
    return total, tl_iv, tr_iv


def enclose_osc_deriv_wide(H_iv, P_iv, h_iv, tl_hint, tr_hint, delta_cut=0.002, n_int=512):
    """Singularity-free r-variable end caps + cosine-graded interior enclosure of L'(h_iv)."""
    tl_a, rl_a = enclose_turning_point(H_iv, iv_pt(lo(h_iv)), tl_hint)
    tl_b, rl_b = enclose_turning_point(H_iv, iv_pt(hi(h_iv)), tl_hint)
    tr_a, rr_a = enclose_turning_point(H_iv, iv_pt(lo(h_iv)), tr_hint)
    tr_b, rr_b = enclose_turning_point(H_iv, iv_pt(hi(h_iv)), tr_hint)
    tl_iv = iv_hull(tl_a, tl_b)
    rl_iv = iv_hull(rl_a, rl_b)
    tr_iv = iv_hull(tr_a, tr_b)
    rr_iv = iv_hull(rr_a, rr_b)

    a_cut = hi(tl_iv) + mp.mpf(delta_cut)
    b_cut = lo(tr_iv) - mp.mpf(delta_cut)
    assert b_cut > a_cut

    # Left cap: int_{r_-}^{r_+} (P_r / |H_theta|) dr
    rp_a, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(a_cut), True)
    rm_a, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(a_cut), False)
    cap_l_th = iv_pair(lo(tl_iv), a_cut)
    r_cap_l = iv_hull(iv_hull(rl_iv, rm_a), rp_a)
    jh_l = H_iv.eval_polar_jet(r_cap_l, cap_l_th)
    jp_l = P_iv.eval_polar_jet(r_cap_l, cap_l_th)
    assert iv_pos(jh_l[2]) and iv_neg(jh_l[3]), "Left cap H_rr > 0, H_th < 0 failed"
    d_cap_l = (rp_a - rm_a) * (jp_l[1] / iv_abs(jh_l[3]))

    # Right cap: int_{r_-}^{r_+} (P_r / |H_theta|) dr
    rp_b, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(b_cut), True)
    rm_b, _ = enclose_r_branch_osc(H_iv, h_iv, iv_pt(b_cut), False)
    cap_r_th = iv_pair(b_cut, hi(tr_iv))
    r_cap_r = iv_hull(iv_hull(rr_iv, rm_b), rp_b)
    jh_r = H_iv.eval_polar_jet(r_cap_r, cap_r_th)
    jp_r = P_iv.eval_polar_jet(r_cap_r, cap_r_th)
    assert iv_pos(jh_r[2]) and iv_pos(jh_r[3]), "Right cap H_rr > 0, H_th > 0 failed"
    d_cap_r = (rp_b - rm_b) * (jp_r[1] / iv_abs(jh_r[3]))

    # Smooth interior [a_cut, b_cut] with cosine-graded panels
    af, bf = float(a_cut), float(b_cut)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid = [a_cut]
    for i in range(1, n_int):
        u = -0.5 * math.pi + math.pi * i / n_int
        p = mp.mpf(midf + halff * math.sin(u))
        if p > grid[-1] and p < b_cut:
            grid.append(p)
    grid.append(b_cut)

    total = d_cap_l + d_cap_r
    r_min_osc = min(lo(r_cap_l), lo(r_cap_r))
    r_max_osc = max(hi(r_cap_l), hi(r_cap_r))
    for t0, t1 in zip(grid, grid[1:]):
        th_pan = iv_pair(t0, t1)
        w = iv_pt(t1) - iv_pt(t0)
        rp, hrp = enclose_r_branch_osc(H_iv, h_iv, th_pan, True)
        rm, hrm = enclose_r_branch_osc(H_iv, h_iv, th_pan, False)
        r_min_osc = min(r_min_osc, lo(rm))
        r_max_osc = max(r_max_osc, hi(rp))
        prp = P_iv.eval_polar_jet(rp, th_pan)[1]
        prm = P_iv.eval_polar_jet(rm, th_pan)[1]
        total = total + (prp / hrp - prm / hrm) * w
    return total, r_min_osc, r_max_osc, lo(tl_iv), hi(tr_iv)


def bound_osc_c0_c1(H_q, Psi_q, r_lo, r_hi, th_lo, th_hi, m_hr_sec, tau_max):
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
    m_x0 = l_x0 = m_d2x0 = m_x1 = l_x1 = m_q = l_q = m_d2q = mp.mpf(0)
    for ir in range(nr):
        ra = r_lo + (r_hi - r_lo) * mp.mpf(ir) / mp.mpf(nr)
        rb = r_hi if ir + 1 == nr else r_lo + (r_hi - r_lo) * mp.mpf(ir + 1) / mp.mpf(nr)
        rb_iv = iv_pair(ra, rb)
        for it in range(nt):
            ta = th_lo + (th_hi - th_lo) * mp.mpf(it) / mp.mpf(nt)
            tb = th_hi if it + 1 == nt else th_lo + (th_hi - th_lo) * mp.mpf(it + 1) / mp.mpf(nt)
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

    # All Gronwall algebra in outward-rounded iv!
    m_omega = lo(iv_pt(m_hr_sec) / iv_pt(r_hi))
    t_cap = hi(iv_pt(tau_max) * iv_rat(Fraction(115, 100)))
    e0 = hi(iv.exp(iv_pt(l_x0) * iv_pt(t_cap)))
    l_p1 = hi(iv_pt(l_x0) + iv_pt(1))
    e1 = hi(iv.exp(iv_pt(l_p1) * iv_pt(t_cap)))

    k_z = hi((iv_pt(m_x1) / iv_pt(max(l_x0, mp.mpf(1)))) * iv_pt(e0))
    denom_sec = lo(iv_pt(r_lo) * iv_pt(m_omega))
    k_tau = hi((iv_pt(2) / iv_pt(denom_sec)) * iv_pt(k_z))
    c_rem_0 = hi(iv_pt(tau_max) * iv_pt(l_q) * iv_pt(k_z) + iv_pt(m_q) * iv_pt(k_tau))

    k_w0 = hi(iv_pt(e0) / iv_pt(m_hr_sec))
    k_w1 = hi(((iv_pt(m_d2x0) * iv_pt(k_z) + iv_pt(l_x1)) * iv_pt(k_w0) / iv_pt(l_p1)) * iv_pt(e1))
    k_tau0_p = hi(iv_pt(k_w0) / iv_pt(denom_sec))
    k_tau_p = hi(
        (iv_pt(4) / iv_pt(denom_sec))
        * (
            iv_pt(k_w1)
            + iv_pt(l_x0) * iv_pt(k_w0) * iv_pt(k_tau)
            + (iv_pt(m_x0) + iv_pt(1))
            * iv_pt(k_w0)
            * (iv_pt(k_z) / iv_pt(r_lo) + (iv_pt(l_x0) * iv_pt(k_z) + iv_pt(m_x1)) / iv_pt(denom_sec))
        )
    )
    term_int = iv_pt(tau_max) * (iv_pt(l_q) * iv_pt(k_w1) + iv_pt(m_d2q) * iv_pt(k_z) * iv_pt(k_w0))
    term_bdry = (
        iv_pt(k_tau) * iv_pt(l_q) * (iv_pt(k_w0) + iv_pt(1))
        + iv_pt(m_q) * iv_pt(k_tau_p)
        + iv_pt(k_tau0_p) * iv_pt(l_q) * (iv_pt(k_z) + iv_pt(m_x0) * iv_pt(k_tau))
    )
    c_rem_1 = hi(term_int + term_bdry)

    g1 = lo(iv_rat(Fraction(1, 100)) / iv_pt(max(k_z, mp.mpf(1))))
    g2 = lo(iv_pt(tau_max) * iv_rat(Fraction(5, 100)) / iv_pt(max(k_tau, mp.mpf(1))))
    g3 = lo(iv_pt("0.5") / iv_pt(max(l_x1, mp.mpf(1))))
    g4 = lo(iv_pt(denom_sec) * iv_pt("0.25") / iv_pt(max(m_x1, mp.mpf(1))))
    gamma_tube = min(g1, g2, g3, g4)
    return c_rem_0, c_rem_1, gamma_tube, m_q, t_cap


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

    # 1. C0 opposite-sign endpoint check
    l_lo, _, _ = enclose_osc_value(H_iv, P_iv, h_lo_iv, hints["theta_l_lo"], hints["theta_r_lo"], 5e-5, 2048)
    l_hi, _, _ = enclose_osc_value(H_iv, P_iv, h_hi_iv, hints["theta_l_hi"], hints["theta_r_hi"], 5e-5, 2048)
    assert iv_neg(l_lo) and iv_pos(l_hi), f"Oscillation #{cid} opposite sign failed: lo={l_lo} hi={l_hi}"
    eps_c0 = min(iv_mig(l_lo), iv_mig(l_hi))

    # 2. Bracket-wide C1 hyperbolicity L'([h_lo, h_hi]) across 8 sub-intervals
    m_sub = 8
    d_hull = None
    r_osc_lo = None
    r_osc_hi = None
    th_osc_lo = None
    th_osc_hi = None
    for s in range(m_sub):
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * Fraction(s, m_sub)
        hb_q = h_hi_q if s + 1 == m_sub else h_lo_q + (h_hi_q - h_lo_q) * Fraction(s + 1, m_sub)
        sub_h = iv_pair(lo(iv_rat(ha_q)), hi(iv_rat(hb_q)))
        ds, rmin_s, rmax_s, tl_s, tr_s = enclose_osc_deriv_wide(
            H_iv, P_iv, sub_h, hints["theta_l_lo"], hints["theta_r_lo"], 0.002, 1024
        )
        assert iv_pos(ds), f"Oscillation #{cid} sub {s} L' not positive: {ds}"
        d_hull = ds if d_hull is None else iv_hull(d_hull, ds)
        r_osc_lo = rmin_s if r_osc_lo is None else min(r_osc_lo, rmin_s)
        r_osc_hi = rmax_s if r_osc_hi is None else max(r_osc_hi, rmax_s)
        th_osc_lo = tl_s if th_osc_lo is None else min(th_osc_lo, tl_s)
        th_osc_hi = tr_s if th_osc_hi is None else max(th_osc_hi, tr_s)
    delta_c1 = iv_mig(d_hull)

    # 3. Rigorous unperturbed period enclosure tau(h) = (1/2) L'_{Psi=1}(h) over [h_lo, h_hi]
    p_one_iv = Poly2Iv({(2, 0): Fraction(1), (0, 2): Fraction(1)})
    tau_max = mp.mpf(0)
    for s in range(4):
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * Fraction(s, 4)
        hb_q = h_hi_q if s == 3 else h_lo_q + (h_hi_q - h_lo_q) * Fraction(s + 1, 4)
        sub_h = iv_pair(lo(iv_rat(ha_q)), hi(iv_rat(hb_q)))
        dt, _, _, _, _ = enclose_osc_deriv_wide(
            H_iv, p_one_iv, sub_h, hints["theta_l_lo"], hints["theta_r_lo"], 0.006, 384
        )
        tau_max = max(tau_max, hi(dt * iv_pt("0.5")))

    # 4. Section transversality on theta = th_well, outer branch
    rp_sec, _ = enclose_r_branch_osc(H_iv, iv_pair(lo(h_lo_iv), hi(h_hi_iv)), th_w_iv, True)
    r_sec_box = iv_pair(lo(rp_sec) - mp.mpf("0.01"), hi(rp_sec) + mp.mpf("0.01"))
    m_hr_sec = lo(H_iv.eval_polar_jet(r_sec_box, th_w_iv)[1])
    assert m_hr_sec > 0, "Section H_r not positive"

    # 5. Time-parameterized C0 + C1 Gronwall + variational bounds
    r_box_lo = max(r_osc_lo - mp.mpf("0.04"), mp.mpf("0.1"))
    r_box_hi = r_osc_hi + mp.mpf("0.04")
    th_box_lo = th_osc_lo - mp.mpf("0.04")
    th_box_hi = th_osc_hi + mp.mpf("0.04")
    c_rem_0, c_rem_1, gamma_tube, m_q, t_cap = bound_osc_c0_c1(
        H_q, Psi_q, r_box_lo, r_box_hi, th_box_lo, th_box_hi, m_hr_sec, tau_max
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
        f"tau<={float(tau_max):.4f} C0={float(c_rem_0):.2e} C1={float(c_rem_1):.2e}"
    )
    dh_act = iv_pt(t_cap) * gamma_iv * iv_pt(m_q)
    h_tube_lo = lo(h_lo_iv - dh_act)
    h_tube_hi = hi(h_hi_iv + dh_act)
    set_prec(old_prec)
    return {"id": cid, "kind": "single_well", "h_lo": h_tube_lo, "h_hi": h_tube_hi, "hr_sign": 0}


def export_tubes_json(tubes, out_path):
    # Pad outward by 1e-25 when serializing decimal strings so reloaded interval strictly encloses [h_lo, h_hi]
    rows = []
    for t in tubes:
        pad = max(abs(t["h_lo"]), abs(t["h_hi"]), mp.mpf(1)) * mp.mpf("1e-25")
        rows.append({
            "id": t["id"],
            "kind": t["kind"],
            "h_lo": mp.nstr(t["h_lo"] - pad, 45),
            "h_hi": mp.nstr(t["h_hi"] + pad, 45),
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
