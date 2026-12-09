#!/usr/bin/env julia
#=
Standalone read-only rigorous FLINT-Arb ball-arithmetic verifier (Julia 1.11 + Arblib.jl)
for the 21 strictly hyperbolic cubic limit cycles witness (data/witness.json).

Strict ball-arithmetic & proof-hygiene policy:
  - All inequalities use explicit Arf endpoints (lbound/ubound/abs_lbound/abs_ubound)
    or explicit Arblib predicates; NEVER unsafe overlapping Arb comparisons.
  - Zero Float64 rounding in any panel endpoint, envelope, Lipschitz/Gronwall
    constant, norm, or Lean threshold comparison. Float64/midpoint scalar guesses
    (root seeds, Newton/Krawczyk centers, preconditioner Y) are untrusted hints
    validated exclusively by rigorous FLINT-Arb ball contraction.
  - All rational inputs and panel partitions use exact Rational{BigInt} arithmetic
    converted to FLINT-Arb balls via Arb(string(num); prec) / Arb(string(den); prec).
  - Rotation cycles (#00..#19, including far-outer #18, #19):
      * 4 exact rational arctan charts (zero trig) with exact Q[s] seam identity
        H^(c)(s, +1) == H^((c+1) mod 4)(s, -1).
      * Exact Rational{BigInt} panel partition of [-1, 1] per chart with strict
        interior Interval Newton contraction N(S_k) subset int(S_k) and strict
        radial derivative sign on EVERY panel.
      * Adjacent-panel gluing at EVERY interior panel boundary and 4-chart gluing
        at all 4 seams t = +1 <-> t = -1 -> single globally defined, C^omega,
        2*pi-periodic radial branch r_i(h, theta) for every rotation cycle.
      * Branch-identity gluing tying h_lo, h_hi, h_mid to the bracket-wide tube.
  - Single-well oscillation (#20):
      * Parametrized 2D Krawczyk contraction directly over each FULL energy
        sub-interval H_sub = [h_m, h_{m+1}] (no endpoint-hull shortcut!) with
        strict interior containment K(B; H_sub) subset int(B) AND explicit
        operator norm ||I - Y * DG(B)||_inf < 1.
      * Sub-interval turning-point gluing at every energy interface h_{m+1}
        plus endpoint-to-sub-interval gluing -> globally continuous unique
        C^omega turning-point curves (theta_L(h), r_L(h)), (theta_R(h), r_R(h)).
      * Exact dyadic Rational{BigInt} cutpoints and interior panel grid with
        strict panel-to-panel gluing on r_+(h, theta), r_-(h, theta) and
        gluing to the singularity-free r-variable end caps.
      * Complete time-domain Gronwall + tube-invariance + 2D return-window
        transversality + first-return uniqueness + variational Gronwall +
        explicit perturbed return-time derivative tau_gamma'(h) remainder bound.
=#

using Arblib
using JSON
using Printf

const DEFAULT_PREC = 384
const D_TAYLOR = 20

# =============================================================================
# Strict FLINT-Arb endpoint helpers
# =============================================================================
@inline arb_lo(x::Arb) = lbound(Arf, x)
@inline arb_hi(x::Arb) = ubound(Arf, x)
@inline arb_mag(x::Arb) = abs_ubound(Arf, x)
@inline arb_mig(x::Arb) = abs_lbound(Arf, x)
@inline arb_mid(x::Arb) = midpoint(Arb, x)
@inline arb_mid_arf(x::Arb) = midpoint(Arf, x)
@inline arb_mid_f64(x::Arb) = Float64(midpoint(Arf, x))
@inline arb_pos(x::Arb) = arb_lo(x) > 0
@inline arb_neg(x::Arb) = arb_hi(x) < 0
@inline arb_has_zero(x::Arb) = !iszero(Arblib.contains_zero(x))
@inline arb_subset(inner::Arb, outer::Arb) = !iszero(Arblib.contains(outer, inner))
@inline arb_strict_subset(inner::Arb, outer::Arb) = (arb_lo(inner) > arb_lo(outer)) && (arb_hi(inner) < arb_hi(outer))
@inline arb_hull(a::Arb, b::Arb) = Arblib.union(a, b)
@inline arb_pair(a::Arf, b::Arf, prec::Int) = Arb((a, b); prec = prec)

@inline function arb_mid_clamped_arf(x::Arb)::Arf
    a = arb_lo(x)
    b = arb_hi(x)
    m = arb_mid_arf(x)
    if m < a; return a; end
    if m > b; return b; end
    return m
end

@inline function arb_width_arf(x::Arb)
    p = precision(x)
    d = Arb(arb_hi(x); prec = p) - Arb(arb_lo(x); prec = p)
    return arb_mag(d)
end

@inline function arb_from_center_rad(c::Arf, rad::Arf, prec::Int)
    cb = Arb(c; prec = prec)
    rb = Arb(rad; prec = prec)
    return arb_pair(arb_lo(cb - rb), arb_hi(cb + rb), prec)
end

@inline function arb_pad_box(box::Arb, rad::Arf, prec::Int)
    rb = Arb(rad; prec = prec)
    return arb_pair(arb_lo(Arb(arb_lo(box); prec = prec) - rb),
                    arb_hi(Arb(arb_hi(box); prec = prec) + rb), prec)
end

@inline function rat_to_arb(q::Rational{BigInt}, prec::Int)
    return Arb(string(numerator(q)); prec = prec) / Arb(string(denominator(q)); prec = prec)
end

@inline function snap_dyadic_rat(val_f::Float64, bits::Int = 30)::Rational{BigInt}
    scale = BigInt(1) << bits
    return round(BigInt, val_f * Float64(scale)) // scale
end

function parse_rat(s::AbstractString)::Rational{BigInt}
    parts = split(strip(s), "/")
    if length(parts) == 1
        return Rational{BigInt}(parse(BigInt, parts[1]), BigInt(1))
    elseif length(parts) == 2
        return parse(BigInt, parts[1]) // parse(BigInt, parts[2])
    else
        error("Invalid rational string: $s")
    end
end

# =============================================================================
# Exact rational polynomial algebra & JSON audit
# =============================================================================
const PolyQ = Dict{Tuple{Int, Int}, Rational{BigInt}}

function load_poly_q(terms)::PolyQ
    p = PolyQ()
    for t in terms
        i = Int(t["i"])
        j = Int(t["j"])
        q = parse_rat(string(t["coeff"]))
        @assert string(numerator(q)) == string(t["num"]) "num mismatch at ($i,$j)"
        @assert string(denominator(q)) == string(t["den"]) "den mismatch at ($i,$j)"
        if q != 0
            p[(i, j)] = q
        end
    end
    return p
end

function poly_dx_q(p::PolyQ)::PolyQ
    out = PolyQ()
    for ((i, j), c) in p
        if i > 0
            out[(i - 1, j)] = c * i
        end
    end
    return out
end

function poly_dy_q(p::PolyQ)::PolyQ
    out = PolyQ()
    for ((i, j), c) in p
        if j > 0
            out[(i, j - 1)] = c * j
        end
    end
    return out
end

function poly_add_q(a::PolyQ, b::PolyQ)::PolyQ
    out = copy(a)
    for (k, v) in b
        nv = get(out, k, BigInt(0) // BigInt(1)) + v
        if nv == 0
            delete!(out, k)
        else
            out[k] = nv
        end
    end
    return out
end

function poly_neg_q(a::PolyQ)::PolyQ
    return PolyQ(k => -v for (k, v) in a)
end

function poly_mul_q(a::PolyQ, b::PolyQ)::PolyQ
    out = PolyQ()
    for ((i1, j1), c1) in a
        for ((i2, j2), c2) in b
            k = (i1 + i2, j1 + j2)
            out[k] = get(out, k, BigInt(0) // BigInt(1)) + c1 * c2
        end
    end
    filter!(kv -> kv.second != 0, out)
    return out
end

function verify_exact_json_algebra(w)
    H = load_poly_q(w["H_terms"])
    Psi = load_poly_q(w["Psi_terms"])
    P_vf = load_poly_q(w["P_vf_terms"])
    Q_vf = load_poly_q(w["Q_vf_terms"])
    gamma = parse_rat(string(w["gamma_q"]))
    @assert gamma == BigInt(1) // (BigInt(10)^Int(w["gamma_exp_k"]))
    @assert maximum(i + j for (i, j) in keys(H)) == 4
    @assert maximum(i + j for (i, j) in keys(Psi)) == 2
    @assert maximum(i + j for (i, j) in keys(P_vf)) == 3
    @assert maximum(i + j for (i, j) in keys(Q_vf)) == 3

    Hx = poly_dx_q(H)
    Hy = poly_dy_q(H)
    P_exp = poly_add_q(poly_neg_q(Hy), poly_mul_q(PolyQ((1, 0) => gamma), Psi))
    Q_exp = poly_add_q(Hx, poly_mul_q(PolyQ((0, 1) => gamma), Psi))
    @assert P_exp == P_vf "P_vf != -H_y + gamma*x*Psi"
    @assert Q_exp == Q_vf "Q_vf != H_x + gamma*y*Psi"

    lhs = poly_add_q(poly_mul_q(Hx, P_vf), poly_mul_q(Hy, Q_vf))
    rad = poly_add_q(poly_mul_q(PolyQ((1, 0) => BigInt(1) // BigInt(1)), Hx),
                     poly_mul_q(PolyQ((0, 1) => BigInt(1) // BigInt(1)), Hy))
    rhs = poly_mul_q(PolyQ((0, 0) => gamma), poly_mul_q(Psi, rad))
    @assert lhs == rhs "Polar energy identity failed"

    brackets = w["brackets"]
    @assert length(brackets) == 21
    inner_b = Tuple{Rational{BigInt}, Rational{BigInt}, Int}[]
    outer_b = Tuple{Rational{BigInt}, Rational{BigInt}, Int}[]
    sw_cnt = 0
    for b in brackets
        h_lo = parse_rat(string(b["h_lo"]))
        h_hi = parse_rat(string(b["h_hi"]))
        @assert h_lo < h_hi
        bq = b["budget_q"]
        eps_lb = parse_rat(string(bq["eps_c0_lb"]))
        del_lb = parse_rat(string(bq["delta_c1_lb"]))
        c0_ub = parse_rat(string(bq["c_rem_0_ub"]))
        c1_ub = parse_rat(string(bq["c_rem_1_ub"]))
        gt_lb = parse_rat(string(bq["gamma_tube_lb"]))
        @assert c0_ub * gamma * 10 < eps_lb
        @assert c1_ub * gamma * 10 < del_lb
        @assert gamma <= gt_lb
        k = string(b["kind"])
        if k == "inner_rotation"
            push!(inner_b, (h_lo, h_hi, Int(b["id"])))
        elseif k == "outer_rotation" || k == "far_outer_rotation"
            push!(outer_b, (h_lo, h_hi, Int(b["id"])))
        elseif k == "single_well"
            sw_cnt += 1
        end
    end
    @assert length(inner_b) == 9 && length(outer_b) == 11 && sw_cnt == 1
    for grp in (inner_b, outer_b)
        sort!(grp; by = z -> z[1])
        for idx in 1:(length(grp) - 1)
            @assert grp[idx][2] < grp[idx + 1][1] "Overlapping brackets!"
        end
    end
    return H, Psi, P_vf, Q_vf, gamma
end

# =============================================================================
# Polar & Cartesian Arb polynomial evaluators
# =============================================================================
struct Poly2Arb
    terms::Vector{Tuple{Int, Int, Arb}}
    # Untrusted Float64 coefficients used ONLY for initial root-seed proposals
    terms_f::Vector{Tuple{Int, Int, Float64}}
    deg::Int
    prec::Int
end

function Poly2Arb(pq::PolyQ, prec::Int)
    ts = Tuple{Int, Int, Arb}[]
    tf = Tuple{Int, Int, Float64}[]
    deg = 0
    for ((i, j), c) in pq
        push!(ts, (i, j, rat_to_arb(c, prec)))
        push!(tf, (i, j, Float64(c)))
        deg = max(deg, i + j)
    end
    return Poly2Arb(ts, tf, deg, prec)
end

function eval_xy(p::Poly2Arb, x::Arb, y::Arb)::Arb
    pr = p.prec
    xp = Vector{Arb}(undef, p.deg + 1)
    yp = Vector{Arb}(undef, p.deg + 1)
    xp[1] = Arb(1; prec = pr)
    yp[1] = Arb(1; prec = pr)
    for k in 1:p.deg
        xp[k + 1] = xp[k] * x
        yp[k + 1] = yp[k] * y
    end
    acc = Arb(0; prec = pr)
    for (i, j, c) in p.terms
        acc += c * xp[i + 1] * yp[j + 1]
    end
    return acc
end

function eval_polar_jet(p::Poly2Arb, r::Arb, th::Arb)
    pr = p.prec
    ct = cos(th)
    st = sin(th)
    cp = Vector{Arb}(undef, p.deg + 1)
    sp = Vector{Arb}(undef, p.deg + 1)
    cp[1] = Arb(1; prec = pr)
    sp[1] = Arb(1; prec = pr)
    for k in 1:p.deg
        cp[k + 1] = cp[k] * ct
        sp[k + 1] = sp[k] * st
    end
    ak = [Arb(0; prec = pr) for _ in 0:p.deg]
    ak_th = [Arb(0; prec = pr) for _ in 0:p.deg]
    for (i, j, c) in p.terms
        k = i + j
        ak[k + 1] += c * cp[i + 1] * sp[j + 1]
        dt = Arb(0; prec = pr)
        if i > 0
            dt -= Arb(i; prec = pr) * cp[i] * sp[j + 2]
        end
        if j > 0
            dt += Arb(j; prec = pr) * cp[i + 2] * sp[j]
        end
        ak_th[k + 1] += c * dt
    end
    f = ak[p.deg + 1]
    fr = Arb(0; prec = pr)
    frr = Arb(0; prec = pr)
    fth = ak_th[p.deg + 1]
    frth = Arb(0; prec = pr)
    two = Arb(2; prec = pr)
    for k in (p.deg - 1):-1:0
        frr = frr * r + two * fr
        fr = fr * r + f
        f = f * r + ak[k + 1]
        frth = frth * r + fth
        fth = fth * r + ak_th[k + 1]
    end
    return (f, fr, frr, fth, frth)
end

function eval_radial_f(p::Poly2Arb, th_f::Float64)
    ct, st = cos(th_f), sin(th_f)
    ak = zeros(Float64, p.deg + 1)
    for (i, j, c) in p.terms_f
        ak[i + j + 1] += c * (ct^i) * (st^j)
    end
    return ak
end

# =============================================================================
# 1. Global Radial Convexity Certification
# =============================================================================
function verify_convexity(w, H_arb::Poly2Arb, prec::Int)
    r_a_q = parse_rat(string(w["valley_annulus_q"][1]))
    r_b_q = parse_rat(string(w["valley_annulus_q"][2]))
    c_min_lb = parse_rat(string(w["c_min_convexity_lb_q"]))
    r_a = rat_to_arb(r_a_q, prec)
    r_b = rat_to_arb(r_b_q, prec)

    n_r = 16
    r_boxes = Vector{Arb}(undef, n_r)
    for ir in 0:(n_r - 1)
        ra_q = r_a_q + (r_b_q - r_a_q) * (BigInt(ir) // BigInt(n_r))
        rb_q = (ir + 1 == n_r) ? r_b_q : r_a_q + (r_b_q - r_a_q) * (BigInt(ir + 1) // BigInt(n_r))
        r_boxes[ir + 1] = arb_pair(arb_lo(rat_to_arb(ra_q, prec)), arb_hi(rat_to_arb(rb_q, prec)), prec)
    end

    n_th = 1024
    two_pi = Arb(2; prec = prec) * Arb(pi; prec = prec)
    two_pi_hi = arb_hi(two_pi)
    n_th_a = Arb(n_th; prec = prec)
    min_hrr = Arf(Inf; prec = prec)
    max_hr_a = Arf(-Inf; prec = prec)
    min_hr_b = Arf(Inf; prec = prec)
    for k in 0:(n_th - 1)
        t0 = arb_lo((two_pi * Arb(k; prec = prec)) / n_th_a)
        t1 = (k + 1 == n_th) ? two_pi_hi : arb_hi((two_pi * Arb(k + 1; prec = prec)) / n_th_a)
        th = arb_pair(t0, t1, prec)
        for rb in r_boxes
            _, _, hrr, _, _ = eval_polar_jet(H_arb, rb, th)
            @assert arb_pos(hrr) "H_rr not positive on panel $k"
            if arb_lo(hrr) < min_hrr; min_hrr = arb_lo(hrr); end
        end
        _, hr_a, _, _, _ = eval_polar_jet(H_arb, r_a, th)
        _, hr_b, _, _, _ = eval_polar_jet(H_arb, r_b, th)
        @assert arb_neg(hr_a) "H_r(r_a) not negative on panel $k"
        @assert arb_pos(hr_b) "H_r(r_b) not positive on panel $k"
        if arb_hi(hr_a) > max_hr_a; max_hr_a = arb_hi(hr_a); end
        if arb_lo(hr_b) < min_hr_b; min_hr_b = arb_lo(hr_b); end
    end
    @assert min_hrr >= arb_hi(rat_to_arb(c_min_lb, prec)) "min H_rr below bound"
    @printf("  [PASS] Global radial convexity on r in [%.3f, %.3f] x [0, 2pi]: H_rr >= %.6f >= %.3f, H_r(r_a) <= %.4f < 0 < %.4f <= H_r(r_b).\n",
            Float64(r_a_q), Float64(r_b_q), Float64(min_hrr), Float64(c_min_lb), Float64(max_hr_a), Float64(min_hr_b))
end

# =============================================================================
# 2. Exact Rational Arctan Charts, Panel & 4-Chart Gluing, Taylor Quadrature
# =============================================================================
struct ChartPolyArb
    by_s::Vector{Vector{Arb}}
    by_s_q::Vector{Dict{Int, Rational{BigInt}}}
    deg::Int
    prec::Int
end

function ChartPolyArb(pq::PolyQ, chart::Int, mul_s2::Bool, prec::Int)
    max_d = maximum(i + j for (i, j) in keys(pq)) + (mul_s2 ? 2 : 0)
    by_s_q = [Dict{Int, Rational{BigInt}}() for _ in 0:max_d]
    for ((i, j), c) in pq
        d = i + j + (mul_s2 ? 2 : 0)
        if chart == 0
            sgn, td = 1, j
        elseif chart == 1
            sgn, td = (isodd(i) ? -1 : 1), i
        elseif chart == 2
            sgn, td = (isodd(i + j) ? -1 : 1), j
        elseif chart == 3
            sgn, td = (isodd(j) ? -1 : 1), i
        else
            error("Bad chart $chart")
        end
        by_s_q[d + 1][td] = get(by_s_q[d + 1], td, BigInt(0) // BigInt(1)) + (sgn == 1 ? c : -c)
    end
    by_s = Vector{Vector{Arb}}(undef, max_d + 1)
    for d in 0:max_d
        dict = by_s_q[d + 1]
        if isempty(dict)
            by_s[d + 1] = [Arb(0; prec = prec)]
        else
            mt = maximum(keys(dict))
            by_s[d + 1] = [rat_to_arb(get(dict, k, BigInt(0) // BigInt(1)), prec) for k in 0:mt]
        end
    end
    return ChartPolyArb(by_s, by_s_q, max_d, prec)
end

function eval_at_t_q(ch::ChartPolyArb, t_val_q::Rational{BigInt})::Dict{Int, Rational{BigInt}}
    out = Dict{Int, Rational{BigInt}}()
    for d in 0:ch.deg
        acc = BigInt(0) // BigInt(1)
        for (td, coeff) in ch.by_s_q[d + 1]
            acc += coeff * (t_val_q^td)
        end
        if acc != 0
            out[d] = acc
        end
    end
    return out
end

function verify_chart_seam_algebra(h_charts::Vector{ChartPolyArb})
    p1 = BigInt(1) // BigInt(1)
    m1 = BigInt(-1) // BigInt(1)
    for c in 0:3
        nxt = mod(c + 1, 4)
        @assert eval_at_t_q(h_charts[c + 1], p1) == eval_at_t_q(h_charts[nxt + 1], m1) "Chart seam algebra mismatch at $c -> $nxt"
    end
end

function eval_s_jet1(ch::ChartPolyArb, s::Arb, t::Arb)
    pr = ch.prec
    n = ch.deg + 1
    a = Vector{Arb}(undef, n)
    at = Vector{Arb}(undef, n)
    for d in 1:n
        cs = ch.by_s[d]
        v = cs[end]
        vt = Arb(0; prec = pr)
        for k in (length(cs) - 1):-1:1
            vt = vt * t + v
            v = v * t + cs[k]
        end
        a[d] = v
        at[d] = vt
    end
    val = a[n]
    ds = Arb(0; prec = pr)
    dt = at[n]
    for d in (n - 1):-1:1
        ds = ds * s + val
        val = val * s + a[d]
        dt = dt * s + at[d]
    end
    return (val, ds, dt)
end

function poly_shift_jet(coeffs::Vector{Arb}, t0::Arb, D::Int, prec::Int)
    res = [Arb(0; prec = prec) for _ in 1:(D + 1)]
    max_k = 0
    for idx in length(coeffs):-1:1
        c = coeffs[idx]
        new_max = min(max_k + 1, D)
        for k in new_max:-1:1
            res[k + 1] = res[k + 1] * t0 + res[k]
        end
        res[1] = res[1] * t0 + c
        max_k = new_max
    end
    return res
end

function jet_mul(a::Vector{Arb}, b::Vector{Arb}, D::Int, prec::Int)
    out = [Arb(0; prec = prec) for _ in 1:(D + 1)]
    for i in 0:D
        ai = a[i + 1]
        if iszero(ai)
            continue
        end
        for j in 0:(D - i)
            out[i + j + 1] += ai * b[j + 1]
        end
    end
    return out
end

function jet_div(a::Vector{Arb}, b::Vector{Arb}, D::Int, prec::Int)
    if arb_has_zero(b[1])
        return nothing
    end
    inv_b0 = Arb(1; prec = prec) / b[1]
    c = [Arb(0; prec = prec) for _ in 1:(D + 1)]
    for k in 0:D
        s = a[k + 1]
        for j in 1:k
            s -= b[j + 1] * c[k - j + 1]
        end
        c[k + 1] = s * inv_b0
    end
    return c
end

function compute_chart_jets(hc::ChartPolyArb, qc::ChartPolyArb, t0::Arb, s0::Arb, D::Int,
                            need_val::Bool, need_deriv::Bool)
    pr = hc.prec
    dh, dq = hc.deg, qc.deg
    md = max(dh, dq)
    a_jets = [poly_shift_jet(hc.by_s[d + 1], t0, D, pr) for d in 0:dh]
    q_jets = [poly_shift_jet(qc.by_s[d + 1], t0, D, pr) for d in 0:dq]
    s_pows = [[Arb(0; prec = pr) for _ in 1:(D + 1)] for _ in 0:md]
    s_pows[1][1] = Arb(1; prec = pr)
    s_pows[2][1] = s0
    for d in 2:md
        s_pows[d + 1][1] = s_pows[d][1] * s0
    end
    hs0 = Arb(0; prec = pr)
    for d in 1:dh
        hs0 += Arb(d; prec = pr) * a_jets[d + 1][1] * s_pows[d][1]
    end
    if arb_has_zero(hs0)
        return nothing
    end
    inv_hs0 = Arb(1; prec = pr) / hs0
    for k in 1:D
        for d in 2:dh
            acc = Arb(0; prec = pr)
            for j in 0:k
                acc += s_pows[d][k - j + 1] * s_pows[2][j + 1]
            end
            s_pows[d + 1][k + 1] = acc
        end
        rhs = Arb(0; prec = pr)
        for d in 0:dh
            for j in 0:k
                rhs += a_jets[d + 1][j + 1] * s_pows[d + 1][k - j + 1]
            end
        end
        sk = (-rhs) * inv_hs0
        s_pows[2][k + 1] = sk
        for d in 2:md
            s_pows[d + 1][k + 1] += Arb(d; prec = pr) * s_pows[d][1] * sk
        end
    end

    q_jet = nothing
    if need_val
        q_jet = [Arb(0; prec = pr) for _ in 1:(D + 1)]
        for d in 0:dq
            prod = jet_mul(q_jets[d + 1], s_pows[d + 1], D, pr)
            for k in 1:(D + 1)
                q_jet[k] += prod[k]
            end
        end
    end

    hs_jet = nothing
    qs_jet = nothing
    if need_deriv
        qs_jet = [Arb(0; prec = pr) for _ in 1:(D + 1)]
        for d in 1:dq
            prod = jet_mul(q_jets[d + 1], s_pows[d], D, pr)
            df = Arb(d; prec = pr)
            for k in 1:(D + 1)
                qs_jet[k] += df * prod[k]
            end
        end
        hs_jet = [Arb(0; prec = pr) for _ in 1:(D + 1)]
        for d in 1:dh
            prod = jet_mul(a_jets[d + 1], s_pows[d], D, pr)
            df = Arb(d; prec = pr)
            for k in 1:(D + 1)
                hs_jet[k] += df * prod[k]
            end
        end
    end
    return (hs_jet, q_jet, qs_jet)
end

function find_branch_radius_f(H_arb::Poly2Arb, th_f::Float64, h_f::Float64, outer::Bool)::Float64
    ak = eval_radial_f(H_arb, th_f)
    rs = 1.0
    for _ in 1:25
        hr = ak[2] + rs * (2 * ak[3] + rs * (3 * ak[4] + rs * 4 * ak[5]))
        hrr = 2 * ak[3] + rs * (6 * ak[4] + rs * 12 * ak[5])
        rs -= hr / hrr
    end
    if outer
        a = rs
        b = max(2.5, (abs(h_f) / max(ak[5], 0.5))^0.25 * 2.5 + 3.0)
        while ak[1] + b * (ak[2] + b * (ak[3] + b * (ak[4] + b * ak[5]))) < h_f
            b *= 2.0
        end
        for _ in 1:60
            m = 0.5 * (a + b)
            v = ak[1] + m * (ak[2] + m * (ak[3] + m * (ak[4] + m * ak[5])))
            if v < h_f; a = m; else; b = m; end
        end
        return 0.5 * (a + b)
    else
        a, b = 0.0, rs
        for _ in 1:60
            m = 0.5 * (a + b)
            v = ak[1] + m * (ak[2] + m * (ak[3] + m * (ak[4] + m * ak[5])))
            if v > h_f; a = m; else; b = m; end
        end
        return 0.5 * (a + b)
    end
end

function verify_chart_gluing(hc::ChartPolyArb, h_iv::Arb, t_pt_iv::Arb,
                             s_left::Arb, s_right::Arb, outer::Bool, label::String)
    pr = hc.prec
    u_base = arb_hull(s_left, s_right)
    w_u = arb_width_arf(u_base)
    scale_floor = arb_hi(Arb(max(arb_mag(u_base), Arf(1; prec = pr)); prec = pr) /
                         (Arb(10; prec = pr)^40))

    function try_box(u_box::Arb, c_pt::Arf)::Bool
        if !arb_pos(u_box)
            return false
        end
        @assert arb_subset(s_left, u_box) && arb_subset(s_right, u_box)
        df = eval_s_jet1(hc, u_box, t_pt_iv)[2]
        if outer && !arb_pos(df)
            return false
        end
        if !outer && !arb_neg(df)
            return false
        end
        @assert arb_lo(u_box) <= c_pt <= arb_hi(u_box)
        fc = eval_s_jet1(hc, Arb(c_pt; prec = pr), t_pt_iv)[1] - h_iv
        n_iv = Arb(c_pt; prec = pr) - fc / df
        return arb_strict_subset(n_iv, u_box)
    end

    if try_box(u_base, arb_mid_clamped_arf(u_base))
        return u_base
    end

    # Fallback: untrusted scalar polish inside u_base + mild outward pads
    hm = arb_mid(h_iv)
    c_guess = arb_mid_clamped_arf(u_base)
    for _ in 1:8
        fv, dfv, _ = eval_s_jet1(hc, Arb(c_guess; prec = pr), t_pt_iv)
        dfm = arb_mid(dfv)
        if arb_mag(dfm) < Arf(1e-30; prec = pr)
            break
        end
        step = (arb_mid(fv) - hm) / dfm
        c_next = arb_mid_arf(Arb(c_guess; prec = pr) - step)
        if arb_lo(u_base) <= c_next <= arb_hi(u_base)
            c_guess = c_next
        else
            break
        end
        if arb_mag(step) < Arf(1e-90; prec = pr)
            break
        end
    end

    pad_fracs = (BigInt(0)//BigInt(1), BigInt(1)//BigInt(64), BigInt(1)//BigInt(16),
                 BigInt(1)//BigInt(4), BigInt(1)//BigInt(1), BigInt(4)//BigInt(1))
    for pf in pad_fracs
        u_box = if pf == 0
            u_base
        else
            pad_r = max(arb_hi(Arb(w_u; prec = pr) * rat_to_arb(pf, pr)), scale_floor)
            arb_pad_box(u_base, pad_r, pr)
        end
        c = (arb_lo(u_box) <= c_guess <= arb_hi(u_box)) ? c_guess : arb_mid_clamped_arf(u_box)
        if try_box(u_box, c)
            return u_box
        end
    end
    error("Failed rigorous 1D chart gluing ($label)")
end

function enclose_s_on_panel(hc::ChartPolyArb, h_iv::Arb,
                            t0_q::Rational{BigInt}, t1_q::Rational{BigInt},
                            s_hint::Float64, outer::Bool)
    pr = hc.prec
    t0_iv = rat_to_arb(t0_q, pr)
    t1_iv = rat_to_arb(t1_q, pr)
    t_box = arb_pair(arb_lo(t0_iv), arb_hi(t1_iv), pr)
    tm_q = (t0_q + t1_q) // 2
    tm_iv = rat_to_arb(tm_q, pr)
    hm = arb_mid(h_iv)

    sm = Arb(s_hint; prec = pr)
    tol_p = Arf(1e-95; prec = pr)
    for _ in 1:16
        fv, dfv, _ = eval_s_jet1(hc, sm, tm_iv)
        f_m = arb_mid(fv) - hm
        df_m = arb_mid(dfv)
        if arb_mag(df_m) < Arf(1e-30; prec = pr)
            return nothing
        end
        step = f_m / df_m
        sm = arb_mid(sm - step)
        if arb_mag(step) < tol_p
            break
        end
    end

    _, hs_m, ht_m = eval_s_jet1(hc, sm, tm_iv)
    if arb_has_zero(hs_m)
        return nothing
    end
    rad_h = arb_hi(Arb(arb_width_arf(h_iv); prec = pr) / Arb(arb_mig(hs_m); prec = pr))
    rad_init = max(arb_hi(Arb(rad_h; prec = pr) * Arb(2; prec = pr)), Arf(1e-90; prec = pr))
    s_mid_iv = arb_from_center_rad(arb_mid_arf(sm), rad_init, pr)
    verified_mid = false
    for _ in 1:10
        c = arb_mid_clamped_arf(s_mid_iv)
        fc = eval_s_jet1(hc, Arb(c; prec = pr), tm_iv)[1] - h_iv
        df = eval_s_jet1(hc, s_mid_iv, tm_iv)[2]
        if arb_has_zero(df)
            return nothing
        end
        if outer && !arb_pos(df); return nothing; end
        if !outer && !arb_neg(df); return nothing; end
        n_iv = Arb(c; prec = pr) - fc / df
        if arb_strict_subset(n_iv, s_mid_iv) && arb_pos(s_mid_iv)
            s_mid_iv = n_iv
            verified_mid = true
            c2 = arb_mid_clamped_arf(s_mid_iv)
            fc2 = eval_s_jet1(hc, Arb(c2; prec = pr), tm_iv)[1] - h_iv
            df2 = eval_s_jet1(hc, s_mid_iv, tm_iv)[2]
            if !arb_has_zero(df2)
                n2 = Arb(c2; prec = pr) - fc2 / df2
                if arb_strict_subset(n2, s_mid_iv) && arb_pos(n2)
                    s_mid_iv = n2
                end
            end
            break
        end
        w_new = max(arb_width_arf(s_mid_iv), arb_width_arf(n_iv))
        s_mid_iv = arb_from_center_rad(c, arb_hi(Arb(w_new; prec = pr) * Arb(2; prec = pr)), pr)
    end
    if !verified_mid
        return nothing
    end

    w_t = arb_width_arf(t_box)
    slope = arb_hi(Arb(arb_mag(ht_m); prec = pr) / Arb(arb_mig(hs_m); prec = pr))
    r_box_init = max(
        arb_hi((Arb(slope; prec = pr) * Arb(w_t; prec = pr) + Arb(arb_width_arf(s_mid_iv); prec = pr)) * Arb(2; prec = pr)),
        Arf(1e-70; prec = pr),
    )
    s_box = arb_from_center_rad(arb_mid_clamped_arf(s_mid_iv), r_box_init, pr)
    verified_box = false
    min_hs = Arf(0; prec = pr)
    for _ in 1:10
        c = arb_mid_clamped_arf(s_box)
        fc = eval_s_jet1(hc, Arb(c; prec = pr), t_box)[1] - h_iv
        df = eval_s_jet1(hc, s_box, t_box)[2]
        if arb_has_zero(df)
            return nothing
        end
        if outer && !arb_pos(df); return nothing; end
        if !outer && !arb_neg(df); return nothing; end
        n_iv = Arb(c; prec = pr) - fc / df
        if arb_strict_subset(n_iv, s_box) && arb_pos(s_box)
            s_box = n_iv
            df_tight = eval_s_jet1(hc, s_box, t_box)[2]
            if outer && !arb_pos(df_tight); return nothing; end
            if !outer && !arb_neg(df_tight); return nothing; end
            min_hs = arb_mig(df_tight)
            verified_box = true
            break
        end
        w_new = max(arb_width_arf(s_box), arb_width_arf(n_iv))
        s_box = arb_from_center_rad(c, arb_hi(Arb(w_new; prec = pr) * Arb(2; prec = pr)), pr)
    end
    if !verified_box
        return nothing
    end
    return (s_mid_iv, s_box, min_hs)
end

function certify_rotation_taylor(h_charts::Vector{ChartPolyArb}, q_charts::Vector{ChartPolyArb},
                                 H_arb::Poly2Arb, h_iv::Arb, outer::Bool, n_per_chart::Int,
                                 rtol_v::Arf, rtol_d::Arf, D::Int, prec::Int;
                                 need_val::Bool = true, need_deriv::Bool = true)
    total_val = Arb(0; prec = prec)
    total_deriv = Arb(0; prec = prec)
    min_abs_hr = Arf(Inf; prec = prec)
    r_min = Arf(Inf; prec = prec)
    r_max = Arf(0; prec = prec)
    panels = 0
    hm_f = arb_mid_f64(h_iv)
    one_a = Arb(1; prec = prec)
    two_a = Arb(2; prec = prec)
    half_a = Arb(1; prec = prec) / Arb(2; prec = prec)
    chart_panels = [Tuple{Rational{BigInt}, Rational{BigInt}, Arb}[] for _ in 1:4]
    m1_q = BigInt(-1) // BigInt(1)
    p1_q = BigInt(1) // BigInt(1)
    z0_q = BigInt(0) // BigInt(1)
    min_w_enc = BigInt(1) // (BigInt(10)^7)
    min_w_ref = BigInt(1) // (BigInt(10)^6)

    for chart in 0:3
        hc = h_charts[chart + 1]
        qc = q_charts[chart + 1]
        stack = Tuple{Rational{BigInt}, Rational{BigInt}}[]
        for i in 0:(n_per_chart - 1)
            t0_q = m1_q + (BigInt(2 * i) // BigInt(n_per_chart))
            t1_q = (i + 1 == n_per_chart) ? p1_q : (m1_q + (BigInt(2 * (i + 1)) // BigInt(n_per_chart)))
            push!(stack, (t0_q, t1_q))
        end
        while !isempty(stack)
            t0_q, t1_q = pop!(stack)
            panels += 1
            @assert panels <= 25000 "Too many panels in rotation integrator"
            t0_iv = rat_to_arb(t0_q, prec)
            t1_iv = rat_to_arb(t1_q, prec)
            t_box = arb_pair(arb_lo(t0_iv), arb_hi(t1_iv), prec)
            tm_q = (t0_q + t1_q) // 2
            tm_iv = rat_to_arb(tm_q, prec)

            # Untrusted Float64 root-seed proposal
            tm_f = Float64(tm_q)
            th_f = chart * (0.5 * pi) + atan(tm_f)
            r_f = find_branch_radius_f(H_arb, th_f, hm_f, outer)
            s_hint = r_f / sqrt(1.0 + tm_f * tm_f)

            enc = enclose_s_on_panel(hc, h_iv, t0_q, t1_q, s_hint, outer)
            if enc === nothing
                @assert (t1_q - t0_q) > min_w_enc "Failed enclose_s"
                push!(stack, (t0_q, tm_q)); push!(stack, (tm_q, t1_q))
                continue
            end
            s_mid_iv, s_box, hs_min = enc

            if need_val || need_deriv
                mid_j = compute_chart_jets(hc, qc, tm_iv, s_mid_iv, D, need_val, need_deriv)
                box_j = compute_chart_jets(hc, qc, t_box, s_box, D, need_val, need_deriv)
                if mid_j === nothing || box_j === nothing
                    @assert (t1_q - t0_q) > min_w_enc "Failed jets"
                    push!(stack, (t0_q, tm_q)); push!(stack, (tm_q, t1_q))
                    continue
                end
                hs_m, q_m, qs_m = mid_j
                hs_b, q_b, qs_b = box_j
                d_m = need_deriv ? jet_div(qs_m, hs_m, D, prec) : nothing
                d_b = need_deriv ? jet_div(qs_b, hs_b, D, prec) : nothing
                if need_deriv && (d_m === nothing || d_b === nothing)
                    @assert (t1_q - t0_q) > min_w_enc "Failed jet_div"
                    push!(stack, (t0_q, tm_q)); push!(stack, (tm_q, t1_q))
                    continue
                end
                rho = (t1_iv - t0_iv) * half_a
                rho2 = rho * rho
                rpow = rho
                pan_v = Arb(0; prec = prec)
                pan_d = Arb(0; prec = prec)
                for m in 0:(div(D, 2) - 1)
                    k = 2 * m
                    wt = (two_a * rpow) / Arb(k + 1; prec = prec)
                    if need_val; pan_v += wt * q_m[k + 1]; end
                    if need_deriv; pan_d += wt * d_m[k + 1]; end
                    rpow = rpow * rho2
                end
                rem_wt = (two_a * rpow) / Arb(D + 1; prec = prec)
                rem_v = need_val ? rem_wt * q_b[D + 1] : Arb(0; prec = prec)
                rem_d = need_deriv ? rem_wt * d_b[D + 1] : Arb(0; prec = prec)
                if ((need_val && arb_width_arf(rem_v) > rtol_v) ||
                    (need_deriv && arb_width_arf(rem_d) > rtol_d)) &&
                    (t1_q - t0_q) > min_w_ref
                    push!(stack, (t0_q, tm_q)); push!(stack, (tm_q, t1_q))
                    continue
                end
                if need_val; total_val += pan_v + rem_v; end
                if need_deriv; total_deriv += pan_d + rem_d; end
            end

            push!(chart_panels[chart + 1], (t0_q, t1_q, s_box))

            sec_t = sqrt(one_a + t_box * t_box)
            hr_min = arb_lo(Arb(hs_min; prec = prec) / sec_t)
            if hr_min < min_abs_hr; min_abs_hr = hr_min; end
            r_box = s_box * sec_t
            if arb_lo(r_box) < r_min; r_min = arb_lo(r_box); end
            if arb_hi(r_box) > r_max; r_max = arb_hi(r_box); end
        end
    end

    # Obligation 1: Exact gap-free tiling + adjacent-panel gluing on every chart
    panel_gluings = 0
    s_anchor_t0 = nothing
    for chart in 0:3
        plist = chart_panels[chart + 1]
        sort!(plist; by = item -> item[1])
        @assert !isempty(plist)
        @assert plist[1][1] == m1_q "Chart $chart does not start at -1"
        @assert plist[end][2] == p1_q "Chart $chart does not end at +1"
        for k in 1:(length(plist) - 1)
            _, t1_a, s_a = plist[k]
            t0_b, _, s_b = plist[k + 1]
            @assert t1_a == t0_b "Gap between panels $k and $(k + 1) on chart $chart"
            verify_chart_gluing(h_charts[chart + 1], h_iv, rat_to_arb(t1_a, prec), s_a, s_b, outer, "c$(chart):p$(k)")
            panel_gluings += 1
            if chart == 0 && t1_a == z0_q
                s_anchor_t0 = arb_hull(s_a, s_b)
            end
        end
        if chart == 0 && s_anchor_t0 === nothing
            for (t0_a, t1_a, s_a) in plist
                if t0_a <= z0_q && z0_q <= t1_a
                    s_anchor_t0 = s_a
                    break
                end
            end
        end
    end
    @assert s_anchor_t0 !== nothing "Missing chart-0 t=0 anchor panel"

    # Obligation 1: Inter-chart 4-seam gluing (global 2*pi-periodicity on S^1)
    p1_iv = rat_to_arb(p1_q, prec)
    m1_iv = rat_to_arb(m1_q, prec)
    for chart in 0:3
        nxt = mod(chart + 1, 4)
        s_end = chart_panels[chart + 1][end][3]
        s_beg = chart_panels[nxt + 1][1][3]
        verify_chart_gluing(h_charts[chart + 1], h_iv, p1_iv, s_end, s_beg, outer, "seam$(chart)->$(nxt)(+1)")
        verify_chart_gluing(h_charts[nxt + 1], h_iv, m1_iv, s_end, s_beg, outer, "seam$(chart)->$(nxt)(-1)")
    end

    return (val = total_val, deriv = total_deriv, min_abs_hr = min_abs_hr,
            r_min = r_min, r_max = r_max, panels = panels,
            panel_gluings = panel_gluings, s_anchor_t0 = s_anchor_t0)
end

function bound_rot_tube(H_arb::Poly2Arb, P_arb::Poly2Arb, r_lo::Arf, r_hi::Arf, prec::Int, n_theta::Int = 64)
    n_r = 8
    r_lo_a, r_hi_a = Arb(r_lo; prec = prec), Arb(r_hi; prec = prec)
    dr = (r_hi_a - r_lo_a) / Arb(n_r; prec = prec)
    r_boxes = [arb_pair(arb_lo(r_lo_a + Arb(ir; prec = prec) * dr),
                        (ir + 1 == n_r) ? r_hi : arb_hi(r_lo_a + Arb(ir + 1; prec = prec) * dr), prec)
               for ir in 0:(n_r - 1)]
    two_pi = Arb(2; prec = prec) * Arb(pi; prec = prec)
    two_pi_hi = arb_hi(two_pi)
    n_a = Arb(n_theta; prec = prec)
    b = [Arf(0; prec = prec) for _ in 1:5]
    for i in 0:(n_theta - 1)
        t0 = arb_lo((two_pi * Arb(i; prec = prec)) / n_a)
        t1 = (i + 1 == n_theta) ? two_pi_hi : arb_hi((two_pi * Arb(i + 1; prec = prec)) / n_a)
        th = arb_pair(t0, t1, prec)
        for rb in r_boxes
            jh = eval_polar_jet(H_arb, rb, th)
            jp = eval_polar_jet(P_arb, rb, th)
            vals = (arb_mag(jp[1]), arb_mag(jp[2]), arb_mag(jp[3]), arb_mag(jh[2]), arb_mag(jh[3]))
            for k in 1:5
                if vals[k] > b[k]; b[k] = vals[k]; end
            end
        end
    end
    return b
end

function verify_rotation_cycle(b, h_charts, q_charts, H_arb, P_arb, gamma_q, prec::Int)
    cid = Int(b["id"])
    kind = string(b["kind"])
    outer = kind != "inner_rotation"
    h_lo_q = parse_rat(string(b["h_lo"]))
    h_hi_q = parse_rat(string(b["h_hi"]))
    h_mid_q = (h_lo_q + h_hi_q) // 2
    h_lo_iv = rat_to_arb(h_lo_q, prec)
    h_hi_iv = rat_to_arb(h_hi_q, prec)
    h_mid_iv = rat_to_arb(h_mid_q, prec)
    h_br_iv = arb_pair(arb_lo(h_lo_iv), arb_hi(h_hi_iv), prec)

    bq = b["budget_q"]
    eps_lb = arb_hi(rat_to_arb(parse_rat(string(bq["eps_c0_lb"])), prec))
    del_lb = arb_hi(rat_to_arb(parse_rat(string(bq["delta_c1_lb"])), prec))
    c0_ub = arb_lo(rat_to_arb(parse_rat(string(bq["c_rem_0_ub"])), prec))
    c1_ub = arb_lo(rat_to_arb(parse_rat(string(bq["c_rem_1_ub"])), prec))
    gt_lb = arb_hi(rat_to_arb(parse_rat(string(bq["gamma_tube_lb"])), prec))
    gamma_iv = rat_to_arb(gamma_q, prec)

    n_ch = (kind == "far_outer_rotation") ? 32 : 64
    # Refinement tolerances only (soundness does not depend on rtol)
    rtol_v = Arf(clamp(Float64(eps_lb) * 1e-4, 1e-42, 1e-18); prec = prec)
    rtol_d = Arf(clamp(Float64(del_lb) * 1e-4, 1e-36, 1e-14); prec = prec)
    big_tol = Arf(1e20; prec = prec)

    c_lo = certify_rotation_taylor(h_charts, q_charts, H_arb, h_lo_iv, outer, n_ch, rtol_v, big_tol, D_TAYLOR, prec; need_val = true, need_deriv = false)
    c_hi = certify_rotation_taylor(h_charts, q_charts, H_arb, h_hi_iv, outer, n_ch, rtol_v, big_tol, D_TAYLOR, prec; need_val = true, need_deriv = false)
    opp = (arb_neg(c_lo.val) && arb_pos(c_hi.val)) || (arb_pos(c_lo.val) && arb_neg(c_hi.val))
    @assert opp "Cycle #$cid failed opposite sign"
    eps_c0 = min(arb_mig(c_lo.val), arb_mig(c_hi.val))

    c_mid = certify_rotation_taylor(h_charts, q_charts, H_arb, h_mid_iv, outer, n_ch, big_tol, rtol_d, D_TAYLOR, prec; need_val = false, need_deriv = true)
    c_br = certify_rotation_taylor(h_charts, q_charts, H_arb, h_br_iv, outer, 128, big_tol, big_tol, D_TAYLOR, prec; need_val = false, need_deriv = false)

    # Glue h_lo, h_hi, h_mid branches identically to the bracket-wide branch at (chart=0, t=0)
    t_zero_iv = Arb(0; prec = prec)
    verify_chart_gluing(h_charts[1], h_lo_iv, t_zero_iv, c_lo.s_anchor_t0, c_br.s_anchor_t0, outer, "#$(cid):lo-br")
    verify_chart_gluing(h_charts[1], h_hi_iv, t_zero_iv, c_hi.s_anchor_t0, c_br.s_anchor_t0, outer, "#$(cid):hi-br")
    verify_chart_gluing(h_charts[1], h_mid_iv, t_zero_iv, c_mid.s_anchor_t0, c_br.s_anchor_t0, outer, "#$(cid):mid-br")

    m_hr_base = c_br.min_abs_hr
    r_min_all = c_br.r_min
    r_max_all = c_br.r_max

    two_pi_iv = Arb(2; prec = prec) * Arb(pi; prec = prec)
    two_pi2_iv = two_pi_iv * Arb(pi; prec = prec)
    eight_pi2_iv = Arb(4; prec = prec) * two_pi2_iv
    half_iv = Arb(1; prec = prec) / Arb(2; prec = prec)
    qtr_iv = Arb(1; prec = prec) / Arb(4; prec = prec)
    pad_cap = arb_lo(Arb(1; prec = prec) / Arb(20; prec = prec))
    r_floor = arb_hi(Arb(1; prec = prec) / Arb(100; prec = prec))
    eps_floor = arb_hi(Arb(1; prec = prec) / (Arb(10; prec = prec)^20))

    m_hr_safe = arb_lo(Arb(m_hr_base; prec = prec) * half_iv)
    r_pad = min(pad_cap, arb_lo(Arb(r_min_all; prec = prec) * qtr_iv))
    r_tube_lo = max(arb_lo(Arb(r_min_all; prec = prec) - Arb(r_pad; prec = prec)), r_floor)
    r_tube_hi = arb_hi(Arb(r_max_all; prec = prec) + Arb(r_pad; prec = prec))
    tb = bound_rot_tube(H_arb, P_arb, r_tube_lo, r_tube_hi, prec, 64)
    m_p, m_pr, m_prr, _, m_hrr = tb

    m_hr_safe_iv = Arb(m_hr_safe; prec = prec)
    m_hrr_iv = Arb(m_hrr; prec = prec)
    m_p_iv = Arb(m_p; prec = prec)
    m_pr_iv = Arb(m_pr; prec = prec)
    m_prr_iv = Arb(m_prr; prec = prec)

    d1 = arb_lo((m_hr_safe_iv * m_hr_safe_iv) / (Arb(2; prec = prec) * Arb(max(m_hrr, Arf(1; prec = prec)); prec = prec)))
    d2 = arb_lo(Arb(r_pad; prec = prec) * m_hr_safe_iv)
    delta_h = min(d1, d2)
    g_tube_1 = arb_lo(Arb(delta_h; prec = prec) / (two_pi_iv * Arb(max(m_p, eps_floor); prec = prec)))

    m_gh = arb_hi(m_pr_iv / m_hr_safe_iv)
    m_gh_iv = Arb(m_gh; prec = prec)
    m_ghh = arb_hi(m_prr_iv / (m_hr_safe_iv * m_hr_safe_iv) +
                   (m_pr_iv * m_hrr_iv) / (m_hr_safe_iv * m_hr_safe_iv * m_hr_safe_iv))
    m_ghh_iv = Arb(m_ghh; prec = prec)

    b2_mvt = arb_hi(two_pi_iv * m_ghh_iv)
    half_w = arb_hi((Arb(arb_hi(h_br_iv); prec = prec) - Arb(arb_lo(h_br_iv); prec = prec)) * half_iv)
    mvt_rad = arb_hi(Arb(b2_mvt; prec = prec) * Arb(half_w; prec = prec))
    deriv_bracket = c_mid.deriv + arb_from_center_rad(Arf(0; prec = prec), mvt_rad, prec)
    @assert !arb_has_zero(deriv_bracket) "Cycle #$cid failed C1 hyperbolicity"
    delta_c1 = arb_mig(deriv_bracket)

    g_tube_2 = arb_lo(half_iv / (two_pi_iv * Arb(max(m_gh, eps_floor); prec = prec)))
    gamma_tube = min(g_tube_1, g_tube_2)

    c_rem_0 = arb_hi(two_pi2_iv * m_p_iv * m_gh_iv)
    c_rem_1 = arb_hi(eight_pi2_iv * m_gh_iv * m_gh_iv + two_pi2_iv * m_p_iv * m_ghh_iv)

    @assert arb_hi(Arb(c_rem_0; prec = prec) * gamma_iv * Arb(10; prec = prec)) < eps_c0 "Cycle #$cid C0 transfer failed"
    @assert arb_hi(Arb(c_rem_1; prec = prec) * gamma_iv * Arb(10; prec = prec)) < delta_c1 "Cycle #$cid C1 transfer failed"
    @assert arb_hi(gamma_iv) <= gamma_tube "Cycle #$cid tube bound failed"

    @assert eps_c0 >= eps_lb "Cycle #$cid eps_c0 below Lean lb"
    @assert delta_c1 >= del_lb "Cycle #$cid delta_c1 below Lean lb"
    @assert c_rem_0 <= c0_ub "Cycle #$cid c_rem_0 above Lean ub"
    @assert c_rem_1 <= c1_ub "Cycle #$cid c_rem_1 above Lean ub"
    @assert gamma_tube >= gt_lb "Cycle #$cid gamma_tube below Lean lb"

    panels = c_lo.panels + c_hi.panels + c_mid.panels + c_br.panels
    gluings = c_lo.panel_gluings + c_hi.panel_gluings + c_mid.panel_gluings + c_br.panel_gluings
    @printf("  [PASS] #%02d %-18s | eps=%.3e del'=%.3e | C0=%.2e C1=%.2e | panels=%d glued=%d+4seams\n",
            cid, kind, Float64(eps_c0), Float64(delta_c1), Float64(c_rem_0), Float64(c_rem_1), panels, gluings)
    dh_act = two_pi_iv * gamma_iv * m_p_iv
    h_tube_lo = arb_lo(h_lo_iv - dh_act)
    h_tube_hi = arb_hi(h_hi_iv + dh_act)
    return (id = cid, kind = kind, h_lo = h_tube_lo, h_hi = h_tube_hi, hr_sign = outer ? 1 : -1)
end

# =============================================================================
# 3. Single-Well Oscillation Verifier (#20):
#    Parametrized 2D Krawczyk + Gluing + r-Caps + Time-Domain Gronwall/tau'(h)
# =============================================================================
function verify_2d_krawczyk_box(H_arb::Poly2Arb, h_iv::Arb, th_box::Arb, r_box::Arb, prec::Int)
    rc = arb_mid_clamped_arf(r_box)
    tc = arb_mid_clamped_arf(th_box)
    rc_iv = Arb(rc; prec = prec)
    tc_iv = Arb(tc; prec = prec)
    _, hr0, hrr0, hth0, hrth0 = eval_polar_jet(H_arb, rc_iv, tc_iv)
    a, b, c, d = arb_mid(hr0), arb_mid(hth0), arb_mid(hrr0), arb_mid(hrth0)
    det = a * d - b * c
    if arb_mag(det) < Arf(1e-30; prec = prec)
        return nothing
    end
    y00, y01 = arb_mid(d / det), arb_mid(-b / det)
    y10, y11 = arb_mid(-c / det), arb_mid(a / det)
    one_a = Arb(1; prec = prec)

    fc0, fc1, _, _, _ = eval_polar_jet(H_arb, rc_iv, tc_iv)
    fc0 -= h_iv
    _, j00, j10, j01, j11 = eval_polar_jet(H_arb, r_box, th_box)
    m00 = one_a - (y00 * j00 + y01 * j10)
    m01 = -(y00 * j01 + y01 * j11)
    m10 = -(y10 * j00 + y11 * j10)
    m11 = one_a - (y10 * j01 + y11 * j11)
    norm_inf = max(
        arb_hi(Arb(arb_mag(m00); prec = prec) + Arb(arb_mag(m01); prec = prec)),
        arb_hi(Arb(arb_mag(m10); prec = prec) + Arb(arb_mag(m11); prec = prec)),
    )
    dr_b = r_box - rc_iv
    dt_b = th_box - tc_iv
    kr = rc_iv - (y00 * fc0 + y01 * fc1) + (m00 * dr_b + m01 * dt_b)
    kt = tc_iv - (y10 * fc0 + y11 * fc1) + (m10 * dr_b + m11 * dt_b)
    if arb_strict_subset(kr, r_box) && arb_strict_subset(kt, th_box) && norm_inf < Arf(1; prec = prec)
        return (kt, kr, norm_inf)
    end
    return nothing
end

function enclose_turning_point_interval_h(H_arb::Poly2Arb, h_iv::Arb, th_hint::Float64,
                                          prec::Int, r_hint::Float64 = 1.15)
    r = Arb(r_hint; prec = prec)
    th = Arb(th_hint; prec = prec)
    hm = arb_mid(h_iv)
    for _ in 1:20
        f, hr, hrr, hth, hrth = eval_polar_jet(H_arb, r, th)
        f0 = arb_mid(f) - hm
        f1 = arb_mid(hr)
        a, b, c, d = arb_mid(hr), arb_mid(hth), arb_mid(hrr), arb_mid(hrth)
        det = a * d - b * c
        dr = (d * f0 - b * f1) / det
        dt = (-c * f0 + a * f1) / det
        r = arb_mid(r - dr)
        th = arb_mid(th - dt)
        if arb_mag(dr) + arb_mag(dt) < Arf(1e-60; prec = prec)
            break
        end
    end
    _, hr0, hrr0, hth0, hrth0 = eval_polar_jet(H_arb, r, th)
    a, b, c, d = arb_mid(hr0), arb_mid(hth0), arb_mid(hrr0), arb_mid(hrth0)
    det = a * d - b * c
    y00_m, y10_m = arb_mid(d / det), arb_mid(-c / det)

    hw = arb_hi(Arb(arb_width_arf(h_iv); prec = prec) * (Arb(1; prec = prec) / Arb(2; prec = prec)))
    rad_r = max(arb_hi(Arb(arb_mag(y00_m); prec = prec) * Arb(hw; prec = prec) * Arb(4; prec = prec)),
                Arf(1e-50; prec = prec))
    rad_t = max(arb_hi(Arb(arb_mag(y10_m); prec = prec) * Arb(hw; prec = prec) * Arb(4; prec = prec)),
                Arf(1e-50; prec = prec))
    r_c = arb_mid_arf(r)
    t_c = arb_mid_arf(th)
    r_box = arb_from_center_rad(r_c, rad_r, prec)
    th_box = arb_from_center_rad(t_c, rad_t, prec)

    for _ in 1:12
        res = verify_2d_krawczyk_box(H_arb, h_iv, th_box, r_box, prec)
        if res !== nothing
            kt, kr, _ = res
            return (kt, kr)
        end
        rad_r = arb_hi(Arb(rad_r; prec = prec) * Arb(2; prec = prec))
        rad_t = arb_hi(Arb(rad_t; prec = prec) * Arb(2; prec = prec))
        r_box = arb_from_center_rad(r_c, rad_r, prec)
        th_box = arb_from_center_rad(t_c, rad_t, prec)
    end
    error("Failed Parametrized 2D Krawczyk turning-point enclosure")
end

function verify_2d_turning_point_gluing(H_arb::Poly2Arb, h_pt_iv::Arb,
                                        th_a::Arb, r_a::Arb, th_b::Arb, r_b::Arb,
                                        prec::Int, label::String)
    u_th0 = arb_hull(th_a, th_b)
    u_r0 = arb_hull(r_a, r_b)
    wt = arb_width_arf(u_th0)
    wr = arb_width_arf(u_r0)
    floor_r = Arf(1e-40; prec = prec)
    pad_fracs = (BigInt(0)//BigInt(1), BigInt(1)//BigInt(16), BigInt(1)//BigInt(4),
                 BigInt(1)//BigInt(1), BigInt(4)//BigInt(1))
    for pf in pad_fracs
        u_th, u_r = if pf == 0
            (u_th0, u_r0)
        else
            pf_a = rat_to_arb(pf, prec)
            (arb_pad_box(u_th0, max(arb_hi(Arb(wt; prec = prec) * pf_a), floor_r), prec),
             arb_pad_box(u_r0, max(arb_hi(Arb(wr; prec = prec) * pf_a), floor_r), prec))
        end
        @assert arb_subset(th_a, u_th) && arb_subset(th_b, u_th)
        @assert arb_subset(r_a, u_r) && arb_subset(r_b, u_r)
        if verify_2d_krawczyk_box(H_arb, h_pt_iv, u_th, u_r, prec) !== nothing
            return (u_th, u_r)
        end
    end
    error("Failed 2D turning-point gluing ($label)")
end

function verify_polar_r_gluing(H_arb::Poly2Arb, h_iv::Arb, th_pt_iv::Arb,
                               r_left::Arb, r_right::Arb, outer::Bool,
                               prec::Int, label::String)
    u_base = arb_hull(r_left, r_right)
    w_u = arb_width_arf(u_base)
    floor_r = Arf(1e-40; prec = prec)

    function try_box(u_box::Arb, c_pt::Arf)::Bool
        if !arb_pos(u_box); return false; end
        @assert arb_subset(r_left, u_box) && arb_subset(r_right, u_box)
        df = eval_polar_jet(H_arb, u_box, th_pt_iv)[2]
        if outer && !arb_pos(df); return false; end
        if !outer && !arb_neg(df); return false; end
        @assert arb_lo(u_box) <= c_pt <= arb_hi(u_box)
        fc = eval_polar_jet(H_arb, Arb(c_pt; prec = prec), th_pt_iv)[1] - h_iv
        n_iv = Arb(c_pt; prec = prec) - fc / df
        return arb_strict_subset(n_iv, u_box)
    end

    if try_box(u_base, arb_mid_clamped_arf(u_base))
        return u_base
    end

    hm = arb_mid(h_iv)
    c_guess = arb_mid_clamped_arf(u_base)
    for _ in 1:8
        fv, hrv, _, _, _ = eval_polar_jet(H_arb, Arb(c_guess; prec = prec), th_pt_iv)
        dfm = arb_mid(hrv)
        if arb_mag(dfm) < Arf(1e-30; prec = prec); break; end
        step = (arb_mid(fv) - hm) / dfm
        c_next = arb_mid_arf(Arb(c_guess; prec = prec) - step)
        if arb_lo(u_base) <= c_next <= arb_hi(u_base)
            c_guess = c_next
        else
            break
        end
        if arb_mag(step) < Arf(1e-55; prec = prec); break; end
    end

    pad_fracs = (BigInt(0)//BigInt(1), BigInt(1)//BigInt(16), BigInt(1)//BigInt(4),
                 BigInt(1)//BigInt(1), BigInt(4)//BigInt(1))
    for pf in pad_fracs
        u_box = if pf == 0
            u_base
        else
            arb_pad_box(u_base, max(arb_hi(Arb(w_u; prec = prec) * rat_to_arb(pf, prec)), floor_r), prec)
        end
        c = (arb_lo(u_box) <= c_guess <= arb_hi(u_box)) ? c_guess : arb_mid_clamped_arf(u_box)
        if try_box(u_box, c)
            return u_box
        end
    end
    error("Failed polar radial branch gluing ($label)")
end

function enclose_r_branch_osc(H_arb::Poly2Arb, h_iv::Arb, th_iv::Arb, outer::Bool, prec::Int)
    tf = arb_mid_f64(th_iv)
    hf = arb_mid_f64(h_iv)
    ak = eval_radial_f(H_arb, tf)
    rs = 1.15
    for _ in 1:25
        hr = ak[2] + rs * (2 * ak[3] + rs * (3 * ak[4] + rs * 4 * ak[5]))
        hrr = 2 * ak[3] + rs * (6 * ak[4] + rs * 12 * ak[5])
        rs -= hr / hrr
    end
    if outer
        a, b = rs, 2.5
        for _ in 1:55
            m = 0.5 * (a + b)
            v = ak[1] + m * (ak[2] + m * (ak[3] + m * (ak[4] + m * ak[5])))
            if v < hf; a = m; else; b = m; end
        end
        rf = 0.5 * (a + b)
    else
        a, b = 0.2, rs
        for _ in 1:55
            m = 0.5 * (a + b)
            v = ak[1] + m * (ak[2] + m * (ak[3] + m * (ak[4] + m * ak[5])))
            if v > hf; a = m; else; b = m; end
        end
        rf = 0.5 * (a + b)
    end

    tm = arb_mid_clamped_arf(th_iv)
    tm_iv = Arb(tm; prec = prec)
    hm = arb_mid(h_iv)
    rm = Arb(rf; prec = prec)
    for _ in 1:14
        fv, hrv, _, _, _ = eval_polar_jet(H_arb, rm, tm_iv)
        step = (arb_mid(fv) - hm) / arb_mid(hrv)
        rm = arb_mid(rm - step)
        if arb_mag(step) < Arf(1e-55; prec = prec)
            break
        end
    end

    _, hr_m, _, hth_m, _ = eval_polar_jet(H_arb, rm, tm_iv)
    @assert !arb_has_zero(hr_m) "H_r contains 0 at rm"
    slope = arb_hi(Arb(arb_mag(hth_m); prec = prec) / Arb(arb_mig(hr_m); prec = prec))
    rad0 = max(
        arb_hi((Arb(slope; prec = prec) * Arb(arb_width_arf(th_iv); prec = prec) +
                Arb(arb_width_arf(h_iv); prec = prec) / Arb(arb_mig(hr_m); prec = prec)) * Arb(2; prec = prec)),
        Arf(1e-50; prec = prec),
    )
    r_box = arb_from_center_rad(arb_mid_arf(rm), rad0, prec)
    qtr_a = Arb(1; prec = prec) / Arb(4; prec = prec)
    for _ in 1:16
        c = arb_mid_clamped_arf(r_box)
        c_iv = Arb(c; prec = prec)
        f_cm = eval_polar_jet(H_arb, c_iv, tm_iv)[1]
        hth_c = eval_polar_jet(H_arb, c_iv, th_iv)[4]
        fc = f_cm + hth_c * (th_iv - tm_iv) - h_iv
        df = eval_polar_jet(H_arb, r_box, th_iv)[2]
        if arb_has_zero(df)
            r_box = arb_from_center_rad(arb_mid_arf(rm), arb_hi(Arb(arb_width_arf(r_box); prec = prec) * qtr_a), prec)
            continue
        end
        if outer && !arb_pos(df); error("Outer branch H_r not positive"); end
        if !outer && !arb_neg(df); error("Inner branch H_r not negative"); end
        n_iv = c_iv - fc / df
        if arb_strict_subset(n_iv, r_box) && arb_pos(r_box)
            df_tight = eval_polar_jet(H_arb, n_iv, th_iv)[2]
            @assert (outer ? arb_pos(df_tight) : arb_neg(df_tight))
            return (n_iv, df_tight)
        end
        w_new = max(arb_width_arf(r_box), arb_width_arf(n_iv))
        r_box = arb_from_center_rad(c, arb_hi(Arb(w_new; prec = prec) * Arb(2; prec = prec)), prec)
    end
    error("Failed enclose_r_branch_osc at th=$tf")
end

function choose_exact_cutpoints_q(tl_iv::Arb, tr_iv::Arb, delta_cut_q::Rational{BigInt}, prec::Int)
    d_iv = rat_to_arb(delta_cut_q, prec)
    a_hint = Float64(arb_hi(tl_iv + d_iv))
    b_hint = Float64(arb_lo(tr_iv - d_iv))
    a_cut_q = snap_dyadic_rat(a_hint, 30)
    b_cut_q = snap_dyadic_rat(b_hint, 30)
    step_q = BigInt(1) // (BigInt(1) << 24)
    while !(arb_lo(rat_to_arb(a_cut_q, prec)) > arb_hi(tl_iv))
        a_cut_q += step_q
    end
    while !(arb_hi(rat_to_arb(b_cut_q, prec)) < arb_lo(tr_iv))
        b_cut_q -= step_q
    end
    @assert a_cut_q < b_cut_q
    return (a_cut_q, b_cut_q)
end

function build_exact_cosine_grid_q(a_cut_q::Rational{BigInt}, b_cut_q::Rational{BigInt}, n_int::Int)
    af, bf = Float64(a_cut_q), Float64(b_cut_q)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid_q = Rational{BigInt}[a_cut_q]
    for i in 1:(n_int - 1)
        u = -0.5 * pi + pi * i / n_int
        p_q = snap_dyadic_rat(midf + halff * sin(u), 30)
        if p_q > grid_q[end] && p_q < b_cut_q
            push!(grid_q, p_q)
        end
    end
    push!(grid_q, b_cut_q)
    for k in 1:(length(grid_q) - 1)
        @assert grid_q[k] < grid_q[k + 1]
    end
    return grid_q
end

function enclose_osc_value(H_arb::Poly2Arb, P_arb::Poly2Arb, h_iv::Arb,
                           tl_hint::Float64, tr_hint::Float64, prec::Int,
                           delta_cut_q::Rational{BigInt} = BigInt(1)//BigInt(20000), n_int::Int = 2048)
    tl_iv, rl_iv = enclose_turning_point_interval_h(H_arb, h_iv, tl_hint, prec)
    tr_iv, rr_iv = enclose_turning_point_interval_h(H_arb, h_iv, tr_hint, prec)
    a_cut_q, b_cut_q = choose_exact_cutpoints_q(tl_iv, tr_iv, delta_cut_q, prec)
    a_cut_iv = rat_to_arb(a_cut_q, prec)
    b_cut_iv = rat_to_arb(b_cut_q, prec)

    zero_arf = Arf(0; prec = prec)
    rp_a, _ = enclose_r_branch_osc(H_arb, h_iv, a_cut_iv, true, prec)
    rm_a, _ = enclose_r_branch_osc(H_arb, h_iv, a_cut_iv, false, prec)
    cap_l_th = arb_pair(arb_lo(tl_iv), arb_hi(a_cut_iv), prec)
    r_cap_l = arb_hull(arb_hull(rl_iv, rm_a), rp_a)
    jh_l = eval_polar_jet(H_arb, r_cap_l, cap_l_th)
    @assert arb_pos(jh_l[3]) && arb_neg(jh_l[4]) "Left cap monotonicity failed"
    jp_l = eval_polar_jet(P_arb, r_cap_l, cap_l_th)
    w_l = arb_pair(zero_arf, arb_hi(a_cut_iv - Arb(arb_lo(tl_iv); prec = prec)), prec)
    dr_l = arb_pair(zero_arf, arb_hi(Arb(arb_hi(rp_a); prec = prec) - Arb(arb_lo(rm_a); prec = prec)), prec)
    val_cap_l = w_l * dr_l * jp_l[2]

    rp_b, _ = enclose_r_branch_osc(H_arb, h_iv, b_cut_iv, true, prec)
    rm_b, _ = enclose_r_branch_osc(H_arb, h_iv, b_cut_iv, false, prec)
    cap_r_th = arb_pair(arb_lo(b_cut_iv), arb_hi(tr_iv), prec)
    r_cap_r = arb_hull(arb_hull(rr_iv, rm_b), rp_b)
    jh_r = eval_polar_jet(H_arb, r_cap_r, cap_r_th)
    @assert arb_pos(jh_r[3]) && arb_pos(jh_r[4]) "Right cap monotonicity failed"
    jp_r = eval_polar_jet(P_arb, r_cap_r, cap_r_th)
    w_r = arb_pair(zero_arf, arb_hi(Arb(arb_hi(tr_iv); prec = prec) - b_cut_iv), prec)
    dr_r = arb_pair(zero_arf, arb_hi(Arb(arb_hi(rp_b); prec = prec) - Arb(arb_lo(rm_b); prec = prec)), prec)
    val_cap_r = w_r * dr_r * jp_r[2]

    grid_q = build_exact_cosine_grid_q(a_cut_q, b_cut_q, n_int)
    total = val_cap_l + val_cap_r
    qtr = Arb(1; prec = prec) / Arb(4; prec = prec)
    prev_rp = rp_a
    prev_rm = rm_a
    for idx in 1:(length(grid_q) - 1)
        t0_q, t1_q = grid_q[idx], grid_q[idx + 1]
        t0_iv = rat_to_arb(t0_q, prec)
        t1_iv = rat_to_arb(t1_q, prec)
        th_pan = arb_pair(arb_lo(t0_iv), arb_hi(t1_iv), prec)
        tm_q = (t0_q + t1_q) // 2
        tm_iv = rat_to_arb(tm_q, prec)
        w = t1_iv - t0_iv

        rp_m, hrp_m = enclose_r_branch_osc(H_arb, h_iv, tm_iv, true, prec)
        rm_m, hrm_m = enclose_r_branch_osc(H_arb, h_iv, tm_iv, false, prec)
        jp_pm = eval_polar_jet(P_arb, rp_m, tm_iv)
        jp_mm = eval_polar_jet(P_arb, rm_m, tm_iv)
        jh_pm = eval_polar_jet(H_arb, rp_m, tm_iv)
        jh_mm = eval_polar_jet(H_arb, rm_m, tm_iv)
        f_mid = jp_pm[1] - jp_mm[1]
        df_mid = (jp_pm[4] - jp_pm[2] * (jh_pm[4] / hrp_m)) - (jp_mm[4] - jp_mm[2] * (jh_mm[4] / hrm_m))

        rp_b_pan, hrp_b = enclose_r_branch_osc(H_arb, h_iv, th_pan, true, prec)
        rm_b_pan, hrm_b = enclose_r_branch_osc(H_arb, h_iv, th_pan, false, prec)
        verify_polar_r_gluing(H_arb, h_iv, t0_iv, prev_rp, rp_b_pan, true, prec, "val+:$(idx)")
        verify_polar_r_gluing(H_arb, h_iv, t0_iv, prev_rm, rm_b_pan, false, prec, "val-:$(idx)")
        if !arb_subset(rp_m, rp_b_pan)
            verify_polar_r_gluing(H_arb, h_iv, tm_iv, rp_m, rp_b_pan, true, prec, "valm+:$(idx)")
        end
        if !arb_subset(rm_m, rm_b_pan)
            verify_polar_r_gluing(H_arb, h_iv, tm_iv, rm_m, rm_b_pan, false, prec, "valm-:$(idx)")
        end
        prev_rp, prev_rm = rp_b_pan, rm_b_pan

        jp_pb = eval_polar_jet(P_arb, rp_b_pan, th_pan)
        jp_mb = eval_polar_jet(P_arb, rm_b_pan, th_pan)
        jh_pb = eval_polar_jet(H_arb, rp_b_pan, th_pan)
        jh_mb = eval_polar_jet(H_arb, rm_b_pan, th_pan)
        df_box = (jp_pb[4] - jp_pb[2] * (jh_pb[4] / hrp_b)) - (jp_mb[4] - jp_mb[2] * (jh_mb[4] / hrm_b))

        err_rad = arb_hi((w * w * qtr) * Arb(arb_mag(df_box - df_mid); prec = prec))
        total += w * f_mid + arb_from_center_rad(zero_arf, err_rad, prec)
    end
    verify_polar_r_gluing(H_arb, h_iv, b_cut_iv, prev_rp, rp_b, true, prec, "val+:rcap")
    verify_polar_r_gluing(H_arb, h_iv, b_cut_iv, prev_rm, rm_b, false, prec, "val-:rcap")
    return (total, tl_iv, rl_iv, tr_iv, rr_iv)
end

function enclose_osc_deriv_wide(H_arb::Poly2Arb, P_arb::Poly2Arb, h_iv::Arb,
                                tl_hint::Float64, tr_hint::Float64, prec::Int,
                                delta_cut_q::Rational{BigInt} = BigInt(1)//BigInt(500), n_int::Int = 1024)
    # Parametrized 2D Krawczyk directly over the FULL energy interval h_iv (NO endpoint-hull!)
    tl_iv, rl_iv = enclose_turning_point_interval_h(H_arb, h_iv, tl_hint, prec)
    tr_iv, rr_iv = enclose_turning_point_interval_h(H_arb, h_iv, tr_hint, prec)
    a_cut_q, b_cut_q = choose_exact_cutpoints_q(tl_iv, tr_iv, delta_cut_q, prec)
    a_cut_iv = rat_to_arb(a_cut_q, prec)
    b_cut_iv = rat_to_arb(b_cut_q, prec)

    rp_a, _ = enclose_r_branch_osc(H_arb, h_iv, a_cut_iv, true, prec)
    rm_a, _ = enclose_r_branch_osc(H_arb, h_iv, a_cut_iv, false, prec)
    cap_l_th = arb_pair(arb_lo(tl_iv), arb_hi(a_cut_iv), prec)
    r_cap_l = arb_hull(arb_hull(rl_iv, rm_a), rp_a)
    jh_l = eval_polar_jet(H_arb, r_cap_l, cap_l_th)
    jp_l = eval_polar_jet(P_arb, r_cap_l, cap_l_th)
    @assert arb_pos(jh_l[3]) && arb_neg(jh_l[4]) "Left cap H_rr > 0, H_th < 0 failed"
    d_cap_l = (rp_a - rm_a) * (jp_l[2] / abs(jh_l[4]))

    rp_b, _ = enclose_r_branch_osc(H_arb, h_iv, b_cut_iv, true, prec)
    rm_b, _ = enclose_r_branch_osc(H_arb, h_iv, b_cut_iv, false, prec)
    cap_r_th = arb_pair(arb_lo(b_cut_iv), arb_hi(tr_iv), prec)
    r_cap_r = arb_hull(arb_hull(rr_iv, rm_b), rp_b)
    jh_r = eval_polar_jet(H_arb, r_cap_r, cap_r_th)
    jp_r = eval_polar_jet(P_arb, r_cap_r, cap_r_th)
    @assert arb_pos(jh_r[3]) && arb_pos(jh_r[4]) "Right cap H_rr > 0, H_th > 0 failed"
    d_cap_r = (rp_b - rm_b) * (jp_r[2] / abs(jh_r[4]))

    grid_q = build_exact_cosine_grid_q(a_cut_q, b_cut_q, n_int)
    total = d_cap_l + d_cap_r
    r_min_osc = min(arb_lo(r_cap_l), arb_lo(r_cap_r))
    r_max_osc = max(arb_hi(r_cap_l), arb_hi(r_cap_r))
    prev_rp = rp_a
    prev_rm = rm_a
    for idx in 1:(length(grid_q) - 1)
        t0_q, t1_q = grid_q[idx], grid_q[idx + 1]
        t0_iv = rat_to_arb(t0_q, prec)
        t1_iv = rat_to_arb(t1_q, prec)
        th_pan = arb_pair(arb_lo(t0_iv), arb_hi(t1_iv), prec)
        w = t1_iv - t0_iv
        rp, hrp = enclose_r_branch_osc(H_arb, h_iv, th_pan, true, prec)
        rm, hrm = enclose_r_branch_osc(H_arb, h_iv, th_pan, false, prec)
        verify_polar_r_gluing(H_arb, h_iv, t0_iv, prev_rp, rp, true, prec, "der+:$(idx)")
        verify_polar_r_gluing(H_arb, h_iv, t0_iv, prev_rm, rm, false, prec, "der-:$(idx)")
        prev_rp, prev_rm = rp, rm
        if arb_lo(rm) < r_min_osc; r_min_osc = arb_lo(rm); end
        if arb_hi(rp) > r_max_osc; r_max_osc = arb_hi(rp); end
        prp = eval_polar_jet(P_arb, rp, th_pan)[2]
        prm = eval_polar_jet(P_arb, rm, th_pan)[2]
        total += (prp / hrp - prm / hrm) * w
    end
    verify_polar_r_gluing(H_arb, h_iv, b_cut_iv, prev_rp, rp_b, true, prec, "der+:rcap")
    verify_polar_r_gluing(H_arb, h_iv, b_cut_iv, prev_rm, rm_b, false, prec, "der-:rcap")
    return (total, r_min_osc, r_max_osc, tl_iv, rl_iv, tr_iv, rr_iv)
end

function bound_osc_c0_c1(H_q::PolyQ, Psi_q::PolyQ,
                         r_box_lo::Arf, r_box_hi::Arf, th_box_lo::Arf, th_box_hi::Arf,
                         r_win_lo::Arf, r_win_hi::Arf, m_hr_sec::Arf, rho_win::Arf,
                         delta_tube::Arf, alpha_sec_lo::Arf,
                         tau_min::Arf, tau_max::Arf, prec::Int)
    hx = poly_dx_q(H_q)
    hy = poly_dy_q(H_q)
    xq = PolyQ((1, 0) => BigInt(1) // BigInt(1))
    yq = PolyQ((0, 1) => BigInt(1) // BigInt(1))
    x0_1 = poly_neg_q(hy)
    x0_2 = hx
    x1_1 = poly_mul_q(xq, Psi_q)
    x1_2 = poly_mul_q(yq, Psi_q)
    q_poly = poly_mul_q(Psi_q, poly_add_q(poly_mul_q(xq, hx), poly_mul_q(yq, hy)))

    x0_a = (Poly2Arb(x0_1, prec), Poly2Arb(x0_2, prec))
    dx0 = (Poly2Arb(poly_dx_q(x0_1), prec), Poly2Arb(poly_dy_q(x0_1), prec),
           Poly2Arb(poly_dx_q(x0_2), prec), Poly2Arb(poly_dy_q(x0_2), prec))
    d2x0 = (Poly2Arb(poly_dx_q(poly_dx_q(x0_1)), prec), Poly2Arb(poly_dx_q(poly_dy_q(x0_1)), prec),
            Poly2Arb(poly_dy_q(poly_dy_q(x0_1)), prec), Poly2Arb(poly_dx_q(poly_dx_q(x0_2)), prec),
            Poly2Arb(poly_dx_q(poly_dy_q(x0_2)), prec), Poly2Arb(poly_dy_q(poly_dy_q(x0_2)), prec))
    x1_a = (Poly2Arb(x1_1, prec), Poly2Arb(x1_2, prec))
    dx1 = (Poly2Arb(poly_dx_q(x1_1), prec), Poly2Arb(poly_dy_q(x1_1), prec),
           Poly2Arb(poly_dx_q(x1_2), prec), Poly2Arb(poly_dy_q(x1_2), prec))
    q_a = Poly2Arb(q_poly, prec)
    dq = (Poly2Arb(poly_dx_q(q_poly), prec), Poly2Arb(poly_dy_q(q_poly), prec))
    d2q = (Poly2Arb(poly_dx_q(poly_dx_q(q_poly)), prec), Poly2Arb(poly_dx_q(poly_dy_q(q_poly)), prec),
           Poly2Arb(poly_dy_q(poly_dy_q(q_poly)), prec))

    nr, nt = 8, 24
    m_x0 = l_x0 = m_d2x0 = m_x1 = l_x1 = m_q = l_q = m_d2q = Arf(0; prec = prec)
    r_lo_a, r_hi_a = Arb(r_box_lo; prec = prec), Arb(r_box_hi; prec = prec)
    th_lo_a, th_hi_a = Arb(th_box_lo; prec = prec), Arb(th_box_hi; prec = prec)
    dr = (r_hi_a - r_lo_a) / Arb(nr; prec = prec)
    dt = (th_hi_a - th_lo_a) / Arb(nt; prec = prec)
    two_a = Arb(2; prec = prec)

    for ir in 0:(nr - 1)
        ra = arb_lo(r_lo_a + Arb(ir; prec = prec) * dr)
        rb = (ir + 1 == nr) ? r_box_hi : arb_hi(r_lo_a + Arb(ir + 1; prec = prec) * dr)
        rb_iv = arb_pair(ra, rb, prec)
        for it in 0:(nt - 1)
            ta = arb_lo(th_lo_a + Arb(it; prec = prec) * dt)
            tb = (it + 1 == nt) ? th_box_hi : arb_hi(th_lo_a + Arb(it + 1; prec = prec) * dt)
            tb_iv = arb_pair(ta, tb, prec)
            xb = rb_iv * cos(tb_iv)
            yb = rb_iv * sin(tb_iv)

            vx0 = arb_hi(Arb(arb_mag(eval_xy(x0_a[1], xb, yb)); prec = prec) +
                         Arb(arb_mag(eval_xy(x0_a[2], xb, yb)); prec = prec))
            if vx0 > m_x0; m_x0 = vx0; end
            s_dx0 = sum(Arb(arb_mag(eval_xy(p, xb, yb)); prec = prec)^2 for p in dx0)
            lx = arb_hi(sqrt(s_dx0))
            if lx > l_x0; l_x0 = lx; end
            d2_0 = arb_hi(Arb(arb_mag(eval_xy(d2x0[1], xb, yb)); prec = prec) +
                          two_a * Arb(arb_mag(eval_xy(d2x0[2], xb, yb)); prec = prec) +
                          Arb(arb_mag(eval_xy(d2x0[3], xb, yb)); prec = prec) +
                          Arb(arb_mag(eval_xy(d2x0[4], xb, yb)); prec = prec) +
                          two_a * Arb(arb_mag(eval_xy(d2x0[5], xb, yb)); prec = prec) +
                          Arb(arb_mag(eval_xy(d2x0[6], xb, yb)); prec = prec))
            if d2_0 > m_d2x0; m_d2x0 = d2_0; end

            vx1 = arb_hi(Arb(arb_mag(eval_xy(x1_a[1], xb, yb)); prec = prec) +
                         Arb(arb_mag(eval_xy(x1_a[2], xb, yb)); prec = prec))
            if vx1 > m_x1; m_x1 = vx1; end
            s_dx1 = sum(Arb(arb_mag(eval_xy(p, xb, yb)); prec = prec)^2 for p in dx1)
            lx1 = arb_hi(sqrt(s_dx1))
            if lx1 > l_x1; l_x1 = lx1; end

            vq = arb_mag(eval_xy(q_a, xb, yb))
            if vq > m_q; m_q = vq; end
            gq = arb_hi(sqrt(Arb(arb_mag(eval_xy(dq[1], xb, yb)); prec = prec)^2 +
                             Arb(arb_mag(eval_xy(dq[2], xb, yb)); prec = prec)^2))
            if gq > l_q; l_q = gq; end
            hq = arb_hi(Arb(arb_mag(eval_xy(d2q[1], xb, yb)); prec = prec) +
                        two_a * Arb(arb_mag(eval_xy(d2q[2], xb, yb)); prec = prec) +
                        Arb(arb_mag(eval_xy(d2q[3], xb, yb)); prec = prec))
            if hq > m_d2q; m_d2q = hq; end
        end
    end

    @assert l_x0 > 0 && m_x0 > 0 && m_x1 > 0 && l_x1 > 0
    one_a = Arb(1; prec = prec)
    half_a = Arb(1; prec = prec) / Arb(2; prec = prec)
    qtr_a = Arb(1; prec = prec) / Arb(4; prec = prec)

    omega_min = arb_lo(Arb(m_hr_sec; prec = prec) / Arb(r_win_hi; prec = prec))
    @assert omega_min > 0
    delta_tau = min(
        arb_lo(Arb(tau_max; prec = prec) * (Arb(5; prec = prec) / Arb(100; prec = prec))),
        arb_lo(Arb(rho_win; prec = prec) / (two_a * Arb(m_x0; prec = prec))),
    )
    @assert delta_tau > 0
    @assert delta_tau < arb_lo(Arb(tau_min; prec = prec) * qtr_a) "Return window overlaps t = 0"

    t_max = arb_hi(Arb(tau_max; prec = prec) + Arb(delta_tau; prec = prec))
    e0_iv = exp(Arb(l_x0; prec = prec) * Arb(t_max; prec = prec))
    e0 = arb_hi(e0_iv)
    e0_m1 = arb_hi(e0_iv - one_a)
    l_plus = arb_hi(Arb(l_x0; prec = prec) + one_a)
    e1_iv = exp(Arb(l_plus; prec = prec) * Arb(t_max; prec = prec))
    e1 = arb_hi(e1_iv)
    e1_m1 = arb_hi(e1_iv - one_a)

    # C0 trajectory & return-time Gronwall bounds
    k_z = arb_hi((Arb(m_x1; prec = prec) / Arb(l_x0; prec = prec)) * Arb(e0_m1; prec = prec))
    denom_sec = arb_lo(Arb(r_win_lo; prec = prec) * Arb(omega_min; prec = prec))
    @assert denom_sec > 0
    k_tau = arb_hi(Arb(k_z; prec = prec) / Arb(denom_sec; prec = prec))
    c_rem_0 = arb_hi(Arb(tau_max; prec = prec) * Arb(l_q; prec = prec) * Arb(k_z; prec = prec) +
                     Arb(m_q; prec = prec) * Arb(k_tau; prec = prec))

    # First-variational Gronwall bounds: W_0, W_gamma, and Delta W
    k_w0 = arb_hi(Arb(e0; prec = prec) / Arb(m_hr_sec; prec = prec))
    k_wg = arb_hi(Arb(e1; prec = prec) / Arb(m_hr_sec; prec = prec))
    k_w1 = arb_hi(((Arb(m_d2x0; prec = prec) * Arb(k_z; prec = prec) + Arb(l_x1; prec = prec)) *
                   Arb(k_w0; prec = prec) / Arb(l_plus; prec = prec)) * Arb(e1_m1; prec = prec))

    # Exact unperturbed & perturbed return-time derivative bounds |tau_0'(h)| and |tau_gamma'(h) - tau_0'(h)|
    k_tau0_p = arb_hi(Arb(k_w0; prec = prec) / Arb(denom_sec; prec = prec))
    k_dz = arb_hi((Arb(m_x0; prec = prec) + one_a) * Arb(k_tau; prec = prec) + Arb(k_z; prec = prec))
    k_dw = arb_hi(Arb(k_w1; prec = prec) + Arb(l_x0; prec = prec) * Arb(k_w0; prec = prec) * Arb(k_tau; prec = prec))
    r_win_lo_a = Arb(r_win_lo; prec = prec)
    k_da = arb_hi(Arb(k_dw; prec = prec) / r_win_lo_a +
                  (Arb(k_dz; prec = prec) * Arb(k_w0; prec = prec)) / (r_win_lo_a * r_win_lo_a))
    l_dth = arb_hi(Arb(m_x0; prec = prec) / (r_win_lo_a * r_win_lo_a) + Arb(l_x0; prec = prec) / r_win_lo_a)
    k_db = arb_hi(Arb(l_dth; prec = prec) * Arb(k_dz; prec = prec))
    k_tau_p = arb_hi((Arb(k_da; prec = prec) + Arb(k_tau0_p; prec = prec) * Arb(k_db; prec = prec)) /
                     Arb(omega_min; prec = prec))

    # Complete 4-term C1 remainder bound
    term_int = Arb(tau_max; prec = prec) *
               (Arb(l_q; prec = prec) * Arb(k_w1; prec = prec) +
                Arb(m_d2q; prec = prec) * Arb(k_z; prec = prec) * Arb(k_w0; prec = prec))
    term_bdry = Arb(k_tau; prec = prec) * Arb(l_q; prec = prec) * Arb(k_wg; prec = prec) +
                Arb(m_q; prec = prec) * Arb(k_tau_p; prec = prec) +
                Arb(l_q; prec = prec) * Arb(k_dz; prec = prec) * Arb(k_tau0_p; prec = prec)
    c_rem_1 = arb_hi(term_int + term_bdry)

    # All 5 tube-invariance, return-window, first-return, and variational validity bounds
    r_allow = min(delta_tube, arb_lo(Arb(rho_win; prec = prec) * half_a))
    g1 = arb_lo(Arb(r_allow; prec = prec) / (two_a * Arb(k_z; prec = prec)))
    g2 = arb_lo(Arb(delta_tau; prec = prec) / (two_a * Arb(k_tau; prec = prec)))
    g3 = arb_lo(half_a / Arb(l_x1; prec = prec))
    g4 = arb_lo(half_a / Arb(m_x1; prec = prec))
    ang_gap = min(alpha_sec_lo, arb_lo(Arb(omega_min; prec = prec) * Arb(delta_tau; prec = prec)))
    g5 = arb_lo((Arb(r_box_lo; prec = prec) * Arb(ang_gap; prec = prec)) / (two_a * Arb(k_z; prec = prec)))
    gamma_tube = min(g1, g2, g3, g4, g5)
    return (c_rem_0, c_rem_1, gamma_tube, m_q, t_max)
end

function verify_oscillation_cycle(b, H_q::PolyQ, Psi_q::PolyQ, H_arb::Poly2Arb, P_arb::Poly2Arb, gamma_q, prec::Int)
    cid = Int(b["id"])
    h_lo_q = parse_rat(string(b["h_lo"]))
    h_hi_q = parse_rat(string(b["h_hi"]))
    h_lo_iv = rat_to_arb(h_lo_q, prec)
    h_hi_iv = rat_to_arb(h_hi_q, prec)
    th_w_iv = rat_to_arb(parse_rat(string(b["well_section_theta_q"])), prec)
    hints = b["turning_hints"]
    tl0 = Float64(hints["theta_l_lo"])
    tr0 = Float64(hints["theta_r_lo"])
    tl1 = Float64(hints["theta_l_hi"])
    tr1 = Float64(hints["theta_r_hi"])

    # 1. C0 opposite-sign endpoint check with Parametrized 2D Krawczyk & interior/cap gluing
    l_lo, tl_lo, rl_lo, tr_lo, rr_lo = enclose_osc_value(H_arb, P_arb, h_lo_iv, tl0, tr0, prec, BigInt(1)//BigInt(20000), 2048)
    l_hi, tl_hi, rl_hi, tr_hi, rr_hi = enclose_osc_value(H_arb, P_arb, h_hi_iv, tl1, tr1, prec, BigInt(1)//BigInt(20000), 2048)
    @assert arb_neg(l_lo) && arb_pos(l_hi) "Osc #$cid opposite sign failed"
    eps_c0 = min(arb_mig(l_lo), arb_mig(l_hi))

    # 2. Bracket-wide C1 hyperbolicity L'([h_lo, h_hi]) across 8 exact rational sub-intervals
    m_sub = 8
    d_hull = nothing
    r_osc_lo = Arf(Inf; prec = prec)
    r_osc_hi = Arf(0; prec = prec)
    th_osc_lo = Arf(Inf; prec = prec)
    th_osc_hi = Arf(-Inf; prec = prec)
    sub_tp_l = Tuple{Rational{BigInt}, Rational{BigInt}, Arb, Arb}[]
    sub_tp_r = Tuple{Rational{BigInt}, Rational{BigInt}, Arb, Arb}[]
    for s in 0:(m_sub - 1)
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s) // BigInt(m_sub))
        hb_q = (s + 1 == m_sub) ? h_hi_q : h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s + 1) // BigInt(m_sub))
        sub_h = arb_pair(arb_lo(rat_to_arb(ha_q, prec)), arb_hi(rat_to_arb(hb_q, prec)), prec)
        ds, rmin_s, rmax_s, tl_s, rl_s, tr_s, rr_s = enclose_osc_deriv_wide(
            H_arb, P_arb, sub_h, tl0, tr0, prec, BigInt(1)//BigInt(500), 1024
        )
        @assert arb_pos(ds) "Osc #$cid sub $s L' not positive"
        d_hull = (d_hull === nothing) ? ds : arb_hull(d_hull, ds)
        if rmin_s < r_osc_lo; r_osc_lo = rmin_s; end
        if rmax_s > r_osc_hi; r_osc_hi = rmax_s; end
        if arb_lo(tl_s) < th_osc_lo; th_osc_lo = arb_lo(tl_s); end
        if arb_hi(tr_s) > th_osc_hi; th_osc_hi = arb_hi(tr_s); end
        push!(sub_tp_l, (ha_q, hb_q, tl_s, rl_s))
        push!(sub_tp_r, (ha_q, hb_q, tr_s, rr_s))
    end

    # Obligation 2: Glue turning-point curves across every energy interface h_m + endpoints
    verify_2d_turning_point_gluing(H_arb, h_lo_iv, tl_lo, rl_lo, sub_tp_l[1][3], sub_tp_l[1][4], prec, "tpL:lo")
    verify_2d_turning_point_gluing(H_arb, h_lo_iv, tr_lo, rr_lo, sub_tp_r[1][3], sub_tp_r[1][4], prec, "tpR:lo")
    verify_2d_turning_point_gluing(H_arb, h_hi_iv, tl_hi, rl_hi, sub_tp_l[end][3], sub_tp_l[end][4], prec, "tpL:hi")
    verify_2d_turning_point_gluing(H_arb, h_hi_iv, tr_hi, rr_hi, sub_tp_r[end][3], sub_tp_r[end][4], prec, "tpR:hi")
    for s in 1:(m_sub - 1)
        @assert sub_tp_l[s][2] == sub_tp_l[s + 1][1]
        h_if_iv = rat_to_arb(sub_tp_l[s][2], prec)
        verify_2d_turning_point_gluing(
            H_arb, h_if_iv, sub_tp_l[s][3], sub_tp_l[s][4], sub_tp_l[s + 1][3], sub_tp_l[s + 1][4], prec, "tpL:$(s)->$(s+1)"
        )
        verify_2d_turning_point_gluing(
            H_arb, h_if_iv, sub_tp_r[s][3], sub_tp_r[s][4], sub_tp_r[s + 1][3], sub_tp_r[s + 1][4], prec, "tpR:$(s)->$(s+1)"
        )
    end
    delta_c1 = arb_mig(d_hull)

    # 3. Rigorous unperturbed period enclosure tau(h) = (1/2) L'_{Psi=1}(h)
    p_one_arb = Poly2Arb(PolyQ((2, 0) => BigInt(1) // BigInt(1), (0, 2) => BigInt(1) // BigInt(1)), prec)
    half_a = Arb(1; prec = prec) / Arb(2; prec = prec)
    tau_min = Arf(Inf; prec = prec)
    tau_max = Arf(0; prec = prec)
    for s in 0:3
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s) // BigInt(4))
        hb_q = (s == 3) ? h_hi_q : h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s + 1) // BigInt(4))
        sub_h = arb_pair(arb_lo(rat_to_arb(ha_q, prec)), arb_hi(rat_to_arb(hb_q, prec)), prec)
        dt, _, _, _, _, _, _ = enclose_osc_deriv_wide(
            H_arb, p_one_arb, sub_h, tl0, tr0, prec, BigInt(3)//BigInt(500), 384
        )
        tau_sub = dt * half_a
        @assert arb_pos(tau_sub) "Osc #$cid period not positive"
        if arb_lo(tau_sub) < tau_min; tau_min = arb_lo(tau_sub); end
        if arb_hi(tau_sub) > tau_max; tau_max = arb_hi(tau_sub); end
    end

    # 4. 2D return-window transversality & inner-branch separation on W_sec around Sigma_20
    h_br_iv = arb_pair(arb_lo(h_lo_iv), arb_hi(h_hi_iv), prec)
    rp_sec, _ = enclose_r_branch_osc(H_arb, h_br_iv, th_w_iv, true, prec)
    rho_sec_iv = Arb(1; prec = prec) / Arb(100; prec = prec)
    alpha_sec_iv = Arb(1; prec = prec) / Arb(100; prec = prec)
    r_win_lo = arb_lo(Arb(arb_lo(rp_sec); prec = prec) - rho_sec_iv)
    r_win_hi = arb_hi(Arb(arb_hi(rp_sec); prec = prec) + rho_sec_iv)
    th_win_lo = arb_lo(th_w_iv - alpha_sec_iv)
    th_win_hi = arb_hi(th_w_iv + alpha_sec_iv)
    w_sec_r = arb_pair(r_win_lo, r_win_hi, prec)
    w_sec_th = arb_pair(th_win_lo, th_win_hi, prec)
    m_hr_sec = arb_lo(eval_polar_jet(H_arb, w_sec_r, w_sec_th)[2])
    @assert m_hr_sec > 0 "2D return window W_sec H_r not strictly positive"
    rho_win = min(arb_lo(rho_sec_iv), arb_lo(Arb(arb_lo(rp_sec); prec = prec) * sin(alpha_sec_iv)))
    @assert rho_win > 0
    rm_win, _ = enclose_r_branch_osc(H_arb, h_br_iv, w_sec_th, false, prec)
    @assert arb_hi(rm_win) < arb_lo(Arb(r_win_lo; prec = prec) - Arb(rho_win; prec = prec)) "Inner branch not separated from W_sec"

    # 5. Compact tube U_20 + ball-containment check + complete time-domain C0/C1 Gronwall bounds
    pad_b = Arb(4; prec = prec) / Arb(100; prec = prec)
    r_box_lo = max(arb_lo(Arb(r_osc_lo; prec = prec) - pad_b), arb_hi(Arb(1; prec = prec) / Arb(10; prec = prec)))
    r_box_hi = arb_hi(Arb(r_osc_hi; prec = prec) + pad_b)
    th_box_lo = arb_lo(Arb(th_osc_lo; prec = prec) - pad_b)
    th_box_hi = arb_hi(Arb(th_osc_hi; prec = prec) + pad_b)
    @assert r_box_lo <= r_win_lo && r_win_hi <= r_box_hi
    @assert th_box_lo <= th_win_lo && th_win_hi <= th_box_hi
    delta_tube = min(arb_lo(pad_b), arb_lo(Arb(r_osc_lo; prec = prec) * sin(pad_b)))
    @assert delta_tube > 0

    c_rem_0, c_rem_1, gamma_tube, m_q, t_max = bound_osc_c0_c1(
        H_q, Psi_q, r_box_lo, r_box_hi, th_box_lo, th_box_hi,
        r_win_lo, r_win_hi, m_hr_sec, rho_win, delta_tube, arb_lo(alpha_sec_iv),
        tau_min, tau_max, prec
    )

    bq = b["budget_q"]
    eps_lb = arb_hi(rat_to_arb(parse_rat(string(bq["eps_c0_lb"])), prec))
    del_lb = arb_hi(rat_to_arb(parse_rat(string(bq["delta_c1_lb"])), prec))
    c0_ub = arb_lo(rat_to_arb(parse_rat(string(bq["c_rem_0_ub"])), prec))
    c1_ub = arb_lo(rat_to_arb(parse_rat(string(bq["c_rem_1_ub"])), prec))
    gt_lb = arb_hi(rat_to_arb(parse_rat(string(bq["gamma_tube_lb"])), prec))
    gamma_iv = rat_to_arb(gamma_q, prec)

    @assert arb_hi(Arb(c_rem_0; prec = prec) * gamma_iv * Arb(10; prec = prec)) < eps_c0 "Osc #$cid C0 transfer failed"
    @assert arb_hi(Arb(c_rem_1; prec = prec) * gamma_iv * Arb(10; prec = prec)) < delta_c1 "Osc #$cid C1 transfer failed"
    @assert arb_hi(gamma_iv) <= gamma_tube "Osc #$cid tube bound failed"

    @assert eps_c0 >= eps_lb "Osc #$cid eps_c0 below Lean lb"
    @assert delta_c1 >= del_lb "Osc #$cid delta_c1 below Lean lb"
    @assert c_rem_0 <= c0_ub "Osc #$cid c_rem_0 above Lean ub"
    @assert c_rem_1 <= c1_ub "Osc #$cid c_rem_1 above Lean ub"
    @assert gamma_tube >= gt_lb "Osc #$cid gamma_tube below Lean lb"

    @printf("  [PASS] #%02d single_well        | eps=%.3e del'=%.3e | tau in [%.4f,%.4f] C0=%.2e C1=%.2e | 2D-Krawczyk+glued\n",
            cid, Float64(eps_c0), Float64(delta_c1), Float64(tau_min), Float64(tau_max), Float64(c_rem_0), Float64(c_rem_1))
    dh_act = Arb(t_max; prec = prec) * gamma_iv * Arb(m_q; prec = prec)
    h_tube_lo = arb_lo(h_lo_iv - dh_act)
    h_tube_hi = arb_hi(h_hi_iv + dh_act)
    return (id = cid, kind = "single_well", h_lo = h_tube_lo, h_hi = h_tube_hi, hr_sign = 0)
end

function export_tubes_json(tubes, out_path::AbstractString, prec::Int)
    rows = Dict{String, Any}[]
    for t in tubes
        lo_f = prevfloat(Float64(t.h_lo))
        hi_f = nextfloat(Float64(t.h_hi))
        @assert isfinite(lo_f) && isfinite(hi_f) "Non-finite Float64 tube bound"
        @assert Arf(lo_f; prec = prec) <= t.h_lo "Lower bound soundness check failed"
        @assert Arf(hi_f; prec = prec) >= t.h_hi "Upper bound soundness check failed"
        push!(rows, Dict{String, Any}(
            "id" => t.id,
            "kind" => t.kind,
            "h_lo" => lo_f,
            "h_hi" => hi_f,
            "hr_sign" => t.hr_sign,
        ))
    end
    write(out_path, JSON.json(rows))
    println("  Exported $(length(rows)) certified Julia perturbed-tube bounds -> $out_path")
end

function verify_pairwise_disjointness_2d(tubes)
    n = length(tubes)
    @assert n == 21 "Expected 21 certified tubes, got $n"
    ids = sort([t.id for t in tubes])
    @assert ids == collect(0:20) "Missing cycle IDs in tubes"
    total_pairs = div(n * (n - 1), 2)
    energy_sep = 0
    branch_sep = 0
    for a in 1:n
        for b in (a + 1):n
            ta, tb = tubes[a], tubes[b]
            e_disj = (ta.h_hi < tb.h_lo) || (tb.h_hi < ta.h_lo)
            b_disj = (ta.hr_sign != 0) && (tb.hr_sign != 0) && (ta.hr_sign == -tb.hr_sign)
            @assert e_disj || b_disj "Pair (#$(ta.id), #$(tb.id)) NOT separated in R^2!"
            if e_disj
                energy_sep += 1
            else
                branch_sep += 1
            end
        end
    end
    @printf("  [PASS] Global 2D pairwise disjointness: %d / %d unordered pairs strictly disjoint (%d energy-separated, %d opposite-Hr-branch-separated).\n",
            total_pairs, total_pairs, energy_sep, branch_sep)
end

function main()
    witness_path = "data/witness.json"
    prec = DEFAULT_PREC
    cycles_arg = nothing
    chunk_arg = nothing
    export_tubes = nothing
    check_disjoint = nothing
    skip_conv = false

    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--witness" && i < length(ARGS)
            witness_path = ARGS[i + 1]; i += 2
        elseif ARGS[i] == "--prec" && i < length(ARGS)
            prec = parse(Int, ARGS[i + 1]); i += 2
        elseif ARGS[i] == "--cycles" && i < length(ARGS)
            cycles_arg = ARGS[i + 1]; i += 2
        elseif ARGS[i] == "--chunk" && i < length(ARGS)
            chunk_arg = ARGS[i + 1]; i += 2
        elseif ARGS[i] == "--export-tubes" && i < length(ARGS)
            export_tubes = ARGS[i + 1]; i += 2
        elseif ARGS[i] == "--check-disjoint" && i < length(ARGS)
            check_disjoint = ARGS[i + 1]; i += 2
        elseif ARGS[i] == "--skip-convexity"
            skip_conv = true; i += 1
        else
            error("Unknown argument: $(ARGS[i])")
        end
    end

    t0 = time()
    w = JSON.parsefile(witness_path)
    @printf("=== Julia Arblib.jl (FLINT-Arb) Verifier (prec=%d bits, D=%d) ===\n", prec, D_TAYLOR)
    H_q, Psi_q, _, _, gamma_q = verify_exact_json_algebra(w)
    println("  [PASS] Exact rational algebra, deg=3, polar identity, bracket disjointness & 21x3 budgets.")

    if check_disjoint !== nothing
        tubes = NamedTuple[]
        for (root, _, fnames) in walkdir(check_disjoint)
            for fn in sort(fnames)
                if endswith(fn, ".json")
                    for row in JSON.parsefile(joinpath(root, fn))
                        push!(tubes, (
                            id = Int(row["id"]),
                            kind = string(row["kind"]),
                            h_lo = Arf(Float64(row["h_lo"]); prec = prec),
                            h_hi = Arf(Float64(row["h_hi"]); prec = prec),
                            hr_sign = Int(row["hr_sign"]),
                        ))
                    end
                end
            end
        end
        verify_pairwise_disjointness_2d(tubes)
        @printf("=== GLOBAL 210/210 JULIA DISJOINTNESS AUDIT PASSED IN %.2fs ===\n", time() - t0)
        return
    end

    H_arb = Poly2Arb(H_q, prec)
    P_q = poly_mul_q(PolyQ((2, 0) => BigInt(1) // BigInt(1), (0, 2) => BigInt(1) // BigInt(1)), Psi_q)
    P_arb = Poly2Arb(P_q, prec)

    if !skip_conv
        verify_convexity(w, H_arb, prec)
    end

    h_charts = [ChartPolyArb(H_q, c, false, prec) for c in 0:3]
    q_charts = [ChartPolyArb(Psi_q, c, true, prec) for c in 0:3]
    verify_chart_seam_algebra(h_charts)
    println("  [PASS] Exact Q[s] 4-chart seam identity H^(c)(s, +1) == H^((c+1) mod 4)(s, -1) verified.")

    n_all = length(w["brackets"])
    all_ids = collect(0:(n_all - 1))
    sel = if cycles_arg !== nothing
        [parse(Int, strip(s)) for s in split(cycles_arg, ",") if !isempty(strip(s))]
    elseif chunk_arg !== nothing
        ps = split(chunk_arg, "/")
        idx, tot = parse(Int, ps[1]), parse(Int, ps[2])
        [cid for cid in all_ids if mod(cid, tot) == idx]
    else
        all_ids
    end

    tubes = NamedTuple[]
    for cid in sel
        b = w["brackets"][cid + 1]
        if string(b["kind"]) == "single_well"
            push!(tubes, verify_oscillation_cycle(b, H_q, Psi_q, H_arb, P_arb, gamma_q, prec))
        else
            push!(tubes, verify_rotation_cycle(b, h_charts, q_charts, H_arb, P_arb, gamma_q, prec))
        end
    end
    if export_tubes !== nothing
        export_tubes_json(tubes, export_tubes, prec)
    end
    if length(tubes) == n_all
        verify_pairwise_disjointness_2d(tubes)
    end
    @printf("=== ALL %d SELECTED CYCLES PASSED IN %.2fs ===\n", length(sel), time() - t0)
end

main()
