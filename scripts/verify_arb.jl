#!/usr/bin/env julia
#=
Standalone read-only rigorous FLINT-Arb ball-arithmetic verifier (Julia 1.11 + Arblib.jl)
for the 21 strictly hyperbolic cubic limit cycles witness (data/witness.json).

Strict ball-arithmetic policy:
  - All inequalities use explicit Arf endpoints (lbound/ubound/abs_lbound/abs_ubound)
    or explicit Arblib predicates (contains_zero, contains); NEVER unsafe overlapping
    Arb comparisons.
  - All rational inputs are converted via Arb(string(num); prec) / Arb(string(den); prec).
  - Rotation cycles (#00..#19) use the 4 exact rational arctan charts (zero trig)
    with degree-20 Taylor-jet quadrature, interval Newton branch enclosure, MVT
    bracket-wide C1 hyperbolicity, and explicit C0/C1 Gronwall transfer bounds.
  - Single-well oscillation (#20) uses 2D Krawczyk turning-point enclosure,
    singularity-free r-variable end caps + cosine-graded interior panels for L(h),
    L'([h_lo, h_hi]), and exact period tau(h) = (1/2) L'_{Psi=1}(h), plus
    time-parameterized C0/C1 Gronwall + variational transfer bounds.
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
@inline arb_hull(a::Arb, b::Arb) = Arblib.union(a, b)
@inline arb_pair(a::Arf, b::Arf, prec::Int) = Arb((a, b); prec = prec)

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

@inline function rat_to_arb(q::Rational{BigInt}, prec::Int)
    return Arb(string(numerator(q)); prec = prec) / Arb(string(denominator(q)); prec = prec)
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
    rad = poly_add_q(poly_mul_q(PolyQ((1, 0) => BigInt(1)//BigInt(1)), Hx),
                     poly_mul_q(PolyQ((0, 1) => BigInt(1)//BigInt(1)), Hy))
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
    step = Arb(two_pi_hi; prec = prec) / Arb(n_th; prec = prec)
    min_hrr = Arf(Inf; prec = prec)
    max_hr_a = Arf(-Inf; prec = prec)
    min_hr_b = Arf(Inf; prec = prec)
    for k in 0:(n_th - 1)
        t0 = arb_lo(Arb(k; prec = prec) * step)
        t1 = (k + 1 == n_th) ? two_pi_hi : arb_hi(Arb(k + 1; prec = prec) * step)
        if t0 > two_pi_hi
            t0 = two_pi_hi
        end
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
# 2. Exact Rational Arctan Charts & Degree-20 Taylor-Jet Rotation Verifier
# =============================================================================
struct ChartPolyArb
    by_s::Vector{Vector{Arb}}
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
        by_s_q[d + 1][td] = get(by_s_q[d + 1], td, BigInt(0)//BigInt(1)) + (sgn == 1 ? c : -c)
    end
    by_s = Vector{Vector{Arb}}(undef, max_d + 1)
    for d in 0:max_d
        dict = by_s_q[d + 1]
        if isempty(dict)
            by_s[d + 1] = [Arb(0; prec = prec)]
        else
            mt = maximum(keys(dict))
            by_s[d + 1] = [rat_to_arb(get(dict, k, BigInt(0)//BigInt(1)), prec) for k in 0:mt]
        end
    end
    return ChartPolyArb(by_s, max_d, prec)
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

function enclose_s_on_panel(hc::ChartPolyArb, h_iv::Arb, t0::Arf, t1::Arf, s_hint::Float64, outer::Bool)
    pr = hc.prec
    t_box = arb_pair(t0, t1, pr)
    tm = arb_mid_arf(t_box)
    tm_iv = Arb(tm; prec = pr)
    hm = arb_mid_arf(h_iv)

    sm = Arb(s_hint; prec = pr)
    tol_p = Arf(1e-95; prec = pr)
    for _ in 1:16
        fv, dfv, _ = eval_s_jet1(hc, sm, tm_iv)
        f_m = arb_mid(fv) - Arb(hm; prec = pr)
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
    rad_h = arb_mag(Arb(arb_width_arf(h_iv); prec = pr) / Arb(arb_mig(hs_m); prec = pr))
    rad_init = max(arb_mag(Arb(rad_h; prec = pr) * Arb(2; prec = pr)), Arf(1e-90; prec = pr))
    s_mid_iv = arb_from_center_rad(arb_mid_arf(sm), rad_init, pr)
    verified_mid = false
    for _ in 1:10
        c = arb_mid_arf(s_mid_iv)
        fc = eval_s_jet1(hc, Arb(c; prec = pr), tm_iv)[1] - h_iv
        df = eval_s_jet1(hc, s_mid_iv, tm_iv)[2]
        if arb_has_zero(df)
            return nothing
        end
        n_iv = Arb(c; prec = pr) - fc / df
        if arb_subset(n_iv, s_mid_iv)
            s_mid_iv = n_iv
            verified_mid = true
            c2 = arb_mid_arf(s_mid_iv)
            fc2 = eval_s_jet1(hc, Arb(c2; prec = pr), tm_iv)[1] - h_iv
            df2 = eval_s_jet1(hc, s_mid_iv, tm_iv)[2]
            if !arb_has_zero(df2)
                n2 = Arb(c2; prec = pr) - fc2 / df2
                if arb_subset(n2, s_mid_iv)
                    s_mid_iv = n2
                end
            end
            break
        end
        w_new = max(arb_width_arf(s_mid_iv), arb_width_arf(n_iv))
        s_mid_iv = arb_from_center_rad(c, arb_mag(Arb(w_new; prec = pr) * Arb(2; prec = pr)), pr)
    end
    if !verified_mid
        return nothing
    end

    w_t = arb_width_arf(t_box)
    slope = arb_mag(Arb(arb_mag(ht_m); prec = pr) / Arb(arb_mig(hs_m); prec = pr))
    r_box_init = max(
        arb_mag((Arb(slope; prec = pr) * Arb(w_t; prec = pr) + Arb(arb_width_arf(s_mid_iv); prec = pr)) * Arb(2; prec = pr)),
        Arf(1e-70; prec = pr),
    )
    s_box = arb_from_center_rad(arb_mid_arf(s_mid_iv), r_box_init, pr)
    verified_box = false
    min_hs = Arf(0; prec = pr)
    for _ in 1:10
        c = arb_mid_arf(s_box)
        fc = eval_s_jet1(hc, Arb(c; prec = pr), t_box)[1] - h_iv
        df = eval_s_jet1(hc, s_box, t_box)[2]
        if arb_has_zero(df)
            return nothing
        end
        if outer && !arb_pos(df)
            return nothing
        end
        if !outer && !arb_neg(df)
            return nothing
        end
        n_iv = Arb(c; prec = pr) - fc / df
        if arb_subset(n_iv, s_box)
            s_box = n_iv
            df_tight = eval_s_jet1(hc, s_box, t_box)[2]
            min_hs = arb_mig(df_tight)
            verified_box = true
            break
        end
        w_new = max(arb_width_arf(s_box), arb_width_arf(n_iv))
        s_box = arb_from_center_rad(c, arb_mag(Arb(w_new; prec = pr) * Arb(2; prec = pr)), pr)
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
    half_a = Arb(0.5; prec = prec)

    for chart in 0:3
        hc = h_charts[chart + 1]
        qc = q_charts[chart + 1]
        stack = Tuple{Arf, Arf}[]
        for i in 0:(n_per_chart - 1)
            # Exact dyadic panels since n_per_chart is a power of 2!
            t0 = Arf(-1.0 + 2.0 * i / n_per_chart; prec = prec)
            t1 = (i + 1 == n_per_chart) ? Arf(1.0; prec = prec) : Arf(-1.0 + 2.0 * (i + 1) / n_per_chart; prec = prec)
            push!(stack, (t0, t1))
        end
        while !isempty(stack)
            t0, t1 = pop!(stack)
            panels += 1
            @assert panels <= 25000 "Too many panels in rotation integrator"
            t_box = arb_pair(t0, t1, prec)
            tm = arb_mid_arf(t_box)
            tm_f = Float64(tm)
            th_f = chart * (0.5 * pi) + atan(tm_f)
            r_f = find_branch_radius_f(H_arb, th_f, hm_f, outer)
            s_hint = r_f / sqrt(1.0 + tm_f * tm_f)

            enc = enclose_s_on_panel(hc, h_iv, t0, t1, s_hint, outer)
            if enc === nothing
                @assert arb_width_arf(t_box) > Arf(1e-7; prec = prec) "Failed enclose_s"
                push!(stack, (t0, tm)); push!(stack, (tm, t1))
                continue
            end
            s_mid_iv, s_box, hs_min = enc

            if need_val || need_deriv
                mid_j = compute_chart_jets(hc, qc, Arb(tm; prec = prec), s_mid_iv, D, need_val, need_deriv)
                box_j = compute_chart_jets(hc, qc, t_box, s_box, D, need_val, need_deriv)
                if mid_j === nothing || box_j === nothing
                    @assert arb_width_arf(t_box) > Arf(1e-7; prec = prec) "Failed jets"
                    push!(stack, (t0, tm)); push!(stack, (tm, t1))
                    continue
                end
                hs_m, q_m, qs_m = mid_j
                hs_b, q_b, qs_b = box_j
                d_m = need_deriv ? jet_div(qs_m, hs_m, D, prec) : nothing
                d_b = need_deriv ? jet_div(qs_b, hs_b, D, prec) : nothing
                if need_deriv && (d_m === nothing || d_b === nothing)
                    @assert arb_width_arf(t_box) > Arf(1e-7; prec = prec) "Failed jet_div"
                    push!(stack, (t0, tm)); push!(stack, (tm, t1))
                    continue
                end
                rho = (Arb(t1; prec = prec) - Arb(t0; prec = prec)) * half_a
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
                    arb_width_arf(t_box) > Arf(1e-6; prec = prec)
                    push!(stack, (t0, tm)); push!(stack, (tm, t1))
                    continue
                end
                if need_val; total_val += pan_v + rem_v; end
                if need_deriv; total_deriv += pan_d + rem_d; end
            end

            sec_t = sqrt(one_a + t_box * t_box)
            hr_min = arb_lo(Arb(hs_min; prec = prec) / sec_t)
            if hr_min < min_abs_hr; min_abs_hr = hr_min; end
            r_box = s_box * sec_t
            if arb_lo(r_box) < r_min; r_min = arb_lo(r_box); end
            if arb_hi(r_box) > r_max; r_max = arb_hi(r_box); end
        end
    end
    return (val = total_val, deriv = total_deriv, min_abs_hr = min_abs_hr,
            r_min = r_min, r_max = r_max, panels = panels)
end

function bound_rot_tube(H_arb::Poly2Arb, P_arb::Poly2Arb, r_lo::Arf, r_hi::Arf, prec::Int, n_theta::Int = 64)
    n_r = 8
    r_lo_a, r_hi_a = Arb(r_lo; prec = prec), Arb(r_hi; prec = prec)
    dr = (r_hi_a - r_lo_a) / Arb(n_r; prec = prec)
    r_boxes = [arb_pair(arb_lo(r_lo_a + Arb(ir; prec = prec) * dr),
                        (ir + 1 == n_r) ? r_hi : arb_hi(r_lo_a + Arb(ir + 1; prec = prec) * dr), prec)
               for ir in 0:(n_r - 1)]
    two_pi_hi = arb_hi(Arb(2; prec = prec) * Arb(pi; prec = prec))
    step = Arb(two_pi_hi; prec = prec) / Arb(n_theta; prec = prec)
    b = [Arf(0; prec = prec) for _ in 1:5]
    for i in 0:(n_theta - 1)
        t0 = arb_lo(Arb(i; prec = prec) * step)
        t1 = (i + 1 == n_theta) ? two_pi_hi : arb_hi(Arb(i + 1; prec = prec) * step)
        if t0 > two_pi_hi; t0 = two_pi_hi; end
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

    m_hr_base = c_br.min_abs_hr
    r_min_all = c_br.r_min
    r_max_all = c_br.r_max

    two_pi_iv = Arb(2; prec = prec) * Arb(pi; prec = prec)
    two_pi2_iv = two_pi_iv * Arb(pi; prec = prec)
    eight_pi2_iv = Arb(4; prec = prec) * two_pi2_iv

    m_hr_safe = arb_lo(Arb(m_hr_base; prec = prec) * Arb(0.5; prec = prec))
    r_pad = min(Arf(0.05; prec = prec), arb_lo(Arb(r_min_all; prec = prec) * Arb(0.25; prec = prec)))
    r_tube_lo = max(arb_lo(Arb(r_min_all; prec = prec) - Arb(r_pad; prec = prec)), Arf(0.01; prec = prec))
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
    g_tube_1 = arb_lo(Arb(delta_h; prec = prec) / (two_pi_iv * Arb(max(m_p, Arf(1e-20; prec = prec)); prec = prec)))

    m_gh = arb_hi(m_pr_iv / m_hr_safe_iv)
    m_gh_iv = Arb(m_gh; prec = prec)
    m_ghh = arb_hi(m_prr_iv / (m_hr_safe_iv * m_hr_safe_iv) +
                   (m_pr_iv * m_hrr_iv) / (m_hr_safe_iv * m_hr_safe_iv * m_hr_safe_iv))
    m_ghh_iv = Arb(m_ghh; prec = prec)

    b2_mvt = arb_hi(two_pi_iv * m_ghh_iv)
    half_w = arb_hi((Arb(arb_hi(h_br_iv); prec = prec) - Arb(arb_lo(h_br_iv); prec = prec)) * Arb(0.5; prec = prec))
    mvt_rad = arb_hi(Arb(b2_mvt; prec = prec) * Arb(half_w; prec = prec))
    deriv_bracket = c_mid.deriv + arb_from_center_rad(Arf(0; prec = prec), mvt_rad, prec)
    @assert !arb_has_zero(deriv_bracket) "Cycle #$cid failed C1 hyperbolicity"
    delta_c1 = arb_mig(deriv_bracket)

    g_tube_2 = arb_lo(Arb(0.5; prec = prec) / (two_pi_iv * Arb(max(m_gh, Arf(1e-20; prec = prec)); prec = prec)))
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
    @printf("  [PASS] #%02d %-18s | eps=%.3e del'=%.3e | C0=%.2e C1=%.2e | panels=%d\n",
            cid, kind, Float64(eps_c0), Float64(delta_c1), Float64(c_rem_0), Float64(c_rem_1), panels)
    dh_act = two_pi_iv * gamma_iv * m_p_iv
    h_tube_lo = arb_lo(h_lo_iv - dh_act)
    h_tube_hi = arb_hi(h_hi_iv + dh_act)
    return (id = cid, kind = kind, h_lo = h_tube_lo, h_hi = h_tube_hi, hr_sign = outer ? 1 : -1)
end

# =============================================================================
# 3. Single-Well Oscillation Verifier (#20)
# =============================================================================
function enclose_turning_point(H_arb::Poly2Arb, h_iv::Arb, th_hint::Float64, prec::Int, r_hint::Float64 = 1.15)
    r = Arb(r_hint; prec = prec)
    th = Arb(th_hint; prec = prec)
    hm = arb_mid(h_iv)
    for _ in 1:18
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
    y00, y01 = arb_mid(d / det), arb_mid(-b / det)
    y10, y11 = arb_mid(-c / det), arb_mid(a / det)
    one_a = Arb(1; prec = prec)

    rad = max(arb_mag(Arb(arb_width_arf(h_iv); prec = prec) * Arb(20; prec = prec)), Arf(1e-50; prec = prec))
    r_box = arb_from_center_rad(arb_mid_arf(r), rad, prec)
    th_box = arb_from_center_rad(arb_mid_arf(th), rad, prec)
    for _ in 1:12
        rc = arb_mid_arf(r_box)
        tc = arb_mid_arf(th_box)
        fc0, fc1, _, _, _ = eval_polar_jet(H_arb, Arb(rc; prec = prec), Arb(tc; prec = prec))
        fc0 -= h_iv
        _, j00, j10, j01, j11 = eval_polar_jet(H_arb, r_box, th_box)
        m00 = one_a - (y00 * j00 + y01 * j10)
        m01 = -(y00 * j01 + y01 * j11)
        m10 = -(y10 * j00 + y11 * j10)
        m11 = one_a - (y10 * j01 + y11 * j11)
        dr_b = r_box - Arb(rc; prec = prec)
        dt_b = th_box - Arb(tc; prec = prec)
        kr = Arb(rc; prec = prec) - (y00 * fc0 + y01 * fc1) + (m00 * dr_b + m01 * dt_b)
        kt = Arb(tc; prec = prec) - (y10 * fc0 + y11 * fc1) + (m10 * dr_b + m11 * dt_b)
        if arb_subset(kr, r_box) && arb_subset(kt, th_box)
            return (kt, kr)
        end
        rad = arb_mag(Arb(max(arb_width_arf(kr), arb_width_arf(kt), rad); prec = prec) * Arb(2; prec = prec))
        r_box = arb_from_center_rad(rc, rad, prec)
        th_box = arb_from_center_rad(tc, rad, prec)
    end
    error("Failed 2D Krawczyk turning-point enclosure")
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

    tm = arb_mid_arf(th_iv)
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
    slope = arb_mag(Arb(arb_mag(hth_m); prec = prec) / Arb(arb_mig(hr_m); prec = prec))
    rad0 = max(
        arb_mag((Arb(slope; prec = prec) * Arb(arb_width_arf(th_iv); prec = prec) +
                 Arb(arb_width_arf(h_iv); prec = prec) / Arb(arb_mig(hr_m); prec = prec)) * Arb(2; prec = prec)),
        Arf(1e-50; prec = prec),
    )
    r_box = arb_from_center_rad(arb_mid_arf(rm), rad0, prec)
    for _ in 1:16
        c = arb_mid_arf(r_box)
        c_iv = Arb(c; prec = prec)
        f_cm = eval_polar_jet(H_arb, c_iv, tm_iv)[1]
        hth_c = eval_polar_jet(H_arb, c_iv, th_iv)[4]
        fc = f_cm + hth_c * (th_iv - tm_iv) - h_iv
        df = eval_polar_jet(H_arb, r_box, th_iv)[2]
        if arb_has_zero(df)
            r_box = arb_from_center_rad(arb_mid_arf(rm), arb_mag(Arb(arb_width_arf(r_box); prec = prec) * Arb(0.25; prec = prec)), prec)
            continue
        end
        if outer && !arb_pos(df); error("Outer branch H_r not positive"); end
        if !outer && !arb_neg(df); error("Inner branch H_r not negative"); end
        n_iv = c_iv - fc / df
        if arb_subset(n_iv, r_box)
            return (n_iv, eval_polar_jet(H_arb, n_iv, th_iv)[2])
        end
        w_new = max(arb_width_arf(r_box), arb_width_arf(n_iv))
        r_box = arb_from_center_rad(c, arb_mag(Arb(w_new; prec = prec) * Arb(2; prec = prec)), prec)
    end
    error("Failed enclose_r_branch_osc at th=$tf")
end

function enclose_osc_value(H_arb::Poly2Arb, P_arb::Poly2Arb, h_iv::Arb,
                           tl_hint::Float64, tr_hint::Float64, prec::Int,
                           delta_cut::Float64 = 5e-5, n_int::Int = 2048)
    tl_iv, rl_iv = enclose_turning_point(H_arb, h_iv, tl_hint, prec)
    tr_iv, rr_iv = enclose_turning_point(H_arb, h_iv, tr_hint, prec)
    d_arb = Arb(delta_cut; prec = prec)
    a_cut = arb_hi(Arb(arb_hi(tl_iv); prec = prec) + d_arb)
    b_cut = arb_lo(Arb(arb_lo(tr_iv); prec = prec) - d_arb)
    @assert b_cut > a_cut

    zero_arf = Arf(0; prec = prec)
    rp_a, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(a_cut; prec = prec), true, prec)
    rm_a, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(a_cut; prec = prec), false, prec)
    cap_l_th = arb_pair(arb_lo(tl_iv), a_cut, prec)
    r_cap_l = arb_hull(arb_hull(rl_iv, rm_a), rp_a)
    jh_l = eval_polar_jet(H_arb, r_cap_l, cap_l_th)
    @assert arb_pos(jh_l[3]) && arb_neg(jh_l[4]) "Left cap monotonicity failed"
    jp_l = eval_polar_jet(P_arb, r_cap_l, cap_l_th)
    w_l = arb_pair(zero_arf, arb_hi(Arb(a_cut; prec = prec) - Arb(arb_lo(tl_iv); prec = prec)), prec)
    dr_l = arb_pair(zero_arf, arb_hi(Arb(arb_hi(rp_a); prec = prec) - Arb(arb_lo(rm_a); prec = prec)), prec)
    val_cap_l = w_l * dr_l * jp_l[2]

    rp_b, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(b_cut; prec = prec), true, prec)
    rm_b, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(b_cut; prec = prec), false, prec)
    cap_r_th = arb_pair(b_cut, arb_hi(tr_iv), prec)
    r_cap_r = arb_hull(arb_hull(rr_iv, rm_b), rp_b)
    jh_r = eval_polar_jet(H_arb, r_cap_r, cap_r_th)
    @assert arb_pos(jh_r[3]) && arb_pos(jh_r[4]) "Right cap monotonicity failed"
    jp_r = eval_polar_jet(P_arb, r_cap_r, cap_r_th)
    w_r = arb_pair(zero_arf, arb_hi(Arb(arb_hi(tr_iv); prec = prec) - Arb(b_cut; prec = prec)), prec)
    dr_r = arb_pair(zero_arf, arb_hi(Arb(arb_hi(rp_b); prec = prec) - Arb(arb_lo(rm_b); prec = prec)), prec)
    val_cap_r = w_r * dr_r * jp_r[2]

    af, bf = Float64(a_cut), Float64(b_cut)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid = Arf[a_cut]
    for i in 1:(n_int - 1)
        u = -0.5 * pi + pi * i / n_int
        p = Arf(midf + halff * sin(u); prec = prec)
        if p > grid[end] && p < b_cut
            push!(grid, p)
        end
    end
    push!(grid, b_cut)

    total = val_cap_l + val_cap_r
    qtr = Arb(0.25; prec = prec)
    for idx in 1:(length(grid) - 1)
        t0, t1 = grid[idx], grid[idx + 1]
        th_pan = arb_pair(t0, t1, prec)
        tm = arb_mid_arf(th_pan)
        tm_iv = Arb(tm; prec = prec)
        w = Arb(t1; prec = prec) - Arb(t0; prec = prec)

        rp_m, hrp_m = enclose_r_branch_osc(H_arb, h_iv, tm_iv, true, prec)
        rm_m, hrm_m = enclose_r_branch_osc(H_arb, h_iv, tm_iv, false, prec)
        jp_pm = eval_polar_jet(P_arb, rp_m, tm_iv)
        jp_mm = eval_polar_jet(P_arb, rm_m, tm_iv)
        jh_pm = eval_polar_jet(H_arb, rp_m, tm_iv)
        jh_mm = eval_polar_jet(H_arb, rm_m, tm_iv)
        f_mid = jp_pm[1] - jp_mm[1]
        df_mid = (jp_pm[4] - jp_pm[2] * (jh_pm[4] / hrp_m)) - (jp_mm[4] - jp_mm[2] * (jh_mm[4] / hrm_m))

        rp_b, hrp_b = enclose_r_branch_osc(H_arb, h_iv, th_pan, true, prec)
        rm_b, hrm_b = enclose_r_branch_osc(H_arb, h_iv, th_pan, false, prec)
        jp_pb = eval_polar_jet(P_arb, rp_b, th_pan)
        jp_mb = eval_polar_jet(P_arb, rm_b, th_pan)
        jh_pb = eval_polar_jet(H_arb, rp_b, th_pan)
        jh_mb = eval_polar_jet(H_arb, rm_b, th_pan)
        df_box = (jp_pb[4] - jp_pb[2] * (jh_pb[4] / hrp_b)) - (jp_mb[4] - jp_mb[2] * (jh_mb[4] / hrm_b))

        err_rad = arb_hi((w * w * qtr) * Arb(arb_mag(df_box - df_mid); prec = prec))
        total += w * f_mid + arb_from_center_rad(zero_arf, err_rad, prec)
    end
    return total
end

function enclose_osc_deriv_wide(H_arb::Poly2Arb, P_arb::Poly2Arb, h_iv::Arb,
                                tl_hint::Float64, tr_hint::Float64, prec::Int,
                                delta_cut::Float64 = 0.002, n_int::Int = 1024)
    tl_a, rl_a = enclose_turning_point(H_arb, Arb(arb_lo(h_iv); prec = prec), tl_hint, prec)
    tl_b, rl_b = enclose_turning_point(H_arb, Arb(arb_hi(h_iv); prec = prec), tl_hint, prec)
    tr_a, rr_a = enclose_turning_point(H_arb, Arb(arb_lo(h_iv); prec = prec), tr_hint, prec)
    tr_b, rr_b = enclose_turning_point(H_arb, Arb(arb_hi(h_iv); prec = prec), tr_hint, prec)
    tl_iv = arb_hull(tl_a, tl_b)
    rl_iv = arb_hull(rl_a, rl_b)
    tr_iv = arb_hull(tr_a, tr_b)
    rr_iv = arb_hull(rr_a, rr_b)

    d_arb = Arb(delta_cut; prec = prec)
    a_cut = arb_hi(Arb(arb_hi(tl_iv); prec = prec) + d_arb)
    b_cut = arb_lo(Arb(arb_lo(tr_iv); prec = prec) - d_arb)
    @assert b_cut > a_cut

    rp_a, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(a_cut; prec = prec), true, prec)
    rm_a, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(a_cut; prec = prec), false, prec)
    cap_l_th = arb_pair(arb_lo(tl_iv), a_cut, prec)
    r_cap_l = arb_hull(arb_hull(rl_iv, rm_a), rp_a)
    jh_l = eval_polar_jet(H_arb, r_cap_l, cap_l_th)
    jp_l = eval_polar_jet(P_arb, r_cap_l, cap_l_th)
    @assert arb_pos(jh_l[3]) && arb_neg(jh_l[4]) "Left cap H_rr > 0, H_th < 0 failed"
    d_cap_l = (rp_a - rm_a) * (jp_l[2] / abs(jh_l[4]))

    rp_b, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(b_cut; prec = prec), true, prec)
    rm_b, _ = enclose_r_branch_osc(H_arb, h_iv, Arb(b_cut; prec = prec), false, prec)
    cap_r_th = arb_pair(b_cut, arb_hi(tr_iv), prec)
    r_cap_r = arb_hull(arb_hull(rr_iv, rm_b), rp_b)
    jh_r = eval_polar_jet(H_arb, r_cap_r, cap_r_th)
    jp_r = eval_polar_jet(P_arb, r_cap_r, cap_r_th)
    @assert arb_pos(jh_r[3]) && arb_pos(jh_r[4]) "Right cap H_rr > 0, H_th > 0 failed"
    d_cap_r = (rp_b - rm_b) * (jp_r[2] / abs(jh_r[4]))

    af, bf = Float64(a_cut), Float64(b_cut)
    midf, halff = 0.5 * (af + bf), 0.5 * (bf - af)
    grid = Arf[a_cut]
    for i in 1:(n_int - 1)
        u = -0.5 * pi + pi * i / n_int
        p = Arf(midf + halff * sin(u); prec = prec)
        if p > grid[end] && p < b_cut
            push!(grid, p)
        end
    end
    push!(grid, b_cut)

    total = d_cap_l + d_cap_r
    r_min_osc = min(arb_lo(r_cap_l), arb_lo(r_cap_r))
    r_max_osc = max(arb_hi(r_cap_l), arb_hi(r_cap_r))
    for idx in 1:(length(grid) - 1)
        t0, t1 = grid[idx], grid[idx + 1]
        th_pan = arb_pair(t0, t1, prec)
        w = Arb(t1; prec = prec) - Arb(t0; prec = prec)
        rp, hrp = enclose_r_branch_osc(H_arb, h_iv, th_pan, true, prec)
        rm, hrm = enclose_r_branch_osc(H_arb, h_iv, th_pan, false, prec)
        if arb_lo(rm) < r_min_osc; r_min_osc = arb_lo(rm); end
        if arb_hi(rp) > r_max_osc; r_max_osc = arb_hi(rp); end
        prp = eval_polar_jet(P_arb, rp, th_pan)[2]
        prm = eval_polar_jet(P_arb, rm, th_pan)[2]
        total += (prp / hrp - prm / hrm) * w
    end
    return (total, r_min_osc, r_max_osc, arb_lo(tl_iv), arb_hi(tr_iv))
end

function bound_osc_c0_c1(H_q::PolyQ, Psi_q::PolyQ, r_lo::Arf, r_hi::Arf,
                         th_lo::Arf, th_hi::Arf, m_hr_sec::Arf, tau_max::Arf, prec::Int)
    hx = poly_dx_q(H_q)
    hy = poly_dy_q(H_q)
    xq = PolyQ((1, 0) => BigInt(1)//BigInt(1))
    yq = PolyQ((0, 1) => BigInt(1)//BigInt(1))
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
    r_lo_a, r_hi_a = Arb(r_lo; prec = prec), Arb(r_hi; prec = prec)
    th_lo_a, th_hi_a = Arb(th_lo; prec = prec), Arb(th_hi; prec = prec)
    dr = (r_hi_a - r_lo_a) / Arb(nr; prec = prec)
    dt = (th_hi_a - th_lo_a) / Arb(nt; prec = prec)
    two_a = Arb(2; prec = prec)

    for ir in 0:(nr - 1)
        ra = arb_lo(r_lo_a + Arb(ir; prec = prec) * dr)
        rb = (ir + 1 == nr) ? r_hi : arb_hi(r_lo_a + Arb(ir + 1; prec = prec) * dr)
        rb_iv = arb_pair(ra, rb, prec)
        for it in 0:(nt - 1)
            ta = arb_lo(th_lo_a + Arb(it; prec = prec) * dt)
            tb = (it + 1 == nt) ? th_hi : arb_hi(th_lo_a + Arb(it + 1; prec = prec) * dt)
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

    one_a = Arb(1; prec = prec)
    one_f = Arf(1; prec = prec)
    m_omega = arb_lo(Arb(m_hr_sec; prec = prec) / Arb(r_hi; prec = prec))
    t_cap = arb_hi(Arb(tau_max; prec = prec) * (Arb(115; prec = prec) / Arb(100; prec = prec)))
    e0 = arb_hi(exp(Arb(l_x0; prec = prec) * Arb(t_cap; prec = prec)))
    l_p1 = arb_hi(Arb(l_x0; prec = prec) + one_a)
    e1 = arb_hi(exp(Arb(l_p1; prec = prec) * Arb(t_cap; prec = prec)))

    k_z = arb_hi((Arb(m_x1; prec = prec) / Arb(max(l_x0, one_f); prec = prec)) * Arb(e0; prec = prec))
    denom_sec = arb_lo(Arb(r_lo; prec = prec) * Arb(m_omega; prec = prec))
    k_tau = arb_hi((two_a / Arb(denom_sec; prec = prec)) * Arb(k_z; prec = prec))
    c_rem_0 = arb_hi(Arb(tau_max; prec = prec) * Arb(l_q; prec = prec) * Arb(k_z; prec = prec) +
                     Arb(m_q; prec = prec) * Arb(k_tau; prec = prec))

    k_w0 = arb_hi(Arb(e0; prec = prec) / Arb(m_hr_sec; prec = prec))
    k_w1 = arb_hi(((Arb(m_d2x0; prec = prec) * Arb(k_z; prec = prec) + Arb(l_x1; prec = prec)) *
                   Arb(k_w0; prec = prec) / Arb(l_p1; prec = prec)) * Arb(e1; prec = prec))
    k_tau0_p = arb_hi(Arb(k_w0; prec = prec) / Arb(denom_sec; prec = prec))
    k_tau_p = arb_hi(
        (Arb(4; prec = prec) / Arb(denom_sec; prec = prec)) *
        (Arb(k_w1; prec = prec) +
         Arb(l_x0; prec = prec) * Arb(k_w0; prec = prec) * Arb(k_tau; prec = prec) +
         (Arb(m_x0; prec = prec) + one_a) * Arb(k_w0; prec = prec) *
         (Arb(k_z; prec = prec) / Arb(r_lo; prec = prec) +
          (Arb(l_x0; prec = prec) * Arb(k_z; prec = prec) + Arb(m_x1; prec = prec)) / Arb(denom_sec; prec = prec)))
    )
    term_int = Arb(tau_max; prec = prec) *
               (Arb(l_q; prec = prec) * Arb(k_w1; prec = prec) +
                Arb(m_d2q; prec = prec) * Arb(k_z; prec = prec) * Arb(k_w0; prec = prec))
    term_bdry = Arb(k_tau; prec = prec) * Arb(l_q; prec = prec) * (Arb(k_w0; prec = prec) + one_a) +
                Arb(m_q; prec = prec) * Arb(k_tau_p; prec = prec) +
                Arb(k_tau0_p; prec = prec) * Arb(l_q; prec = prec) *
                (Arb(k_z; prec = prec) + Arb(m_x0; prec = prec) * Arb(k_tau; prec = prec))
    c_rem_1 = arb_hi(term_int + term_bdry)

    g1 = arb_lo((Arb(1; prec = prec) / Arb(100; prec = prec)) / Arb(max(k_z, one_f); prec = prec))
    g2 = arb_lo(Arb(tau_max; prec = prec) * (Arb(5; prec = prec) / Arb(100; prec = prec)) / Arb(max(k_tau, one_f); prec = prec))
    g3 = arb_lo(Arb(0.5; prec = prec) / Arb(max(l_x1, one_f); prec = prec))
    g4 = arb_lo(Arb(denom_sec; prec = prec) * Arb(0.25; prec = prec) / Arb(max(m_x1, one_f); prec = prec))
    gamma_tube = min(g1, g2, g3, g4)
    return (c_rem_0, c_rem_1, gamma_tube, m_q, t_cap)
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

    l_lo = enclose_osc_value(H_arb, P_arb, h_lo_iv, tl0, tr0, prec, 5e-5, 2048)
    l_hi = enclose_osc_value(H_arb, P_arb, h_hi_iv, tl1, tr1, prec, 5e-5, 2048)
    @assert arb_neg(l_lo) && arb_pos(l_hi) "Osc #$cid opposite sign failed"
    eps_c0 = min(arb_mig(l_lo), arb_mig(l_hi))

    m_sub = 8
    d_hull = nothing
    r_osc_lo = Arf(Inf; prec = prec)
    r_osc_hi = Arf(0; prec = prec)
    th_osc_lo = Arf(Inf; prec = prec)
    th_osc_hi = Arf(-Inf; prec = prec)
    for s in 0:(m_sub - 1)
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s) // BigInt(m_sub))
        hb_q = (s + 1 == m_sub) ? h_hi_q : h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s + 1) // BigInt(m_sub))
        sub_h = arb_pair(arb_lo(rat_to_arb(ha_q, prec)), arb_hi(rat_to_arb(hb_q, prec)), prec)
        ds, rmin_s, rmax_s, tl_s, tr_s = enclose_osc_deriv_wide(H_arb, P_arb, sub_h, tl0, tr0, prec, 0.002, 1024)
        @assert arb_pos(ds) "Osc #$cid sub $s L' not positive"
        d_hull = (d_hull === nothing) ? ds : arb_hull(d_hull, ds)
        if rmin_s < r_osc_lo; r_osc_lo = rmin_s; end
        if rmax_s > r_osc_hi; r_osc_hi = rmax_s; end
        if tl_s < th_osc_lo; th_osc_lo = tl_s; end
        if tr_s > th_osc_hi; th_osc_hi = tr_s; end
    end
    delta_c1 = arb_mig(d_hull)

    p_one_arb = Poly2Arb(PolyQ((2, 0) => BigInt(1)//BigInt(1), (0, 2) => BigInt(1)//BigInt(1)), prec)
    tau_max = Arf(0; prec = prec)
    for s in 0:3
        ha_q = h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s) // BigInt(4))
        hb_q = (s == 3) ? h_hi_q : h_lo_q + (h_hi_q - h_lo_q) * (BigInt(s + 1) // BigInt(4))
        sub_h = arb_pair(arb_lo(rat_to_arb(ha_q, prec)), arb_hi(rat_to_arb(hb_q, prec)), prec)
        dt, _, _, _, _ = enclose_osc_deriv_wide(H_arb, p_one_arb, sub_h, tl0, tr0, prec, 0.006, 384)
        th_i = arb_hi(dt * Arb(0.5; prec = prec))
        if th_i > tau_max; tau_max = th_i; end
    end

    rp_sec, _ = enclose_r_branch_osc(H_arb, arb_pair(arb_lo(h_lo_iv), arb_hi(h_hi_iv), prec), th_w_iv, true, prec)
    pad_s = Arb(1; prec = prec) / Arb(100; prec = prec)
    r_sec_box = arb_pair(arb_lo(Arb(arb_lo(rp_sec); prec = prec) - pad_s),
                         arb_hi(Arb(arb_hi(rp_sec); prec = prec) + pad_s), prec)
    m_hr_sec = arb_lo(eval_polar_jet(H_arb, r_sec_box, th_w_iv)[2])
    @assert m_hr_sec > 0 "Section H_r not positive"

    pad_b = Arb(4; prec = prec) / Arb(100; prec = prec)
    r_box_lo = max(arb_lo(Arb(r_osc_lo; prec = prec) - pad_b), Arf(0.1; prec = prec))
    r_box_hi = arb_hi(Arb(r_osc_hi; prec = prec) + pad_b)
    th_box_lo = arb_lo(Arb(th_osc_lo; prec = prec) - pad_b)
    th_box_hi = arb_hi(Arb(th_osc_hi; prec = prec) + pad_b)
    c_rem_0, c_rem_1, gamma_tube, m_q, t_cap = bound_osc_c0_c1(H_q, Psi_q, r_box_lo, r_box_hi, th_box_lo, th_box_hi, m_hr_sec, tau_max, prec)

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

    @printf("  [PASS] #%02d single_well        | eps=%.3e del'=%.3e | tau<=%.4f C0=%.2e C1=%.2e\n",
            cid, Float64(eps_c0), Float64(delta_c1), Float64(tau_max), Float64(c_rem_0), Float64(c_rem_1))
    dh_act = Arb(t_cap; prec = prec) * gamma_iv * Arb(m_q; prec = prec)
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
    P_q = poly_mul_q(PolyQ((2, 0) => BigInt(1)//BigInt(1), (0, 2) => BigInt(1)//BigInt(1)), Psi_q)
    P_arb = Poly2Arb(P_q, prec)

    if !skip_conv
        verify_convexity(w, H_arb, prec)
    end

    h_charts = [ChartPolyArb(H_q, c, false, prec) for c in 0:3]
    q_charts = [ChartPolyArb(Psi_q, c, true, prec) for c in 0:3]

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
