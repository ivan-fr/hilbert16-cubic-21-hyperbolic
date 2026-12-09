# An Explicit Planar Cubic Polynomial Vector Field with 21 Strictly Hyperbolic Limit Cycles

[![CI Verification](https://github.com/ivan-fr/hilbert16-cubic-21-hyperbolic/actions/workflows/verify.yml/badge.svg)](https://github.com/ivan-fr/hilbert16-cubic-21-hyperbolic/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25018586.svg)](https://doi.org/10.5281/zenodo.25018586)

**Author:** Ivan Besevic (Independent Researcher, ORCID [0009-0004-4124-1465](https://orcid.org/0009-0004-4124-1465))  
**Zenodo Archive:** [10.5281/zenodo.25018586](https://doi.org/10.5281/zenodo.25018586) (Concept DOI: [10.5281/zenodo.25018585](https://doi.org/10.5281/zenodo.25018585))  
**HexagonMath Preprint:** [`hexagon:2612.00946`](https://hexagonmath.org/2612.00946)

## Main Result

We exhibit an explicit, exact rational planar cubic polynomial vector field ($\deg P_{\mathrm{vf}} = \deg Q_{\mathrm{vf}} = 3$) of the radial-perturbation Hamiltonian form

$$\dot{Z} = J\nabla H(Z) + \gamma\,\Psi(Z)\,Z, \qquad Z = (x, y) \in \mathbb{R}^2, \qquad \gamma = 10^{-41},$$

built from a **general non-harmonic quartic Hamiltonian** $H \in \mathbb{Q}[x, y]$ with $H(0, 0) = c = 19/5 = 3.8$ (containing explicit $R x, R y, R(x^2-y^2), R(2xy)$ terms alongside harmonic terms, where $R = x^2+y^2$) and a quadratic radial factor $\Psi \in \mathbb{Q}[x, y]$, possessing **21 distinct, strictly hyperbolic limit cycles**:

| Branch | Count | Energy Range $h$ | Certified Property |
| :--- | :---: | :---: | :--- |
| Inner rotations ($H_r < 0$) | 9 | $[1.0428, 2.3588]$ | Global $2\pi$-periodic branch gluing + $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Outer rotations ($H_r > 0$) | 9 | $[1.0428, 2.3555]$ | Global $2\pi$-periodic branch gluing + $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Far-outer rotations ($H_r > 0$) | 2 | $3.8358$ and $1.2787 \times 10^{16}$ | Global $2\pi$-periodic branch gluing + $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Single-well oscillation | 1 | $[-1.5204, -1.5194]$ | Parametrized 2D Krawczyk + cap/interior gluing + $C^0$/$C^1$ Grönwall + $\tau_\gamma'(h)$ transfer |
| **Total** | **21** | Pairwise disjoint | **21 / 21 strictly hyperbolic & 210 / 210 pairwise disjoint in $\mathbb{R}^2$** |

## Honest Literature Context

- **Certified strictly hyperbolic cubic limit cycles:** Strictly improves the certified hyperbolic cubic lower bound from **16** (Besevic, `hexagon:2612.00592v1`, finite-amplitude hyperbolic cycles) to **21** (**+5 strictly hyperbolic cubic limit cycles**), and exceeds the classical Li-Liu-Yang (2009) lower bound of **13**.
- **Total isolated cubic limit cycles ($21 < 28$):** Alex Gerko (`hexagon:2612.00823v1`, December 2026) established **28 isolated** cubic limit cycles via radial perturbation of a harmonic quartic Hamiltonian at $\gamma = 10^{-100}$. We explicitly note that **$21 < 28$** in total isolated count and do **not** claim to surpass 28 isolated cycles. Instead, this work contributes two distinct advances:
  1. **Strict $C^1$ hyperbolicity ($f'(h) \neq 1$) across all 21 cycles:** Every cycle is certified with bracket-wide non-vanishing first-order Melnikov derivative ($0 \notin T_i'([h_i^-, h_i^+])$ for `#00..#19`, $0 \notin L'([h_{20}^-, h_{20}^+])$ for `#20`) and explicit $C^1$ Grönwall remainder bounds strictly below $\frac{1}{10}$ of the derivative margin at $\gamma = 10^{-41}$ (whereas Gerko establishes isolation by real-analyticity and leaves hyperbolicity undetermined).
  2. **Public, independently triple-verified CI archive with hardened analytical proofs:** All rational coefficients, exact polynomial identities, convexity bounds, global branch gluings, parametrized 2D Krawczyk turning-point enclosures, and Grönwall transfer inequalities are archived with a SHA-256-verified JSON witness (`data/witness.json`, SHA-256 `332a2fc35d528f85f830bc6e39a52b784c56be8fc9bd15a5efcc42fc784258a0`) and continuously triple-verified in public GitHub Actions CI.

## Hardened Analytical & Interval Verification Guarantees

Both independent interval verifiers (`scripts/verify_mpmath.py` and `scripts/verify_arb.jl`) enforce the following hardened checks:

1. **Global Continuity & $2\pi$-Periodicity of All 20 Rotation Branches (`#00..#19`, including Far-Outer `#18, #19`):**
   - Exact rational panel partitions (`fractions.Fraction` / `Rational{BigInt}`) of $[-1, 1]$ on all 4 rational arctan charts $q_c(t) = J^c(1, t)^\top$ with zero floating-point gap ($t_{c,k}^{\mathrm{right}} = t_{c,k+1}^{\mathrm{left}}$ identically).
   - Strict interior Interval Newton contraction $N(S_k) \subset \operatorname{int}(S_k)$, $S_k > 0$, and strict radial derivative sign $\sigma_i \partial_s H^{(c)}(S_k, [t_k, t_{k+1}]) > 0$ on every panel (no reliance on the $[0.75, 1.29]$ convexity ring for far-outer `#18, #19`).
   - Exhaustive **adjacent-panel gluing** at every interior panel boundary $t_{c,k+1}$ and **4-chart seam gluing** at all 4 chart transitions $t = +1 \leftrightarrow t = -1$ (backed by exact $\mathbb{Q}[s]$ verification of $H^{(c)}(s, +1) = H^{((c+1)\bmod 4)}(s, -1)$), plus anchor gluing tying $h_i^-, h_i^+, h_i^{\mathrm{mid}}$ evaluations to the full-bracket branch $[h_i^-, h_i^+]$.
2. **Parametrized 2D Krawczyk Over Full Energy Sub-Intervals & Gluing for Oscillation `#20`:**
   - Turning points $(\theta_L(h), r_L(h))$ and $(\theta_R(h), r_R(h))$ are enclosed directly over each **full energy sub-interval** $H_m = [h_m, h_{m+1}]$ via parametrized 2D Krawczyk contraction $K(B; H_m) \subset \operatorname{int}(B)$ AND $\|I - Y\,DG(B)\|_\infty < 1$ (no endpoint-hull shortcut).
   - Turning-point boxes are glued across every energy interface $h_{m+1}$ ($m = 0, \dots, 6$) and endpoints $h_{20}^-, h_{20}^+$ via 2D Krawczyk uniqueness boxes; interior branches $r_\pm(h, \theta)$ on exact dyadic rational panels are glued panel-to-panel and to both singularity-free $r$-variable end caps ($H_{rr} > 0$, strictly signed $H_\theta$).
3. **Complete Time-Domain Grönwall, Tube Invariance, Transversality & Perturbed Return-Time Derivative Transfer (`#20`):**
   - Certifies uniform transversality $\dot{\theta}_\gamma = \dot{\theta}_0 = H_r / r \ge \omega_{\min} > 0$ (zero $\gamma$-error because the perturbation is purely radial) on a 2D return window $W_{\mathrm{sec}}$ around $\Sigma_{20}$, strict separation of the inner branch from $W_{\mathrm{sec}}$, convex ball containment inside the padded tube $U_{20}$ and $W_{\mathrm{sec}}$, unique $C^1$ first-return time $\tau_\gamma(h) \in (\tau_0(h) - \delta_\tau, \tau_0(h) + \delta_\tau)$, variational Grönwall bounds on $\partial_h Z_\gamma$, and the complete 4-term $C^1$ remainder bound explicitly incorporating $|\tau_\gamma'(h) - \tau_0'(h)| \le K_{\tau'}\gamma$.
4. **Zero-Float-Rounding Interval Hygiene:**
   - Every panel endpoint, envelope, derivative norm, Lipschitz/Grönwall constant, and exact rational Lean threshold comparison is evaluated strictly in outward-rounded directed interval/ball arithmetic (`mpmath.iv` / `Arblib.jl`); scalar/floating-point seeds and approximate inverse Jacobians act strictly as untrusted hints validated solely by rigorous interval contraction.

## Triple-Verification Architecture

Every claim is independently checked across three completely separate verification stacks:

1. **Lean 4.36.0 Pure-Kernel Formalization (`lean/`):**
   - Zero external dependencies (pure Lean 4.36.0 core, no Mathlib), zero `sorry`, zero `admit`, zero `native_decide`, zero custom `axiom`.
   - Proves 10 theorems (`lean/Cubic21/Theorems.lean`): exact perturbation $\gamma = 10^{-41}$, exact cubic vector field expansion $P_{\mathrm{vf}} = -H_y + \gamma x\Psi$, $Q_{\mathrm{vf}} = H_x + \gamma y\Psi$, exact cubic degree ($\deg P_{\mathrm{vf}} = \deg Q_{\mathrm{vf}} = 3$), exact algebraic polar energy identity $H_x P_{\mathrm{vf}} + H_y Q_{\mathrm{vf}} = \gamma\Psi(x H_x + y H_y)$ over $\mathbb{Q}[x, y]$, exact count (`9 + 9 + 2 + 1 = 21`) and strict pairwise disjointness/ordering of all brackets, and all **42** exact rational $C^0$/$C^1$ Grönwall transfer-budget inequalities plus **21** tube-validity inequalities at $\gamma = 10^{-41}$.
   - `lean/Audit.lean` runs `#print axioms` on all 10 theorems and CI enforces that every theorem depends strictly on subsets of `[propext, Classical.choice, Quot.sound]`.
2. **Standalone Python `mpmath.iv` Outward-Rounded Interval Verifier (`scripts/verify_mpmath.py`):**
   - Strict endpoint comparisons (never `bool(a > b)` on `mpmath.iv` intervals), exact `Fraction` panel partitions, and Lean-to-JSON byte-exact rational verification across $H$ (15 terms), $\Psi$ (6 terms), $P_{\mathrm{vf}}$ (10 terms), $Q_{\mathrm{vf}}$ (10 terms), $\gamma$, and all 21 brackets + 105 rational budget entries.
   - Certifies global radial convexity ($H_{rr} \ge 1.962 > 1.75$), all 20 rotation cycles (degree-18 Taylor-jet arctan charts + panel/4-chart/anchor gluing), single-well oscillation `#20` (parametrized 2D Krawczyk + gluing + $r$-caps + complete time-domain Grönwall + $\tau_\gamma'(h)$ transfer), and all $\binom{21}{2} = 210$ perturbed 2D orbit-tube pairwise separations in $\mathbb{R}^2$.
3. **Standalone Julia 1.11 `Arblib.jl` / FLINT-Arb Cross-Verifier (`scripts/verify_arb.jl`):**
   - Independently cross-verifies exact JSON rational algebra, exact $\mathbb{Q}[s]$ 4-chart seam identities, global radial convexity, all 21/21 hyperbolic cycles (degree-20 Taylor-jet arctan charts + full gluing for `#00..#19`, parametrized 2D Krawczyk + gluing + complete time-domain Grönwall + $\tau_\gamma'(h)$ transfer for `#20`), and all $\binom{21}{2} = 210$ perturbed 2D orbit-tube pairwise separations in 384-bit FLINT-Arb ball arithmetic using strict `Arf` endpoint predicates.

## Repository Layout

```text
.
├── .github/workflows/verify.yml   # Public CI: Lean 4.36.0 + mpmath.iv + Arblib.jl + pdflatex
├── CITATION.cff                   # Citation metadata
├── LICENSE                        # MIT License
├── README.md                      # This overview
├── data/
│   ├── SHA256SUMS                 # Byte-exact SHA-256 checksum for witness.json
│   └── witness.json               # Exact rational H, Psi, P_vf, Q_vf, gamma, 21 brackets & budgets
├── lean/
│   ├── Audit.lean                 # #print axioms audit for all 10 theorems
│   ├── Cubic21.lean               # Root Lean module
│   ├── Cubic21/
│   │   ├── Poly.lean              # Pure-kernel exact Q and Poly2Q algebra
│   │   ├── Theorems.lean          # 10 pure-kernel theorems (degree, polar identity, 63 budgets)
│   │   └── Witness.lean           # Exact rational polynomials & brackets matching witness.json
│   ├── lakefile.toml              # Pure Lean 4.36.0 package (zero external deps)
│   └── lean-toolchain             # leanprover/lean4:v4.36.0
├── paper/
│   ├── main.tex                   # Publication-ready LaTeX preprint (pure 7-bit ASCII)
│   └── main.pdf                   # Compiled PDF
└── scripts/
    ├── Project.toml               # Julia 1.11 Arblib.jl + JSON environment
    ├── requirements.txt           # Python mpmath==1.3.0
    ├── verify_arb.jl              # Independent Julia 1.11 FLINT-Arb verifier
    └── verify_mpmath.py           # Independent Python mpmath.iv verifier + Lean<->JSON checker
```

## Quick Reproduction

```bash
# 1. Verify witness checksum
(cd data && sha256sum -c SHA256SUMS)

# 2. Run Python mpmath.iv verifier (all 21 cycles, or chunked with --chunk i/7)
pip install -r scripts/requirements.txt
python3 scripts/verify_mpmath.py --witness data/witness.json --lean lean/Cubic21/Witness.lean

# 3. Run Julia 1.11 Arblib.jl (FLINT-Arb) verifier (all 21 cycles)
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts scripts/verify_arb.jl --witness data/witness.json

# 4. Build Lean 4.36.0 pure-kernel proof & run axiom audit
(cd lean && lake build && lake env lean Audit.lean)
```

## Acknowledgments

We gratefully acknowledge **Google Gemini Neon** for assistance with formal verification engineering, independent cross-verifier implementation, and manuscript preparation.
