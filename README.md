# An Explicit Planar Cubic Polynomial Vector Field with 21 Strictly Hyperbolic Limit Cycles

[![CI Verification](https://github.com/ivan-fr/hilbert16-cubic-21-hyperbolic/actions/workflows/verify.yml/badge.svg)](https://github.com/ivan-fr/hilbert16-cubic-21-hyperbolic/actions/workflows/verify.yml)

**Author:** Ivan Besevic (Independent Researcher, ORCID [0009-0004-4124-1465](https://orcid.org/0009-0004-4124-1465))

## Main Result

We exhibit an explicit, exact rational planar cubic polynomial vector field ($\deg P_{\mathrm{vf}} = \deg Q_{\mathrm{vf}} = 3$) of the radial-perturbation Hamiltonian form

$$\dot{Z} = J\nabla H(Z) + \gamma\,\Psi(Z)\,Z, \qquad Z = (x, y) \in \mathbb{R}^2, \qquad \gamma = 10^{-41},$$

built from a **general non-harmonic quartic Hamiltonian** $H \in \mathbb{Q}[x, y]$ with $H(0, 0) = c = 19/5 = 3.8$ (containing explicit $R x, R y, R(x^2-y^2), R(2xy)$ terms alongside harmonic terms, where $R = x^2+y^2$) and a quadratic radial factor $\Psi \in \mathbb{Q}[x, y]$, possessing **21 distinct, strictly hyperbolic limit cycles**:

| Branch | Count | Energy Range $h$ | Certified Property |
| :--- | :---: | :---: | :--- |
| Inner rotations ($H_r < 0$) | 9 | $[1.0428, 2.3588]$ | $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Outer rotations ($H_r > 0$) | 9 | $[1.0428, 2.3555]$ | $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Far-outer rotations ($H_r > 0$) | 2 | $3.8358$ and $1.2787 \times 10^{16}$ | $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| Single-well oscillation | 1 | $[-1.5204, -1.5194]$ | $C^0$ existence + strict $C^1$ hyperbolicity ($f'(h) \neq 1$) |
| **Total** | **21** | Pairwise disjoint | **21 / 21 strictly hyperbolic** |

## Honest Literature Context

- **Certified strictly hyperbolic cubic limit cycles:** Strictly improves the certified hyperbolic cubic lower bound from **16** (Besevic, `hexagon:2612.00592v1`, finite-amplitude hyperbolic cycles) to **21** (**+5 strictly hyperbolic cubic limit cycles**), and exceeds the classical Li-Liu-Yang (2009) lower bound of **13**.
- **Total isolated cubic limit cycles ($21 < 28$):** Alex Gerko (`hexagon:2612.00823v1`, December 2026) established **28 isolated** cubic limit cycles via radial perturbation of a harmonic quartic Hamiltonian at $\gamma = 10^{-100}$. We explicitly note that **$21 < 28$** in total isolated count and do **not** claim to surpass 28 isolated cycles. Instead, this work contributes two distinct advances:
  1. **Strict $C^1$ hyperbolicity ($f'(h) \neq 1$) across all 21 cycles:** Every cycle is certified with bracket-wide non-vanishing first-order Melnikov derivative ($0 \notin T_i'([h_i^-, h_i^+])$ for `#00..#19`, $0 \notin L'([h_{20}^-, h_{20}^+])$ for `#20`) and explicit $C^1$ Grönwall remainder bounds strictly below $\frac{1}{10}$ of the derivative margin at $\gamma = 10^{-41}$ (whereas Gerko establishes isolation by real-analyticity and leaves hyperbolicity undetermined).
  2. **Public, independently triple-verified CI archive with a general non-harmonic quartic Hamiltonian:** All rational coefficients, exact polynomial identities, convexity bounds, Melnikov enclosures, and Grönwall transfer inequalities are archived in a single SHA-256-verified JSON witness (`data/witness.json`, SHA-256 `332a2fc35d528f85f830bc6e39a52b784c56be8fc9bd15a5efcc42fc784258a0`) and continuously triple-verified in public GitHub Actions CI.

## Triple-Verification Architecture

Every claim is independently checked across three completely separate verification stacks:

1. **Lean 4.36.0 Pure-Kernel Formalization (`lean/`):**
   - Zero external dependencies (pure Lean 4.36.0 core, no Mathlib), zero `sorry`, zero `admit`, zero `native_decide`, zero custom `axiom`.
   - Proves 10 theorems (`lean/Cubic21/Theorems.lean`): exact perturbation $\gamma = 10^{-41}$, exact cubic vector field expansion $P_{\mathrm{vf}} = -H_y + \gamma x\Psi$, $Q_{\mathrm{vf}} = H_x + \gamma y\Psi$, exact cubic degree ($\deg P_{\mathrm{vf}} = \deg Q_{\mathrm{vf}} = 3$), exact algebraic polar energy identity $H_x P_{\mathrm{vf}} + H_y Q_{\mathrm{vf}} = \gamma\Psi(x H_x + y H_y)$ over $\mathbb{Q}[x, y]$, exact count (`9 + 9 + 2 + 1 = 21`) and strict pairwise disjointness/ordering of all brackets, and all **42** exact rational $C^0$/$C^1$ Grönwall transfer-budget inequalities plus **21** tube-validity inequalities at $\gamma = 10^{-41}$.
   - `lean/Audit.lean` runs `#print axioms` on all 10 theorems and CI enforces that every theorem depends strictly on subsets of `[propext, Classical.choice, Quot.sound]`.
2. **Standalone Python `mpmath.iv` Outward-Rounded Interval Verifier (`scripts/verify_mpmath.py`):**
   - Strict endpoint comparisons (never `bool(a > b)` on `mpmath.iv` intervals).
   - Verifies exact Lean-to-JSON rational coefficient equality across $H$ (15 terms), $\Psi$ (6 terms), $P_{\mathrm{vf}}$ (10 terms), $Q_{\mathrm{vf}}$ (10 terms), $\gamma$, and all 21 brackets + 105 rational budget entries.
   - Independently certifies global radial convexity ($H_{rr} \ge 1.962 > 1.75$ on $r \in [0.75, 1.29]$), all 20 rotation cycles on the 4 exact rational arctan charts (zero trigonometry, degree-18 Taylor-jet quadrature), the single-well oscillation cycle (`#20`) via 2D Krawczyk turning-point enclosures, singularity-free $r$-variable end caps, exact period $\tau(h) = \frac{1}{2} L'_{\Psi \equiv 1}(h)$, and time-parameterized $C^0$/$C^1$ Grönwall + variational bounds, plus a dedicated CI job (`python-pairwise-disjointness`) certifying all $\binom{21}{2} = 210$ perturbed 2D orbit-tube pairs strictly disjoint in $\mathbb{R}^2$.
3. **Standalone Julia 1.11 `Arblib.jl` / FLINT-Arb Cross-Verifier (`scripts/verify_arb.jl`):**
   - Independently verifies exact JSON rational algebra, global radial convexity, all 21/21 hyperbolic cycles (degree-20 Taylor-jet arctan charts for `#00..#19`, $r$-variable end caps + time-domain Grönwall for `#20`), and all $\binom{21}{2} = 210$ perturbed 2D orbit-tube pairwise disjointness checks in 384-bit FLINT-Arb ball arithmetic using strict `Arf` endpoint predicates.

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
