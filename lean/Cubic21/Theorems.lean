import Cubic21.Witness

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace Cubic21

/-- Helper: strict chain ordering `b_0.hHi < b_1.hLo < b_1.hHi < ...` for a list of brackets. -/
def strictlyOrderedChain : List BracketCert → Bool
  | [] => true
  | [b] => Q.ltB b.hLo b.hHi
  | b1 :: b2 :: rest =>
      Q.ltB b1.hLo b1.hHi && Q.ltB b1.hHi b2.hLo && strictlyOrderedChain (b2 :: rest)

def innerBrackets : List BracketCert :=
  brackets.filter (fun b => b.kind == BranchKind.innerRotation)

def outerAllBrackets : List BracketCert :=
  brackets.filter (fun b => b.kind == BranchKind.outerRotation || b.kind == BranchKind.farOuterRotation)

def outerMainBrackets : List BracketCert :=
  brackets.filter (fun b => b.kind == BranchKind.outerRotation)

def farOuterBrackets : List BracketCert :=
  brackets.filter (fun b => b.kind == BranchKind.farOuterRotation)

def singleWellBrackets : List BracketCert :=
  brackets.filter (fun b => b.kind == BranchKind.singleWell)

/-- Theorem 1: Exact perturbation parameter `gamma = 10^(-41)`. -/
theorem exact_gamma_eq :
    Q.eqProp gammaQ (q 1 (10 ^ 41)) :=
  Q.eqB_sound rfl

/-- Theorem 2: Exact polynomial expansion of the planar vector field
    `P_vf = -H_y + gamma * x * Psi` and `Q_vf = H_x + gamma * y * Psi` in `Q[x, y]`. -/
theorem vector_field_exact_expansion :
    Poly2Q.eqPoly P_vf_poly (Poly2Q.add (Poly2Q.neg (Poly2Q.dy H_poly)) (Poly2Q.mulMono 1 0 gammaQ Psi_poly)) = true ∧
    Poly2Q.eqPoly Q_vf_poly (Poly2Q.add (Poly2Q.dx H_poly) (Poly2Q.mulMono 0 1 gammaQ Psi_poly)) = true :=
  ⟨rfl, rfl⟩

/-- Theorem 3: Exact degrees `deg(H) = 4`, `deg(Psi) = 2`, and exact cubic vector field degree
    `deg(P_vf) = deg(Q_vf) = 3` with non-vanishing leading cubic coefficients. -/
theorem vector_field_exact_cubic_degree :
    Poly2Q.degLeB H_poly 4 = true ∧ Poly2Q.hasDegTermB H_poly 4 = true ∧
    Poly2Q.degLeB Psi_poly 2 = true ∧ Poly2Q.hasDegTermB Psi_poly 2 = true ∧
    Poly2Q.degLeB P_vf_poly 3 = true ∧ Poly2Q.hasDegTermB P_vf_poly 3 = true ∧
    Poly2Q.degLeB Q_vf_poly 3 = true ∧ Poly2Q.hasDegTermB Q_vf_poly 3 = true :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Theorem 4: Exact algebraic polar energy identity over `Q[x, y]`:
    `H_x * P_vf + H_y * Q_vf = gamma * Psi * (x * H_x + y * H_y)`. -/
theorem polar_energy_identity :
    let hx := Poly2Q.dx H_poly
    let hy := Poly2Q.dy H_poly
    let lhs := Poly2Q.add (Poly2Q.mul hx P_vf_poly) (Poly2Q.mul hy Q_vf_poly)
    let radialGrad := Poly2Q.add (Poly2Q.mulMono 1 0 Q.one hx) (Poly2Q.mulMono 0 1 Q.one hy)
    let rhs := Poly2Q.scale gammaQ (Poly2Q.mul Psi_poly radialGrad)
    Poly2Q.eqPoly lhs rhs = true :=
  rfl

/-- Theorem 5: Exact count of 21 brackets with branch breakdown `9 + 9 + 2 + 1 = 21`. -/
theorem brackets_count_and_breakdown :
    brackets.length = 21 ∧
    innerBrackets.length = 9 ∧
    outerMainBrackets.length = 9 ∧
    farOuterBrackets.length = 2 ∧
    singleWellBrackets.length = 1 :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Theorem 6: Every bracket is strictly nonempty (`hLo < hHi`), the 9 inner rotation brackets
    and the 11 outer+far-outer rotation brackets are strictly pairwise disjoint and ordered,
    and the single-well oscillation bracket lies strictly below 0 while all 20 rotation
    brackets lie strictly above 1. -/
theorem brackets_nonempty_and_strictly_ordered :
    (∀ b ∈ brackets, Q.ltProp b.hLo b.hHi) ∧
    strictlyOrderedChain innerBrackets = true ∧
    strictlyOrderedChain outerAllBrackets = true ∧
    (∀ b ∈ singleWellBrackets, Q.ltProp b.hHi Q.zero) ∧
    (∀ b ∈ innerBrackets, Q.ltProp Q.one b.hLo) ∧
    (∀ b ∈ outerAllBrackets, Q.ltProp Q.one b.hLo) := by
  refine ⟨?_, rfl, rfl, ?_, ?_, ?_⟩
  · intro b hb
    have h : brackets.all (fun x => Q.ltB x.hLo x.hHi) = true := rfl
    exact Q.ltB_sound (List.all_eq_true.mp h b hb)
  · intro b hb
    have h : singleWellBrackets.all (fun x => Q.ltB x.hHi Q.zero) = true := rfl
    exact Q.ltB_sound (List.all_eq_true.mp h b hb)
  · intro b hb
    have h : innerBrackets.all (fun x => Q.ltB Q.one x.hLo) = true := rfl
    exact Q.ltB_sound (List.all_eq_true.mp h b hb)
  · intro b hb
    have h : outerAllBrackets.all (fun x => Q.ltB Q.one x.hLo) = true := rfl
    exact Q.ltB_sound (List.all_eq_true.mp h b hb)

/-- Theorem 7: All 21 exact rational C0 Gronwall transfer-budget inequalities at `gamma = 10^(-41)`:
    `0 < eps_i`, `0 < C_rem_0_i`, and `10 * C_rem_0_i * gamma < eps_i`. -/
theorem all_21_c0_transfer_budgets :
    ∀ b ∈ brackets,
      Q.ltProp Q.zero b.epsC0Lb ∧
      Q.ltProp Q.zero b.cRem0Ub ∧
      Q.ltProp (Q.scaleNat 10 (Q.mul b.cRem0Ub gammaQ)) b.epsC0Lb := by
  intro b hb
  have h : brackets.all (fun x =>
      Q.ltB Q.zero x.epsC0Lb &&
      Q.ltB Q.zero x.cRem0Ub &&
      Q.ltB (Q.scaleNat 10 (Q.mul x.cRem0Ub gammaQ)) x.epsC0Lb) = true := rfl
  have hx := List.all_eq_true.mp h b hb
  simp only [Bool.and_eq_true] at hx
  exact ⟨Q.ltB_sound hx.1.1, Q.ltB_sound hx.1.2, Q.ltB_sound hx.2⟩

/-- Theorem 8: All 21 exact rational C1 hyperbolicity Gronwall transfer-budget inequalities
    at `gamma = 10^(-41)`: `0 < delta_i'`, `0 < C_rem_1_i`, and `10 * C_rem_1_i * gamma < delta_i'`. -/
theorem all_21_c1_hyperbolicity_budgets :
    ∀ b ∈ brackets,
      Q.ltProp Q.zero b.deltaC1Lb ∧
      Q.ltProp Q.zero b.cRem1Ub ∧
      Q.ltProp (Q.scaleNat 10 (Q.mul b.cRem1Ub gammaQ)) b.deltaC1Lb := by
  intro b hb
  have h : brackets.all (fun x =>
      Q.ltB Q.zero x.deltaC1Lb &&
      Q.ltB Q.zero x.cRem1Ub &&
      Q.ltB (Q.scaleNat 10 (Q.mul x.cRem1Ub gammaQ)) x.deltaC1Lb) = true := rfl
  have hx := List.all_eq_true.mp h b hb
  simp only [Bool.and_eq_true] at hx
  exact ⟨Q.ltB_sound hx.1.1, Q.ltB_sound hx.1.2, Q.ltB_sound hx.2⟩

/-- Theorem 9: All 21 exact rational tube-validity inequalities `gamma <= gamma_tube_i`. -/
theorem all_21_tube_budgets :
    ∀ b ∈ brackets, Q.leProp gammaQ b.gammaTubeLb := by
  intro b hb
  have h : brackets.all (fun x => Q.leB gammaQ x.gammaTubeLb) = true := rfl
  exact Q.leB_sound (List.all_eq_true.mp h b hb)

/-- Theorem 10: Master algebraic, degree, disjointness, and 42-budget certificate theorem. -/
theorem master_cubic_21_hyperbolic_certificate :
    Q.eqProp gammaQ (q 1 (10 ^ 41)) ∧
    Poly2Q.degLeB P_vf_poly 3 = true ∧
    Poly2Q.hasDegTermB P_vf_poly 3 = true ∧
    Poly2Q.degLeB Q_vf_poly 3 = true ∧
    Poly2Q.hasDegTermB Q_vf_poly 3 = true ∧
    brackets.length = 21 ∧
    strictlyOrderedChain innerBrackets = true ∧
    strictlyOrderedChain outerAllBrackets = true ∧
    (∀ b ∈ brackets,
      Q.ltProp b.hLo b.hHi ∧
      Q.ltProp (Q.scaleNat 10 (Q.mul b.cRem0Ub gammaQ)) b.epsC0Lb ∧
      Q.ltProp (Q.scaleNat 10 (Q.mul b.cRem1Ub gammaQ)) b.deltaC1Lb ∧
      Q.leProp gammaQ b.gammaTubeLb) := by
  refine ⟨exact_gamma_eq, vector_field_exact_cubic_degree.2.2.2.2.1,
    vector_field_exact_cubic_degree.2.2.2.2.2.1,
    vector_field_exact_cubic_degree.2.2.2.2.2.2.1,
    vector_field_exact_cubic_degree.2.2.2.2.2.2.2,
    brackets_count_and_breakdown.1,
    brackets_nonempty_and_strictly_ordered.2.1,
    brackets_nonempty_and_strictly_ordered.2.2.1, ?_⟩
  intro b hb
  exact ⟨brackets_nonempty_and_strictly_ordered.1 b hb,
    (all_21_c0_transfer_budgets b hb).2.2,
    (all_21_c1_hyperbolicity_budgets b hb).2.2,
    all_21_tube_budgets b hb⟩

end Cubic21
