namespace Cubic21

/-- Exact unreduced rational number `num / den` with positive denominator `den > 0`.
    Keeping `Q` free of embedded proof terms makes kernel reduction fast and clean. -/
structure Q where
  num : Int
  den : Nat
  deriving DecidableEq, Repr

namespace Q

def mkQ (n : Int) (d : Nat) : Q := ⟨n, d⟩

def zero : Q := ⟨0, 1⟩
def one : Q := ⟨1, 1⟩

def posDen (a : Q) : Bool := decide (0 < a.den)

def neg (a : Q) : Q := ⟨-a.num, a.den⟩

def add (a b : Q) : Q :=
  if a.num == 0 then b
  else if b.num == 0 then a
  else if a.den == b.den then ⟨a.num + b.num, a.den⟩
  else if a.den != 0 && b.den % a.den == 0 then
    let k := b.den / a.den
    ⟨a.num * Int.ofNat k + b.num, b.den⟩
  else if b.den != 0 && a.den % b.den == 0 then
    let k := a.den / b.den
    ⟨a.num + b.num * Int.ofNat k, a.den⟩
  else
    ⟨a.num * Int.ofNat b.den + b.num * Int.ofNat a.den, a.den * b.den⟩

def sub (a b : Q) : Q := add a (neg b)

def mul (a b : Q) : Q :=
  if a.num == 0 || b.num == 0 then zero
  else ⟨a.num * b.num, a.den * b.den⟩

def scaleNat (n : Nat) (a : Q) : Q :=
  if n == 0 || a.num == 0 then zero
  else ⟨Int.ofNat n * a.num, a.den⟩

/-- Exact rational equality `a = b` (for positive denominators). -/
def eqProp (a b : Q) : Prop :=
  0 < a.den ∧ 0 < b.den ∧ a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

/-- Exact rational strict inequality `a < b` (for positive denominators). -/
def ltProp (a b : Q) : Prop :=
  0 < a.den ∧ 0 < b.den ∧ a.num * Int.ofNat b.den < b.num * Int.ofNat a.den

/-- Exact rational non-strict inequality `a <= b` (for positive denominators). -/
def leProp (a b : Q) : Prop :=
  0 < a.den ∧ 0 < b.den ∧ a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den

def eqB (a b : Q) : Bool :=
  decide (0 < a.den) && decide (0 < b.den) &&
    decide (a.num * Int.ofNat b.den = b.num * Int.ofNat a.den)

def ltB (a b : Q) : Bool :=
  decide (0 < a.den) && decide (0 < b.den) &&
    decide (a.num * Int.ofNat b.den < b.num * Int.ofNat a.den)

def leB (a b : Q) : Bool :=
  decide (0 < a.den) && decide (0 < b.den) &&
    decide (a.num * Int.ofNat b.den ≤ b.num * Int.ofNat a.den)

def isZeroB (a : Q) : Bool :=
  decide (0 < a.den) && decide (a.num = 0)

def isPosB (a : Q) : Bool :=
  decide (0 < a.den) && decide (0 < a.num)

def isNonZeroB (a : Q) : Bool :=
  decide (0 < a.den) && decide (a.num ≠ 0)

theorem eqB_sound {a b : Q} (h : eqB a b = true) : eqProp a b := by
  unfold eqB at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem ltB_sound {a b : Q} (h : ltB a b = true) : ltProp a b := by
  unfold ltB at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem leB_sound {a b : Q} (h : leB a b = true) : leProp a b := by
  unfold leB at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

end Q

/-- Shorthand constructor matching `data/witness.json` exact rational entries. -/
abbrev q (n : Int) (d : Nat) : Q := Q.mkQ n d

/-- Sparse bivariate polynomial over `Q`: list of `(i, j, c)` representing `c * x^i * y^j`. -/
abbrev Poly2Q := List (Nat × Nat × Q)

namespace Poly2Q

/-- Exact coefficient of `x^i y^j` in `p`. -/
def coeff (p : Poly2Q) (i j : Nat) : Q :=
  p.foldl (fun acc t => if t.1 == i && t.2.1 == j then Q.add acc t.2.2 else acc) Q.zero

def neg (p : Poly2Q) : Poly2Q :=
  p.map (fun t => (t.1, t.2.1, Q.neg t.2.2))

/-- Insert and combine a monomial term `(i, j, c)` into a sparse polynomial. -/
def insertTerm (p : Poly2Q) (i j : Nat) (c : Q) : Poly2Q :=
  if c.num == 0 then p
  else match p with
  | [] => [(i, j, c)]
  | (i0, j0, c0) :: rest =>
      if i0 == i && j0 == j then (i0, j0, Q.add c0 c) :: rest
      else (i0, j0, c0) :: insertTerm rest i j c

def add (p r : Poly2Q) : Poly2Q :=
  r.foldl (fun acc t => insertTerm acc t.1 t.2.1 t.2.2) p

def scale (c : Q) (p : Poly2Q) : Poly2Q :=
  p.map (fun t => (t.1, t.2.1, Q.mul c t.2.2))

def mulMono (di dj : Nat) (c : Q) (p : Poly2Q) : Poly2Q :=
  p.map (fun t => (t.1 + di, t.2.1 + dj, Q.mul c t.2.2))

def dx (p : Poly2Q) : Poly2Q :=
  p.filterMap (fun t =>
    if t.1 == 0 then none
    else some (t.1 - 1, t.2.1, Q.scaleNat t.1 t.2.2))

def dy (p : Poly2Q) : Poly2Q :=
  p.filterMap (fun t =>
    if t.2.1 == 0 then none
    else some (t.1, t.2.1 - 1, Q.scaleNat t.2.1 t.2.2))

def mul (p r : Poly2Q) : Poly2Q :=
  p.foldl (fun acc t => add acc (mulMono t.1 t.2.1 t.2.2 r)) []

/-- Maximum total degree `i + j` appearing syntactically in `p`. -/
def maxDeg (p : Poly2Q) : Nat :=
  p.foldl (fun acc t => Nat.max acc (t.1 + t.2.1)) 0

/-- All monomial pairs `(i, j)` with `i + j <= d`. -/
def allMonomials (d : Nat) : List (Nat × Nat) :=
  (List.range (d + 1)).foldl (fun acc i =>
    acc ++ (List.range (d + 1 - i)).map (fun j => (i, j))) []

/-- Normalize a sparse polynomial so every monomial `(i, j)` appears at most once. -/
def normalize (p : Poly2Q) : Poly2Q :=
  p.foldl (fun acc t => insertTerm acc t.1 t.2.1 t.2.2) []

/-- Check that `p` and `r` are identically equal in `Q[x, y]` by verifying positive
    denominators and checking that every collected monomial in `normalize p - r` vanishes. -/
def eqPoly (p r : Poly2Q) : Bool :=
  p.all (fun t => Q.posDen t.2.2) &&
  r.all (fun t => Q.posDen t.2.2) &&
  (add (normalize p) (neg r)).all (fun t => Q.isZeroB t.2.2)

/-- Check that every term in `p` has positive denominator and total degree `<= d`. -/
def degLeB (p : Poly2Q) (d : Nat) : Bool :=
  p.all (fun t => Q.posDen t.2.2 && decide (t.1 + t.2.1 ≤ d))

/-- Check that `p` has at least one nonzero coefficient of exact total degree `d`. -/
def hasDegTermB (p : Poly2Q) (d : Nat) : Bool :=
  (List.range (d + 1)).any (fun i => Q.isNonZeroB (coeff p i (d - i)))

end Poly2Q

/-- Branch classification of the 21 certified strictly hyperbolic cubic limit cycles. -/
inductive BranchKind where
  | innerRotation
  | outerRotation
  | farOuterRotation
  | singleWell
  deriving DecidableEq, Repr

/-- Exact rational bracket and Gronwall/C1 hyperbolicity budget for one certified limit cycle. -/
structure BracketCert where
  id : Nat
  kind : BranchKind
  hLo : Q
  hHi : Q
  epsC0Lb : Q
  deltaC1Lb : Q
  cRem0Ub : Q
  cRem1Ub : Q
  gammaTubeLb : Q
  deriving DecidableEq, Repr

end Cubic21
