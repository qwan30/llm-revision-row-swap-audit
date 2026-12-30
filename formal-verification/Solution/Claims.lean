import Spec.Claims

theorem C001 : Frozen.C001 := by unfold Frozen.C001; first | unfold Frozen.displayPP <;> decide | decide
theorem C002 : Frozen.C002 := by unfold Frozen.C002; first | unfold Frozen.displayPP <;> decide | decide
theorem C003 : Frozen.C003 := by unfold Frozen.C003; first | unfold Frozen.displayPP <;> decide | decide
theorem C004 : Frozen.C004 := by unfold Frozen.C004; first | unfold Frozen.displayPP <;> decide | decide
theorem C005 : Frozen.C005 := by unfold Frozen.C005; first | unfold Frozen.displayPP <;> decide | decide
theorem C006 : Frozen.C006 := by unfold Frozen.C006; first | unfold Frozen.displayPP <;> decide | decide
theorem C007 : Frozen.C007 := by
  intro bits p d hd yes no
  constructor
  · intro pass i
    cases h : bits i with
    | true => rfl
    | false =>
      have := no ⟨i,h⟩
      omega
  · intro all
    have := yes all
    omega

theorem C008 : Frozen.C008 := by
  intro a b k
  omega

private theorem bound (x d : Int) (hd : 0 < d) (hx : x=0 ∨ x=d) : x ≤ d := by omega

theorem C010 : Frozen.C010 := by
  intro a b c e f g h i cov dist d hd ha hb hc he hf hg hh hi cl cu dl du hz
  have ua := bound a d hd ha
  have ub := bound b d hd hb
  have uc := bound c d hd hc
  have ue := bound e d hd he
  have uf := bound f d hd hf
  have ug := bound g d hd hg
  have uh := bound h d hd hh
  have ui := bound i d hd hi
  clear ha hb hc he hf hg hh hi
  constructor
  · rintro ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩
    have := hz rfl
    omega
  · clear hz
    intro miss
    omega
