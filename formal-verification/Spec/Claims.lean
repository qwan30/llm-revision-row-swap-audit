namespace Frozen

def displayPP (a b n bp : Int) : Prop :=
  0 < n ∧ 0 ≤ a ∧ a ≤ n ∧ 0 ≤ b ∧ b ≤ n ∧
  (2*bp-1)*n < 20000*(a-b) ∧ 20000*(a-b) < (2*bp+1)*n

def C001 : Prop := 30*4*2 = 240 ∧ 36+16+5 = 57 ∧ 138+19+5 = 162 ∧
  (162-57)*10000 = 4375*240 ∧ (138-36)*10000 = 4250*240
def C002 : Prop := displayPP 70 33 240 1542
def C003 : Prop := displayPP 72 35 240 1542 ∧ (72-35 : Int) = 70-33
def C004 : Prop := (68-38)*10000 = 1250*240
def C005 : Prop := displayPP 6 53 240 (-1958) ∧ displayPP 220 221 240 (-42)
def C006 : Prop := displayPP 248 52 256 7656

def C007 : Prop := ∀ (bits : Fin 8 → Bool) (p d : Int), 0 < d →
  ((∀ i, bits i = true) → 9032*d ≤ 10000*p) →
  ((∃ i, bits i = false) → 10000*p ≤ 201*d) →
  (4616*d ≤ 10000*p ↔ ∀ i, bits i = true)

def C008 : Prop := ∀ a b k : Int, (a+k)-(b+k) = a-b

end Frozen

def Frozen.C010 : Prop :=
  ∀ a b c e f g h i cov dist d : Int, 0 < d →
  (a=0 ∨ a=d) → (b=0 ∨ b=d) → (c=0 ∨ c=d) → (e=0 ∨ e=d) →
  (f=0 ∨ f=d) → (g=0 ∨ g=d) → (h=0 ∨ h=d) → (i=0 ∨ i=d) →
  0 ≤ cov → cov ≤ d → 0 ≤ dist → dist ≤ d → (h=d → dist=0) →
  let z := -92081547324879920*d + 11724480679052785*a + 11792230540283079*b +
    12032534763508789*c + 12049615549627232*e + 11724480679052819*f +
    12787885739216122*g + 4311960435864483*cov - 6592682299501689*dist +
    11770096862663069*h + 10433657728880794*i
  (a=d ∧ b=d ∧ c=d ∧ e=d ∧ f=d ∧ g=d ∧ h=d ∧ i=d → 2233435217404769*d ≤ z) ∧
  (a=0 ∨ b=0 ∨ c=0 ∨ e=0 ∨ f=0 ∨ g=0 ∨ h=0 ∨ i=0 → z ≤ -3888262075611542*d)

