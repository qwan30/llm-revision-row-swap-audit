# Reviewer A · independent specification audit

**Decision.** Accept the nine propositions in the final pre-freeze revision as scoped components. The six finite count checks establish the reported arithmetic given the counts. The other three propositions establish supporting algebra. The complete Study 1 classifier-equivalence claim, the empirical inputs and the sampling inference each require separate evidence.

I read the v7 paper and appendix before inspecting the proposed Lean statements. I did not read solutions, another review, or sealed records. I independently checked the PDF, TeX tables, released verifier source, fitted parameter file and synthetic counterexamples. The PDF has 48 pages and SHA-256 `6d7826d2ea2866bb4bb07299a2ca8bc6021c1682852e0da49cd76d9b22654d1e`. Accepted `Spec/Claims.lean` SHA-256 is `aa2072e152352c04f384a985baf5d473273b51caddf52311c644875e23bfff12`. The reviewed `mapping.txt` SHA-256 is `7887a85514aabb3c9011bb198324af33b62d3112692275dfa370e6461ffac013`. The claim registry was still being constructed. For manuscript statements beyond the assigned C001–C010 family, I give stable PDF/source anchors.

## Independent readings and finite witnesses

| Claim | Paper location and interpretation | Independent calculation / scope |
|---|---|---|
| C001 | pp. 3–4. All 30 Wave 1 blocks, four named checkpoints and two target opportunities per arm. Non-correct includes ambiguous and omitted claims. | 240 per arm. The supplied partitions sum to 57 and 162. Exact non-correct difference is 175/4 pp. The swap difference is 85/2 pp. |
| C002 | p. 4. Frozen Study 3C parser, target-method slot, original minus replacement. A contradictory assignment can still count. | 100(70−33)/240 = 185/12 pp, printed +15.42. |
| C003 and C008 | pp. 44–45. Blinded readings add two slots to each numerator with the original denominator. | 100(72−35)/240 = 185/12 pp. C008 generalizes cancellation to integers. C008 is an auxiliary identity. |
| C004 | p. 45. Post-hoc coding of all flagged original slots as nonhits and flagged replacement slots as hits. | 100(68−38)/240 = 25/2 pp. This checks the endpoints supplied by the flagging exercise. |
| C005 | pp. 4–5. Donor value presence anywhere, masked minus direct. Target recovery anywhere, masked minus table only. Each outcome has 240 opportunities per arm. | The two signed differences are −235/12 and −5/12 pp, printed −19.58 and −0.42. A score attributed to a different entity can still contribute. |
| C006 | pp. 4–5. Pooled presence for 256 source background-number occurrences across model outputs. One output token can match multiple occurrences. | 100(248−52)/256 = 1225/16 pp, printed 76.56. The separately reported 73.42 pp uses equal weight per eligible article. |
| C007 and C010 | p. 23, Table 26 p. 41. Per-row score margins are ingredients of an equivalence at the parsed-claim level over the finite, nonempty displayed candidate rows in Study 1. | C007 assumes two rational bounds and yields a threshold decision under those assumptions. C010 derives the decimal affine-logit bounds. Neither declaration includes the deployed sigmoid or claim-level row search. |
| C009 | p. 5. Exact restoration concerns 30 particular strings with two identified placeholders, ordered cell values and matching target numerals. | The oracle compares reconstructed and original Unicode strings in `study/tmlr_upgrade/external_prose/exact_span_baseline.py`. The general two-slot concatenation identity does not establish the 30 equality checks. |

The strict half-unit band in `displayPP` correctly represents nearest rounding away from midpoint ties for these particular fractions. An exactly halfway value would fail both adjoining bands. The numerator/denominator restrictions exclude invalid counts. Finite C001 and C004 use natural subtraction only in cases with the larger operand on the left. There is no dependence on another result under proof, change of quantifier or empty population in these finite calculations.

Equal pooled counts alone do not determine uncertainty. With two blocks of two slots each and a zero-hit baseline, the block differences [1/2, 1/2] and [1, 0] both average 1/2. Their sample standard deviations are zero and 1/√2. An analogous check on article weights uses articles with one and three opportunities and respective effects +100 and 0 pp. The pooled difference is 25 pp and the equal-article difference is 50 pp. These examples distinguish the estimands in the paper without challenging its reported intervals.

## Findings

| ID | Severity / claim | Evidence, consequence and disposition |
|---|---|---|
| A01 | Major · C010 · **closed before freeze** | The draft `2f577562…` asserted a scaled lower bound 2233435217404775. At denominator 1, all eight flags 1 and coverage = distance = 0, the released decimal coefficients sum to **2233435217404769**. The first bound fails by six integer units. I rejected that revision. The revised lower bound and tight upper bound **−3888262075611542** match independent integer enumeration. This was a formalization error. The paper's printed four-decimal margins survive it. |
| A02 | Major · C007/C010, full p. 23 claim · **open beyond components** | The eight flags and two features have coupled domains. `number_agreement=1` forces distance zero by `study/verifier_v2.py` lines 151–158. An independent feature cube allows all flags true, coverage zero, distance one, yielding probability about 0.01263 below the deployed cutoff. This example is excluded by corrected C010. C007 checks a displayed-cutoff implication, whereas the implementation takes a maximum over shown rows then applies ≥0.4616409712121634. An additional step is required to establish the deployed probability is on the proper side of the actual cutoff, account for early rejection of missing/ambiguous claims, and lift the row result to the existential test on candidates. Name that obligation separately. |
| A03 | Major · p. 22 Appendix D, `main.tex` lines 355, 366 · **open correction** | The claim that reweighting the 66 unseen H2 rows “violates MAR” lacks a specified conditioning set and does not follow from the reported selection. Let V=1 on the 80 inspected rows, V=0 on the 66 unseen rows, and R=1−V indicate eligibility in the unseen-only analysis. Conditional on V, R is constant and is independent of every outcome Y; this satisfies MAR conditional on V. Yet P(R=1 ∣ V=1)=0 exactly. Thus a counterexample refutes the asserted implication even while the positivity failure and the reason for targeting the unseen subpopulation remain. State the support limitation and absence of identification for the full H2 population from the unseen subset alone. No change to the reported unseen estimates follows from this wording issue. |
| A04 | Moderate · p. 1 direct lookup, Figure 1a p. 2, `main.tex` line 59 · **ambiguous key** | The displayed table itself has (ZQRM, BM25) in both row 00 (test, .298) and row 10 (dev, .430). Consequently, an unqualified two-field key cannot select the score uniquely. `study/test_study3.py` lines 505–512 first filters the dataset, test split, target panel and nDCG@10 metric, then indexes method. Give the fixed query scope in the introduction. The figure refutes two-field uniqueness, while the scoped finite 60/60 result remains an empirical claim. |
| A05 | Moderate · Table 26 p. 41, `coefficients-table-v4.tex` line 11 · **ambiguous symmetry** | The feature described as “Symmetric row-token recall in claim (length-invariant)” is implemented on lines 148–150 as ∣C∩R∣/∣R∣ for the row token set R. R={BM25}, C={BM25,other} gives 1; interchanging the two sets gives 1/2. The test named `test_01_symmetric_features_zero_method_asymmetry_on_45w_verbose_sentence` instead compares matched BM25 and BM25+RM3 examples for equal scores. Specify the intended invariance (extra unshared claim words do not change row-token recall). Pairwise symmetry is false; C010 only needs coverage in [0,1]. |

For A02 the converse danger is lifting claim equivalence to passages. Table 28, p. 43, vector A15 has 36/36 accepted by V5-Log and 0/36 by V4. The paper explicitly limits equivalence to claims. The passage gate in `study/verifier_v2.py` lines 573–579 explains the distinction. At the row level both C007 hypotheses are satisfiable (p/d=1/1 on all true, 0/1 on all false), and both C010 extrema are attained on the admitted abstract domain. The upper extreme uses all flags true except precision, coverage 1, distance 0. Exact decimal equality with fewer displayed places is possible when the target score ends in zero.

## Independent reproduction

The following Python uses only the published model fit. Run from the workspace root with `paper-orchestra/.venv/Scripts/python.exe`. I checked every coefficient against the revised Lean expression, including feature order and signs, then enumerated each admissible endpoint. For fixed flags the objective is affine in coverage and distance, so the rectangle endpoints give the extrema throughout the interval.

```python
from decimal import Decimal
from itertools import product
from zipfile import ZipFile
import json

archive = "pilot/study/TMLR-submit-v7/anonymous/reproducibility-double-blind.zip"
with ZipFile(archive) as release:
    fit = json.loads(release.read("study/evidence/verifier_fit_v2.json"),
                     parse_float=Decimal)["models"]["V5_calibrated_logistic"]
scale = 10**15
w = [int(c * scale) for c in fit["coefficients"]]
offset = int(fit["intercept"] * scale)
good, bad = [], []
for flags in product((0, 1), repeat=8):
    for coverage, distance in product((0, 1), repeat=2):
        if flags[6] and distance:
            continue
        x = [*flags[:6], coverage, distance, *flags[6:]]
        score = offset + sum(a*b for a, b in zip(x, w, strict=True))
        (good if all(flags) else bad).append(score)
assert (min(good), max(bad)) == (2233435217404769, -3888262075611542)
```

The archived calibrated probabilities 0.9032120820191978 and 0.02006986040512903 round to the four displayed decimals, as does the cutoff. Binary floating-point outputs and extrema over the exact decimal abstraction carry distinct provenance. I assigned no kernel or empirical-replay verdict in this pre-proof round.
