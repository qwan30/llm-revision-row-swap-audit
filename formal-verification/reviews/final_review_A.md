# Reviewer A · final disposition

**Accept C001–C008 and C010 at their frozen scopes.** I verified all nine hashes in `SPEC_LOCK.json`, reviewed solution SHA-256 `85bb29148c05e8e6112363159ed15f2c4360486a1bf413254df58d8de10f6d47` against spec `aa2072e152352c04f384a985baf5d473273b51caddf52311c644875e23bfff12`, and independently ran the pinned `lake env lean Audit.lean`. Exit code was zero. C001–C006 reported no axioms. C007, C008 and C010 reported only `propext` and `Quot.sound`. The recorded clean build and three negative controls agree with the frozen-type fallback. No paranoid-comparator result was established.

The accepted scope comprises six calculations on supplied counts, a threshold implication assuming two score bands, integer cancellation and bounds on the exact decimal affine score. C009's 30-case restoration is empirical. C012's end-to-end equivalence remains **UNPROVED**, including score computation in floating point and aggregation to a claim decision.

**Findings.** A01/B1 is closed at the frozen hash. The proposed corrections at `7a6c862f12618f2c29811618cafd9f0ebff74fbe11bb83b079ce1c477be1b0e6` and counterexamples at `94c9dd9b2f6a322e7130455b4b79aafb6e6225ee65b5cca4dca9316b4584ad2c` accurately record A02–A05 and B2. The manuscript still needs author decisions on the lookup key (C011), missingness inference (C013), direction of token recall (C014) and V0 quantifier (C015). B4/B5 remain limitations of the archived experimental evidence.

The reviewed register explicitly leaves 846 additional source fragments unresolved. These fragments include compound claims and repetitions, so a distinct-claim coverage rate remains unavailable. This verdict applies to the approved statements and scoped findings above.
