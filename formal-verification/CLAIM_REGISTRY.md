# Verification ledger

C001–C016 and C863–C872 are individually scoped obligations. C017-C862 index 846 additional source fragments from 32 TeX files. See [full ledger](CLAIM_TRACEABILITY.csv) and [dependency graph](dependencies.dot). Source fragments include repetitions, captions, rows and compound claims. The CSV records evidence, section, scope, required evidence and expanded macro values for each row. C873 restores the denominator row that starts with a TeX rule. The table below indexes the first 162 row checks. For further verifier comparisons see [arena](evidence/arena.json) and [paired checks](evidence/paired.json). They are not a count of distinct scientific claims. Graph edges are established dependencies only. Missing edges outside the assessed subset are unknown.

|ID|Location|Scope|Declaration|Proof|Empirical|Review|Evidence|
|---|---|---|---|---|---|---|---|
|C001|PDF p4 lines 31–32|Wave 1 +43.75 pp and swaps +42.50 pp|C001|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md) [inference](evidence/inference.log)|
|C002|PDF p4 lines 45–46|Original minus replacement +15.42 pp|C002|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md) [lineage](evidence/lineage.log) [archive](evidence/archive.log)|
|C003|PDF p45 lines 7–8|Reread +15.42 pp|C003|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C004|PDF p45 lines 13–14|Joint adverse scenario +12.50 pp|C004|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C005|PDF p4 lines 63–64|Masked minus direct donor −19.58 pp derived, masked minus table-only target −0.42 pp on p5|C005|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C006|PDF p5 lines 34–35|Masked minus regenerated +76.56 pp pooled|C006|KERNEL_VERIFIED|REPRODUCED|CLOSED|[replay](evidence/replay.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C007|PDF p23 lines 47–48|Printed threshold separates rational score bands|C007|KERNEL_VERIFIED|NOT_APPLICABLE|CLOSED|[audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C008|PDF p45 lines 8–9|Equal increments cancel in count differences|C008|KERNEL_VERIFIED|NOT_APPLICABLE|CLOSED|[audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C009|PDF p5 lines 40–41|Exact restoration||NOT_APPLICABLE|REPRODUCED|OPEN|[replay](evidence/replay.log)|
|C010|PDF p23 lines 48–49|Exact affine score extrema only|C010|KERNEL_VERIFIED|NOT_APPLICABLE|CLOSED|[fit](evidence/fit.log) [audit](evidence/audit.log) [final_review_A](reviews/final_review_A.md) [final_review_B](reviews/final_review_B.md)|
|C011|PDF p1 lines 22–23|60 scoped matches, two-field key ambiguous||NOT_APPLICABLE|REPRODUCED|OPEN|[bridge](evidence/bridge.log)|
|C012|PDF p23 lines 48–49|All 9216 archived target decisions agree. Universal equivalence unproved||UNPROVED|PARTIALLY_REPRODUCED|BLOCKED|[bridge](evidence/bridge.log) [decisions](evidence/decisions.json) [claim-decisions](evidence/claim-decisions.csv) [appendix_B](reviews/appendix_B.md)|
|C013|PDF p22 lines 7–8|MAR violation does not follow from reported selection alone||UNPROVED|NOT_APPLICABLE|BLOCKED|[findings](evidence/../counterexamples/findings.md)|
|C014|PDF p41 lines 38–39|Set symmetry fails, intended invariance unclear||UNPROVED|NOT_APPLICABLE|BLOCKED|[findings](evidence/../counterexamples/findings.md)|
|C015|PDF p23 lines 41–42|Existential reading conflicts with evaluator||UNPROVED|NOT_APPLICABLE|BLOCKED|[cross_A](evidence/../reviews/cross_A.md)|
|C016|PDF p48 lines 60–61|259 returns from 1260 planned||NOT_APPLICABLE|PARTIALLY_REPRODUCED|OPEN|[archive](evidence/archive.log)|
|C863|PDF p4 lines 21-25|Wave 2 synthetic stale 114/240 errors, 10 donor matches||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json)|
|C864|PDF p4 lines 33-34|39/120 vs 91/120 passages with errors||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json)|
|C865|PDF p4 lines 35-36|5/240 vs 134/240 donor matches||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json)|
|C866|PDF p4 lines 41-44|3C rank and sign preserved, maximum distance gap 0.019||NOT_APPLICABLE|REPRODUCED|OPEN|[lineage](evidence/lineage.log)|
|C867|PDF p45 lines 29-32|149 vs 120 correct, AUROC .830 vs .591 and 112 vs 93 additional correct||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json)|
|C868|PDF p34 lines 70-75|Unseen S1 weighted 1.17/4.54, S2C 2.56/5.26, S3 0/0.65 percent||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json)|
|C869|PDF p45 lines 4-7|480 agreed sets, seven differences, four stale flags changed||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json) [replay](evidence/replay.log) [archive](evidence/archive.log)|
|C870|PDF p4 lines 33-33|Wave 1 paired 95% interval [34.20,53.30]||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json) [replay](evidence/replay.log) [archive](evidence/archive.log)|
|C871|PDF p4 lines 46-47|Study 3C interval [6.78,24.06], exact p .00116||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json) [replay](evidence/replay.log) [archive](evidence/archive.log)|
|C872|PDF p5 lines 33-35|Background presence +73.42 points equal article weight||NOT_APPLICABLE|REPRODUCED|OPEN|[results](reviews/reviewer_B_evidence/results.json) [replay](evidence/replay.log) [archive](evidence/archive.log)|

## Blocked entries

|ID|Location|Additional evidence required|
|---|---|---|
|C012|PDF p23 lines 48–49|Operational proof from extraction through numeric evaluation and aggregation|
|C013|PDF p22 lines 7–8|Specified conditioning variables, outcome model and assumptions about unobserved labels|
|C014|PDF p41 lines 38–39|Author definition of symmetry and treatment of empty token sets|
|C015|PDF p23 lines 41–42|Author resolution of existential wording versus all-token implementation|
|C254|main.tex:146|Independent record of author and AI contributions|
|C268|main.tex:174|Public sources for the attributed result and its limitations|
|C303|main.tex:204|Controlled judge sensitivity experiment|
|C491|main.tex:355|See C013|
|C512|main.tex:368|Dated original access-denial receipt|
|C554|main.tex:396|See C012 and C015|
|C653|main.tex:462|See C014|
|C695|main.tex:502|Complete timing logs including supplementary runs and review|

## Supplemental table checks

|ID|Source|Replay|Evidence|
|---|---|---|---|
|C311|legacy_paper/generated_v4/study1-contrasts-lineage.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C312|legacy_paper/generated_v4/study1-contrasts-lineage.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C313|legacy_paper/generated_v4/study1-contrasts-lineage.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C314|legacy_paper/generated_v4/study1-contrasts-lineage.tex:8|REPRODUCED|[values](evidence/study1-tables.json)|
|C315|legacy_paper/generated_v4/study1-contrasts-lineage.tex:9|REPRODUCED|[values](evidence/study1-tables.json)|
|C316|legacy_paper/generated_v4/study1-contrasts-lineage.tex:11|REPRODUCED|[values](evidence/study1-tables.json)|
|C317|legacy_paper/generated_v4/study1-contrasts-lineage.tex:12|REPRODUCED|[values](evidence/study1-tables.json)|
|C318|legacy_paper/generated_v4/study1-contrasts-lineage.tex:13|REPRODUCED|[values](evidence/study1-tables.json)|
|C334|legacy_paper/generated_v4/study1-denominator-table.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C335|legacy_paper/generated_v4/study1-denominator-table.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C336|legacy_paper/generated_v4/study1-denominator-table.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C337|legacy_paper/generated_v4/study1-denominator-table.tex:8|REPRODUCED|[values](evidence/study1-tables.json)|
|C338|legacy_paper/generated_v4/study1-denominator-table.tex:9|REPRODUCED|[values](evidence/study1-tables.json)|
|C339|legacy_paper/generated_v4/study1-denominator-table.tex:11|REPRODUCED|[values](evidence/study1-tables.json)|
|C342|legacy_paper/generated_v4/retrieval-table.tex:5|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C343|legacy_paper/generated_v4/retrieval-table.tex:6|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C344|legacy_paper/generated_v4/retrieval-table.tex:7|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C345|legacy_paper/generated_v4/retrieval-table.tex:8|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C346|legacy_paper/generated_v4/retrieval-table.tex:9|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C347|legacy_paper/generated_v4/retrieval-table.tex:10|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C348|legacy_paper/generated_v4/retrieval-table.tex:12|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C354|legacy_paper/generated_v4/secondary-contrasts-table.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C355|legacy_paper/generated_v4/secondary-contrasts-table.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C356|legacy_paper/generated_v4/secondary-contrasts-table.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C357|legacy_paper/generated_v4/secondary-contrasts-table.tex:8|REPRODUCED|[values](evidence/study1-tables.json)|
|C358|legacy_paper/generated_v4/secondary-contrasts-table.tex:10|REPRODUCED|[values](evidence/study1-tables.json)|
|C359|legacy_paper/generated_v4/secondary-contrasts-table.tex:11|REPRODUCED|[values](evidence/study1-tables.json)|
|C360|legacy_paper/generated_v4/secondary-contrasts-table.tex:12|REPRODUCED|[values](evidence/study1-tables.json)|
|C361|legacy_paper/generated_v4/secondary-contrasts-table.tex:13|REPRODUCED|[values](evidence/study1-tables.json)|
|C362|legacy_paper/generated_v4/secondary-contrasts-table.tex:15|REPRODUCED|[values](evidence/study1-tables.json)|
|C363|legacy_paper/generated_v4/secondary-contrasts-table.tex:16|REPRODUCED|[values](evidence/study1-tables.json)|
|C364|legacy_paper/generated_v4/secondary-contrasts-table.tex:17|REPRODUCED|[values](evidence/study1-tables.json)|
|C365|legacy_paper/generated_v4/secondary-contrasts-table.tex:18|REPRODUCED|[values](evidence/study1-tables.json)|
|C366|legacy_paper/generated_v4/secondary-contrasts-table.tex:20|REPRODUCED|[values](evidence/study1-tables.json)|
|C367|legacy_paper/generated_v4/secondary-contrasts-table.tex:21|PARTIALLY_REPRODUCED|[values](evidence/study1-tables.json)|
|C368|legacy_paper/generated_v4/secondary-contrasts-table.tex:22|PARTIALLY_REPRODUCED|[values](evidence/study1-tables.json)|
|C369|legacy_paper/generated_v4/secondary-contrasts-table.tex:23|REPRODUCED|[values](evidence/study1-tables.json)|
|C370|legacy_paper/generated_v4/secondary-contrasts-table.tex:25|REPRODUCED|[values](evidence/study1-tables.json)|
|C371|legacy_paper/generated_v4/secondary-contrasts-table.tex:26|REPRODUCED|[values](evidence/study1-tables.json)|
|C372|legacy_paper/generated_v4/secondary-contrasts-table.tex:27|REPRODUCED|[values](evidence/study1-tables.json)|
|C373|legacy_paper/generated_v4/secondary-contrasts-table.tex:28|REPRODUCED|[values](evidence/study1-tables.json)|
|C374|legacy_paper/generated_v4/secondary-contrasts-table.tex:30|REPRODUCED|[values](evidence/study1-tables.json)|
|C375|legacy_paper/generated_v4/secondary-contrasts-table.tex:31|REPRODUCED|[values](evidence/study1-tables.json)|
|C376|legacy_paper/generated_v4/secondary-contrasts-table.tex:32|REPRODUCED|[values](evidence/study1-tables.json)|
|C377|legacy_paper/generated_v4/secondary-contrasts-table.tex:33|REPRODUCED|[values](evidence/study1-tables.json)|
|C378|legacy_paper/generated_v4/secondary-contrasts-table.tex:35|REPRODUCED|[values](evidence/study1-tables.json)|
|C379|legacy_paper/generated_v4/secondary-contrasts-table.tex:36|REPRODUCED|[values](evidence/study1-tables.json)|
|C380|legacy_paper/generated_v4/secondary-contrasts-table.tex:37|REPRODUCED|[values](evidence/study1-tables.json)|
|C381|legacy_paper/generated_v4/secondary-contrasts-table.tex:38|PARTIALLY_REPRODUCED|[values](evidence/study1-tables.json)|
|C382|legacy_paper/generated_v4/secondary-contrasts-table.tex:40|REPRODUCED|[values](evidence/study1-tables.json)|
|C383|legacy_paper/generated_v4/secondary-contrasts-table.tex:41|REPRODUCED|[values](evidence/study1-tables.json)|
|C384|legacy_paper/generated_v4/secondary-contrasts-table.tex:42|REPRODUCED|[values](evidence/study1-tables.json)|
|C385|legacy_paper/generated_v4/secondary-contrasts-table.tex:43|REPRODUCED|[values](evidence/study1-tables.json)|
|C390|legacy_paper/generated_v4/secondary-judge-table.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C391|legacy_paper/generated_v4/secondary-judge-table.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C392|legacy_paper/generated_v4/secondary-judge-table.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C393|legacy_paper/generated_v4/secondary-judge-table.tex:8|REPRODUCED|[values](evidence/study1-tables.json)|
|C394|legacy_paper/generated_v4/secondary-judge-table.tex:10|REPRODUCED|[values](evidence/study1-tables.json)|
|C395|legacy_paper/generated_v4/secondary-judge-table.tex:11|REPRODUCED|[values](evidence/study1-tables.json)|
|C396|legacy_paper/generated_v4/secondary-judge-table.tex:12|REPRODUCED|[values](evidence/study1-tables.json)|
|C397|legacy_paper/generated_v4/secondary-judge-table.tex:13|REPRODUCED|[values](evidence/study1-tables.json)|
|C398|legacy_paper/generated_v4/secondary-judge-table.tex:15|REPRODUCED|[values](evidence/study1-tables.json)|
|C399|legacy_paper/generated_v4/secondary-judge-table.tex:16|REPRODUCED|[values](evidence/study1-tables.json)|
|C400|legacy_paper/generated_v4/secondary-judge-table.tex:17|REPRODUCED|[values](evidence/study1-tables.json)|
|C401|legacy_paper/generated_v4/secondary-judge-table.tex:18|REPRODUCED|[values](evidence/study1-tables.json)|
|C402|legacy_paper/generated_v4/secondary-judge-table.tex:20|REPRODUCED|[values](evidence/study1-tables.json)|
|C403|legacy_paper/generated_v4/secondary-judge-table.tex:21|REPRODUCED|[values](evidence/study1-tables.json)|
|C404|legacy_paper/generated_v4/secondary-judge-table.tex:22|PARTIALLY_REPRODUCED|[values](evidence/study1-tables.json)|
|C405|legacy_paper/generated_v4/secondary-judge-table.tex:23|REPRODUCED|[values](evidence/study1-tables.json)|
|C408|legacy_paper/generated_v4/cross-split-table.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C409|legacy_paper/generated_v4/cross-split-table.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C410|legacy_paper/generated_v4/cross-split-table.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C416|legacy_paper/generated_v4/study2-contrasts.tex:5|REPRODUCED|[values](evidence/study2.json)|
|C417|legacy_paper/generated_v4/study2-contrasts.tex:6|REPRODUCED|[values](evidence/study2.json)|
|C418|legacy_paper/generated_v4/study2-contrasts.tex:7|REPRODUCED|[values](evidence/study2.json)|
|C419|legacy_paper/generated_v4/study2-contrasts.tex:8|REPRODUCED|[values](evidence/study2.json)|
|C421|legacy_paper/generated_v4/study2-contrasts.tex:11|REPRODUCED|[values](evidence/study2.json)|
|C422|legacy_paper/generated_v4/study2-contrasts.tex:12|REPRODUCED|[values](evidence/study2.json)|
|C423|legacy_paper/generated_v4/study2-contrasts.tex:13|REPRODUCED|[values](evidence/study2.json)|
|C439|legacy_paper/generated_v4/study1-rungs-compact.tex:5|REPRODUCED|[values](evidence/study1-tables.json)|
|C440|legacy_paper/generated_v4/study1-rungs-compact.tex:6|REPRODUCED|[values](evidence/study1-tables.json)|
|C441|legacy_paper/generated_v4/study1-rungs-compact.tex:7|REPRODUCED|[values](evidence/study1-tables.json)|
|C442|legacy_paper/generated_v4/study1-rungs-compact.tex:9|REPRODUCED|[values](evidence/study1-tables.json)|
|C445|legacy_paper/generated_v4/study2-2a-grid.tex:5|REPRODUCED|[values](evidence/study2.json)|
|C446|legacy_paper/generated_v4/study2-2a-grid.tex:6|REPRODUCED|[values](evidence/study2.json)|
|C447|legacy_paper/generated_v4/study2-2a-grid.tex:7|REPRODUCED|[values](evidence/study2.json)|
|C448|legacy_paper/generated_v4/study2-2a-grid.tex:9|REPRODUCED|[values](evidence/study2.json)|
|C449|legacy_paper/generated_v4/study2-2a-grid.tex:10|REPRODUCED|[values](evidence/study2.json)|
|C459|legacy_paper/generated_v4/study2-ir-table.tex:5|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C460|legacy_paper/generated_v4/study2-ir-table.tex:6|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C461|legacy_paper/generated_v4/study2-ir-table.tex:7|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C462|legacy_paper/generated_v4/study2-ir-table.tex:8|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C463|legacy_paper/generated_v4/study2-ir-table.tex:9|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C464|legacy_paper/generated_v4/study2-ir-table.tex:10|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C469|legacy_paper/generated_v4/study3-ir-table.tex:5|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C470|legacy_paper/generated_v4/study3-ir-table.tex:6|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C471|legacy_paper/generated_v4/study3-ir-table.tex:7|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C472|legacy_paper/generated_v4/study3-ir-table.tex:8|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C473|legacy_paper/generated_v4/study3-ir-table.tex:9|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C474|legacy_paper/generated_v4/study3-ir-table.tex:10|PARTIALLY_REPRODUCED|[values](evidence/retrieval.json)|
|C478|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:5|REPRODUCED|[values](evidence/study2.json)|
|C479|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:7|REPRODUCED|[values](evidence/study2.json)|
|C480|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:8|REPRODUCED|[values](evidence/study2.json)|
|C481|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:9|REPRODUCED|[values](evidence/study2.json)|
|C482|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:10|REPRODUCED|[values](evidence/study2.json)|
|C483|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:11|REPRODUCED|[values](evidence/study2.json)|
|C484|legacy_paper/generated_v4/study2-16r-slice-contrasts.tex:12|REPRODUCED|[values](evidence/study2.json)|
|C515|generated_v6/verifier-table.tex:5|REPRODUCED|[values](evidence/verifier-tables.json)|
|C516|generated_v6/verifier-table.tex:6|REPRODUCED|[values](evidence/verifier-tables.json)|
|C517|generated_v6/verifier-table.tex:7|REPRODUCED|[values](evidence/verifier-tables.json)|
|C518|generated_v6/verifier-table.tex:8|REPRODUCED|[values](evidence/verifier-tables.json)|
|C519|generated_v6/verifier-table.tex:9|REPRODUCED|[values](evidence/verifier-tables.json)|
|C597|legacy_paper/generated_v4/minicheck-s2c-2x2.tex:5|REPRODUCED|[values](evidence/verifier-tables.json)|
|C598|legacy_paper/generated_v4/minicheck-s2c-2x2.tex:6|REPRODUCED|[values](evidence/verifier-tables.json)|
|C606|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:5|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C607|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:6|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C608|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:7|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C609|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:8|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C610|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:9|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C611|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:10|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C612|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:11|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C613|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:12|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C614|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:13|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C615|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:14|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C616|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:15|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C617|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:16|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C618|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:17|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C619|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:19|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C620|legacy_paper/generated_v4/v5-minimal-pair-probes.tex:20|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C655|legacy_paper/generated_v4/coefficients-table-v4.tex:5|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C656|legacy_paper/generated_v4/coefficients-table-v4.tex:6|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C657|legacy_paper/generated_v4/coefficients-table-v4.tex:7|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C658|legacy_paper/generated_v4/coefficients-table-v4.tex:8|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C659|legacy_paper/generated_v4/coefficients-table-v4.tex:9|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C660|legacy_paper/generated_v4/coefficients-table-v4.tex:10|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C661|legacy_paper/generated_v4/coefficients-table-v4.tex:11|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C662|legacy_paper/generated_v4/coefficients-table-v4.tex:12|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C663|legacy_paper/generated_v4/coefficients-table-v4.tex:13|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C664|legacy_paper/generated_v4/coefficients-table-v4.tex:14|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C665|legacy_paper/generated_v4/coefficients-table-v4.tex:16|PARTIALLY_REPRODUCED|[values](evidence/verifier-tables.json)|
|C676|legacy_paper/generated_v4/redteam-detail-table-v4.tex:5|REPRODUCED|[values](evidence/verifier-tables.json)|
|C677|legacy_paper/generated_v4/redteam-detail-table-v4.tex:6|REPRODUCED|[values](evidence/verifier-tables.json)|
|C678|legacy_paper/generated_v4/redteam-detail-table-v4.tex:7|REPRODUCED|[values](evidence/verifier-tables.json)|
|C679|legacy_paper/generated_v4/redteam-detail-table-v4.tex:8|REPRODUCED|[values](evidence/verifier-tables.json)|
|C680|legacy_paper/generated_v4/redteam-detail-table-v4.tex:9|REPRODUCED|[values](evidence/verifier-tables.json)|
|C681|legacy_paper/generated_v4/redteam-detail-table-v4.tex:10|REPRODUCED|[values](evidence/verifier-tables.json)|
|C682|legacy_paper/generated_v4/redteam-detail-table-v4.tex:11|REPRODUCED|[values](evidence/verifier-tables.json)|
|C683|legacy_paper/generated_v4/redteam-detail-table-v4.tex:12|REPRODUCED|[values](evidence/verifier-tables.json)|
|C684|legacy_paper/generated_v4/redteam-detail-table-v4.tex:13|REPRODUCED|[values](evidence/verifier-tables.json)|
|C685|legacy_paper/generated_v4/redteam-detail-table-v4.tex:14|REPRODUCED|[values](evidence/verifier-tables.json)|
|C686|legacy_paper/generated_v4/redteam-detail-table-v4.tex:15|REPRODUCED|[values](evidence/verifier-tables.json)|
|C687|legacy_paper/generated_v4/redteam-detail-table-v4.tex:16|REPRODUCED|[values](evidence/verifier-tables.json)|
|C688|legacy_paper/generated_v4/redteam-detail-table-v4.tex:17|REPRODUCED|[values](evidence/verifier-tables.json)|
|C689|legacy_paper/generated_v4/redteam-detail-table-v4.tex:18|REPRODUCED|[values](evidence/verifier-tables.json)|
|C690|legacy_paper/generated_v4/redteam-detail-table-v4.tex:19|REPRODUCED|[values](evidence/verifier-tables.json)|
|C691|legacy_paper/generated_v4/redteam-detail-table-v4.tex:20|REPRODUCED|[values](evidence/verifier-tables.json)|
|C804|legacy_paper/generated_v4/verifier-extension.tex:5|REPRODUCED|[values](evidence/verifier-tables.json)|
|C805|legacy_paper/generated_v4/verifier-extension.tex:6|REPRODUCED|[values](evidence/verifier-tables.json)|
|C806|legacy_paper/generated_v4/verifier-extension.tex:7|REPRODUCED|[values](evidence/verifier-tables.json)|
|C807|legacy_paper/generated_v4/verifier-extension.tex:8|REPRODUCED|[values](evidence/verifier-tables.json)|
|C808|legacy_paper/generated_v4/verifier-extension.tex:9|REPRODUCED|[values](evidence/verifier-tables.json)|
|C873|legacy_paper/generated_v4/verifier-extension.tex:10|REPRODUCED|[values](evidence/verifier-tables.json)|
