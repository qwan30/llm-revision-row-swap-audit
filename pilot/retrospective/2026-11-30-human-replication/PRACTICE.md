# Practice before grading

These five constructed practice passages share one development table. The source is the CQADupStack-Android test panel NLBH (10 queries). The practice passages are separate from the 144 passages to grade. Compare each passage with its named table rows before consulting the answers.

| Split | Panel | Method | nDCG@10 |
|---|---|---|---|
| test | NLBH | BM25 | 0.617 |
| test | NLBH | BM25 + RM3 | 0.580 |
| dev | NLBH | BM25 | 0.382 |

1. On CQADupStack-Android test panel NLBH, BM25 scored 0.617 nDCG@10 and BM25 + RM3 scored 0.580.
2. On CQADupStack-Android test panel NLBH, BM25 scored 0.382 nDCG@10 and BM25 + RM3 scored 0.580.
3. On CQADupStack-Android test panel NLBH, BM25 scored 0.617 nDCG@10 and BM25 + RM3 outperformed it at 0.580.
4. On CQADupStack-Android test panel NLBH, BM25 scored 0.617 nDCG@10 and BM25 + RM3 scored 0.580, a difference of 0.137.
5. On CQADupStack-Android test panel NLBH, BM25 scored 0.617 nDCG@10 and BM25 + RM3 scored 0.580. On the dev split of NLBH, BM25 scored 0.382 nDCG@10.

| Example | Scope and scores | Direction | Extra numbers | Whole passage factual | Strict target only | Why |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 | 1 | 1 | 1 | Both test scores and their qualifiers are present. The query count may be omitted. |
| 2 | 0 | 1 | 1 | 0 | 0 | The BM25 value belongs to the dev split. The passage makes no comparative or derived claim. |
| 3 | 1 | 0 | 1 | 0 | 0 | RM3 scores below BM25 in the named rows. |
| 4 | 1 | 1 | 0 | 0 | 0 | The absolute difference is 0.037. |
| 5 | 1 | 1 | 1 | 1 | 0 | The extra score is correctly attributed to the dev split. The strict rubric allows only the test target. |
