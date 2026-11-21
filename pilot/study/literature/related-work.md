# Related work and novelty check

Search and primary-source verification on 2026-11-20 (Vietnam time).

## Discovery

Search phrases were "scientific manuscript revision numerical misattribution," "scientific table to text factuality provenance," and "factual manuscript editing result evidence locks." We ran the workspace paper-search connector against arXiv, OpenAlex, Crossref, Semantic Scholar, DBLP and OpenReview, and ran a complementary OpenAlex search via papers.exe. Targeted web searches covered numerical provenance in AI-drafted manuscripts and symbolic source annotations. The discovery output is in discovery.json. OpenReview's local client was unavailable, DBLP did not return usable JSON and Semantic Scholar rate-limited the third query. Search coverage is selective and cannot establish priority.

## Closest primary sources

| Work | Verified anchor | What transfers to this design |
| --- | --- | --- |
| Alfaqeeh et al., Beyond Fabrication (arXiv v2) | Sections 3–4, especially §4.2, Equations 4–5, Tables 6–9. Its checker perturbs values in already-written claims at the reported precision to calibrate post-generation verification against candidate logs. | Direct overlap on numerical misattribution and simple provenance checks. Here the manipulated value is an actual alternative-run result presented in the editor's evidence before generation. |
| Hennigen et al., Towards Verifiable Text Generation with Symbolic References (SymGen) | COLM 2024/arXiv v2, abstract and method, human verification experiment. The model emits explicit references to structured conditioning data. | The source-ID intervention is an application of symbolic grounding, with an attribution-versus-retention outcome in a controlled Results rewrite. We claim no novelty for symbolic references themselves. |
| Kruthof, EditPropBench (arXiv v2) | §§3–4 and Figure 2. Controlled fact graphs distinguish the target of a factual change, required downstream updates and protected sentences. | Shares an editing setting and fact-preservation concern. The editor in this study receives a prose-only revision request with the targeted facts fixed. |
| Yang, PatchWrite (arXiv v1) | §§3–5. Experimental-number and citation-key attestation accompany bounded edits and rollback. Sections 4.2 and 5 give cases that can pass the gate with the wrong attested citation. | Close in manuscript scope. Our manipulation is presented before generation and our endpoint distinguishes the coordinates of a result even when its score exists. We apply no acceptance or rollback gate. |
| Song et al., PaperOrchestra (arXiv v1) | §3 Content Refinement Agent and §5.5 with Figure 4. Simulated peer review and score-based retention govern successive revisions. | Supports studying a realistic revision stage. Its acceptance and feedback generation differ from one fixed-feedback attempt, so it is a potential separate replication. |
| Lu et al., SciTab (arXiv v3) | Benchmark construction and evaluation sections. Expert-verified claims are paired with scientific tables to test compositional verification. | Informs table-grounded grading. This study elicits revisions and scores changes on preassigned claims. |

The bounded contribution is a paired input-side experiment on the availability of nearby real wrong-run values in two-claim Results revision, crossed with a known symbolic-grounding prompt intervention. This motivates the design and does not establish a positive effect or a 'first' claim.

Primary papers: [Beyond Fabrication](https://arxiv.org/html/2610.38691v2), [SymGen](https://arxiv.org/html/2311.09188v2), [EditPropBench](https://arxiv.org/html/2605.02083v2), [PatchWrite](https://arxiv.org/html/2608.23001v1), [PaperOrchestra](https://arxiv.org/html/2604.05018), [SciTab](https://arxiv.org/abs/2305.13186).

## Score calibration sources

BEIR Table 2 reports SciFact BM25 0.665 and a BM25 cross-encoder reranker 0.688; NFCorpus values are 0.325 and 0.350. FIRST Table 1 reports Contriever and Contriever + FIRST at 67.7 and 74.6 on SciFact and 32.8 and 37.4 on NFCorpus (0–100). NAIL Table 2 gives SciFact BM25 0.691 and BM25 + NAIL 0.710. These published figures calibrate the scorer and remain separate from our new local retrieval runs. [BEIR Table 2](https://arxiv.org/html/2104.08663#S5.T2) · [FIRST Table 1](https://aclanthology.org/2024.emnlp-main.491.pdf) · [NAIL Table 2](https://aclanthology.org/2023.emnlp-main.156.pdf).
