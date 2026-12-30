"""Bind exact manuscript source positions to measured replay data."""
from pathlib import Path
import json
def enrich(rows):
    byloc={r['location']:r for r in rows}
    byid={r['ID']:r for r in rows}
    byid['C012']['evidence']+=' evidence/decisions.json evidence/claim-decisions.csv reviews/appendix_B.md'
    byid['C012']['conclusion']='All 9216 archived target decisions agree. Universal equivalence unproved'
    scopes={
    'study1-contrasts-lineage':'36 paired blocks, four checkpoints. Percentage points, crossed REML and paired t. Exact domain test over six datasets where printed.',
    'study1-denominator-table':'3456 target labels. Compare three-place extracted decimal first to target then to displayed scores. Keep omissions and other precision.',
    'study1-rungs-compact':'1152 targets per rung across four conditions, 36 held-out blocks. Percent of slots and signed point contrasts.',
    'secondary-contrasts-table':'Any error by parser or judge, signed mean over 36 blocks. Two-sided t, Wilcoxon and paired signs. Holm and BH over 16 tests per endpoint.',
    'secondary-judge-table':'Judge misattribution, 36 paired blocks, t, Wilcoxon and paired signs. Holm and BH over 16 tests.',
    'cross-split-table':'Separate development, calibration and evaluation cohorts. Rung misattribution rates and point contrasts from released labels.',
    'study2-contrasts':'2A fixed 16 across 12 blocks. 2B across 24 blocks, except RM3 near opposite realized signs on 16. Four checkpoints, paired and crossed tests.',
    'study2-2a-grid':'96 targets per cell, 12 blocks. Fixed 16 rescoring across draft and display sizes, seed vs other visible score.',
    'study2-16r-slice-contrasts':'12 blocks, six subforums. Frozen display scope first row then fixed 16. Swap intervals and sign tests.',
    'retrieval-table':'Study 1 per-query means across six datasets, corpus metadata and published comparator transcribed. No retrieval rerun.',
    'study2-ir-table':'Study 2 per-query nDCG and MRR means and archived corpus counts. No retrieval rerun.',
    'study3-ir-table':'Study 3 archived summary means and corpus metadata only. No independent per-query scores used.'}
    linked=[]
    for filename in ('study1-tables','retrieval','study2','verifier-tables'):
        path='evidence/'+filename+'.json'
        for loc,record in json.loads(Path(path).read_bytes()).items():
            r=byloc[loc]
            table=Path(loc.split(':')[0]).stem
            assert r['ID'] not in linked and r['category']=='table row'
            linked.append(r['ID'])
            scope=record['scope'] if filename=='verifier-tables' else scopes[table]
            diff=record['disagreements']
            if diff:scope+=' Single rounding differs at zero-based positions '+str(diff)+'. See reviews/appendix_A.md.'
            r.update(definitions_assumptions_quantifiers=scope,REVIEW='OPEN',
                EMPIRICAL='PARTIALLY_REPRODUCED' if diff or filename=='retrieval' or table in ('coefficients-table-v4','v5-minimal-pair-probes') else 'REPRODUCED',
                evidence=path+(' reviews/appendix_A.md' if diff else ''))
    assert len(linked)==162
    refs={19:'C001 C870',20:'C002 C866',21:'C005',22:'C005',23:'C006 C872',24:'C009',82:'C011',91:'C009'}
    for n,deps in refs.items():
        r=byid[f'C{n:03}']
        parents=[byid[k] for k in deps.split()]
        r.update(dependencies=deps,definitions_assumptions_quantifiers=' '.join(p['definitions_assumptions_quantifiers'] for p in parents),evidence=' '.join(dict.fromkeys(' '.join(p['evidence'] for p in parents).split())),EMPIRICAL='PARTIALLY_REPRODUCED' if n in (19,20,82) else 'REPRODUCED',REVIEW='OPEN')
    for r in rows[16:862]:
        s=r['verbatim']
        if s.startswith(('\\definecolor','\\raggedright','{\\fontsize','\\fcolorbox','{\\setlength')) or (s.startswith('\\paragraph{') and s.endswith('}') and s.count('{')==1):
            r.update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='Source markup only',definitions_assumptions_quantifiers='No standalone assertion')
    def bind(numbers,parents,scope,paths,partial=()):
        for n in numbers:
            r=byid[f'C{n:03}']
            assert r['REVIEW']=='BLOCKED',r
            r.update(dependencies=parents,definitions_assumptions_quantifiers=scope,evidence=paths,
                     EMPIRICAL='PARTIALLY_REPRODUCED' if n in partial else 'REPRODUCED',REVIEW='OPEN')
    wave='evidence/wave-prompt.log evidence/lineage.log evidence/replay-repeat.log evidence/inference.log'
    bind([84,117,118,127,128,129,131,132,133,134,135,136,142,143,144,146,147,148,151,152,153,154,155,157,158,159,212],
         'C001 C863 C865 C870','30 paired held-out blocks. Four recorded checkpoints, two method slots. Compare the reconstructed prompts and fixed scorer. Timing and historical prespecification require external provenance.',wave,(118,127,128,129,136,144,155,212))
    bind([145],'C864','Passages with any non-correct slot among 120 per arm','reviews/reviewer_B_evidence/results.json')
    bind([85,120,121,160,161,162,163,164,165,166,167,168,169,170,171,213],
         'C002 C866 C871','English and Gaming substitution pairs. Thirty blocks, otherwise equal reconstructed prompts, eight slots each arm. G01 is a single illustrative Mistral case.',
         'evidence/study3c-prompt.log evidence/lineage.log evidence/replay-repeat.log',(121,213))
    bind([86,100,122,123,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,194,195,196,197,198,199,200,202,203,204,205,206,207,209,210,211,215,216,217],
         'C005 C006 C009 C872','30 published excerpts, 120 outputs per condition, 240 target or donor opportunities. 256 background occurrences from 23 articles. Oracle uses one patch per article. Protocol calls for expert files. Timing not authenticated.',
         'evidence/external_prose-prompt.log evidence/replay-repeat.log evidence/archive.log .work/supp/study/tmlr_upgrade/external_prose/protocol.md .work/supp/study/tmlr_upgrade/external_prose/scorer.py',(123,174,176,195,196,197,200,215))
    for n in [116,156,208]:
        byid[f'C{n:03}'].update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='Table header',definitions_assumptions_quantifiers='Header applies to the data rows below')
    bind(range(787,796),'','Two returned sheets, 144 distinct IDs. Sampling bound assumes independent simple random sampling within strata. Session independence, reviewer identity and adjudicator rationale are not externally authenticated.',
         'evidence/ratings.json evidence/ratings.log .work/supp/study/ai_replication/README.md',(787,790,795))
    bind([*range(797,804),809,810,811],'C873','Post-freeze scores, 133 calibration records and 15 challenge examples. Matched decisions and regenerated summary. No model inference or independent gold collection.',
         'evidence/postfreeze.json evidence/postfreeze.log .work/supp/study/postfreeze_verifiers/README.md',(797,801))
    for n in range(804,809):
        byid[f'C{n}']['evidence']+=' evidence/postfreeze.json'
    bind(range(812,824),'','TeX sealed subset. Rebuilt 240 prompt hashes, matched every positive revision and counted retained tokens by archived interpretation. No human validation. Substitution also changes ties.',
         'evidence/extensions.json .work/supp/study/validation/05_statistical_audit/study3b_attribution_ledger.csv .work/supp/study/study3b/experiment.py',(812,816,820,822))
    bind(range(824,829),'','48 distinct tables and label totals verified. Wilson interval conditional on aggregate counts. Sampling provenance, individual predictions and independent IR labels unavailable for verification.',
         'evidence/extensions.json .work/supp/study/validation/04_external_benchmark/cross_dataset/tabfact_results.json',range(824,829))
    bind(range(829,832),'','30 tables with three ordinal assertions each. Recomputed truth from numeric comparisons and replayed the locked-mode gate.',
         'evidence/extensions.json .work/supp/study/validation/06_evaluation_validation/independent_metamorphic_probes.csv')
    bind([*range(833,851),*range(852,863)],'','Offline ledger replay, 259 responses from 1260 planned. One complete configuration. Bounds permit 0 to 2 hits per interrupted or blank response. Provider behavior and stop cause lack independent attestation.',
         'evidence/extensions.json .work/supp/study/tmlr_upgrade/frontier_v2/openrouter_heldout/results.json .work/supp/study/tmlr_upgrade/frontier_v2/openrouter_heldout/protocol.json',(834,835,836,842,843))
    byid['C851'].update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='Table header',definitions_assumptions_quantifiers='Hosted response table columns')
    bind(range(696,703),'','Clean-room replay from the published archive. Generated analysis products and release digests matched.',
         'evidence/cleanroom_replay.json evidence/archive.log .work/supp/study/verify_replay_v6.py')
    bind([*range(704,711),*range(712,718)],'C002 C866','30 blocks, 4 models. Recomputed t intervals and exact two-sided sign-flip probabilities from released block differences. Holm uses 15 checkpoint tests.',
         'evidence/secondary.json .work/supp/study/tmlr_upgrade/study3c/protocol.md .work/supp/study/tmlr_upgrade/study3c/result.json')
    bind(range(719,738),'C002','Two archived readings on 480 method slots. Identities, session separation and absence of other information cannot be certified from the files.',
         'evidence/overlap.json evidence/overlap.log .work/supp/study/tmlr_upgrade/study3c_blind/README.md .work/supp/study/tmlr_upgrade/study3c_blind/differences.tsv',(719,720,721,722,723,724,734,735))
    mech='evidence/cleanroom_replay.json .work/supp/study/tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json .work/supp/study/paper_v6/generated_v6/macros.tex'
    bind(range(739,748),'C005 C006','Regenerated summaries from released numeric spans and revisions. Background semantics depend on article context.',mech,(745,))
    bind(range(749,758),'','200 distinct tables. AUC is pairwise concordance with half credit for ties. 48 earlier records matched by prompt hash and content. Includes overlong premises. Gold provenance external.',
         'evidence/overlap.json evidence/overlap.log .work/supp/study/tmlr_upgrade/external_verifier/tabfact200_results.json',(749,755,757))
    for n in range(824,828):
        r=byid[f'C{n}']
        r.update(dependencies='C750',definitions_assumptions_quantifiers='Matched all earlier 48 prompts to the 200-item release. Recomputed outcomes with later logits at 0.631. Original selection procedure and historical model execution not authenticated.')
        r['evidence']+=' evidence/overlap.json'
        if n in [825,826]:r['EMPIRICAL']='REPRODUCED'
    bind(range(759,786),'C002 C005 C006','Five recorded configurations. Matched prompts, archived quality fields, regenerated diagnostics, bootstrap summaries and Holm over 15 contrasts. Earlier Q8 manifest unavailable. Timing and review history not independently established.',
         mech+' evidence/secondary.json .work/supp/study/tmlr_upgrade/frontier_v2/frontier_aggregate_v6.json',(767,772,782,785))
    byid['C692'].update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='Page break',definitions_assumptions_quantifiers='No standalone assertion')
    figure='evidence/walkthrough.json evidence/wave-prompt.log'
    bind([17,25,26,40,*range(43,50),*range(52,57),59,60,61,62,63,64,69,72,*range(74,82),149,221,222],'','Specific Android block, six of sixteen rows. Wave 1 and Wave 2 revisions checked for Qwen, Llama and Phi. NFCorpus joins stripped prose with the adjacent-ID record. The figure paraphrases the prompt.',figure,(52,53,64,72,81,149,222))
    byid['C052']['SPEC_FIDELITY']='MISMATCH'
    byid['C052']['conclusion']='Figure names ZQRM within the quoted instruction. The instruction uses a generic reference. ZQRM appears in the draft and log.'
    bind([70,71],'','Figure summarizes other verifier experiments. Individual Android causal explanations remain unestablished.','evidence/verifier-tables.json .work/supp/study/evidence/verifiers_v5/verifier_arena_v5.json',(70,71))
    bind([83,87,92,96,103,106,111,112,114,115,130,141,150,172,173,192,201,214,218,219,229,230,231,232,233,234,236,237,238,239,240,241,242,277],
         'C001 C002 C005 C006 C715 C844','Design and interpretation of fixed-input comparisons. Paired units are blocks or articles. Historical intent and mechanism are outside output replay.',
         wave+' evidence/extensions.json evidence/secondary.json evidence/cleanroom_replay.json .work/supp/study/tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json',
         (87,92,112,141,172,201,214,218,231,232,234,236,238,240,241,242,277))
    bind([226,255,256,523,524],'C750 C788','TabFact label provenance as archived. AI sessions cannot be independently authenticated.','evidence/ratings.json evidence/overlap.json',(226,255))
    for n in [42,51,58,66,68,73,257,258,259,260,266,288,289,310,333,341,353,389,407,415,438,444,477,514,529,530,531,569,570,571,584,585,586,594,595,605,622,641,654,675]:
        r=byid[f'C{n:03}']
        assert r['REVIEW']=='BLOCKED',n
        r.update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='LaTeX layout or column labels',definitions_assumptions_quantifiers='Applies to adjoining content. Denominators assessed with data rows.')
    render='evidence/render-legacy.json evidence/render-retry.log'
    arena=render+' evidence/arena.json .work/supp/study/evidence/verifiers_v5/verifier_arena_v5.json'
    gold='evidence/gold.json .work/supp/study/evidence/gold_v5/gold_reconciliation_summary_v5.json'
    audit='evidence/amendment.json evidence/amendment.log '+render
    bind([113,278,279,280,281,282,283,284,285,286,287,*range(290,298)],'','Study 1 original vs amended analysis on fixed outputs. Replayed 24-file snapshot and 2400 Study 2 target labels. Timestamp and first-access history rely on local records. Passage flags differ.',
         audit+' evidence/tests.log evidence/decisions.json .work/supp/study/evidence/heldout-v2-lock.json', (113,278,279,281,282,283,284,285,286,287,296))
    bind([110,227,264,488,493,494,495,496,498,499,502,503,509,510,513,520,521,528,*range(532,543),*range(543,551),552,558,559,567,568,*range(572,582),593,596,621,623,*range(624,639),640,*range(642,653)],'','FAR and FRR among flawed and clean passages. Weighted S1, raw S2C and S3. Table cells checked against archived summaries. Dominance recalculated componentwise. Interval endpoints and historical provenance need separate evaluation.',
         arena+' evidence/verifier-tables.json evidence/postfreeze.json .work/supp/study/schema_gate_v5.py',
         (110,264,493,494,495,496,498,499,509,510,513,528,543,544,546,547,548,549,550,558,559,621,*range(624,639),640,651))
    bind([551,560,583,*range(587,593)],'C542','Unweighted paired comparisons against V5. Exact binomial tails on discordant passages. Stars derive from paired t tests on means by block.',
         'evidence/paired.json evidence/paired.log '+render,(551,))
    bind([223,224,225,245,246,247,490,491,492,497,500,504,505,506,507,508,522,555,556,557,561,562,563,564,565,566],'','1046 released records, 2092 non-self passes, 705 adjudications. Six blank human sheets. Prior inspection is by passage, with 32 blocks shared. Session provenance and label validity remain distinct from reproduced counts.',
         gold+' evidence/tests.log evidence/arena.json .work/supp/study/evidence/sealed_heldout-361-complete-frame-audit.csv',(225,245,247,490,491,492,504,505,507,508,555,565))
    bind([248,501,511,553,554,*range(599,603),653,674],'','Fixed minimal pairs, L3 probes and 10-feature classifier definitions. The scope of the prose is broader than the executable tests.',
         'evidence/verifier-tables.json evidence/extensions.json counterexamples/findings.md',(248,554,653))
    for n,dep in [(491,'C013'),(554,'C015 C012'),(653,'C014')]:
        byid[f'C{n}']['dependencies']=dep
    for n in [327,332,457,465,467,475,582,603,604,639,667,668,669]:
        r=byid[f'C{n}']
        assert r['REVIEW']=='BLOCKED'
        r.update(category='layout or heading',EMPIRICAL='NOT_APPLICABLE',REVIEW='CLOSED',evidence='LaTeX inclusion, layout or column headers',definitions_assumptions_quantifiers='No separate result')
    meta='evidence/provenance.json .work/supp/study/THIRD_PARTY_NOTICES.md .work/supp/study/LICENSE'
    bind([18,249,250,251,252,253,254,458,468,666,*range(670,674),693,694,695],'','Pinned hashes and notices compared with submitted model rows. Original checkpoints, corpus contents, GPU timing and external license compliance are outside this offline replay.',
        meta+' evidence/retrieval.json evidence/gold.json evidence/overlap.json',(18,249,251,252,253,254,458,468,666,670,671,672,673,693,694,695))
    bind([119,124],'C009','Local review digest and declared protocol only. Implementation date and session independence are not attested.',
        'evidence/provenance.json .work/supp/study/evidence/v5_prospective/review_v5.json .work/supp/study/tmlr_upgrade/external_prose/protocol.md',(119,124))
    first='evidence/diagnostics.json evidence/study1-tables.json evidence/decoding.json evidence/amendment.json .work/supp/study/tables_v2/sealed_heldout-cross-family-iaa.json'
    bind([138,243,*range(298,310),*range(319,327),328,329,330,331,340,349,350,351,352,386,387,388,406,424,426,427,437],'','96 blocks across six datasets, 36 held out. Each held-out cell contributes two target slots per model. Score comparisons and parser classes use distinct denominators. Historical judge behavior and raw IR runs not authenticated.',
        first+' evidence/retrieval.json .work/supp/study/tables_v2/glm-cluster-robust-v2.json',(243,298,299,301,302,303,309,326,340,349,351,352,387,388,426))
    bind([125,126,139,140,261,411,412,413,414,420,425,428,443,450,451,452,456,466,476,489],'','Study 2A uses 12 blocks and both scoring scopes. Study 2B uses 24 blocks. Study 2C compares greedy to three seeds at the prompt level across 12 blocks. Study 3 uses separate subforums. Exact assignment chronology and external validity not inferred.',
        'evidence/study2.json evidence/decoding.json evidence/retrieval.json evidence/amendment.json evidence/lineage.log .work/supp/study/evidence/v4_deconfounded/study2-analysis-v4.json',(125,126,140,261,411,412,413,425,450,451,452,456,466,489))
    bind([137,262,263,*range(429,437),453,454,455],'C001 C863 C870','Same 30 blocks, 12 with synthetic scores inside table range. Noncentral t power checked by direct integration. Planning assumptions are conditional. Row-depth comparisons are between blocks.',
        'evidence/diagnostics.json evidence/wave-prompt.log evidence/inference.log .work/supp/study/evidence/v5_prospective/power_v5.json .work/supp/study/evidence/v5_prospective/wave1_amendment_v5.json',(262,263,435,436,453,454))
    cite='evidence/citations/cx_gate.json evidence/citations/cx_C_fielddiff.json evidence/citations/abstracts.json evidence/citations/main.bbl .work/supp/study/literature/v6/adjudication.json'
    literature=[89,90,94,95,97,98,99,102,104,105,107,108,109,265,*range(267,277),486,487,525,526,527]
    bind(literature,'','Related work. Printed reference keys checked against BibTeX. Unblinded field screening cannot verify substantive claims. See the evidence workbook and manual abstract review.',cite,literature)
    for n in literature:
        r=byid[f'C{n:03}']
        r['category']='related work or qualitative interpretation'
        if n in [90,94,95,97,98,99,102,271,272,273,274,276]:
            r['definitions_assumptions_quantifiers']='Compared the relevant public ACL Anthology abstract with the manuscript wording. Scope limited to the named methods and data. See APPENDIX_AUDIT.md.'
        elif n!=109:
            r.update(REVIEW='BLOCKED',EMPIRICAL='NOT_TESTABLE',conclusion='Substantive attribution requires full-text corroboration beyond bibliographic evidence. '+r['verbatim'])
    byid['C095']['SPEC_FIDELITY']='AMBIGUOUS'
    byid['C512'].update(evidence='evidence/citations/abstracts.json',definitions_assumptions_quantifiers='The 4B critic is described by Yang et al. Historical access denial requires the original request receipt. No restricted model retrieval attempted.',REVIEW='BLOCKED')
    for n in [12,13,15,491,554]:
        byid[f'C{n:03}']['REVIEW']='BLOCKED'
    # Link exact evidence for newly resolved attributions. Preserve blocked claims where substantive evidence is missing.
    for n in literature:
        r=byid[f'C{n:03}']
        r['evidence']+=' evidence/citations/contexts.json'
        if n in (89,104,105,107,108,267,269,270,275,486,487,525,526,527):
            r.update(EMPIRICAL='PARTIALLY_REPRODUCED',REVIEW='OPEN',conclusion=r['verbatim'],
                     definitions_assumptions_quantifiers='Public abstract review supports the topic or method. Some cited works, experimental details and comparisons lack full text confirmation. See citation evidence and APPENDIX_AUDIT.md.')
    byid['C095']['conclusion']='Benchmark name used for two companion methods. Distinguish STAF and CAVE.'
    byid['C265'].update(EMPIRICAL='NOT_APPLICABLE',REVIEW='OPEN',conclusion='Table introduces comparisons with selected work. Exhaustiveness and priority unestablished.')
    byid['C268']['definitions_assumptions_quantifiers']='Publisher request returned HTTP 403. Archived synthesis only, no independent source check of script spoofability.'
    for n in [52,95,631,653,491,554]:
        r=byid[f'C{n:03}']
        r['evidence']+=' SUPPLEMENTAL_FINDINGS.md'
    byid['C631']['conclusion']='21 of 65. Single-rounding upper confidence limit 45.1%, published 45.0% after two stages.'
    byid['C631']['SPEC_FIDELITY']='MISMATCH'
    for n in [18,84,85,86,117,128,132,143,148,160,161,163,175,186,207,212,213]:
        byid[f'C{n:03}']['importance']='primary or main comparison'
    for n in [78,80,149,221]:byid[f'C{n:03}']['dependencies']='C063 C064'
    for n in [223,245,497,504,506,507,520,521,528]:byid[f'C{n}']['dependencies']='C492'
    for n in [548,549,550,552,558,568,621]:byid[f'C{n}']['dependencies']='C542 C637'
    for n in range(572,582):byid[f'C{n}']['dependencies']=f'C{n-40} C542'
    for n in [556,557]:byid[f'C{n}']['dependencies']='C555'
    for n in [304,305,306,307,308,321,323,324]:byid[f'C{n}']['dependencies']='C319 C320'
    for n in [428,424,263,267,269,270,275]:
        byid[f'C{n}']['evidence']+=' APPENDIX_AUDIT.md'
    for n in [694,695]:
        r=byid[f'C{n}']
        r['definitions_assumptions_quantifiers']='Reported durations sum to 12.2 hours. No complete interval logs reconciled for independent wall-clock measurement. Supplementary compute remains unknown.'
    byid['C695'].update(REVIEW='BLOCKED',EMPIRICAL='NOT_TESTABLE')
    for n in [254,303]:
        byid[f'C{n}'].update(REVIEW='BLOCKED',EMPIRICAL='NOT_TESTABLE',definitions_assumptions_quantifiers='Behavior or authorship history cannot be inferred from archived predictions alone.')
    for n in [109,114,192,227,420,596,623,642]:
        r=byid[f'C{n}']
        r['EMPIRICAL']='NOT_APPLICABLE'
    byid['C263'].update(EMPIRICAL='REPRODUCED',
        definitions_assumptions_quantifiers='Ten distinct R0 blocks, eight placeholder slots each. Unclipped two-sided t interval with nine degrees of freedom.',
        conclusion='2/80 errors. The raw interval runs from -3.16 to 8.16 percent.')
    byid['C426']['definitions_assumptions_quantifiers']+=' Strict ID rejects 445 missing, 57 other-row and three unknown IDs out of 1181 numerically correct claims.'
    byid['C454']['definitions_assumptions_quantifiers']+=' Six pilot blocks give 91.73 percent power with the sample SD, 91.74 with the printed SD of 15.81.'
    byid['C454']['evidence']+=' SUPPLEMENTAL_FINDINGS.md'
    for n in (209,210,211,739,774,775,776,777,778,783,784):
        byid[f'C{n}']['evidence']+=' evidence/figures.json'
    for r in rows:
        if r['category']=='layout or heading':
            r['evidence']='../pilot/study/TMLR-submit-v7/source/'+r['location'].split(':')[0]
        else:
            r['evidence']=' '.join(dict.fromkeys(r['evidence'].split()))
    return linked






