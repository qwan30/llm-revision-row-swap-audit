"""Index exact manuscript-source assertions and table rows of the frozen release."""
import csv
import json
import re
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
V=HERE.parent
STUDY=V.parent
release=STUDY/"deliverables/reproducibility-double-blind.zip"
records=[]
direct=[
 ("136","literal recurrence","study3b/result.json; study3b/outputs_*.json","05_statistical_audit/study3b_reanalysis.json","The endpoint counts tokens anywhere; two distractor cells and their ranking change.","no","SUPPORTED"),
 ("162/240","Wave 1 target scoring","evidence/v5_prospective/heldout_raw_generations_v5.json","05_statistical_audit/study3_reanalysis.json","Two target claims per passage; four fixed checkpoints.","no","SUPPORTED"),
 ("39/120","Wave 1 passage scoring","evidence/v5_prospective/heldout_raw_generations_v5.json","05_statistical_audit/study3_reanalysis.json","Passage denominator distinct from claim slots.","no","SUPPORTED"),
 ("131/144","blinded annotation","ai_replication/rater-a.csv; ai_replication/rater-b.csv","06_evaluation_validation/annotation_agreement_analysis.json","Same-family agreement is not human accuracy.","yes","SUPPORTED"),
 ("0/206","verifier census","postfreeze_verifiers/inputs.json; postfreeze_verifiers/decisions.json","04_external_benchmark/matched_verifiers.csv","Relative to R5 AI-assisted labels; no universal error bound.","yes","SUPPORTED"),
 ("schema generalization","schema transfer","schema_gate_v5.py; evidence/verifiers_v5","06_evaluation_validation/independent_metamorphic_probes.csv","Configurable engineering interface; no transfer of structural accuracy tested.","yes","OVERSTATED"),
 ("5 neural models","compute scope","study3b/runtime.json; postfreeze_verifiers/calibration_lock.json","05_statistical_audit/study3b_reanalysis.json","Bespoke is additional to original five; explicitly restrict count.","no","OVERSTATED"),
 ("GPU hours total","compute scope","REPRODUCE.md; postfreeze_verifiers/bespoke_scores.jsonl","05_statistical_audit/study3b_reanalysis.json","Historical estimate excludes supplementary compute; total unavailable.","no","PARTIALLY_SUPPORTED"),
 ("12 false mutations","hand-selected verifier challenge","postfreeze_verifiers/inputs.json; decisions.json","postfreeze_verifiers/summary.json","Single fixture and correlated mutations.","construction","SUPPORTED"),
 ("deterministic typed slot","typed lookup","evidence/v5_prospective/cases_v5.json","06_evaluation_validation/OBJECTIVE_EVALUATION_PROTOCOL.md","Closed-world score tables only.","no","SUPPORTED")]
def route(text,context):
    low=(context+" "+text).lower()
    for token,cat,data,analysis,limit,ai,status in direct:
        if token.lower() in text.lower():return cat,data,analysis,limit,ai,status
    if any(s in low for s in ("related work","positioning","sec_related","\\citet")):
        return "prior work","paper/references.bib; literature/citation-check.tsv","03_literature_novelty/citation_verification.csv","Primary-source comparison depends on task and split; see field-level receipt.","no","PARTIALLY_SUPPORTED"
    if any(s in low for s in ("ethics","licens","responsible nlp","hardware","checklist")):
        return "governance","THIRD_PARTY_NOTICES.md; REPRODUCE.md","01_frozen_artifacts/frozen_review_manifest.json","File contents establish documentation; authorship and institutional attestations require the author.","mixed","PARTIALLY_SUPPORTED"
    if any(s in low for s in ("verifier","minicheck","adjudicat","gold","probe","redteam","coefficien","v5-minimal","ai-assessment","schema")):
        return "verifier/dataset","evidence/verifiers_v5; evidence/gold_v5; postfreeze_verifiers/inputs.json","postfreeze_verifiers/summary.json; evidence/analysis_audit_r5.json","Calibration and inspected cases are separate; descriptive only across reference protocols.","yes or programmatic for synthetic inputs","SUPPORTED"
    if any(s in low for s in ("membership","tex blocks","table-membership")):
        return "paired distractor substitution","study3b/cases.json; study3b/outputs_*.json","05_statistical_audit/study3b_reanalysis.json","Single subforum; row score ordering often changes.","no","SUPPORTED"
    if any(s in low for s in ("study~3","study 3","study3","wave~","wave 1","wave 2","sthree")):
        return "Study 3","evidence/v5_prospective/cases_v5_ext.json; evidence/v5_prospective/heldout_*generations_v5.json","evidence/v5_prospective/study3_analysis_v5_ext.json; 05_statistical_audit/study3_reanalysis.json","Wave 1 matched; Wave 2 changes seeds and wave. Slots allocated between blocks.","no for numeric outcomes","SUPPORTED"
    if any(s in low for s in ("study~2","study 2","study2","stwo","proximity","non-harm","cue sign")):
        return "Study 2","evidence/v4_deconfounded/heldout_raw_generations_v4.json; evidence/v4_deconfounded/cases_v4.json","evidence/v4_deconfounded/study2-analysis-v4.json; study2-cre-reanalysis.json","Nested conditions share a block; absence of two-sided equivalence is retained.","mixed","SUPPORTED"
    return "Study 1 / study design","evidence/cases_v2.json; evidence/runs_v2; evidence/heldout-v2-lock.json","tables_v2/master-analysis-v2.json; evidence/analysis_audit_r5.json","Fixed IR templates, shared blocks; judge analyses can retain condition cues.","mixed","SUPPORTED"

def add(src,line,section,exact,kind):
    cat,data,analysis,limit,ai,status=route(exact,section+" "+src)
    matched = any(item[0].lower() in exact.lower() for item in direct)
    status = "PARTIALLY_SUPPORTED" if status == "SUPPORTED" and (not matched or kind == "background/inference") else status
    expanded = re.sub(r"\\([A-Za-z]+)", lambda m: macros.get(m[1],m[0]), exact)
    if kind == "generated table row" and src.startswith("generated_v4/"):
        analysis = "render_v4.py; paper/" + src + "; 15_reproducibility/replay_receipt.json"
        data = "Frozen inputs selected by render_v4.py for " + src
        cat = "Rendered numerical exhibit"
        limit = "Replay checks numerical transcription. Experimental interpretation requires the study-specific audit."
    records.append(dict(claim_id=f"C{len(records)+1:04}",manuscript_location=f"{src}:{line} ({section})",
        exact_manuscript_claim_tex=exact,claim_with_macro_values=expanded,claim_category=kind,supporting_experiment=cat,supporting_data=data,
        supporting_analysis=analysis,evidence_strength="direct within tested design" if status=="SUPPORTED" else "qualified or external; see limitation",
        relevant_limitations=limit,dependence_on_AI_judgment=ai,untested_assumptions="Transfer beyond recorded inputs requires additional evidence.",
        verification_status=status,required_correction=limit if status=="OVERSTATED" or "compute scope"==cat else "Preserve scope and evidence qualification.",
        reviewer_responsible="orchestrator, drawing on recorded methods/NLP audits"))

with zipfile.ZipFile(release) as z:
    def lines(path):return z.read("study/paper/"+path).decode().splitlines()
    macros = {}
    for path in ("generated_v4/macros.tex", "generated_v4/membership-estimate.tex"):
        for line in lines(path):
            m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}", line)
            if m: macros[m[1]] = m[2]
    src="main.tex";section="Title and abstract";seen=set()
    for i,raw in enumerate(lines(src),1):
        t=raw.strip()
        if i<38 or not t:continue
        m=re.match(r"\\(?:sub)?section\*?\{(.+)\}",t)
        if m:section=m[1];continue
        for name in re.findall(r"\\input\{([^}]+)\}",t):
            if name in seen or name in ("track_config","generated_v4/macros","generated_v4/membership-estimate"):continue
            seen.add(name)
            for j,line in enumerate(lines(name+".tex"),1):
                a=line.strip()
                if len(a)<9 or a.startswith(("%","\\begin","\\end","\\label","\\centering","\\definecolor","\\setlength")):continue
                if "&" in a or re.search(r"[a-zA-Z]{4}",re.sub(r"\\[a-zA-Z]+","",a)):
                    add(name+".tex",j,section,a,"generated table row" if "&" in a else "figure/related work/supplement")
        if t.startswith(("\\title{","\\caption{")):
            add(src,i,section,t,"title or caption");continue
        if t.startswith(("\\","%","{","}")) and not t.startswith(("\\item","\\textbf","\\emph","\\citet","\\multicolumn")):continue
        if len(t)<19:continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\\])",t):
            if len(sentence)>12:
                kind="background/inference" if section in ("Introduction","Discussion and Conclusion","Related Work") else "manuscript assertion"
                add(src,i,section,sentence,kind)
with (HERE/"claim_evidence_matrix.csv").open("w",encoding="utf8",newline="") as h:
    w=csv.DictWriter(h,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(len(records),"source assertions, captions and table rows")
