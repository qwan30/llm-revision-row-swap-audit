from __future__ import annotations

import json
import statistics
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research")
papers = json.loads((BASE / "q1_q2_papers_corpus.json").read_text(encoding="utf-8"))
journals = json.loads((BASE / "journals_metadata.json").read_text(encoding="utf-8"))

print(f"N_papers={len(papers)} N_journals={len(journals)} OA={sum(1 for p in papers if p['is_oa'])}")
non_s = [p for p in papers if p["archetype"] != "Survey / Taxonomy"]
low_ns = sum(1 for p in non_s if p["compute_class"].startswith("Low"))
mod_ns = sum(1 for p in non_s if p["compute_class"].startswith("Moderate"))
high_ns = sum(1 for p in non_s if p["compute_class"].startswith("High"))
print(f"Non-survey={len(non_s)} ({len(non_s)/len(papers)*100:.1f}%): low={low_ns} ({low_ns/len(non_s)*100:.1f}%), mod={mod_ns} ({mod_ns/len(non_s)*100:.1f}%), high={high_ns} ({high_ns/len(non_s)*100:.1f}%)")

for t in ["Q1", "Q1/Q2 (TMLR)", "Q1-Scopus / Q2-JCR", "Q1/Q2", "Q2"]:
    sub = [p for p in papers if p["tier"] == t]
    cits = [p["cited_by_count"] for p in sub]
    low = sum(1 for p in sub if p["compute_class"].startswith("Low"))
    ns = sum(1 for p in sub if p["archetype"] != "Survey / Taxonomy")
    print(f"Tier {t:20s}: n={len(sub):3d}, non_survey={ns:3d}, low_compute={low:3d} ({low/len(sub)*100:.1f}%), med_cit={statistics.median(cits):.1f}")
