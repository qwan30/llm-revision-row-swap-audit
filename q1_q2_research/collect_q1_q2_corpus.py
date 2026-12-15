from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

JOURNALS = [
    {"name": "Information Processing & Management", "issn": "0306-4573", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Knowledge-Based Systems", "issn": "0950-7051", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Expert Systems with Applications", "issn": "0957-4174", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Engineering Applications of Artificial Intelligence", "issn": "0952-1976", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Information and Software Technology", "issn": "0950-5849", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Journal of Systems and Software", "issn": "0164-1212", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "ACM Transactions on Information Systems", "issn": "1046-8188", "tier": "Q1", "publisher": "ACM"},
    {"name": "Transactions of the Association for Computational Linguistics", "issn": "2307-387X", "tier": "Q1", "publisher": "MIT Press"},
    {"name": "Information Fusion", "issn": "1566-2535", "tier": "Q1", "publisher": "Elsevier"},
    {"name": "Empirical Software Engineering", "issn": "1382-3256", "tier": "Q1", "publisher": "Springer"},
    {"name": "Transactions on Machine Learning Research", "issn": "2835-8856", "tier": "Q1/Q2 (TMLR)", "publisher": "JMLR/TMLR"},
    {"name": "Neurocomputing", "issn": "0925-2312", "tier": "Q1/Q2", "publisher": "Elsevier"},
    {"name": "IEEE Access", "issn": "2169-3536", "tier": "Q1-Scopus / Q2-JCR", "publisher": "IEEE"},
    {"name": "Applied Intelligence", "issn": "0924-669X", "tier": "Q2", "publisher": "Springer"},
    {"name": "Data & Knowledge Engineering", "issn": "0169-023X", "tier": "Q2", "publisher": "Elsevier"},
    {"name": "Language Resources and Evaluation", "issn": "1574-020X", "tier": "Q2", "publisher": "Springer"},
    {"name": "Computer Speech & Language", "issn": "0885-2308", "tier": "Q1/Q2", "publisher": "Elsevier"},
    {"name": "Natural Language Processing", "issn": "1351-3249", "tier": "Q2", "publisher": "Cambridge"},
]

SEARCH_TOPICS = [
    ("RAG & Retrieval", "retrieval-augmented generation OR dense retrieval OR reranking LLM"),
    ("Hallucination & Verification", "hallucination detection OR fact verification OR faithfulness LLM"),
    ("Small & Quantized LLMs", "quantization OR small language model OR inference efficiency 4-bit"),
    ("LLM Evaluation & Benchmarking", "evaluation benchmark OR LLM-as-a-judge OR calibration language model"),
    ("LLM Agents & Software Engineering", "code generation OR software testing OR agentic workflow large language model"),
]

HEADERS = {"User-Agent": "Q1Q2ResearchCollector/1.0 (mailto:research-collector@example.org)"}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reconstruct_abstract(inv_index: dict | None) -> str:
    if not inv_index:
        return ""
    pos_map = {}
    for word, positions in inv_index.items():
        for pos in positions:
            pos_map[pos] = word
    return " ".join(pos_map[i] for i in sorted(pos_map))


def classify_archetype(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    if any(k in text for k in ["survey", "systematic review", "scoping review", "literature review", "taxonomy"]):
        return "Survey / Taxonomy"
    if any(k in text for k in ["benchmark", "dataset", "corpus", "evaluation framework", "testbed"]):
        return "Benchmark / Dataset / Eval"
    if any(k in text for k in ["empirical study", "empirical evaluation", "comparative study", "an analysis of", "audit", "investigating", "understanding"]):
        return "Empirical Study / Audit"
    if any(k in text for k in ["quantiz", "pruning", "distill", "compress", "lightweight", "training-free", "zero-shot", "rerank", "calibrat", "verify", "verific"]):
        return "Lightweight / Post-Hoc Method"
    return "Method / Framework"


def estimate_compute_class(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    if any(k in text for k in ["pre-train", "pretraining", "from scratch", "billion tokens", "a100", "h100"]):
        return "High (Multi-GPU)"
    if any(k in text for k in ["training-free", "zero-shot", "prompt", "black-box", "post-hoc", "quantiz", "4-bit", "gguf", "cpu", "lora", "small language model", "lightweight", "empirical", "survey", "benchmark", "evaluation", "rerank", "calibrat"]):
        return "Low-to-Modest (Consumer GPU / Inference-Only)"
    return "Moderate (Fine-tuning / Single-GPU)"


def main() -> None:
    out_dir = Path(r"d:\projects\research-paper\q1_q2_research")
    out_dir.mkdir(parents=True, exist_ok=True)

    journal_records = []
    source_ids = {}

    for j in JOURNALS:
        url = f"https://api.openalex.org/sources?filter=issn:{j['issn']}&per-page=5"
        try:
            data = fetch_json(url)
            results = data.get("results", [])
            if results:
                s = results[0]
                sid = s["id"].split("/")[-1]
                source_ids[j["issn"]] = sid
                stats = s.get("summary_stats", {}) or {}
                journal_records.append({
                    "journal": j["name"],
                    "openalex_display_name": s.get("display_name", ""),
                    "issn": j["issn"],
                    "source_id": sid,
                    "tier": j["tier"],
                    "publisher": j["publisher"],
                    "2yr_mean_citedness": round(stats.get("2yr_mean_citedness") or 0.0, 2),
                    "h_index": stats.get("h_index") or 0,
                    "works_count": s.get("works_count") or 0,
                    "is_oa": s.get("is_oa", False),
                    "homepage_url": s.get("homepage_url") or "",
                })
            else:
                journal_records.append({**j, "source_id": "", "2yr_mean_citedness": 0.0, "h_index": 0, "works_count": 0, "is_oa": False, "homepage_url": "", "openalex_display_name": ""})
        except Exception as exc:
            print(f"WARN journal {j['name']}: {exc}")
        time.sleep(0.15)

    (out_dir / "journals_metadata.json").write_text(json.dumps(journal_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Fetched metadata for {len(journal_records)} journals ({len(source_ids)} resolved IDs).")

    sid_to_journal = {r["source_id"]: r for r in journal_records if r.get("source_id")}
    all_sids = "|".join(sid_to_journal.keys())

    papers_by_id = {}
    for topic_name, query in SEARCH_TOPICS:
        params = urllib.parse.urlencode({
            "search": query,
            "filter": f"primary_location.source.id:{all_sids},publication_year:2024-2026,type:article",
            "sort": "cited_by_count:desc",
            "per-page": "30",
        })
        url = f"https://api.openalex.org/works?{params}"
        try:
            data = fetch_json(url)
            for w in data.get("results", []):
                wid = w["id"]
                if wid in papers_by_id:
                    if topic_name not in papers_by_id[wid]["topics_matched"]:
                        papers_by_id[wid]["topics_matched"].append(topic_name)
                    continue
                loc = w.get("primary_location") or {}
                src = loc.get("source") or {}
                sid = (src.get("id") or "").split("/")[-1]
                jinfo = sid_to_journal.get(sid, {})
                title = (w.get("title") or "").strip()
                abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
                oa = w.get("open_access") or {}
                authors = [
                    (a.get("author") or {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:5]
                ]
                papers_by_id[wid] = {
                    "openalex_id": wid.split("/")[-1],
                    "title": title,
                    "year": w.get("publication_year"),
                    "publication_date": w.get("publication_date") or "",
                    "journal": jinfo.get("journal") or src.get("display_name", ""),
                    "tier": jinfo.get("tier", ""),
                    "journal_2yr_citedness": jinfo.get("2yr_mean_citedness", 0.0),
                    "cited_by_count": w.get("cited_by_count") or 0,
                    "doi": w.get("doi") or "",
                    "oa_url": oa.get("oa_url") or loc.get("landing_page_url") or "",
                    "is_oa": bool(oa.get("is_oa")),
                    "authors": "; ".join(a for a in authors if a),
                    "topics_matched": [topic_name],
                    "archetype": classify_archetype(title, abstract),
                    "compute_class": estimate_compute_class(title, abstract),
                    "abstract": abstract[:2000],
                }
        except Exception as exc:
            print(f"WARN topic {topic_name}: {exc}")
        time.sleep(0.2)

    # Also query recent 2025-2026 high-relevance works sorted by publication_date to catch fresh 2025-2026 Q1/Q2 trends
    for topic_name, query in SEARCH_TOPICS:
        params = urllib.parse.urlencode({
            "search": query,
            "filter": f"primary_location.source.id:{all_sids},publication_year:2025-2026,type:article",
            "sort": "relevance_score:desc",
            "per-page": "15",
        })
        url = f"https://api.openalex.org/works?{params}"
        try:
            data = fetch_json(url)
            for w in data.get("results", []):
                wid = w["id"]
                if wid in papers_by_id:
                    continue
                loc = w.get("primary_location") or {}
                src = loc.get("source") or {}
                sid = (src.get("id") or "").split("/")[-1]
                jinfo = sid_to_journal.get(sid, {})
                title = (w.get("title") or "").strip()
                abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
                oa = w.get("open_access") or {}
                authors = [
                    (a.get("author") or {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:5]
                ]
                papers_by_id[wid] = {
                    "openalex_id": wid.split("/")[-1],
                    "title": title,
                    "year": w.get("publication_year"),
                    "publication_date": w.get("publication_date") or "",
                    "journal": jinfo.get("journal") or src.get("display_name", ""),
                    "tier": jinfo.get("tier", ""),
                    "journal_2yr_citedness": jinfo.get("2yr_mean_citedness", 0.0),
                    "cited_by_count": w.get("cited_by_count") or 0,
                    "doi": w.get("doi") or "",
                    "oa_url": oa.get("oa_url") or loc.get("landing_page_url") or "",
                    "is_oa": bool(oa.get("is_oa")),
                    "authors": "; ".join(a for a in authors if a),
                    "topics_matched": [topic_name],
                    "archetype": classify_archetype(title, abstract),
                    "compute_class": estimate_compute_class(title, abstract),
                    "abstract": abstract[:2000],
                }
        except Exception as exc:
            print(f"WARN recent topic {topic_name}: {exc}")
        time.sleep(0.2)

    papers = sorted(papers_by_id.values(), key=lambda x: (-x["cited_by_count"], -(x["year"] or 0)))
    (out_dir / "q1_q2_papers_corpus.json").write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "openalex_id", "year", "publication_date", "tier", "journal", "journal_2yr_citedness",
        "cited_by_count", "archetype", "compute_class", "topics_matched", "is_oa", "title", "doi", "oa_url", "authors"
    ]
    with (out_dir / "q1_q2_papers_corpus.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for p in papers:
            row = {k: p[k] for k in csv_fields}
            row["topics_matched"] = " | ".join(p["topics_matched"])
            writer.writerow(row)

    print(f"Saved {len(papers)} unique Q1-Q2 papers to {out_dir}")


if __name__ == "__main__":
    main()
