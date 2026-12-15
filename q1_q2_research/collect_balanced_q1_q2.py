from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research")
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
    if any(k in text for k in ["survey", "systematic review", "scoping review", "literature review", "taxonomy", "comprehensive review", "overview"]):
        return "Survey / Taxonomy"
    if any(k in text for k in ["benchmark", "dataset", "corpus", "evaluation framework", "testbed", "exam-based"]):
        return "Benchmark / Dataset / Eval"
    if any(k in text for k in ["empirical study", "empirical evaluation", "comparative study", "an analysis of", "audit", "investigating", "understanding", "experiment with", "systematic evaluation", "scaling laws"]):
        return "Empirical Study / Audit"
    if any(k in text for k in ["quantiz", "pruning", "distill", "compress", "lightweight", "training-free", "zero-shot", "rerank", "calibrat", "verify", "verific", "post-hoc", "prompt", "black-box", "token-efficient", "mitigat"]):
        return "Lightweight / Post-Hoc Method"
    return "Method / Framework"


def estimate_compute_class(title: str, abstract: str) -> str:
    text = f"{title} {abstract}".lower()
    if any(k in text for k in ["pre-train", "pretraining", "from scratch", "billion tokens", "h100", "cluster", "foundation model training"]):
        return "High (Multi-GPU)"
    if any(k in text for k in [
        "training-free", "zero-shot", "prompt", "black-box", "post-hoc", "quantiz", "4-bit", "gguf",
        "cpu", "lora", "small language model", "lightweight", "empirical", "survey", "benchmark",
        "evaluation", "rerank", "calibrat", "llm-as-a-judge", "inference-time", "decoding", "test-time",
        "retrieval-augmented", "rag", "hallucination detection", "fact verification"
    ]):
        return "Low-to-Modest (Consumer GPU / Inference-Only)"
    return "Moderate (Fine-tuning / Single-GPU)"


def main() -> None:
    journals = json.loads((BASE / "journals_metadata.json").read_text(encoding="utf-8"))
    existing = json.loads((BASE / "q1_q2_papers_corpus.json").read_text(encoding="utf-8"))
    papers_by_id = {p["openalex_id"]: p for p in existing}

    # Stratified per-journal sweep: 10 recent (2024-2026) LLM/AI/IR/SE papers per journal
    for j in journals:
        sid = j.get("source_id")
        if not sid:
            continue
        params = urllib.parse.urlencode({
            "search": "large language model OR retrieval-augmented OR hallucination OR quantization OR LLM-as-a-judge OR fact verification",
            "filter": f"primary_location.source.id:{sid},publication_year:2024-2026,type:article",
            "sort": "cited_by_count:desc",
            "per-page": "12",
        })
        url = f"https://api.openalex.org/works?{params}"
        added = 0
        try:
            data = fetch_json(url)
            for w in data.get("results", []):
                oid = w["id"].split("/")[-1]
                if oid in papers_by_id:
                    continue
                loc = w.get("primary_location") or {}
                oa = w.get("open_access") or {}
                title = (w.get("title") or "").strip()
                abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
                authors = [
                    (a.get("author") or {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:5]
                ]
                papers_by_id[oid] = {
                    "openalex_id": oid,
                    "title": title,
                    "year": w.get("publication_year"),
                    "publication_date": w.get("publication_date") or "",
                    "journal": j["journal"],
                    "tier": j["tier"],
                    "journal_2yr_citedness": j.get("2yr_mean_citedness", 0.0),
                    "cited_by_count": w.get("cited_by_count") or 0,
                    "doi": w.get("doi") or "",
                    "oa_url": oa.get("oa_url") or loc.get("landing_page_url") or "",
                    "is_oa": bool(oa.get("is_oa")),
                    "authors": "; ".join(a for a in authors if a),
                    "topics_matched": ["Stratified Per-Journal LLM/AI Sweep"],
                    "archetype": classify_archetype(title, abstract),
                    "compute_class": estimate_compute_class(title, abstract),
                    "abstract": abstract[:2000],
                }
                added += 1
        except Exception as exc:
            print(f"WARN {j['journal']}: {exc}")
        print(f"  {j['journal']} ({j['tier']}): +{added} new papers")
        time.sleep(0.15)

    papers = sorted(papers_by_id.values(), key=lambda x: (-x["cited_by_count"], -(x["year"] or 0)))
    (BASE / "q1_q2_papers_corpus.json").write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "openalex_id", "year", "publication_date", "tier", "journal", "journal_2yr_citedness",
        "cited_by_count", "archetype", "compute_class", "topics_matched", "is_oa", "title", "doi", "oa_url", "authors"
    ]
    with (BASE / "q1_q2_papers_corpus.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for p in papers:
            row = {k: p[k] for k in csv_fields}
            row["topics_matched"] = " | ".join(p["topics_matched"])
            writer.writerow(row)
    print(f"TOTAL BALANCED Q1-Q2 CORPUS: {len(papers)} unique papers.")


if __name__ == "__main__":
    main()
