from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research")


def main() -> None:
    papers = json.loads((BASE / "q1_q2_papers_corpus.json").read_text(encoding="utf-8"))
    print(f"=== TOTAL UNIQUE Q1-Q2 PAPERS: {len(papers)} ===")

    print("\n--- By Year ---")
    for k, v in sorted(Counter(p["year"] for p in papers).items()):
        print(f"  {k}: {v}")

    print("\n--- By Tier ---")
    for k, v in Counter(p["tier"] for p in papers).most_common():
        print(f"  {k}: {v}")

    print("\n--- By Journal ---")
    for k, v in Counter(p["journal"] for p in papers).most_common():
        print(f"  {k}: {v}")

    print("\n--- By Archetype ---")
    for k, v in Counter(p["archetype"] for p in papers).most_common():
        print(f"  {k}: {v}")

    print("\n--- By Estimated Compute Class ---")
    for k, v in Counter(p["compute_class"] for p in papers).most_common():
        print(f"  {k}: {v}")

    print("\n--- By Topic Matched ---")
    tc = Counter()
    for p in papers:
        for t in p["topics_matched"]:
            tc[t] += 1
    for k, v in tc.most_common():
        print(f"  {k}: {v}")

    print("\n--- Top 25 Non-Survey Low-to-Modest Compute Q1/Q2 Papers (2024-2026) ---")
    low_non_survey = [
        p for p in papers
        if p["archetype"] != "Survey / Taxonomy"
        and p["compute_class"] != "High (Multi-GPU)"
    ]
    print(f"Count of non-survey low/moderate compute papers: {len(low_non_survey)} / {len(papers)}")
    for i, p in enumerate(low_non_survey[:25], 1):
        print(f"{i:2d}. [{p['tier']}] ({p['year']}, cit={p['cited_by_count']}) {p['journal']} | {p['archetype']} | {p['compute_class']}")
        print(f"    Title: {p['title']}")
        print(f"    DOI/OA: {p['doi']} | OA={p['is_oa']} {p['oa_url']}")
        if p["abstract"]:
            print(f"    Abs: {p['abstract'][:260]}...")

    print("\n--- Recent 2025-2026 Q1/Q2 Non-Survey Papers (sorted by date) ---")
    recent = sorted(
        [p for p in papers if (p["year"] or 0) >= 2025 and p["archetype"] != "Survey / Taxonomy"],
        key=lambda x: (x["publication_date"], x["cited_by_count"]),
        reverse=True,
    )
    print(f"Count of 2025-2026 non-survey papers: {len(recent)}")
    for i, p in enumerate(recent[:20], 1):
        print(f"{i:2d}. [{p['tier']}] ({p['publication_date']}, cit={p['cited_by_count']}) {p['journal']} | {p['archetype']}")
        print(f"    Title: {p['title']}")
        print(f"    Topics: {', '.join(p['topics_matched'])} | OA={p['is_oa']} {p['oa_url']}")

    print("\n=== AGENT-REACH SIGNALS SUMMARY ===")
    reach_dir = BASE / "reach"
    for f in sorted(reach_dir.glob("*.json")):
        raw_bytes = f.read_bytes()
        raw = (
            raw_bytes.decode("utf-16")
            if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
            else raw_bytes.decode("utf-8", errors="replace")
        ).strip()
        try:
            obj = json.loads(raw)
        except Exception as exc:
            print(f"  {f.name}: JSON parse error ({exc}) len={len(raw)}")
            continue
        ok = obj.get("ok")
        items = obj.get("items") or []
        err = obj.get("error")
        print(f"\n[{f.name}] ok={ok} items={len(items)} err={err}")
        for it in items[:6]:
            title = (it.get("title") or "").replace("\n", " ")[:110]
            url = it.get("url") or ""
            txt = (it.get("text") or "").replace("\n", " ")[:180]
            print(f"  - {title} ({url})")
            if txt:
                print(f"    {txt}")


if __name__ == "__main__":
    main()
