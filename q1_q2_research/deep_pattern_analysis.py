from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research")


def load_reach_json(path: Path) -> dict:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        text = raw.decode("utf-8", errors="replace")
    return json.loads(text.strip())


def main() -> None:
    papers = json.loads((BASE / "q1_q2_papers_corpus.json").read_text(encoding="utf-8"))
    by_j = defaultdict(list)
    for p in papers:
        by_j[p["journal"]].append(p)

    lines = []
    lines.append(f"=== PER-JOURNAL Q1-Q2 EXEMPLARS (N={len(papers)}, 18 journals) ===\n")
    for j, plist in sorted(by_j.items()):
        tier = plist[0]["tier"]
        non_surv = [p for p in plist if p["archetype"] != "Survey / Taxonomy"]
        low_c = sum(1 for p in plist if p["compute_class"].startswith("Low"))
        lines.append(f"## {j} [{tier}] (n={len(plist)}, non-survey={len(non_surv)}, low-compute={low_c}/{len(plist)})")
        for p in non_surv[:4]:
            lines.append(f"  - ({p['year']}, cit={p['cited_by_count']}) [{p['archetype']}] [{p['compute_class']}]")
            lines.append(f"    {p['title']}")
            if p["doi"]:
                lines.append(f"    DOI: {p['doi']}")
        lines.append("")

    # Cross-tabs
    lines.append("=== CROSS-TAB: TIER x ARCHETYPE ===")
    tier_arch = defaultdict(Counter)
    tier_comp = defaultdict(Counter)
    for p in papers:
        t = "Q1" if p["tier"] == "Q1" else ("Q2" if p["tier"] == "Q2" else "Q1/Q2 Hybrid")
        tier_arch[t][p["archetype"]] += 1
        tier_comp[t][p["compute_class"]] += 1
    for t in ["Q1", "Q1/Q2 Hybrid", "Q2"]:
        tot = sum(tier_arch[t].values())
        lines.append(f"  {t} (n={tot}): {dict(tier_arch[t])}")
        lines.append(f"    Compute: {dict(tier_comp[t])}")

    (BASE / "per_journal_exemplars.txt").write_text("\n".join(lines), encoding="utf-8")

    reach_lines = []
    for name in [
        "web_elsevier_criteria.json",
        "web_quant_judge_gap.json",
        "web_quant_rag_gap.json",
        "web_gaps_2026.json",
        "web_q1_criteria.json",
    ]:
        p = BASE / "reach" / name
        if not p.exists():
            continue
        try:
            d = load_reach_json(p)
        except Exception as exc:
            reach_lines.append(f"[{name}] PARSE ERROR: {exc}")
            continue
        reach_lines.append(f"=== {name} (ok={d.get('ok')}, items={len(d.get('items') or [])}) ===")
        for it in d.get("items") or []:
            title = (it.get("title") or "").replace("\n", " ").strip()
            url = it.get("url") or ""
            txt = (it.get("text") or "").replace("\n", " ").strip()[:320]
            reach_lines.append(f"  * {title}")
            reach_lines.append(f"    URL: {url}")
            reach_lines.append(f"    Snippet: {txt}")
        reach_lines.append("")

    (BASE / "reach_signals_parsed.txt").write_text("\n".join(reach_lines), encoding="utf-8")
    print(f"Wrote per_journal_exemplars.txt ({len(lines)} lines) and reach_signals_parsed.txt ({len(reach_lines)} lines)")


if __name__ == "__main__":
    main()
