from __future__ import annotations

import json
import re
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research\scoop_check")


def load_json_any(path: Path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        text = raw.decode("utf-8", errors="replace")
    return json.loads(text.strip())


def norm(title: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", title.lower())).strip()


def main() -> None:
    out = []
    # Check txt outputs first (in case of stderr errors)
    for q in ["q1", "q2", "q3"]:
        txt_p = BASE / f"{q}.txt"
        js_p = BASE / f"{q}.json"
        out.append(f"=== {q}.txt (first 12 lines) ===")
        if txt_p.exists():
            tb = txt_p.read_bytes()
            tt = tb.decode("utf-16") if tb.startswith((b"\xff\xfe", b"\xfe\xff")) else tb.decode("utf-8", errors="replace")
            lines = tt.splitlines()
            out.extend(lines[:12])
        out.append(f"  json exists: {js_p.exists()} size={js_p.stat().st_size if js_p.exists() else 0}")

    seen = {}
    for q in ["q1", "q2", "q3"]:
        js_p = BASE / f"{q}.json"
        if not js_p.exists() or js_p.stat().st_size < 10:
            continue
        data = load_json_any(js_p)
        # Could be list of ranked records or dict by source
        records = []
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            if "papers" in data and isinstance(data["papers"], list):
                records = data["papers"]
            elif "results" in data and isinstance(data["results"], list):
                records = data["results"]
            else:
                for src, vals in data.items():
                    if isinstance(vals, list):
                        for v in vals:
                            if isinstance(v, dict):
                                v.setdefault("source", src)
                                records.append(v)
        for r in records:
            title = (r.get("title") or "").strip()
            if not title:
                continue
            key = norm(title)
            if key not in seen:
                seen[key] = {**r, "queries": [q]}
            else:
                if q not in seen[key]["queries"]:
                    seen[key]["queries"].append(q)

    out.append(f"\n=== DEDUPLICATED PAPER-SEARCH RESULTS: {len(seen)} ===")
    for i, r in enumerate(seen.values(), 1):
        out.append(f"{i:2d}. [{r.get('year') or r.get('publication_date')}] {r.get('title')} | venue={r.get('venue')} | cit={r.get('citation_count')} | src={r.get('source') or r.get('sources')} | q={r['queries']}")
        out.append(f"    URL: {r.get('url') or r.get('doi')}")
        abs_t = (r.get("abstract") or "").replace("\n", " ").strip()[:320]
        if abs_t:
            out.append(f"    Abs: {abs_t}")

    out.append("\n=== WEB SCOOP-CHECK RESULTS ===")
    for name in ["web_s1_ties_rrf.json", "web_s2_selective_rescore.json", "web_s3_fusion_tax.json", "web_s4_rrf_ties.json", "web_s5_adaptive_rescore.json"]:
        p = BASE / name
        if not p.exists():
            continue
        d = load_json_any(p)
        out.append(f"\n--- {name} (ok={d.get('ok')}, n={len(d.get('items') or [])}) ---")
        for it in d.get("items") or []:
            out.append(f"  * {(it.get('title') or '').replace(chr(10), ' ')}")
            out.append(f"    URL: {it.get('url')}")
            out.append(f"    Text: {(it.get('text') or '').replace(chr(10), ' ')[:300]}")

    dst = BASE / "scoop_summary.txt"
    dst.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {len(out)} lines to {dst}")


if __name__ == "__main__":
    main()
