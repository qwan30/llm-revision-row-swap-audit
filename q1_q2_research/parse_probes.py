from __future__ import annotations

import json
from pathlib import Path

BASE = Path(r"d:\projects\research-paper\q1_q2_research\reach")


def load(path: Path) -> dict:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        text = raw.decode("utf-8", errors="replace")
    return json.loads(text.strip())


def main() -> None:
    out = []
    for f in sorted(BASE.glob("probe_*.json")):
        d = load(f)
        out.append(f"=== {f.name} (ok={d.get('ok')}, n={len(d.get('items') or [])}) ===")
        for it in d.get("items") or []:
            out.append(f"  * {(it.get('title') or '').replace(chr(10), ' ')}")
            out.append(f"    URL: {it.get('url')}")
            out.append(f"    Text: {(it.get('text') or '').replace(chr(10), ' ')[:300]}")
        out.append("")
    dst = Path(r"d:\projects\research-paper\q1_q2_research\probes_parsed.txt")
    dst.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {len(out)} lines to {dst}")


if __name__ == "__main__":
    main()
