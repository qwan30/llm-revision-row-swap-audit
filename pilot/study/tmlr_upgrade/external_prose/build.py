"""Build 32 distinct-paper SciGen free-form scientific prose revision blocks (1 dev, 1 cal, 30 held-out)."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "source"
SCIGEN_COMMIT = "e4c169d910c076bbe5fd2e90e7c809d8ae2f7227"
SCIGEN_LICENSE = "CC BY-NC-SA 4.0"

NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+)(?!\w|\.\d)")
TAGS_RE = re.compile(r"\[(?:BOLD|ITALIC|UNDERLINE|EMPTY)\]")
HTML_TAG_RE = re.compile(r"</?(?:bold|italic|underline|sub|sup)>", re.IGNORECASE)
GARBLE_RE = re.compile(r"(?:[A-Z]\d[A-Z0-9]{5,}|¯¯¯|\x00)")

SOURCE_TIERS = (
    ("test-CL.json", 0),
    ("test-Other.json", 0),
    ("dev.json", 0),
    ("train.json", 0),
    ("medium_dev.json", 1),
    ("medium_train.json", 1),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(value: object) -> str:
    s = HTML_TAG_RE.sub("", TAGS_RE.sub("", str(value))).replace("−", "-").replace("\xa0", " ")
    return " ".join(s.split())


def decimal_cell(value: str) -> str | None:
    hit = re.fullmatch(r"([-]?(?:\d+\.\d+|\.\d+))\s*[%*†‡]?", clean(value))
    return hit.group(1) if hit else None


def row_mentioned_in_draft(label: str, draft: str) -> bool:
    low = draft.lower()
    lbl = label.lower().strip()
    if len(lbl) >= 2 and lbl in low:
        return True
    toks = [t for t in re.findall(r"[a-z0-9][a-z0-9\-_+/.]{1,}", lbl) if len(t) >= 3 and not t.isdigit()]
    return any(t in low for t in toks)


SENT_SPLIT_RE = re.compile(
    r"(?<!\bvs\.)(?<!\bcf\.)(?<!\bresp\.)(?<!\bal\.)(?<!\bFig\.)(?<!\bTab\.)(?<!\bEq\.)"
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bNo\.)(?<!\bDr\.)(?<!\betc\.)(?<!\b[A-Z]\.)"
    r"(?<=[.!?])\s+(?=[A-Z])"
)
BAD_ENDING_RE = re.compile(
    r"(?:\b(?:vs|cf|resp|e\.g|i\.e|al|Fig|Tab|Eq|No|Dr|etc)\.|,\.|\.\s+[A-Z]\b\s+(?:classes|class))\s*$",
    re.IGNORECASE,
)


def clean_passages(text: str):
    parts = [clean(p) for p in re.split(r"\[CONTINUE\]|\n+", text) if clean(p)]
    if not parts:
        return
    joined = " ".join(p if p[-1] in ".!?" else p + "." for p in parts)
    sentences = SENT_SPLIT_RE.split(joined)
    for length in (2, 3, 4):
        for i in range(len(sentences) - length + 1):
            chunk = sentences[i : i + length]
            cand = " ".join(chunk)
            wc = len(cand.split())
            if not (20 <= wc <= 78):
                continue
            if not cand.endswith((".", "?", "!")) or not cand[0].isupper():
                continue
            if "[" in cand or "]" in cand or GARBLE_RE.search(cand):
                continue
            if BAD_ENDING_RE.search(cand) or ",." in cand or "and. " in cand or cand.count("(") != cand.count(")"):
                continue
            if not all(ord(ch) < 0x2500 or ch in "±–—’‘“”×≤≥Δσμ" for ch in cand):
                continue
            yield cand


def replace_spans(text: str, replacements: list[tuple[int, int, str]]) -> str:
    out = text
    for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
        out = out[:start] + repl + out[end:]
    return out


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [" | ".join(headers)]
    lines.extend(" | ".join(r) for r in rows)
    return "\n".join(lines)


def build_candidates() -> list[dict]:
    chosen: dict[str, tuple[tuple, dict]] = {}
    for fname, tier in SOURCE_TIERS:
        data = json.loads((SOURCE_DIR / fname).read_bytes())
        for src_id, item in data.items():
            gid = re.sub(r"v\d+$", "", str(item["paper_id"])).lower()
            rows = [[clean(c) for c in r] for r in item["table_content_values"]]
            headers = [clean(c) for c in item["table_column_names"]]
            if len(rows) < 3 or len(headers) < 3 or any(len(r) != len(headers) for r in rows):
                continue
            if any(GARBLE_RE.search(h) for h in headers):
                continue
            table_txt = format_table(headers, rows)
            if len(table_txt) > 2000:
                continue
            row_labels = [r[0] for r in rows]
            cells = [[decimal_cell(v) for v in r] for r in rows]
            all_dec = Counter(Decimal(s) for r in cells for s in r if s)

            for draft in dict.fromkeys(clean_passages(item["text"])):
                matches = list(NUMBER_RE.finditer(draft))
                str_freq = Counter(m.group(0) for m in matches)
                dec_freq = Counter(Decimal(m.group(0)) for m in matches)
                match_by_str = {m.group(0): m for m in matches}

                for r_i, row in enumerate(cells):
                    lbl = row_labels[r_i]
                    if not lbl or row[0] is not None or row_labels.count(lbl) != 1 or len(lbl) < 2 or GARBLE_RE.search(lbl):
                        continue
                    if not row_mentioned_in_draft(lbl, draft):
                        continue
                    eligible = [
                        j
                        for j, s in enumerate(row)
                        if j > 0
                        and s
                        and headers[j]
                        and headers.count(headers[j]) == 1
                        and all_dec[Decimal(s)] == 1
                        and str_freq[s] == 1
                        and dec_freq[Decimal(s)] == 1
                    ]
                    for j, k in itertools.combinations(eligible, 2):
                        tj, tk = row[j], row[k]
                        dtj, dtk = Decimal(tj), Decimal(tk)
                        if dtj == dtk:
                            continue
                        # Choose donor row with clean decimal values in exact same columns, closest plausible scale
                        donors = []
                        for donor_i, other in enumerate(cells):
                            dlbl = row_labels[donor_i]
                            if donor_i == r_i or not dlbl or dlbl == lbl or not other[j] or not other[k]:
                                continue
                            dj, dk = other[j], other[k]
                            ddj, ddk = Decimal(dj), Decimal(dk)
                            if ddj == ddk or {ddj, ddk} & {dtj, dtk}:
                                continue
                            if ddj in dec_freq or ddk in dec_freq:
                                continue
                            if (ddj < 0) != (dtj < 0) or (ddk < 0) != (dtk < 0):
                                continue
                            # Same order of magnitude / plausible replacement (not 0.000 vs 80.0)
                            if abs(dtj) > 1 and abs(ddj) == 0:
                                continue
                            if abs(dtk) > 1 and abs(ddk) == 0:
                                continue
                            dist = float(abs(ddj - dtj) + abs(ddk - dtk))
                            donors.append((dist, donor_i, dj, dk))
                        if not donors:
                            continue
                        donors.sort(key=lambda x: (x[0], x[1]))
                        _, donor_i, dj, dk = donors[0]

                        # Order the 2 target slots by appearance in draft so <VAL_1> precedes <VAL_2>
                        mj, mk = match_by_str[tj], match_by_str[tk]
                        pair_info = sorted(
                            [
                                (mj.start(), mj.end(), j, headers[j], tj, dj),
                                (mk.start(), mk.end(), k, headers[k], tk, dk),
                            ],
                            key=lambda x: x[0],
                        )
                        spans = [[p[0], p[1]] for p in pair_info]
                        cols = [p[2] for p in pair_info]
                        col_names = [p[3] for p in pair_info]
                        target_vals = [p[4] for p in pair_info]
                        stale_vals = [p[5] for p in pair_info]

                        stale_draft = replace_spans(
                            draft,
                            [(spans[0][0], spans[0][1], stale_vals[0]), (spans[1][0], spans[1][1], stale_vals[1])],
                        )
                        masked_draft = replace_spans(
                            draft,
                            [(spans[0][0], spans[0][1], "<VAL_1>"), (spans[1][0], spans[1][1], "<VAL_2>")],
                        )
                        # Verify clean substitution
                        if target_vals[0] in stale_draft or target_vals[1] in stale_draft:
                            continue
                        if stale_vals[0] not in stale_draft or stale_vals[1] not in stale_draft:
                            continue
                        if "<VAL_1>" not in masked_draft or "<VAL_2>" not in masked_draft:
                            continue

                        wc = len(draft.split())
                        rank = (tier, abs(wc - 45), len(table_txt), fname, src_id, r_i, cols[0], cols[1])
                        cand = {
                            "paper_id": gid,
                            "paper_title": clean(item["paper"]),
                            "source_file": fname,
                            "source_tier": "expert" if tier == 0 else "medium",
                            "source_id": str(src_id),
                            "caption": clean(item["table_caption"]),
                            "headers": headers,
                            "rows": rows,
                            "target_row_index": r_i,
                            "target_row_label": lbl,
                            "donor_row_index": donor_i,
                            "donor_row_label": row_labels[donor_i],
                            "target_col_indices": cols,
                            "target_col_names": col_names,
                            "target_values": target_vals,
                            "stale_values": stale_vals,
                            "spans": spans,
                            "human_draft": draft,
                            "stale_draft": stale_draft,
                            "masked_draft": masked_draft,
                            "word_count": wc,
                            "table_chars": len(table_txt),
                        }
                        if gid not in chosen or rank < chosen[gid][0]:
                            chosen[gid] = (rank, cand)

    ordered = [
        v[1]
        for _, v in sorted(
            chosen.items(),
            key=lambda kv: (0 if kv[1][1]["source_tier"] == "expert" else 1, hashlib.sha256(f"scigen-20261201/{kv[0]}".encode()).hexdigest()),
        )
    ]
    return ordered


def main() -> None:
    candidates = build_candidates()
    print(f"Total eligible distinct arXiv papers: {len(candidates)} (expert={sum(c['source_tier']=='expert' for c in candidates)})")
    if len(candidates) < 32:
        raise RuntimeError(f"Need at least 32 distinct papers, got {len(candidates)}")
    selected = candidates[:32]
    # Reserve first 2 non-expert-or-hashed items for dev/cal, keep all expert papers in held-out!
    # Deterministic partition: pick indices 30 and 31 as train_dev / calibration_val so all expert papers are in held-out
    ordered_32 = [selected[30], selected[31], *selected[:30]]
    splits = ["train_dev", "calibration_val"] + ["sealed_heldout"] * 30
    cases = []
    lineage_rows = []
    for idx, (split, item) in enumerate(zip(splits, ordered_32)):
        block_id = f"SG{idx:02d}"
        case = {"block": block_id, "split": split, **item}
        cases.append(case)
        lineage_rows.append((split, block_id, f"scigen:{item['paper_id']}", "unit"))

    assert len({c["paper_id"] for c in cases}) == 32

    (HERE / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    with (HERE / "lineage.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["split", "block_id", "source_group_id", "usage_role"])
        writer.writerows(lineage_rows)

    source_hashes = {fname: sha256_file(SOURCE_DIR / fname) for fname, _ in SOURCE_TIERS}
    source_meta = {
        "dataset": "UKPLab/SciGen",
        "authors": "Moosavi, Rücklé, Roth, and Gurevych (NeurIPS 2021)",
        "commit": SCIGEN_COMMIT,
        "license": SCIGEN_LICENSE,
        "source_files_sha256": source_hashes,
        "eligible_distinct_papers": len(candidates),
        "selected_blocks": len(cases),
        "heldout_expert_count": sum(c["source_tier"] == "expert" for c in cases if c["split"] == "sealed_heldout"),
        "heldout_medium_count": sum(c["source_tier"] == "medium" for c in cases if c["split"] == "sealed_heldout"),
    }
    (HERE / "source.json").write_text(json.dumps(source_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")

    for c in cases:
        print(
            f"{c['block']} [{c['split']:15s}] [{c['source_tier']:6s}] {c['paper_id']:12s} "
            f"row={c['target_row_label']!r:22s} cols={c['target_col_names']} "
            f"tgt={c['target_values']} stale={c['stale_values']} wc={c['word_count']}"
        )


if __name__ == "__main__":
    main()
