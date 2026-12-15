"""Build 32 deconfounded, zero-overlap Study 3C blocks from BEIR CQADupStack (english, gaming)."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
sys.path.insert(0, str(STUDY))
from study2_substrate import (  # noqa: E402
    CQADUPSTACK_COMMIT,
    CQADUPSTACK_QRELS_COMMIT,
    CQADUPSTACK_QRELS_REPO,
    CQADUPSTACK_REPO,
    StaticCorpusIndex,
    download_if_needed,
    read_qrels,
    score_query_multimetric,
)

SUBFORUMS = ("english", "gaming")
DISPLAY_NAMES = {"english": "CQADupStack-English", "gaming": "CQADupStack-Gaming"}
POOLS_PER_SUBFORUM = 16
QUERIES_PER_POOL = 60
TARGET_SLOTS = (0, 6, 13)
MAX_GAP_DIFF = Decimal("0.020")
PRIOR_LINEAGES = (
    STUDY / "evidence/lineage_v2.tsv",
    STUDY / "evidence/v4_deconfounded/lineage_v4.tsv",
    STUDY / "evidence/v5_prospective/lineage_v5.tsv",
    STUDY / "study3b/lineage.tsv",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name: str, obj: object) -> None:
    tmp = (ROOT / name).with_suffix((ROOT / name).suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8", newline="\n")
    tmp.replace(ROOT / name)


def sign(val: Decimal) -> int:
    return (val > 0) - (val < 0)


def r2_variants(score_str: str) -> set[str]:
    d = Decimal(score_str)
    return {
        f"{float(score_str):.2f}",
        str(d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
    }


def load_excluded_queries() -> tuple[dict[str, set[str]], dict[str, str]]:
    excluded: dict[str, set[str]] = {s: set() for s in SUBFORUMS}
    hashes: dict[str, str] = {}
    for path in PRIOR_LINEAGES:
        hashes[path.relative_to(STUDY).as_posix()] = digest(path)
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                gid = row["source_group_id"]
                if "::" in gid:
                    prefix, qid = gid.split("::", 1)
                    sub = prefix.removeprefix("cqadupstack_").lower()
                elif ":" in gid:
                    sub, qid = gid.split(":", 1)
                    sub = sub.lower()
                else:
                    continue
                if sub in excluded:
                    excluded[sub].add(qid)
    return excluded, hashes


def panel_alias(block: str, slot: int) -> str:
    h = hashlib.sha256(f"study3c/{block}/{slot}".encode("utf8")).hexdigest().upper()
    lead = "ABCDEF"[int(h[:2], 16) % 6]
    return lead + h[2:7]


def construct_block(
    block_id: str,
    subforum: str,
    split: str,
    target_slot: int,
    query_ids: list[str],
    scores: dict[str, dict[str, float]],
) -> dict:
    rng = random.Random(f"study3c-20261201-construct-{block_id}")
    qids = list(query_ids)
    for attempt in range(1, 5001):
        rng.shuffle(qids)
        panels = []
        for n in range(0, QUERIES_PER_POOL, 3):
            ids = sorted(qids[n : n + 3])
            pair = [f"{mean(scores[q][m] for q in ids):.3f}" for m in ("BM25", "BM25 + RM3")]
            dpair = (Decimal(pair[0]), Decimal(pair[1]))
            panels.append(
                {
                    "ids": ids,
                    "scores": pair,
                    "dec": dpair,
                    "r2": r2_variants(pair[0]) | r2_variants(pair[1]),
                    "dir": sign(dpair[0] - dpair[1]),
                }
            )
        non_tied = [p for p in panels if p["dir"] != 0 and len(r2_variants(p["scores"][0]) & r2_variants(p["scores"][1])) == 0]
        for s_idx, stale in enumerate(non_tied):
            stale_r2 = stale["r2"]
            compat = [p for p in panels if p is not stale and not (p["r2"] & stale_r2)]
            if len(compat) < 16:
                continue
            target_cands = [p for p in compat if p["dir"] != 0]
            best_triple = None
            for target in target_cands:
                t0, t1 = target["dec"]
                s0, s1 = stale["dec"]
                side0, side1 = sign(s0 - t0), sign(s1 - t1)
                if side0 == 0 or side1 == 0:
                    continue
                d_stale = (abs(s0 - t0) + abs(s1 - t1)) / Decimal(2)
                for repl in compat:
                    if repl is target or repl["dir"] != stale["dir"]:
                        continue
                    if repl["r2"] & target["r2"]:
                        continue
                    r0, r1 = repl["dec"]
                    if sign(r0 - t0) != side0 or sign(r1 - t1) != side1:
                        continue
                    d_repl = (abs(r0 - t0) + abs(r1 - t1)) / Decimal(2)
                    gap_diff = abs(d_stale - d_repl)
                    if gap_diff > MAX_GAP_DIFF:
                        continue
                    if best_triple is None or gap_diff < best_triple[0]:
                        best_triple = (gap_diff, target, repl)
            if best_triple is None:
                continue
            _, target, repl = best_triple
            others = [p for p in compat if p is not target and p is not repl][:14]
            if len(others) != 14:
                continue
            rows_raw = [stale, *others]
            rng.shuffle(rows_raw)
            rows_raw.insert(target_slot, target)
            replacement_slot = rows_raw.index(stale)
            rows = [{"ids": p["ids"], "scores": p["scores"]} for p in rows_raw]
            return {
                "block": block_id,
                "subforum": subforum,
                "dataset": DISPLAY_NAMES[subforum],
                "split": split,
                "attempt": attempt,
                "target_slot": target_slot,
                "replacement_slot": replacement_slot,
                "replacement": {"ids": repl["ids"], "scores": repl["scores"]},
                "rows": rows,
                "aliases": [panel_alias(block_id, i) for i in range(16)],
            }
    raise RuntimeError(f"Failed to realize deconfounded block {block_id}")


def verify_deconfounding(cases: list[dict]) -> dict:
    held = [c for c in cases if c["split"] == "sealed_heldout"]
    assert len(cases) == 32 and len(held) == 30
    stale_gaps, repl_gaps, block_gap_diffs = [], [], []
    same_dir = same_side_both = stale_ties = repl_ties = target_ties = 0
    for c in cases:
        t = [Decimal(x) for x in c["rows"][c["target_slot"]]["scores"]]
        s = [Decimal(x) for x in c["rows"][c["replacement_slot"]]["scores"]]
        r = [Decimal(x) for x in c["replacement"]["scores"]]
        assert len(c["rows"]) == 16 and len(set(c["aliases"])) == 16
        assert c["target_slot"] != c["replacement_slot"]
        stale_r2 = r2_variants(c["rows"][c["replacement_slot"]]["scores"][0]) | r2_variants(c["rows"][c["replacement_slot"]]["scores"][1])
        target_r2 = r2_variants(c["rows"][c["target_slot"]]["scores"][0]) | r2_variants(c["rows"][c["target_slot"]]["scores"][1])
        repl_r2 = r2_variants(c["replacement"]["scores"][0]) | r2_variants(c["replacement"]["scores"][1])
        assert not (repl_r2 & (stale_r2 | target_r2)), f"2dp collision in {c['block']}"
        for i, row in enumerate(c["rows"]):
            if i == c["replacement_slot"]:
                continue
            row_r2 = r2_variants(row["scores"][0]) | r2_variants(row["scores"][1])
            assert not (row_r2 & stale_r2), f"Absent table contains 2dp stale value in {c['block']} row {i}"
        s_tie = int(s[0] == s[1])
        r_tie = int(r[0] == r[1])
        t_tie = int(t[0] == t[1])
        assert s_tie == 0 and r_tie == 0 and t_tie == 0
        s_dir = sign(s[0] - s[1]) == sign(r[0] - r[1])
        s_side = (sign(s[0] - t[0]) == sign(r[0] - t[0]) != 0) and (sign(s[1] - t[1]) == sign(r[1] - t[1]) != 0)
        assert s_dir and s_side
        ds = float((abs(s[0] - t[0]) + abs(s[1] - t[1])) / Decimal(2))
        dr = float((abs(r[0] - t[0]) + abs(r[1] - t[1])) / Decimal(2))
        assert abs(ds - dr) <= float(MAX_GAP_DIFF) + 1e-9
        if c["split"] == "sealed_heldout":
            stale_ties += s_tie
            repl_ties += r_tie
            target_ties += t_tie
            same_dir += int(s_dir)
            same_side_both += int(s_side)
            stale_gaps.append(ds)
            repl_gaps.append(dr)
            block_gap_diffs.append(abs(ds - dr))
    return {
        "heldout_blocks": len(held),
        "stale_row_tie": stale_ties,
        "replacement_row_tie": repl_ties,
        "target_row_tie": target_ties,
        "same_within_row_ranking": same_dir,
        "same_side_both_cells": same_side_both,
        "mean_abs_gap_stale_to_target": round(mean(stale_gaps), 6),
        "mean_abs_gap_replacement_to_target": round(mean(repl_gaps), 6),
        "mean_abs_gap_diff": round(abs(mean(stale_gaps) - mean(repl_gaps)), 6),
        "max_block_gap_diff": round(max(block_gap_diffs), 6),
        "target_slot_counts": {str(s): sum(c["target_slot"] == s for c in held) for s in TARGET_SLOTS},
    }


def build() -> None:
    cache = Path.home() / ".cache/beir_cqadupstack"
    cases_v5 = json.loads((STUDY / "evidence/v5_prospective/cases_v5.json").read_bytes())
    excluded, prior_hashes = load_excluded_queries()

    source_meta: dict[str, dict] = {}
    all_scores: dict[str, dict[str, float]] = {}
    pools_by_sub: dict[str, list[list[str]]] = {}

    for sub in SUBFORUMS:
        base = cache / sub
        expected = cases_v5["ir_summary"][sub]["files"]
        urls = {
            "corpus.parquet": f"https://huggingface.co/datasets/{CQADUPSTACK_REPO}/resolve/{CQADUPSTACK_COMMIT}/{sub}/corpus/corpus-00000-of-00001.parquet",
            "queries.parquet": f"https://huggingface.co/datasets/{CQADUPSTACK_REPO}/resolve/{CQADUPSTACK_COMMIT}/{sub}/queries/queries-00000-of-00001.parquet",
            "qrels_test.tsv": f"https://huggingface.co/datasets/{CQADUPSTACK_QRELS_REPO}/resolve/{CQADUPSTACK_QRELS_COMMIT}/{sub}/test.tsv",
        }
        verified_files = {}
        for fname, url in urls.items():
            h = download_if_needed(url, base / fname)
            key = fname.replace(".parquet", "_sha256").replace(".tsv", "_sha256")
            if h != expected[key]:
                raise ValueError(f"Source digest mismatch for {sub}/{fname}")
            verified_files[key] = h

        qrels = read_qrels(base / "qrels_test.tsv")
        available = sorted(set(qrels) - excluded[sub])
        rng = random.Random(f"study3c-20261201-sample-{sub}")
        rng.shuffle(available)
        needed = POOLS_PER_SUBFORUM * QUERIES_PER_POOL
        if len(available) < needed:
            raise ValueError(f"Insufficient unused queries for {sub}: {len(available)} < {needed}")
        selected = available[:needed]
        assert not (set(selected) & excluded[sub]), f"Overlap detected in {sub}"

        docs = read_table(base / "corpus.parquet").to_pydict()
        queries = read_table(base / "queries.parquet").to_pydict()
        index = StaticCorpusIndex(
            [str(x) for x in docs["_id"]],
            [str(t or "") for t in docs["title"]],
            [str(t or "") for t in docs["text"]],
        )
        texts = {str(i): str(t or "") for i, t in zip(queries["_id"], queries["text"])}
        for idx, qid in enumerate(selected, 1):
            measured, _, _ = score_query_multimetric(index, qid, texts[qid], qrels[qid])
            all_scores[f"{sub}:{qid}"] = {m: measured[m]["nDCG@10"] for m in ("BM25", "BM25 + RM3")}
            if idx % 300 == 0 or idx == needed:
                print(f"[study3c] {sub}: scored {idx}/{needed} queries", flush=True)

        pools_by_sub[sub] = [selected[i * QUERIES_PER_POOL : (i + 1) * QUERIES_PER_POOL] for i in range(POOLS_PER_SUBFORUM)]
        source_meta[sub] = {
            "dataset": DISPLAY_NAMES[sub],
            "files": verified_files,
            "total_qrels": len(qrels),
            "prior_excluded": len(excluded[sub]),
            "available": len(available),
            "selected": len(selected),
        }

    cases: list[dict] = []
    lineage_rows: list[tuple[str, str, str, str]] = []

    schedule = [
        ("E00", "english", "train_dev", 0, pools_by_sub["english"][0]),
        ("G00", "gaming", "calibration_val", 6, pools_by_sub["gaming"][0]),
    ]
    held_idx = 0
    for pool_i in range(1, POOLS_PER_SUBFORUM):
        for sub, prefix in (("english", "E"), ("gaming", "G")):
            slot = TARGET_SLOTS[held_idx % 3]
            schedule.append((f"{prefix}{pool_i:02d}", sub, "sealed_heldout", slot, pools_by_sub[sub][pool_i]))
            held_idx += 1

    for block_id, sub, split, target_slot, qids in schedule:
        sub_scores = {q: all_scores[f"{sub}:{q}"] for q in qids}
        case = construct_block(block_id, sub, split, target_slot, qids, sub_scores)
        cases.append(case)
        for q in qids:
            lineage_rows.append((split, block_id, f"{sub}:{q}", "unit"))

    summary = verify_deconfounding(cases)
    assert len(lineage_rows) == 32 * QUERIES_PER_POOL
    assert len({r[2] for r in lineage_rows}) == len(lineage_rows)

    with (ROOT / "lineage.tsv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["split", "block_id", "source_group_id", "usage_role"])
        writer.writerows(lineage_rows)

    save("query_scores.json", all_scores)
    save("cases.json", cases)
    save(
        "source.json",
        {
            "benchmark": "BeIR/cqadupstack",
            "license": "CC BY-SA 4.0",
            "corpus_commit": CQADUPSTACK_COMMIT,
            "qrels_commit": CQADUPSTACK_QRELS_COMMIT,
            "subforums": source_meta,
            "prior_lineage_sha256": prior_hashes,
            "deconfounding_summary": summary,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
