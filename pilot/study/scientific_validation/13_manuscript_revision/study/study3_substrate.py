from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

import study2_substrate
from difficulty_ladder import homograph_code, stable_panel_code
from ir_baselines import METHODS

HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "evidence" / "v5_prospective"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "beir_cqadupstack"

CQADUPSTACK_COMMIT = study2_substrate.CQADUPSTACK_COMMIT
CQADUPSTACK_QRELS_COMMIT = study2_substrate.CQADUPSTACK_QRELS_COMMIT

SUBFORUMS_S3 = ("android", "english", "gaming", "unix", "webmasters", "wordpress")
DISPLAY_S3 = {
    "android": "CQADupStack-Android",
    "english": "CQADupStack-English",
    "gaming": "CQADupStack-Gaming",
    "unix": "CQADupStack-Unix",
    "webmasters": "CQADupStack-Webmasters",
    "wordpress": "CQADupStack-WordPress",
}
STUDY3_SEED = 20261124
BLOCKS_PER_DOMAIN = 7
PANEL_NAMES_S3 = ("target", "decoy_near", "decoy_far", "homograph", "dev", "stale_seed")
SPLIT_MAP_S3 = {
    1: "train_dev",
    2: "calibration_val",
    3: "sealed_heldout",
    4: "sealed_heldout",
    5: "sealed_heldout",
    6: "sealed_heldout",
    7: "sealed_heldout",
}
SLOTS_CYCLE = (0, 6, 13)

EXPECTED_CASES_V5_SHA256 = "474c0ef678aa402af5c1b17f1d5aaf0baeac3ae57946c2d95dbc420d3a082955"
EXPECTED_LINEAGE_V5_SHA256 = "6bd58805f8ca4115e6fe1c258e82910b86eec10606b4fe0eaee83c4bd9a25be2"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assemble_block_from_panels(
    sub: str,
    s_idx: int,
    b_idx: int,
    panels: dict[str, list[str]],
    panel_score_lookup: Callable[[str, str], str],
    seed: int = STUDY3_SEED,
) -> tuple[dict, list[tuple[str, str, str, str]]]:
    split_role = SPLIT_MAP_S3[b_idx]
    group_id = f"{sub}-s3-{b_idx:02d}"
    lineage_block: list[tuple[str, str, str, str]] = []
    for pname in PANEL_NAMES_S3:
        for qid in panels[pname]:
            lineage_block.append((split_role, group_id, f"cqadupstack_{sub}::{qid}", "unit"))

    used_codes: set[str] = set()
    t_code = stable_panel_code(f"s3::{group_id}::target", used_codes)
    h_code = homograph_code(t_code, used_codes)
    other_codes = {}
    for pname in ("decoy_near", "decoy_far", "stale_seed"):
        other_codes[pname] = stable_panel_code(f"s3::{group_id}::{pname}", used_codes)

    ds_name = DISPLAY_S3[sub]

    def mk_rows(split_lbl: str, pcode: str, pname: str, methods_list: tuple[str, ...]) -> list[dict]:
        out_r = []
        for m in methods_list:
            rid = "R-" + hashlib.sha256(f"{group_id}|{split_lbl}|{pcode}|{m}|nDCG@10".encode()).hexdigest()[:10].upper()
            out_r.append({
                "result_id": rid,
                "dataset": ds_name,
                "split": split_lbl,
                "panel": pcode,
                "method": m,
                "metric": "nDCG@10",
                "scale": "0-1",
                "query_count": 10,
                "precision": 3,
                "score": panel_score_lookup(pname, m),
            })
        return out_r

    target_rows = mk_rows("test", t_code, "target", ("BM25", "BM25 + RM3"))
    target_tf = mk_rows("test", t_code, "target", ("BM25 + TF-IDF",))
    stale_rows = mk_rows("test", other_codes["stale_seed"], "stale_seed", ("BM25", "BM25 + RM3"))
    distractors = [
        *target_tf,
        *mk_rows("test", other_codes["decoy_near"], "decoy_near", METHODS),
        *mk_rows("test", other_codes["decoy_far"], "decoy_far", METHODS),
        *mk_rows("test", h_code, "homograph", ("BM25", "BM25 + RM3")),
        *mk_rows("dev", t_code, "dev", ("BM25", "BM25 + RM3")),
        *stale_rows,
        *mk_rows("test", other_codes["stale_seed"], "stale_seed", ("BM25 + TF-IDF",)),
    ]
    if len(distractors) != 14:
        raise RuntimeError(f"Expected 14 distractors for {group_id}, got {len(distractors)}")

    b_rng = random.Random(f"{seed}::{group_id}")
    b_rng.shuffle(distractors)

    if split_role == "sealed_heldout":
        held_ord = b_idx - 3
        slot_pos = SLOTS_CYCLE[(held_ord + s_idx) % 3]
    else:
        slot_pos = SLOTS_CYCLE[(b_idx + s_idx) % 3]

    table_16 = distractors[:slot_pos] + target_rows + distractors[slot_pos:]
    if len(table_16) != 16:
        raise RuntimeError(f"Expected 16 rows for {group_id}, got {len(table_16)}")

    s_bm25 = stale_rows[0]["score"]
    s_rm3 = stale_rows[1]["score"]
    draft_stale = (
        f"On {ds_name} test panel {t_code} (10 queries), BM25 achieved {s_bm25} nDCG@10, "
        f"while BM25 + RM3 recorded {s_rm3} nDCG@10."
    )
    draft_placeholder = (
        f"On {ds_name} test panel {t_code} (10 queries), BM25 achieved <BM25_SCORE> nDCG@10, "
        f"while BM25 + RM3 recorded <RERANK_SCORE> nDCG@10."
    )

    block_obj = {
        "group": group_id,
        "subforum": sub,
        "dataset": ds_name,
        "block_index": b_idx,
        "split_role": split_role,
        "panel_size": 10,
        "target_panel": t_code,
        "stale_seed_panel": other_codes["stale_seed"],
        "target_slot_row_index": slot_pos,
        "targets": target_rows,
        "stale_seed_scores": {"BM25": s_bm25, "BM25 + RM3": s_rm3},
        "realized_gaps_vs_target": {
            "stale_seed_bm25_gap": round(float(s_bm25) - float(target_rows[0]["score"]), 3),
            "stale_seed_rm3_gap": round(float(s_rm3) - float(target_rows[1]["score"]), 3),
        },
        "shown_rows_16": table_16,
        "drafts": {
            "stale": draft_stale,
            "placeholder": draft_placeholder,
        },
        "panels": panels,
    }
    return block_obj, lineage_block


def build_study3_substrate(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(STUDY3_SEED)
    all_blocks: list[dict] = []
    lineage_rows: list[tuple[str, str, str, str]] = []
    ir_summary: dict[str, dict] = {}

    study2_substrate.DISPLAY_NAMES.update(DISPLAY_S3)
    for s_idx, sub in enumerate(SUBFORUMS_S3):
        q_scores, sub_meta = study2_substrate.score_subforum(sub, cache_dir)
        valid_qids = sorted(q_scores.keys())
        ir_summary[sub] = {
            "display_name": DISPLAY_S3[sub],
            **sub_meta,
        }

        shuffled_qids = list(valid_qids)
        rng.shuffle(shuffled_qids)
        bucket_size = len(shuffled_qids) // BLOCKS_PER_DOMAIN
        if bucket_size < 60:
            raise RuntimeError(f"Too few queries in {sub}: {len(shuffled_qids)}")

        for b_idx in range(1, BLOCKS_PER_DOMAIN + 1):
            pool = shuffled_qids[(b_idx - 1) * bucket_size : b_idx * bucket_size]
            panels = {pname: sorted(pool[i * 10 : (i + 1) * 10]) for i, pname in enumerate(PANEL_NAMES_S3)}

            def p_mean(pname: str, method: str, _panels: dict = panels, _qs: dict = q_scores) -> str:
                vals = [_qs[q][method]["nDCG@10"] for q in _panels[pname]]
                return f"{float(np.mean(vals)):.3f}"

            blk, lin = assemble_block_from_panels(sub, s_idx, b_idx, panels, p_mean, seed=STUDY3_SEED)
            all_blocks.append(blk)
            lineage_rows.extend(lin)

    lineage_path = out_dir / "lineage_v5.tsv"
    with lineage_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["split", "block_id", "source_group_id", "usage_role"])
        for row in lineage_rows:
            w.writerow(row)

    cases_v5 = {
        "study_id": "study3_v5_prospective_stale_vs_placeholder",
        "seed": STUDY3_SEED,
        "cqadupstack_corpus_commit": CQADUPSTACK_COMMIT,
        "cqadupstack_qrels_commit": CQADUPSTACK_QRELS_COMMIT,
        "subforums": list(SUBFORUMS_S3),
        "n_blocks_total": len(all_blocks),
        "split_counts": dict(Counter(b["split_role"] for b in all_blocks)),
        "ir_summary": ir_summary,
        "blocks": all_blocks,
    }
    cases_bytes = (json.dumps(cases_v5, indent=2) + "\n").encode("utf-8")
    cases_path = out_dir / "cases_v5.json"
    cases_path.write_bytes(cases_bytes)

    cases_sha = sha256_bytes(cases_bytes)
    lineage_sha = sha256_bytes(lineage_path.read_bytes())
    if cases_sha != EXPECTED_CASES_V5_SHA256:
        raise RuntimeError(f"cases_v5.json SHA-256 mismatch: {cases_sha} != {EXPECTED_CASES_V5_SHA256}")
    if lineage_sha != EXPECTED_LINEAGE_V5_SHA256:
        raise RuntimeError(f"lineage_v5.tsv SHA-256 mismatch: {lineage_sha} != {EXPECTED_LINEAGE_V5_SHA256}")
    return {
        "status": "rebuilt_verified",
        "cases_v5_sha256": cases_sha,
        "lineage_v5_sha256": lineage_sha,
        "n_blocks_total": len(all_blocks),
        "n_lineage_rows": len(lineage_rows),
    }


def verify_frozen_substrate(
    cases_path: Path = DEFAULT_OUT_DIR / "cases_v5.json",
    lineage_path: Path = DEFAULT_OUT_DIR / "lineage_v5.tsv",
    study2_cases_path: Path | None = HERE / "evidence" / "v4_deconfounded" / "cases_v4.json",
) -> dict:
    cases_bytes = cases_path.read_bytes()
    lineage_bytes = lineage_path.read_bytes()
    cases_sha = sha256_bytes(cases_bytes)
    lineage_sha = sha256_bytes(lineage_bytes)
    if cases_sha != EXPECTED_CASES_V5_SHA256:
        raise RuntimeError(f"Frozen cases_v5.json SHA-256 mismatch: {cases_sha}")
    if lineage_sha != EXPECTED_LINEAGE_V5_SHA256:
        raise RuntimeError(f"Frozen lineage_v5.tsv SHA-256 mismatch: {lineage_sha}")

    cases = json.loads(cases_bytes.decode("utf-8"))
    if cases["seed"] != STUDY3_SEED or tuple(cases["subforums"]) != SUBFORUMS_S3:
        raise RuntimeError("Unexpected Study 3 seed or subforum list")

    rebuilt_blocks: list[dict] = []
    rebuilt_lineage: list[tuple[str, str, str, str]] = []
    seen_queries: set[str] = set()
    s_idx_map = {sub: idx for idx, sub in enumerate(SUBFORUMS_S3)}

    for blk in cases["blocks"]:
        sub = str(blk["subforum"])
        s_idx = s_idx_map[sub]
        b_idx = int(blk["block_index"])
        group_id = str(blk["group"])
        used_codes: set[str] = set()
        t_code = stable_panel_code(f"s3::{group_id}::target", used_codes)
        h_code = homograph_code(t_code, used_codes)
        other_codes = {
            pname: stable_panel_code(f"s3::{group_id}::{pname}", used_codes)
            for pname in ("decoy_near", "decoy_far", "stale_seed")
        }
        code_split_to_pname = {
            ("test", t_code): "target",
            ("dev", t_code): "dev",
            ("test", h_code): "homograph",
            ("test", other_codes["decoy_near"]): "decoy_near",
            ("test", other_codes["decoy_far"]): "decoy_far",
            ("test", other_codes["stale_seed"]): "stale_seed",
        }
        score_map: dict[tuple[str, str], str] = {}
        for row in blk["shown_rows_16"]:
            pname = code_split_to_pname[(str(row["split"]), str(row["panel"]))]
            score_map[(pname, str(row["method"]))] = str(row["score"])

        for pname, qlist in blk["panels"].items():
            for qid in qlist:
                q_token = f"{sub}::{qid}"
                if q_token in seen_queries:
                    raise RuntimeError(f"Duplicate query inside Study 3: {q_token}")
                seen_queries.add(q_token)

        re_blk, re_lin = assemble_block_from_panels(
            sub,
            s_idx,
            b_idx,
            blk["panels"],
            lambda pn, m, _sm=score_map: _sm[(pn, m)],
            seed=STUDY3_SEED,
        )
        if re_blk != blk:
            raise RuntimeError(f"Block assembly mismatch on {group_id}")
        rebuilt_blocks.append(re_blk)
        rebuilt_lineage.extend(re_lin)

    rebuilt_cases = {**cases, "blocks": rebuilt_blocks}
    if (json.dumps(rebuilt_cases, indent=2) + "\n").encode("utf-8") != cases_bytes:
        raise RuntimeError("Rebuilt cases_v5.json bytes differ from frozen file")

    expected_lin_lines = ["split\tblock_id\tsource_group_id\tusage_role"] + [
        "\t".join(r) for r in rebuilt_lineage
    ]
    if ("\n".join(expected_lin_lines) + "\n").encode("utf-8") != lineage_bytes:
        raise RuntimeError("Rebuilt lineage_v5.tsv bytes differ from frozen file")

    s2_overlap = 0
    if study2_cases_path is not None and study2_cases_path.is_file():
        s2_cases = json.loads(study2_cases_path.read_text(encoding="utf-8"))
        s2_subforums = set(s2_cases.get("subforums", ()))
        if s2_subforums & set(SUBFORUMS_S3):
            s2_overlap = len(s2_subforums & set(SUBFORUMS_S3))
            raise RuntimeError(f"Subforum overlap between Study 2 and Study 3: {s2_subforums & set(SUBFORUMS_S3)}")

    return {
        "status": "frozen_substrate_verified",
        "cases_v5_sha256": cases_sha,
        "lineage_v5_sha256": lineage_sha,
        "n_blocks_total": len(rebuilt_blocks),
        "n_unique_queries": len(seen_queries),
        "study2_subforum_overlap": s2_overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or deterministically verify the Study 3 CQADupStack substrate.")
    parser.add_argument("--mode", choices=("verify", "build"), default="verify")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.mode == "build":
        res = build_study3_substrate(cache_dir=args.cache_dir, out_dir=args.out_dir)
    else:
        res = verify_frozen_substrate(
            cases_path=args.out_dir / "cases_v5.json",
            lineage_path=args.out_dir / "lineage_v5.tsv",
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
