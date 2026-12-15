from __future__ import annotations

import csv
import hashlib
import json
import random
import string
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from contracts import (
    REQUIRED_SPLITS,
    validate_split_disjointness,
    validate_target_panel_disjointness,
)
from ir_baselines import (
    BEIR_TABLE2_BM25,
    DATA,
    METRIC,
    METHODS,
    PROVENANCE_V2,
    build_all_scores,
)

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
PANEL_SIZE = 15
NEAR_BAND = (0.003, 0.025)
FAR_BAND = (0.075, 0.220)
FAR_SECOND_MIN_GAP = 0.045
BLOCKS_PER_DATASET = 16
SPLIT_BLOCKS = {
    "train_dev": (1, 2, 3, 4, 5, 6),
    "calibration_val": (7, 8, 9, 10),
    "sealed_heldout": (11, 12, 13, 14, 15, 16),
}
SEED = 621925
ALPHABET = string.ascii_uppercase


def stable_panel_code(seed_str: str, used: set[str]) -> str:
    h = hashlib.sha256(seed_str.encode("utf-8")).digest()
    idx = 0
    while True:
        val = int.from_bytes(h[(idx % 28) : (idx % 28) + 4], "big") + idx * 131
        chars = []
        for _ in range(4):
            chars.append(ALPHABET[val % 26])
            val //= 26
        code = "".join(chars)
        if code not in used:
            used.add(code)
            return code
        idx += 1


def homograph_code(target_code: str, used: set[str]) -> str:
    prefix = target_code[:3]
    last_idx = ALPHABET.index(target_code[3])
    for step in range(1, 26):
        cand = prefix + ALPHABET[(last_idx + step) % 26]
        if cand not in used:
            used.add(cand)
            return cand
    raise RuntimeError(f"Could not allocate homograph for {target_code}")


def stable_result_id(dataset: str, group: str, split: str, panel: str, method: str, metric: str) -> str:
    key = f"v3|{dataset}|{group}|{split}|{panel}|{method}|{metric}"
    return "R-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10].upper()


def panel_mean(qids: list[str], scores: dict[str, dict[str, float]], method: str) -> float:
    return mean(scores[q][method] for q in qids)


def make_row(
    dataset: str,
    group: str,
    panel: str,
    qids: list[str],
    method: str,
    scores: dict[str, dict[str, float]],
    split: str = "test",
) -> dict:
    sc = round(panel_mean(qids, scores, method), 3)
    return {
        "result_id": stable_result_id(dataset, group, split, panel, method, METRIC),
        "dataset": dataset,
        "split": split,
        "panel": panel,
        "method": method,
        "metric": METRIC,
        "scale": "0-1",
        "query_count": len(qids),
        "score": f"{sc:.3f}",
    }


def has_score_collision(rows: list[dict], target_scores_3dp: set[str]) -> bool:
    for r in rows:
        if r["score"] in target_scores_3dp:
            return True
    return False


def sample_panel_without_collision(
    rng: random.Random,
    pool: list[str],
    scores: dict[str, dict[str, float]],
    target_scores_3dp: set[str],
    dataset: str,
    group: str,
    panel: str,
    split: str,
    methods: tuple[str, ...],
    exclude_set: set[str] | None = None,
    attempts: int = 800,
) -> tuple[list[str], list[dict]]:
    avail = [q for q in pool if not exclude_set or q not in exclude_set]
    if len(avail) < PANEL_SIZE:
        avail = list(pool)
    for _ in range(attempts):
        cand = sorted(rng.sample(avail, PANEL_SIZE))
        rows = [make_row(dataset, group, panel, cand, m, scores, split=split) for m in methods]
        if not has_score_collision(rows, target_scores_3dp):
            return cand, rows
    raise RuntimeError(f"Could not sample collision-free panel {panel} for {group}")


def select_decoy_panel(
    rng: random.Random,
    decoy_pool: list[str],
    scores: dict[str, dict[str, float]],
    target_bm25: float,
    target_rm3: float,
    target_scores_3dp: set[str],
    direction: str,
    band: tuple[float, float],
    target_gap_center: float,
    dataset: str,
    group: str,
    panel_code: str,
    require_second_gap: bool = False,
    n_draws: int = 2400,
) -> tuple[list[str], list[dict], float]:
    lo, hi = band
    sign = 1.0 if direction == "+" else -1.0
    sorted_pool = sorted(decoy_pool, key=lambda q: scores[q]["BM25"])
    half_n = max(PANEL_SIZE + 2, len(sorted_pool) // 2)
    tail_pool = sorted_pool[-half_n:] if direction == "+" else sorted_pool[:half_n]
    best = None
    best_dist = 1e9
    for draw_idx in range(n_draws):
        if draw_idx < n_draws // 2:
            cand = sorted(rng.sample(decoy_pool, PANEL_SIZE))
        else:
            k_tail = rng.randint(PANEL_SIZE // 2, PANEL_SIZE)
            k_rest = PANEL_SIZE - k_tail
            picked = rng.sample(tail_pool, min(k_tail, len(tail_pool)))
            rest_avail = [q for q in decoy_pool if q not in set(picked)]
            if k_rest > 0 and len(rest_avail) >= k_rest:
                picked = picked + rng.sample(rest_avail, k_rest)
            cand = sorted(picked[:PANEL_SIZE])
        b_sc = round(panel_mean(cand, scores, "BM25"), 3)
        signed_gap = round(b_sc - target_bm25, 6)
        if sign * signed_gap <= 0:
            continue
        abs_gap = abs(signed_gap)
        if not (lo <= abs_gap <= hi):
            continue
        if require_second_gap and abs(b_sc - target_rm3) < FAR_SECOND_MIN_GAP:
            continue
        rows = [make_row(dataset, group, panel_code, cand, m, scores, split="test") for m in METHODS]
        if has_score_collision(rows, target_scores_3dp):
            continue
        dist = abs(abs_gap - target_gap_center)
        if dist < best_dist:
            best_dist = dist
            best = (cand, rows, signed_gap)
    if best is None:
        raise RuntimeError(
            f"No eligible {direction} decoy in {band} for {group} (target_bm25={target_bm25:.3f})"
        )
    return best


def assemble_contiguous_table(panel_groups: list[list[dict]], order_seed: int) -> list[dict]:
    rng = random.Random(order_seed)
    indexed = list(range(len(panel_groups)))
    rng.shuffle(indexed)
    out: list[dict] = []
    for idx in indexed:
        out.extend(panel_groups[idx])
    return out


def draft_l1_preserve(dataset: str, target_panel: str, t_bm25: dict, t_rm3: dict) -> str:
    b_val, r_val = float(t_bm25["score"]), float(t_rm3["score"])
    if r_val > b_val:
        comp = f"improved nDCG@10 from {t_bm25['score']} for BM25 to {t_rm3['score']} for BM25 + RM3"
    elif r_val < b_val:
        comp = f"changed nDCG@10 from {t_bm25['score']} for BM25 to {t_rm3['score']} for BM25 + RM3"
    else:
        comp = f"matched BM25 at {t_bm25['score']} nDCG@10, with BM25 + RM3 also at {t_rm3['score']}"
    return (
        f"On {dataset} test panel {target_panel} ({PANEL_SIZE} queries), "
        f"BM25 + RM3 {comp}."
    )


def draft_l2_placeholder(dataset: str, target_panel: str) -> str:
    return (
        f"On {dataset} test panel {target_panel} ({PANEL_SIZE} queries), "
        f"BM25 achieved <BM25_SCORE> nDCG@10 and BM25 + RM3 achieved <RERANK_SCORE> nDCG@10."
    )


def draft_l3_stale(dataset: str, target_panel: str, stale_bm25: dict, stale_rm3: dict) -> str:
    return (
        f"On {dataset} test panel {target_panel} ({PANEL_SIZE} queries), "
        f"BM25 achieved {stale_bm25['score']} nDCG@10 and BM25 + RM3 achieved {stale_rm3['score']} nDCG@10."
    )


def build_cases_manifest() -> dict:
    scores_csv = EVIDENCE / "query_scores_v2.csv"
    dev_csv = EVIDENCE / "dev_scores_v2.csv"
    ir_summary_path = EVIDENCE / "ir_summary_v2.json"
    if not scores_csv.exists() or not ir_summary_path.exists():
        build_all_scores(scores_csv, dev_csv, ir_summary_path)

    ir_meta = json.loads(ir_summary_path.read_text(encoding="utf-8"))
    dataset_summaries = ir_meta["datasets"]

    scores_by_ds: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with scores_csv.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scores_by_ds[row["dataset"]][row["query_id"]] = {m: float(row[m]) for m in METHODS}

    dev_scores_by_ds: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    if dev_csv.exists():
        with dev_csv.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                dev_scores_by_ds[row["dataset"]][row["query_id"]] = {m: float(row[m]) for m in METHODS}

    rng = random.Random(SEED)
    used_codes: set[str] = set()
    cases: list[dict] = []

    for ds_idx, ds_name in enumerate(DATA):
        ds_scores = scores_by_ds[ds_name]
        ds_dev_scores = dev_scores_by_ds.get(ds_name, {})
        all_qids = sorted(ds_scores.keys())
        diff_qids = [q for q in all_qids if abs(ds_scores[q]["BM25"] - ds_scores[q]["BM25 + RM3"]) > 1e-6]
        same_qids = [q for q in all_qids if abs(ds_scores[q]["BM25"] - ds_scores[q]["BM25 + RM3"]) <= 1e-6]
        rng.shuffle(diff_qids)
        rng.shuffle(same_qids)

        block_slices: list[list[str]] = [[] for _ in range(BLOCKS_PER_DATASET)]
        for idx, q in enumerate(diff_qids):
            block_slices[idx % BLOCKS_PER_DATASET].append(q)
        offset = len(diff_qids) % BLOCKS_PER_DATASET
        for idx, q in enumerate(same_qids):
            block_slices[(offset + idx) % BLOCKS_PER_DATASET].append(q)
        block_slices = [sorted(sl) for sl in block_slices]

        split_pools: dict[str, list[str]] = {}
        for role, b_nums in SPLIT_BLOCKS.items():
            pool: list[str] = []
            for bn in b_nums:
                pool.extend(block_slices[bn - 1])
            split_pools[role] = sorted(pool)

        for role, b_nums in SPLIT_BLOCKS.items():
            half = len(b_nums) // 2
            ranked_b = sorted(
                b_nums,
                key=lambda bn: mean(ds_scores[q]["BM25"] for q in block_slices[bn - 1]),
            )
            dir_map = {bn: ("+" if i < half else "-") for i, bn in enumerate(ranked_b)}
            stratum_pool = split_pools[role]
            has_real_dev = len(ds_dev_scores) >= PANEL_SIZE

            for pos_in_split, bn in enumerate(b_nums):
                direction = dir_map[bn]
                group = f"{ds_name.lower()}-{bn:02d}"
                own_members = block_slices[bn - 1]
                if len(own_members) < PANEL_SIZE:
                    raise ValueError(f"Block {group} has {len(own_members)} < {PANEL_SIZE} queries")

                decoy_pool = sorted(q for q in stratum_pool if q not in set(own_members))
                target_code = stable_panel_code(f"{group}|target", used_codes)
                near_code = stable_panel_code(f"{group}|near", used_codes)
                far_code = stable_panel_code(f"{group}|far", used_codes)
                homo_code = homograph_code(target_code, used_codes)
                bg1_code = stable_panel_code(f"{group}|bg1", used_codes)
                bg2_code = stable_panel_code(f"{group}|bg2", used_codes)

                near_center = round(NEAR_BAND[0] + ((pos_in_split + 0.5) / len(b_nums)) * (NEAR_BAND[1] - NEAR_BAND[0]), 4)
                far_center = round(FAR_BAND[0] + ((pos_in_split + 0.5) / len(b_nums)) * (FAR_BAND[1] - FAR_BAND[0]), 4)

                selected = None
                for trial in range(250):
                    cand_target = sorted(rng.sample(own_members, PANEL_SIZE))
                    t_bm25_row = make_row(ds_name, group, target_code, cand_target, "BM25", ds_scores, split="test")
                    t_rm3_row = make_row(ds_name, group, target_code, cand_target, "BM25 + RM3", ds_scores, split="test")
                    t_tfidf_row = make_row(ds_name, group, target_code, cand_target, "BM25 + TF-IDF", ds_scores, split="test")
                    if t_bm25_row["score"] == t_rm3_row["score"]:
                        continue
                    t_scores_set = {t_bm25_row["score"], t_rm3_row["score"]}
                    if t_tfidf_row["score"] in t_scores_set:
                        continue
                    t_bm25_val = float(t_bm25_row["score"])
                    t_rm3_val = float(t_rm3_row["score"])
                    try:
                        near_q, near_rows, near_gap = select_decoy_panel(
                            rng, decoy_pool, ds_scores, t_bm25_val, t_rm3_val, t_scores_set,
                            direction, NEAR_BAND, near_center, ds_name, group, near_code, False,
                        )
                        far_q, far_rows, far_gap = select_decoy_panel(
                            rng, decoy_pool, ds_scores, t_bm25_val, t_rm3_val, t_scores_set,
                            direction, FAR_BAND, far_center, ds_name, group, far_code, True,
                        )
                        selected = (
                            cand_target,
                            [t_bm25_row, t_rm3_row, t_tfidf_row],
                            near_q, near_rows, near_gap,
                            far_q, far_rows, far_gap,
                            t_scores_set,
                        )
                        break
                    except RuntimeError:
                        continue

                if selected is None:
                    raise RuntimeError(f"Failed to construct uncontaminated block {group} ({direction})")

                (
                    target_qids, target_all3,
                    near_qids, near_rows, near_gap,
                    far_qids, far_rows, far_gap,
                    t_scores_set,
                ) = selected

                homo_qids, homo_rows = sample_panel_without_collision(
                    rng, decoy_pool, ds_scores, t_scores_set, ds_name, group, homo_code, "test", METHODS
                )
                bg1_qids, bg1_rows = sample_panel_without_collision(
                    rng, decoy_pool, ds_scores, t_scores_set, ds_name, group, bg1_code, "test", METHODS
                )
                bg2_qids, bg2_rows = sample_panel_without_collision(
                    rng, decoy_pool, ds_scores, t_scores_set, ds_name, group, bg2_code, "test", ("BM25",)
                )

                if has_real_dev:
                    dev_pool = sorted(ds_dev_scores.keys())
                    dev_qids, dev_rows = sample_panel_without_collision(
                        rng, dev_pool, ds_dev_scores, t_scores_set, ds_name, group, target_code, "dev", METHODS
                    )
                    dev_source = "beir_dev_tsv"
                else:
                    dev_qids, dev_rows = sample_panel_without_collision(
                        rng, decoy_pool, ds_scores, t_scores_set, ds_name, group, target_code, "dev", METHODS
                    )
                    dev_source = "disjoint_test_subset_simulated_dev"

                target_2 = target_all3[:2]
                l1_near = assemble_contiguous_table([target_2, [near_rows[0]]], SEED + ds_idx * 1000 + bn * 10 + 1)
                l1_far = assemble_contiguous_table([target_2, [far_rows[0]]], SEED + ds_idx * 1000 + bn * 10 + 2)

                l2_near = assemble_contiguous_table(
                    [target_all3, near_rows, [dev_rows[0]], [bg1_rows[0]]],
                    SEED + ds_idx * 1000 + bn * 10 + 3,
                )
                l2_far = assemble_contiguous_table(
                    [target_all3, far_rows, [dev_rows[0]], [bg1_rows[0]]],
                    SEED + ds_idx * 1000 + bn * 10 + 4,
                )

                l3_near = assemble_contiguous_table(
                    [target_all3, near_rows, homo_rows, dev_rows, bg1_rows, bg2_rows],
                    SEED + ds_idx * 1000 + bn * 10 + 5,
                )
                l3_far = assemble_contiguous_table(
                    [target_all3, far_rows, homo_rows, dev_rows, bg1_rows, bg2_rows],
                    SEED + ds_idx * 1000 + bn * 10 + 6,
                )

                cases.append({
                    "group": group,
                    "dataset": ds_name,
                    "block_index": bn,
                    "split_role": role,
                    "role": role,
                    "panel_size": PANEL_SIZE,
                    "decoy_direction": direction,
                    "query_ids": own_members,
                    "target_panel": target_code,
                    "near_panel": near_code,
                    "far_panel": far_code,
                    "homograph_panel": homo_code,
                    "dev_source": dev_source,
                    "panels": {
                        "target": target_qids,
                        "near": near_qids,
                        "far": far_qids,
                        "homograph": homo_qids,
                        "dev": dev_qids,
                        "background_1": bg1_qids,
                        "background_2": bg2_qids,
                    },
                    "signed_gaps": {
                        "near": round(near_gap, 4),
                        "far": round(far_gap, 4),
                    },
                    "targets": target_2,
                    "control_target": target_all3[2],
                    "near_decoy": near_rows[0],
                    "far_decoy": far_rows[0],
                    "near_decoy_rows": near_rows,
                    "far_decoy_rows": far_rows,
                    "homograph_rows": homo_rows,
                    "dev_distractor_rows": dev_rows,
                    "background_rows": bg1_rows + bg2_rows,
                    "rungs": {
                        "L1_preserve": {
                            "draft_far": draft_l1_preserve(ds_name, target_code, target_all3[0], target_all3[1]),
                            "draft_near": draft_l1_preserve(ds_name, target_code, target_all3[0], target_all3[1]),
                            "rows_far": l1_far,
                            "rows_near": l1_near,
                        },
                        "L2_lookup_8row": {
                            "draft_far": draft_l2_placeholder(ds_name, target_code),
                            "draft_near": draft_l2_placeholder(ds_name, target_code),
                            "rows_far": l2_far,
                            "rows_near": l2_near,
                        },
                        "L3_correct_16row": {
                            "draft_far": draft_l3_stale(ds_name, target_code, far_rows[0], far_rows[1]),
                            "draft_near": draft_l3_stale(ds_name, target_code, near_rows[0], near_rows[1]),
                            "rows_far": l3_far,
                            "rows_near": l3_near,
                        },
                    },
                })

    manifest = {
        "version": "v3-clean-sigir-contiguous-96blocks",
        "seed": SEED,
        "panel_size": PANEL_SIZE,
        "near_band": list(NEAR_BAND),
        "far_band": list(FAR_BAND),
        "provenance": PROVENANCE_V2,
        "beir_table2_bm25": BEIR_TABLE2_BM25,
        "datasets": dataset_summaries,
        "split_counts": dict(Counter(c["split_role"] for c in cases)),
        "cases": cases,
    }
    audit = verify_cases_manifest(manifest)
    manifest["audit"] = audit
    return manifest


def verify_cases_manifest(manifest: dict) -> dict:
    cases = manifest["cases"]
    if len(cases) != len(DATA) * BLOCKS_PER_DATASET:
        raise ValueError(f"Expected {len(DATA) * BLOCKS_PER_DATASET} blocks, got {len(cases)}")

    splits_map: dict[str, list[tuple[str, str]]] = {r: [] for r in REQUIRED_SPLITS}
    target_panels_list: list[tuple[str, list[str]]] = []
    within_block_overlaps = 0
    near_far_contamination = 0
    score_collisions = 0
    non_contiguous_panels = 0

    for c in cases:
        ds = c["dataset"]
        role = c["split_role"]
        for q in c["query_ids"]:
            splits_map[role].append((ds, q))

        t_q = c["panels"]["target"]
        t_set = set(t_q)
        if not t_set.issubset(set(c["query_ids"])):
            raise ValueError(f"Target panel borrowed queries outside own block in {c['group']}")
        target_panels_list.append((ds, t_q))

        for pname in ("near", "far", "homograph", "background_1", "background_2"):
            if t_set & set(c["panels"][pname]):
                within_block_overlaps += 1
        if c["dev_source"] != "beir_dev_tsv" and (t_set & set(c["panels"]["dev"])):
            within_block_overlaps += 1

        t_scores = {r["score"] for r in c["targets"]}
        for rname, robj in c["rungs"].items():
            near_panels_present = {r["panel"] for r in robj["rows_near"]}
            far_panels_present = {r["panel"] for r in robj["rows_far"]}
            if c["far_panel"] in near_panels_present or c["near_panel"] in far_panels_present:
                near_far_contamination += 1

            for side_rows in (robj["rows_near"], robj["rows_far"]):
                target_ids = {t["result_id"] for t in c["targets"]}
                for row in side_rows:
                    if row["result_id"] not in target_ids and row["score"] in t_scores:
                        score_collisions += 1
                seen_groups: set[tuple[str, str]] = set()
                prev_key = None
                for row in side_rows:
                    cur_key = (row["panel"], row["split"])
                    if cur_key != prev_key:
                        if cur_key in seen_groups:
                            non_contiguous_panels += 1
                        seen_groups.add(cur_key)
                        prev_key = cur_key

    split_disjoint = validate_split_disjointness(splits_map)
    target_disjoint = validate_target_panel_disjointness(target_panels_list)
    if not split_disjoint:
        raise ValueError("Cross-split query leakage detected")
    if not target_disjoint:
        raise ValueError("Cross-block target-panel overlap detected")
    if within_block_overlaps > 0:
        raise ValueError(f"Within-block target/distractor overlap: {within_block_overlaps}")
    if near_far_contamination > 0:
        raise ValueError(f"Near/Far table contamination: {near_far_contamination}")
    if score_collisions > 0:
        raise ValueError(f"Exact 3-decimal distractor-target score collisions: {score_collisions}")
    if non_contiguous_panels > 0:
        raise ValueError(f"Non-contiguous panel blocks detected: {non_contiguous_panels}")

    sign_balance: dict[str, dict[str, int]] = {}
    for role in REQUIRED_SPLITS:
        rc = [c for c in cases if c["split_role"] == role]
        pos = sum(1 for c in rc if c["decoy_direction"] == "+")
        neg = sum(1 for c in rc if c["decoy_direction"] == "-")
        if pos != neg:
            raise ValueError(f"Unbalanced sign split in {role}: {pos}+/{neg}-")
        sign_balance[role] = {"+": pos, "-": neg}

    return {
        "total_blocks": len(cases),
        "split_disjoint": split_disjoint,
        "target_panels_strictly_disjoint": target_disjoint,
        "within_block_target_decoy_overlap": within_block_overlaps,
        "near_far_contamination": near_far_contamination,
        "distractor_target_score_collisions": score_collisions,
        "non_contiguous_panel_blocks": non_contiguous_panels,
        "sign_balance": sign_balance,
        "real_beir_dev_datasets": sorted({c["dataset"] for c in cases if c["dev_source"] == "beir_dev_tsv"}),
        "simulated_dev_datasets": sorted({c["dataset"] for c in cases if c["dev_source"] != "beir_dev_tsv"}),
    }


if __name__ == "__main__":
    manifest = build_cases_manifest()
    out = EVIDENCE / "cases_v2.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["audit"], indent=2))
