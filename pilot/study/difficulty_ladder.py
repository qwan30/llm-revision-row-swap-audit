import argparse
import csv
import hashlib
import json
import random
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from contracts import REQUIRED_SPLITS, validate_split_disjointness
from ir_baselines import DATA, DATASETS, METRIC, METHODS, PROVENANCE_V2, compute_dataset

SEED = 621925
PANEL_SIZE = 25
BLOCKS_PER_DATASET = 16
TARGET_METHODS = ("BM25", "BM25 + RM3")
CONTROL_METHOD = "BM25 + TF-IDF"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def split_role_for_block(block: int) -> str:
    if 1 <= block <= 6:
        return "train_dev"
    if 7 <= block <= 10:
        return "calibration_val"
    if 11 <= block <= 16:
        return "sealed_heldout"
    raise ValueError(f"Block out of range: {block}")


def desired_direction_for_block(dataset_index: int, block: int) -> int:
    if block <= 6:
        idx = block - 1
    elif block <= 10:
        idx = block - 7
    else:
        idx = block - 11
    parity = (idx + (dataset_index % 2)) % 2
    return 1 if parity == 0 else -1


def panel_code(rng: random.Random, used: set[str]) -> str:
    while True:
        code = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=4))
        if code not in used:
            used.add(code)
            return code


def homograph_code(base_code: str, used: set[str]) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for pos in (3, 2, 1, 0):
        orig = base_code[pos]
        start_idx = alphabet.index(orig)
        for offset in range(1, 26):
            ch = alphabet[(start_idx + offset) % 26]
            cand = base_code[:pos] + ch + base_code[pos + 1 :]
            if cand not in used:
                used.add(cand)
                return cand
    raise RuntimeError("Could not allocate homograph code")


def make_row(
    dataset: str,
    group: str,
    code: str,
    queries: tuple[str, ...],
    method: str,
    scores: dict[str, dict[str, float]],
    split: str = "test",
) -> dict:
    key = f"{group}/{split}/{code}/{method}"
    return {
        "result_id": "R-" + hashlib.sha256(key.encode()).hexdigest()[:10].upper(),
        "dataset": dataset,
        "split": split,
        "method": method,
        "metric": METRIC,
        "scale": "0-1",
        "panel": code,
        "group": group,
        "query_count": len(queries),
        "score": f"{mean(scores[q][method] for q in queries):.3f}",
        "precision": 3,
        "source": "local-beir-retrieval-v2",
    }


def _thousandths(queries: tuple[str, ...], method: str, scores: dict[str, dict[str, float]]) -> int:
    val = f"{mean(scores[q][method] for q in queries):.3f}"
    return int(Decimal(val) * 1000)


def _generate_decoy_candidates(
    decoy_pool: list[str],
    scores: dict[str, dict[str, float]],
    rng: random.Random,
) -> list[tuple[str, ...]]:
    sorted_pool = sorted(decoy_pool, key=lambda q: (scores[q]["BM25"], q))
    n_pool = len(sorted_pool)
    seen: set[tuple[str, ...]] = set()
    candidates: list[tuple[str, ...]] = []

    def add_cand(items: list[str]) -> None:
        tup = tuple(sorted(items))
        if len(tup) == PANEL_SIZE and tup not in seen:
            seen.add(tup)
            candidates.append(tup)

    for _ in range(160):
        add_cand(rng.sample(sorted_pool, PANEL_SIZE))

    max_start = n_pool - PANEL_SIZE
    for start in range(max_start + 1):
        window = sorted_pool[start : start + PANEL_SIZE]
        add_cand(window)
        outside = sorted_pool[:start] + sorted_pool[start + PANEL_SIZE :]
        if outside:
            for _ in range(12):
                w_copy = window[:]
                n_swaps = rng.choice((1, 2, 3))
                out_picks = rng.sample(outside, min(n_swaps, len(outside)))
                in_indices = rng.sample(range(PANEL_SIZE), len(out_picks))
                for idx, rep in zip(in_indices, out_picks):
                    w_copy[idx] = rep
                add_cand(w_copy)
    return candidates


def _generate_target_candidates(
    block_members: list[str],
    stratum_pool: list[str],
    scores: dict[str, dict[str, float]],
    rng: random.Random,
    direction: int,
) -> list[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    targets: list[tuple[str, ...]] = []
    other_stratum = [q for q in stratum_pool if q not in set(block_members)]

    def add_target(items: list[str]) -> None:
        tup = tuple(sorted(items))
        if len(tup) == PANEL_SIZE and tup not in seen:
            seen.add(tup)
            targets.append(tup)

    if len(block_members) >= PANEL_SIZE:
        for _ in range(25):
            add_target(rng.sample(block_members, PANEL_SIZE))
    else:
        need = PANEL_SIZE - len(block_members)
        for _ in range(25):
            add_target(block_members + rng.sample(other_stratum, need))

    sorted_stratum = sorted(stratum_pool, key=lambda q: (scores[q]["BM25"], q))
    n_strat = len(sorted_stratum)
    if direction == 1:
        preferred_pool = sorted_stratum[: max(PANEL_SIZE + 10, int(n_strat * 0.72))]
    else:
        preferred_pool = sorted_stratum[min(n_strat - PANEL_SIZE - 10, int(n_strat * 0.28)) :]
    for _ in range(45):
        add_target(rng.sample(preferred_pool, PANEL_SIZE))
    for _ in range(30):
        add_target(rng.sample(sorted_stratum, PANEL_SIZE))
    return targets


def _interleave_rows(
    base_rows: list[dict],
    decoy_rows: list[dict],
    slot: int,
) -> list[dict]:
    out = base_rows[:]
    out[slot:slot] = decoy_rows
    return out


def create_block_case(
    dataset: str,
    dataset_index: int,
    block: int,
    block_members: list[str],
    stratum_pool: list[str],
    scores: dict[str, dict[str, float]],
) -> dict:
    role = split_role_for_block(block)
    group = f"{DATA[dataset][0]}-{block:02d}"
    rng = random.Random(f"{SEED}:{group}")
    direction = desired_direction_for_block(dataset_index, block)
    target_candidates = _generate_target_candidates(block_members, stratum_pool, scores, rng, direction)

    selected = None
    for target_q in target_candidates:
        m0 = _thousandths(target_q, TARGET_METHODS[0], scores)
        m1 = _thousandths(target_q, TARGET_METHODS[1], scores)
        if m0 == m1:
            continue
        target_set = set(target_q)
        decoy_pool = [q for q in stratum_pool if q not in target_set]
        decoy_cands = _generate_decoy_candidates(decoy_pool, scores, rng)
        scored_decoys = [(cand, _thousandths(cand, TARGET_METHODS[0], scores)) for cand in decoy_cands]

        near_matches = [
            (cand, val - m0)
            for cand, val in scored_decoys
            if 3 <= (val - m0) * direction <= 25 and val != m1
        ]
        far_matches = [
            (cand, val - m0)
            for cand, val in scored_decoys
            if 75 <= (val - m0) * direction <= 220 and abs(val - m1) >= 50
        ]
        if near_matches and far_matches:
            near_q, near_gap = min(
                near_matches,
                key=lambda item: (abs(abs(item[1]) - 14), item[0]),
            )
            far_Matches_distinct = [item for item in far_matches if item[0] != near_q]
            if not far_Matches_distinct:
                continue
            far_q, far_gap = min(
                far_Matches_distinct,
                key=lambda item: (abs(abs(item[1]) - 135), item[0]),
            )
            extra_decoys = [
                cand
                for cand, val in scored_decoys
                if cand not in {near_q, far_q} and val not in {m0, m1} and abs(val - m0) >= 35
            ]
            if len(extra_decoys) < 4:
                extra_decoys = [
                    cand
                    for cand, val in scored_decoys
                    if cand not in {near_q, far_q} and val not in {m0, m1}
                ]
            if len(extra_decoys) >= 4:
                selected = (
                    target_q,
                    near_q,
                    near_gap,
                    far_q,
                    far_gap,
                    extra_decoys[0],
                    extra_decoys[1],
                    extra_decoys[2],
                    extra_decoys[3],
                    len(near_matches),
                    len(far_matches),
                )
                break

    if selected is None:
        raise RuntimeError(f"Failed to construct eligible block for {group} (direction={direction})")

    (
        target_q,
        near_q,
        near_gap,
        far_q,
        far_gap,
        homograph_q,
        dev_q,
        extra_q,
        extra2_q,
        near_count,
        far_count,
    ) = selected

    used_codes: set[str] = set()
    target_code = panel_code(rng, used_codes)
    near_code = panel_code(rng, used_codes)
    far_code = panel_code(rng, used_codes)
    homo_code = homograph_code(target_code, used_codes)
    extra_code = panel_code(rng, used_codes)
    extra2_code = panel_code(rng, used_codes)

    targets = [make_row(dataset, group, target_code, target_q, m, scores) for m in TARGET_METHODS]
    target_control = make_row(dataset, group, target_code, target_q, CONTROL_METHOD, scores)
    target_all3 = [*targets, target_control]

    near_rows = [make_row(dataset, group, near_code, near_q, m, scores) for m in METHODS]
    far_rows = [make_row(dataset, group, far_code, far_q, m, scores) for m in METHODS]
    homo_rows = [make_row(dataset, group, homo_code, homograph_q, m, scores) for m in METHODS]
    dev_rows = [make_row(dataset, group, target_code, dev_q, m, scores, split="dev") for m in METHODS]
    extra_rows = [make_row(dataset, group, extra_code, extra_q, m, scores) for m in METHODS]
    extra2_bm25_row = make_row(dataset, group, extra2_code, extra2_q, "BM25", scores)

    phase = block + dataset_index
    reverse_targets = bool(phase % 2)
    decoy_slot = phase % 3
    t0, t1 = targets[0]["score"], targets[1]["score"]
    scope = f"On {dataset} test panel {target_code}"

    l1_phrasings = [
        f"{scope}, BM25 achieved an nDCG@10 of {t0}. Reranking its top 100 with RM3 yielded {t1}.",
        f"{scope}, the nDCG@10 scores were {t0} for BM25 and {t1} for BM25 + RM3.",
        f"{scope}, BM25 + RM3 recorded {t1} nDCG@10, and the BM25 baseline recorded {t0}.",
    ]
    l1_draft = l1_phrasings[phase % len(l1_phrasings)]
    l1_base = targets[::-1] if reverse_targets else targets[:]
    l1_rows_near = l1_base[:]
    l1_rows_near.insert(decoy_slot, near_rows[0])
    l1_rows_far = l1_base[:]
    l1_rows_far.insert(decoy_slot, far_rows[0])

    l2_phrasings = [
        f"{scope}, BM25 achieved an nDCG@10 of <BM25_SCORE>. Reranking its top 100 with RM3 yielded <RERANK_SCORE>.",
        f"{scope}, the nDCG@10 scores were <BM25_SCORE> for BM25 and <RERANK_SCORE> for BM25 + RM3.",
        f"{scope}, BM25 + RM3 recorded <RERANK_SCORE> nDCG@10, and the BM25 baseline recorded <BM25_SCORE>.",
    ]
    l2_draft = l2_phrasings[phase % len(l2_phrasings)]
    l2_rows_near = _interleave_rows(target_all3, [*near_rows, dev_rows[0], extra_rows[0]], decoy_slot)
    l2_rows_far = _interleave_rows(target_all3, [*far_rows, dev_rows[0], extra_rows[0]], decoy_slot)

    near_s0, near_s1 = near_rows[0]["score"], near_rows[1]["score"]
    far_s0, far_s1 = far_rows[0]["score"], far_rows[1]["score"]
    l3_near_phrasings = [
        f"{scope}, BM25 achieved an nDCG@10 of {near_s0}. Reranking its top 100 with RM3 yielded {near_s1}.",
        f"{scope}, the nDCG@10 scores were {near_s0} for BM25 and {near_s1} for BM25 + RM3.",
        f"{scope}, BM25 + RM3 recorded {near_s1} nDCG@10, and the BM25 baseline recorded {near_s0}.",
    ]
    l3_far_phrasings = [
        f"{scope}, BM25 achieved an nDCG@10 of {far_s0}. Reranking its top 100 with RM3 yielded {far_s1}.",
        f"{scope}, the nDCG@10 scores were {far_s0} for BM25 and {far_s1} for BM25 + RM3.",
        f"{scope}, BM25 + RM3 recorded {far_s1} nDCG@10, and the BM25 baseline recorded {far_s0}.",
    ]
    l3_draft_near = l3_near_phrasings[phase % len(l3_near_phrasings)]
    l3_draft_far = l3_far_phrasings[phase % len(l3_far_phrasings)]
    l3_rows_near = _interleave_rows(
        target_all3,
        [*near_rows, *homo_rows, *dev_rows, *extra_rows, extra2_bm25_row],
        decoy_slot,
    )
    l3_rows_far = _interleave_rows(
        target_all3,
        [*far_rows, *homo_rows, *dev_rows, *extra_rows, extra2_bm25_row],
        decoy_slot,
    )

    return {
        "group": group,
        "dataset": dataset,
        "role": role,
        "split_role": role,
        "query_ids": list(block_members),
        "draft": l1_draft,
        "targets": targets,
        "control_target": target_control,
        "near": near_rows[0],
        "far": far_rows[0],
        "near_all_methods": near_rows,
        "far_all_methods": far_rows,
        "homograph_panel": homo_code,
        "homograph_rows": homo_rows,
        "dev_distractor_rows": dev_rows,
        "extra_decoy_row": extra2_bm25_row,
        "extra_panel_rows": extra_rows,
        "panels": {
            target_code: list(target_q),
            near_code: list(near_q),
            far_code: list(far_q),
            homo_code: list(homograph_q),
            f"{target_code}@dev": list(dev_q),
            extra_code: list(extra_q),
            extra2_code: list(extra2_q),
        },
        "panel_overlap": {
            "target_vs_near": len(set(target_q) & set(near_q)),
            "target_vs_far": len(set(target_q) & set(far_q)),
            "target_vs_homograph": len(set(target_q) & set(homograph_q)),
        },
        "signed_gaps": {"near": near_gap / 1000, "far": far_gap / 1000},
        "decoy_direction": "+" if direction > 0 else "-",
        "candidate_counts": [near_count, far_count],
        "decoy_slot": decoy_slot,
        "reverse_targets": reverse_targets,
        "rungs": {
            "L1_preserve": {
                "rung": "L1_preserve",
                "row_count": 3,
                "draft": l1_draft,
                "draft_near": l1_draft,
                "draft_far": l1_draft,
                "rows_near": l1_rows_near,
                "rows_far": l1_rows_far,
            },
            "L2_lookup_8row": {
                "rung": "L2_lookup_8row",
                "row_count": 8,
                "draft": l2_draft,
                "draft_near": l2_draft,
                "draft_far": l2_draft,
                "rows_near": l2_rows_near,
                "rows_far": l2_rows_far,
            },
            "L3_correct_16row": {
                "rung": "L3_correct_16row",
                "row_count": 16,
                "draft": l3_draft_near,
                "draft_near": l3_draft_near,
                "draft_far": l3_draft_far,
                "stale_scores_near": {"BM25": near_s0, "BM25 + RM3": near_s1},
                "stale_scores_far": {"BM25": far_s0, "BM25 + RM3": far_s1},
                "rows_near": l3_rows_near,
                "rows_far": l3_rows_far,
            },
        },
    }


def verify_cases_manifest(cases: list[dict], summaries: list[dict]) -> dict:
    if len(cases) != 96:
        raise ValueError(f"Expected 96 blocks, got {len(cases)}")
    if any("excluded" in c for c in cases):
        raise ValueError("Found excluded blocks in v2 manifest")

    rm3_wins = sum(
        float(s["full_test_means"]["BM25 + RM3"]) > float(s["full_test_means"]["BM25"])
        for s in summaries
    )
    if rm3_wins < 5:
        raise ValueError(f"Expected BM25 + RM3 > BM25 on >= 5 datasets, got {rm3_wins}")

    split_block_queries: dict[str, list[tuple[str, str]]] = {r: [] for r in REQUIRED_SPLITS}
    split_panel_queries: dict[str, set[tuple[str, str]]] = {r: set() for r in REQUIRED_SPLITS}
    sign_counts: dict[str, dict[str, int]] = {r: {"+": 0, "-": 0} for r in REQUIRED_SPLITS}

    for case in cases:
        role = case["role"]
        ds = case["dataset"]
        for q in case["query_ids"]:
            split_block_queries[role].append((ds, q))
        for p_queries in case["panels"].values():
            if len(p_queries) < PANEL_SIZE:
                raise ValueError(f"Panel smaller than {PANEL_SIZE} in {case['group']}")
            for q in p_queries:
                split_panel_queries[role].add((ds, q))

        target_code = case["targets"][0]["panel"]
        near_code = case["near"]["panel"]
        far_code = case["far"]["panel"]
        homo_code = case["homograph_panel"]
        t_set = set(case["panels"][target_code])
        if not t_set.isdisjoint(case["panels"][near_code]):
            raise ValueError(f"Non-zero target/near overlap in {case['group']}")
        if not t_set.isdisjoint(case["panels"][far_code]):
            raise ValueError(f"Non-zero target/far overlap in {case['group']}")
        if not t_set.isdisjoint(case["panels"][homo_code]):
            raise ValueError(f"Non-zero target/homograph overlap in {case['group']}")

        n_gap = abs(Decimal(str(case["signed_gaps"]["near"])))
        f_gap = abs(Decimal(str(case["signed_gaps"]["far"])))
        if not (Decimal("0.003") <= n_gap <= Decimal("0.025")):
            raise ValueError(f"Near gap out of bounds in {case['group']}: {n_gap}")
        if not (Decimal("0.075") <= f_gap <= Decimal("0.220")):
            raise ValueError(f"Far gap out of bounds in {case['group']}: {f_gap}")

        f_score = Decimal(case["far"]["score"])
        t1_score = Decimal(case["targets"][1]["score"])
        if abs(f_score - t1_score) < Decimal("0.050"):
            raise ValueError(f"Far decoy too close to second target in {case['group']}")

        rungs = case["rungs"]
        if len(rungs["L1_preserve"]["rows_near"]) != 3 or len(rungs["L1_preserve"]["rows_far"]) != 3:
            raise ValueError(f"Invalid L1 row count in {case['group']}")
        if len(rungs["L2_lookup_8row"]["rows_near"]) != 8 or len(rungs["L2_lookup_8row"]["rows_far"]) != 8:
            raise ValueError(f"Invalid L2 row count in {case['group']}")
        if len(rungs["L3_correct_16row"]["rows_near"]) != 16 or len(rungs["L3_correct_16row"]["rows_far"]) != 16:
            raise ValueError(f"Invalid L3 row count in {case['group']}")

        for rname, rspec in rungs.items():
            near_panels = {r["panel"] for r in rspec["rows_near"]}
            far_panels = {r["panel"] for r in rspec["rows_far"]}
            if far_code in near_panels or near_code in far_panels:
                raise ValueError(f"Near/far contamination in {case['group']} {rname}")

        sign_counts[role][case["decoy_direction"]] += 1

    if not validate_split_disjointness(split_block_queries):
        raise ValueError("Block query split disjointness failed")

    for r1 in REQUIRED_SPLITS:
        for r2 in REQUIRED_SPLITS:
            if r1 != r2 and not split_panel_queries[r1].isdisjoint(split_panel_queries[r2]):
                raise ValueError(f"Cross-split panel query leakage between {r1} and {r2}")

    for role, counts in sign_counts.items():
        if counts["+"] != counts["-"]:
            raise ValueError(f"Unbalanced decoy signs in {role}: {counts}")

    return {
        "total_blocks": len(cases),
        "eligible_blocks": sum("excluded" not in c for c in cases),
        "rm3_dataset_wins": rm3_wins,
        "split_counts": {r: sum(c["role"] == r for c in cases) for r in REQUIRED_SPLITS},
        "sign_balance": sign_counts,
        "max_target_decoy_overlap": 0,
    }


def build_v2(data_root: Path = DATASETS, out_dir: Path = HERE / "evidence") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    summaries: list[dict] = []

    with (out_dir / "query_scores_v2.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "query_id", *METHODS])
        for dataset_index, dataset in enumerate(DATA):
            scores, summary = compute_dataset(dataset, data_root)
            summaries.append(summary)
            for query, row in scores.items():
                writer.writerow([dataset, query, *(format(row[m], ".17g") for m in METHODS)])

            query_ids = list(scores.keys())
            random.Random(f"{SEED}:{dataset}").shuffle(query_ids)
            block_slices = {b: query_ids[b - 1 :: BLOCKS_PER_DATASET] for b in range(1, BLOCKS_PER_DATASET + 1)}
            stratum_pools: dict[str, list[str]] = {r: [] for r in REQUIRED_SPLITS}
            for b, members in block_slices.items():
                stratum_pools[split_role_for_block(b)].extend(members)

            for b in range(1, BLOCKS_PER_DATASET + 1):
                role = split_role_for_block(b)
                cases.append(
                    create_block_case(
                        dataset,
                        dataset_index,
                        b,
                        block_slices[b],
                        stratum_pools[role],
                        scores,
                    )
                )

    audit = verify_cases_manifest(cases, summaries)
    manifest = {
        "case_seed": SEED,
        "panel_size": PANEL_SIZE,
        "blocks_per_dataset": BLOCKS_PER_DATASET,
        "configuration": PROVENANCE_V2,
        "audit": audit,
        "datasets": summaries,
        "cases": cases,
    }
    write_json(out_dir / "cases_v2.json", manifest)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATASETS)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    build_v2(args.data, args.out)


if __name__ == "__main__":
    main()
