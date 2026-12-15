"""Post-hoc mechanistic audit for SciGen, Study 3C, and Phi-4-Mini quantization control (v6.1)."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
UPGRADE = HERE.parent
STUDY = UPGRADE.parent
OUTPUT_PATH = HERE / "mechanistic_results_v6.json"

Q4_MODELS = ("llama3.1-8b", "mistral-7b", "phi4-mini", "qwen2.5-7b")
SCIGEN_ARMS = ("direct_stale", "mask_then_revise", "regenerate_from_table")
Q8_SCIGEN_ARMS = ("direct_stale", "mask_then_revise")
STUDY3C_ARMS = ("present", "absent")
SUBFORUMS = ("english", "gaming")

BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261204


class InputTracker:
    """Read study-relative files while binding every read path to its SHA-256 digest."""

    def __init__(self, root: Path = STUDY) -> None:
        self.root = root
        self.hashes: dict[str, str] = {}

    def record(self, path: Path) -> str:
        rel = path.resolve().relative_to(self.root.resolve()).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        existing = self.hashes.get(rel)
        if existing is not None and existing != digest:
            raise ValueError(f"Input file changed during audit: {rel}")
        self.hashes[rel] = digest
        return digest

    def read_json(self, rel: str) -> Any:
        path = self.root / rel
        self.record(path)
        return json.loads(path.read_bytes())

    def load_module(self, name: str, rel: str):
        path = self.root / rel
        self.record(path)
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from {rel}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def exact_signflip_p_ints(int_diffs: list[int]) -> float:
    dist: dict[int, int] = {0: 1}
    for x in int_diffs:
        nxt: Counter[int] = Counter()
        for k, n in dist.items():
            nxt[k + x] += n
            nxt[k - x] += n
        dist = nxt
    obs = abs(sum(int_diffs))
    return float(sum(n for v, n in dist.items() if abs(v) >= obs) / (2 ** len(int_diffs)))


def exact_signflip_p_fractions(frac_diffs: list[Fraction]) -> float:
    lcm = 1
    for fr in frac_diffs:
        lcm = math.lcm(lcm, fr.denominator)
    return exact_signflip_p_ints([int(fr * lcm) for fr in frac_diffs])


def paired_t_summary(diffs: np.ndarray) -> tuple[float, list[float], float]:
    avg = float(diffs.mean())
    if len(diffs) > 1 and float(np.std(diffs, ddof=1)) > 0.0:
        se = float(stats.sem(diffs))
        ci = [float(x) for x in stats.t.interval(0.95, len(diffs) - 1, loc=avg, scale=se)]
        tp = float(stats.ttest_1samp(diffs, 0.0).pvalue)
    else:
        ci = [avg, avg]
        tp = 1.0
    return avg, ci, tp


def paired_bootstrap_ci(diffs: np.ndarray, seed: int = BOOTSTRAP_SEED, draws: int = BOOTSTRAP_DRAWS) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(draws, len(diffs)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def extract_background_numbers(case: dict[str, Any], sg_scorer) -> list[tuple[str, int, int, Decimal]]:
    draft = case["human_draft"]
    spans = case["spans"]
    out: list[tuple[str, int, int, Decimal]] = []
    for m in sg_scorer.NUMBER_RE.finditer(draft):
        s, e = m.span()
        if any(not (e <= sp[0] or s >= sp[1]) for sp in spans):
            continue
        dec = sg_scorer._to_decimal(m.group(0))
        if dec is not None:
            out.append((m.group(0), s, e, dec))
    return out


def _bg_contrast_from_counts(
    bg_blocks: list[dict[str, Any]],
    bg_by_block: dict[str, list[Decimal]],
    kept_grid: dict[tuple[str, str, str], int],
    models: tuple[str, ...],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    n_models = len(models)
    block_a_pcts: list[float] = []
    block_b_pcts: list[float] = []
    block_frac_diffs: list[Fraction] = []
    block_count_diffs: list[int] = []

    for c in bg_blocks:
        blk = c["block"]
        n_bg = len(bg_by_block[blk])
        sum_a = sum(kept_grid[blk, m, arm_a] for m in models)
        sum_b = sum(kept_grid[blk, m, arm_b] for m in models)
        block_a_pcts.append(100.0 * sum_a / (n_models * n_bg))
        block_b_pcts.append(100.0 * sum_b / (n_models * n_bg))
        block_frac_diffs.append(Fraction(sum_a - sum_b, n_models * n_bg))
        block_count_diffs.append(sum_a - sum_b)

    diffs_arr = np.array(block_a_pcts, dtype=float) - np.array(block_b_pcts, dtype=float)
    avg, ci, tp = paired_t_summary(diffs_arr)
    boot = paired_bootstrap_ci(diffs_arr)
    signflip_p = exact_signflip_p_fractions(block_frac_diffs)

    total_bg = sum(len(bg_by_block[c["block"]]) for c in bg_blocks) * n_models
    pool_a = sum(kept_grid[c["block"], m, arm_a] for c in bg_blocks for m in models)
    pool_b = sum(kept_grid[c["block"], m, arm_b] for c in bg_blocks for m in models)
    pool_a_pct = 100.0 * pool_a / total_bg
    pool_b_pct = 100.0 * pool_b / total_bg

    per_model: dict[str, Any] = {}
    for m in models:
        m_a_pcts = [100.0 * kept_grid[c["block"], m, arm_a] / len(bg_by_block[c["block"]]) for c in bg_blocks]
        m_b_pcts = [100.0 * kept_grid[c["block"], m, arm_b] / len(bg_by_block[c["block"]]) for c in bg_blocks]
        m_fracs = [
            Fraction(kept_grid[c["block"], m, arm_a] - kept_grid[c["block"], m, arm_b], len(bg_by_block[c["block"]]))
            for c in bg_blocks
        ]
        m_arr = np.array(m_a_pcts, dtype=float) - np.array(m_b_pcts, dtype=float)
        m_avg, m_ci, m_tp = paired_t_summary(m_arr)
        m_tot = sum(len(bg_by_block[c["block"]]) for c in bg_blocks)
        m_pa = sum(kept_grid[c["block"], m, arm_a] for c in bg_blocks)
        m_pb = sum(kept_grid[c["block"], m, arm_b] for c in bg_blocks)
        per_model[m] = {
            "arm_a_block_mean_pct": float(np.mean(m_a_pcts)),
            "arm_b_block_mean_pct": float(np.mean(m_b_pcts)),
            "difference_pp": m_avg,
            "paired_t95_pp": m_ci,
            "block_t_p": m_tp,
            "exact_block_signflip_p": exact_signflip_p_fractions(m_fracs),
            "full_pool_arm_a_kept": int(m_pa),
            "full_pool_arm_b_kept": int(m_pb),
            "full_pool_total": int(m_tot),
            "full_pool_difference_pp": float(100.0 * (m_pa - m_pb) / m_tot),
        }

    return {
        "arms": [arm_a, arm_b],
        "n_blocks_with_bg": len(bg_blocks),
        "df": len(bg_blocks) - 1,
        "arm_a_block_mean_pct": float(np.mean(block_a_pcts)),
        "arm_b_block_mean_pct": float(np.mean(block_b_pcts)),
        "difference_pp": avg,
        "paired_t95_pp": ci,
        "block_t_p": tp,
        "block_bootstrap95_pp": boot,
        "exact_block_signflip_p": signflip_p,
        "full_pool_ratio": {
            "arm_a_kept": int(pool_a),
            "arm_b_kept": int(pool_b),
            "bg_total_count": int(total_bg),
            "arm_a_pct": float(pool_a_pct),
            "arm_b_pct": float(pool_b_pct),
            "difference_pp": float(pool_a_pct - pool_b_pct),
            "exact_pooled_count_signflip_p": exact_signflip_p_ints(block_count_diffs),
        },
        "per_model": per_model,
    }


def _summarize_scigen_arm(
    cases: list[dict[str, Any]],
    bg_by_block: dict[str, list[Decimal]],
    scores_grid: dict[tuple[str, str, str], dict[str, Any]],
    kept_grid: dict[tuple[str, str, str], int],
    models: tuple[str, ...],
    arm: str,
) -> dict[str, Any]:
    bg_blocks = [c for c in cases if bg_by_block[c["block"]]]
    bg_total_per_model = sum(len(bg_by_block[c["block"]]) for c in cases)

    def _agg(sub_models: tuple[str, ...]) -> dict[str, Any]:
        rows = [scores_grid[c["block"], m, arm] for m in sub_models for c in cases]
        bg_kept = sum(kept_grid[c["block"], m, arm] for m in sub_models for c in cases)
        bg_total = bg_total_per_model * len(sub_models)
        block_bg_pcts = [
            100.0 * sum(kept_grid[c["block"], m, arm] for m in sub_models) / (len(sub_models) * len(bg_by_block[c["block"]]))
            for c in bg_blocks
        ]
        both_rec = sum(1 for r in rows if r["target_recovered"] == 2)
        both_ord = sum(1 for r in rows if r["target_recovered"] == 2 and r["order_preserved"] == 1)
        clean_both = sum(1 for r in rows if r["clean_both_recovered"] == 1)
        clean_ord = sum(1 for r in rows if r["clean_both_recovered"] == 1 and r["order_preserved"] == 1)
        reversals = [
            {"block": c["block"], "model": m, "target_values": list(c["target_values"])}
            for m in sub_models
            for c in cases
            if scores_grid[c["block"], m, arm]["target_recovered"] == 2
            and scores_grid[c["block"], m, arm]["order_preserved"] == 0
        ]
        return {
            "passages": len(rows),
            "bg_kept_count": int(bg_kept),
            "bg_total_count": int(bg_total),
            "bg_kept_pct": float(100.0 * bg_kept / bg_total),
            "bg_block_mean_pct": float(np.mean(block_bg_pcts)),
            "both_recovered_count": int(both_rec),
            "both_ordered_count": int(both_ord),
            "order_reversals_count": int(both_rec - both_ord),
            "order_preserved_given_both_pct": float(100.0 * both_ord / both_rec) if both_rec else 0.0,
            "clean_both_recovered_count": int(clean_both),
            "clean_both_recovered_pct": float(100.0 * clean_both / len(rows)),
            "clean_and_ordered_count": int(clean_ord),
            "clean_and_ordered_pct": float(100.0 * clean_ord / len(rows)),
            "target_recovered_count": int(sum(r["target_recovered"] for r in rows)),
            "target_recovered_pct": float(np.mean([r["target_recovered"] * 50.0 for r in rows])),
            "stale_retained_count": int(sum(r["stale_retained"] for r in rows)),
            "stale_retained_pct": float(np.mean([r["stale_retained"] * 50.0 for r in rows])),
            "masked_rouge_l": float(np.mean([r["masked_rouge_l"] for r in rows])),
            "reversal_cases": reversals,
        }

    summary = _agg(models)
    if len(models) > 1:
        summary["by_model"] = {m: _agg((m,)) for m in models}
    return summary


def compute_m1_and_m2(tracker: InputTracker) -> tuple[dict[str, Any], dict[str, Any]]:
    sg_scorer = tracker.load_module("scigen_scorer_v6", "tmlr_upgrade/external_prose/scorer.py")
    all_cases = tracker.read_json("tmlr_upgrade/external_prose/cases.json")
    sg_result = tracker.read_json("tmlr_upgrade/external_prose/result.json")
    cases = sorted((c for c in all_cases if c["split"] == "sealed_heldout"), key=lambda x: x["block"])
    if len(cases) != 30:
        raise ValueError(f"Expected 30 held-out SciGen cases, got {len(cases)}")

    bg_raw_by_block = {c["block"]: extract_background_numbers(c, sg_scorer) for c in cases}
    bg_by_block = {blk: [x[3] for x in items] for blk, items in bg_raw_by_block.items()}
    bg_blocks = [c for c in cases if bg_by_block[c["block"]]]

    scores_grid: dict[tuple[str, str, str], dict[str, Any]] = {}
    kept_grid: dict[tuple[str, str, str], int] = {}

    for m in Q4_MODELS:
        records = tracker.read_json(f"tmlr_upgrade/external_prose/outputs_{m}.json")
        by_key = {r["job_key"]: r["revision"] for r in records}
        for c in cases:
            blk = c["block"]
            bg_decs = bg_by_block[blk]
            for arm in SCIGEN_ARMS:
                rev = by_key[f"{blk}/{arm}"]
                scores_grid[blk, m, arm] = sg_scorer.score_revision(c, rev)
                _, rev_decs = sg_scorer.extract_numbers(rev)
                kept_grid[blk, m, arm] = sum(1 for d in bg_decs if d in rev_decs)

    arms_summary = {
        arm: _summarize_scigen_arm(cases, bg_by_block, scores_grid, kept_grid, Q4_MODELS, arm)
        for arm in SCIGEN_ARMS
    }

    for arm in SCIGEN_ARMS:
        expected_arm = sg_result["arm_summary"][arm]
        got = arms_summary[arm]
        if (
            got["target_recovered_count"] != expected_arm["target_recovered_count"]
            or got["stale_retained_count"] != expected_arm["stale_retained_count"]
            or got["clean_both_recovered_count"] != expected_arm["clean_both_recovered_count"]
            or abs(got["masked_rouge_l"] - expected_arm["masked_rouge_l"]) > 1e-12
        ):
            raise ValueError(f"SciGen arm summary disagrees with result.json for {arm}")

    q8_records = tracker.read_json("tmlr_upgrade/frontier_v2/outputs_phi4-mini-q8.json")
    q8_by_key = {r["job_key"]: r["revision"] for r in q8_records if r["job_key"].startswith("scigen/")}
    if len(q8_by_key) != 60:
        raise ValueError(f"Expected 60 Q8 SciGen records, got {len(q8_by_key)}")
    q8_scores: dict[tuple[str, str, str], dict[str, Any]] = {}
    q8_kept: dict[tuple[str, str, str], int] = {}
    for c in cases:
        blk = c["block"]
        bg_decs = bg_by_block[blk]
        for arm in Q8_SCIGEN_ARMS:
            rev = q8_by_key[f"scigen/{blk}/{arm}"]
            q8_scores[blk, "phi4-mini-q8", arm] = sg_scorer.score_revision(c, rev)
            _, rev_decs = sg_scorer.extract_numbers(rev)
            q8_kept[blk, "phi4-mini-q8", arm] = sum(1 for d in bg_decs if d in rev_decs)

    q8_arms = {
        arm: _summarize_scigen_arm(cases, bg_by_block, q8_scores, q8_kept, ("phi4-mini-q8",), arm)
        for arm in Q8_SCIGEN_ARMS
    }
    q8_bg_contrast = _bg_contrast_from_counts(
        bg_blocks, bg_by_block, q8_kept, ("phi4-mini-q8",), "mask_then_revise", "direct_stale"
    )

    bg_contrasts = {
        "mask_vs_regen": _bg_contrast_from_counts(
            bg_blocks, bg_by_block, kept_grid, Q4_MODELS, "mask_then_revise", "regenerate_from_table"
        ),
        "mask_vs_direct": _bg_contrast_from_counts(
            bg_blocks, bg_by_block, kept_grid, Q4_MODELS, "mask_then_revise", "direct_stale"
        ),
    }

    lomo_specs = (
        ("stale_retained_pp", lambda b, m, a: scores_grid[b, m, a]["stale_retained"] * 50.0, cases),
        ("target_recovered_pp", lambda b, m, a: scores_grid[b, m, a]["target_recovered"] * 50.0, cases),
        ("clean_both_recovered_pp", lambda b, m, a: scores_grid[b, m, a]["clean_both_recovered"] * 100.0, cases),
        ("bg_kept_block_mean_pp", lambda b, m, a: 100.0 * kept_grid[b, m, a] / len(bg_by_block[b]), bg_blocks),
        ("masked_rouge_l", lambda b, m, a: scores_grid[b, m, a]["masked_rouge_l"], cases),
    )

    def _lomo_contrast(arm_a: str, arm_b: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for out_key, fn, unit_cases in lomo_specs:
            diff_mat = np.array(
                [[fn(c["block"], m, arm_a) - fn(c["block"], m, arm_b) for m in Q4_MODELS] for c in unit_cases],
                dtype=float,
            )
            per_m = {m: float(diff_mat[:, i].mean()) for i, m in enumerate(Q4_MODELS)}
            drop = {m: float(np.delete(diff_mat, i, axis=1).mean()) for i, m in enumerate(Q4_MODELS)}
            out[out_key] = {
                "all_4_q4": float(diff_mat.mean()),
                "mistral_only": per_m["mistral-7b"],
                "excl_mistral_3_q4": drop["mistral-7b"],
                "per_model": per_m,
                "drop_model": drop,
            }
        bg_tot_m = sum(len(bg_by_block[c["block"]]) for c in cases)
        bg_diff_counts = {
            m: sum(kept_grid[c["block"], m, arm_a] - kept_grid[c["block"], m, arm_b] for c in cases)
            for m in Q4_MODELS
        }
        per_m_bg = {m: float(100.0 * bg_diff_counts[m] / bg_tot_m) for m in Q4_MODELS}
        drop_bg = {
            m: float(100.0 * sum(bg_diff_counts[x] for x in Q4_MODELS if x != m) / (bg_tot_m * (len(Q4_MODELS) - 1)))
            for m in Q4_MODELS
        }
        out["bg_kept_pooled_pp"] = {
            "all_4_q4": float(100.0 * sum(bg_diff_counts.values()) / (bg_tot_m * len(Q4_MODELS))),
            "mistral_only": per_m_bg["mistral-7b"],
            "excl_mistral_3_q4": drop_bg["mistral-7b"],
            "per_model": per_m_bg,
            "drop_model": drop_bg,
        }
        return {
            k: out[k]
            for k in (
                "stale_retained_pp",
                "target_recovered_pp",
                "clean_both_recovered_pp",
                "bg_kept_pooled_pp",
                "bg_kept_block_mean_pp",
                "masked_rouge_l",
            )
        }

    arm_mean_metrics = (
        ("stale_retained_pp", "stale_retained_pct"),
        ("target_recovered_pp", "target_recovered_pct"),
        ("clean_both_recovered_pp", "clean_both_recovered_pct"),
        ("bg_kept_pooled_pp", "bg_kept_pct"),
        ("bg_kept_block_mean_pp", "bg_block_mean_pct"),
        ("masked_rouge_l", "masked_rouge_l"),
    )
    lomo_section = {
        "mask_vs_direct": _lomo_contrast("mask_then_revise", "direct_stale"),
        "mask_vs_regen": _lomo_contrast("mask_then_revise", "regenerate_from_table"),
        "arm_means_mistral_vs_other3": {
            arm: {
                out_key: {
                    "all_4_q4": float(arms_summary[arm][src_key]),
                    "mistral_only": float(arms_summary[arm]["by_model"]["mistral-7b"][src_key]),
                    "excl_mistral_3_q4": float(
                        np.mean([arms_summary[arm]["by_model"][m][src_key] for m in Q4_MODELS if m != "mistral-7b"])
                    ),
                }
                for out_key, src_key in arm_mean_metrics
            }
            for arm in SCIGEN_ARMS
        },
    }

    for contrast_key, lomo_key, src_key in (
        ("mask_vs_stale__stale_retained_pp", "mask_vs_direct", "stale_retained_pp"),
        ("mask_vs_stale__target_recovered_pp", "mask_vs_direct", "target_recovered_pp"),
        ("mask_vs_stale__masked_rouge_l", "mask_vs_direct", "masked_rouge_l"),
        ("mask_vs_regen__masked_rouge_l", "mask_vs_regen", "masked_rouge_l"),
    ):
        for m, expected_v in sg_result["contrasts"][contrast_key]["leave_one_model_out"].items():
            got_v = lomo_section[lomo_key][src_key]["drop_model"][m]
            if abs(got_v - expected_v) > 1e-12:
                raise ValueError(f"LOMO mismatch vs result.json for {contrast_key}/{m}")

    m1 = {
        "analysis_status": "exploratory_post_hoc",
        "split": "sealed_heldout",
        "blocks_total": len(cases),
        "blocks_with_bg": len(bg_blocks),
        "blocks_without_bg": len(cases) - len(bg_blocks),
        "bg_occurrences_per_model": sum(len(v) for v in bg_by_block.values()),
        "bg_occurrences_q4_pool": sum(len(v) for v in bg_by_block.values()) * len(Q4_MODELS),
        "q4_models": list(Q4_MODELS),
        "arms": arms_summary,
        "phi4_mini_q8": {
            "model": "phi4-mini-q8",
            "arms": q8_arms,
            "bg_contrast_mask_vs_direct": q8_bg_contrast,
        },
        "bg_contrasts_q4": bg_contrasts,
        "leave_one_model_out": lomo_section,
    }

    planted_caught = 0
    planted_total = 0
    bg_false_masked = 0
    bg_total = 0
    blocks_all_caught = 0
    blocks_false_masked = 0
    by_block_m2: list[dict[str, Any]] = []

    for c in cases:
        t_idx = c["target_row_index"]
        target_row_decs: set[Decimal] = set()
        for cell in c["rows"][t_idx]:
            _, decs = sg_scorer.extract_numbers(str(cell))
            target_row_decs |= decs
        other_row_decs: set[Decimal] = set()
        for idx, row in enumerate(c["rows"]):
            if idx == t_idx:
                continue
            for cell in row:
                _, decs = sg_scorer.extract_numbers(str(cell))
                other_row_decs |= decs
        other_row_decs -= target_row_decs

        b_stale_total = len(c["stale_values"])
        b_stale_caught = sum(1 for v in c["stale_values"] if Decimal(v) in other_row_decs)
        planted_total += b_stale_total
        planted_caught += b_stale_caught
        if b_stale_caught == b_stale_total:
            blocks_all_caught += 1

        bg_items = bg_raw_by_block[c["block"]]
        matched_bg = [raw for raw, _, _, dec in bg_items if dec in other_row_decs]
        b_bg_total = len(bg_items)
        b_bg_fm = len(matched_bg)
        bg_total += b_bg_total
        bg_false_masked += b_bg_fm
        if b_bg_fm > 0:
            blocks_false_masked += 1

        by_block_m2.append(
            {
                "block": c["block"],
                "planted_stale_caught": int(b_stale_caught),
                "planted_stale_total": int(b_stale_total),
                "legitimate_bg_false_masked": int(b_bg_fm),
                "legitimate_bg_total": int(b_bg_total),
                "false_masked_values": matched_bg,
            }
        )

    m2 = {
        "analysis_status": "exploratory_post_hoc",
        "split": "sealed_heldout",
        "rule": "Mask numeric draft tokens matching other_row_decs = {nums in rows != target_row_index} - target_row_decs",
        "blocks_total": len(cases),
        "blocks_with_bg": len(bg_blocks),
        "planted_stale_caught": int(planted_caught),
        "planted_stale_total": int(planted_total),
        "planted_stale_caught_pct": float(100.0 * planted_caught / planted_total),
        "blocks_all_stale_caught": int(blocks_all_caught),
        "legitimate_bg_false_masked": int(bg_false_masked),
        "legitimate_bg_total": int(bg_total),
        "legitimate_bg_false_masked_pct": float(100.0 * bg_false_masked / bg_total),
        "blocks_with_false_masked_bg": int(blocks_false_masked),
        "blocks_with_false_masked_bg_pct_of_bg_blocks": float(100.0 * blocks_false_masked / len(bg_blocks)),
        "blocks_with_false_masked_bg_pct_of_all_blocks": float(100.0 * blocks_false_masked / len(cases)),
        "by_block": by_block_m2,
    }
    return m1, m2


def _study3c_paired_summary(rows: list[dict[str, Any]], outcome: str, denominator: int) -> dict[str, Any]:
    grid = {(r["block"], r["model"], r["arm"]): int(r[outcome]) for r in rows}
    models = sorted({r["model"] for r in rows})
    blocks = sorted({r["block"] for r in rows})
    mat_p = np.array([[grid[b, m, "present"] for m in models] for b in blocks], dtype=float)
    mat_a = np.array([[grid[b, m, "absent"] for m in models] for b in blocks], dtype=float)
    diff = mat_p - mat_a
    block_changes = diff.mean(axis=1) * 100.0 / denominator
    avg, ci, tp = paired_t_summary(block_changes)
    boot = paired_bootstrap_ci(block_changes)
    flip_p = exact_signflip_p_ints([int(round(v)) for v in diff.sum(axis=1).tolist()])

    per_model: dict[str, Any] = {}
    lomo: dict[str, float] = {}
    for i, m in enumerate(models):
        m_p = mat_p[:, i]
        m_a = mat_a[:, i]
        m_d = (m_p - m_a) * 100.0 / denominator
        m_avg, m_ci, m_tp = paired_t_summary(m_d)
        m_flip = exact_signflip_p_ints([int(round(v)) for v in (m_p - m_a).tolist()])
        opp = len(blocks) * denominator
        per_model[m] = {
            "present_count": int(round(m_p.sum())),
            "absent_count": int(round(m_a.sum())),
            "opportunities_per_arm": int(opp),
            "present_pct": float(m_p.sum() * 100.0 / opp),
            "absent_pct": float(m_a.sum() * 100.0 / opp),
            "difference_pp": m_avg,
            "paired_t95_pp": m_ci,
            "block_t_p": m_tp,
            "exact_block_signflip_p": m_flip,
        }
        lomo[m] = float(np.delete(diff, i, axis=1).mean() * 100.0 / denominator)

    opp_total = len(blocks) * len(models) * denominator
    c_p = int(round(mat_p.sum()))
    c_a = int(round(mat_a.sum()))
    return {
        "counts": {"present": c_p, "absent": c_a},
        "opportunities_per_arm": int(opp_total),
        "present_pct": float(c_p * 100.0 / opp_total),
        "absent_pct": float(c_a * 100.0 / opp_total),
        "difference_pp": avg,
        "paired_t95_pp": ci,
        "block_bootstrap95_pp": boot,
        "block_t_p": tp,
        "exact_block_signflip_p": flip_p,
        "df": len(blocks) - 1,
        "per_model": per_model,
        "leave_one_model_out_pp": lomo,
    }


def _assert_study3c_match(label: str, got: dict[str, Any], expected: dict[str, Any]) -> None:
    if (
        got["counts"] != expected["counts"]
        or got["opportunities_per_arm"] != expected["opportunities_per_arm"]
        or abs(got["difference_pp"] - expected["difference_pp"]) > 1e-12
        or abs(got["exact_block_signflip_p"] - expected["exact_block_signflip_p"]) > 1e-12
    ):
        raise ValueError(f"Study 3C re-scoring disagrees with result.json on {label}")


def compute_m3(
    tracker: InputTracker,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]], Any]:
    s3c_scorer = tracker.load_module("study3c_scorer_v6", "tmlr_upgrade/study3c/scorer.py")
    s3c_cases_raw = tracker.read_json("tmlr_upgrade/study3c/cases.json")
    s3c_result = tracker.read_json("tmlr_upgrade/study3c/result.json")
    cases = {c["block"]: c for c in s3c_cases_raw if c["split"] == "sealed_heldout"}
    if len(cases) != 30:
        raise ValueError(f"Expected 30 held-out Study 3C blocks, got {len(cases)}")

    rows: list[dict[str, Any]] = []
    phi4_q4_scores: dict[tuple[str, str], dict[str, Any]] = {}
    for m in Q4_MODELS:
        records = tracker.read_json(f"tmlr_upgrade/study3c/outputs_{m}.json")
        by_key = {r["job_key"]: r["revision"] for r in records}
        for blk, c in sorted(cases.items()):
            for arm in STUDY3C_ARMS:
                sc = s3c_scorer.score_revision(c, by_key[f"{blk}/{arm}"])
                if m == "phi4-mini":
                    phi4_q4_scores[blk, arm] = sc
                rows.append({"block": blk, "subforum": c["subforum"], "model": m, "arm": arm, **sc})

    endpoints = {
        "primary_target_slot_stale": _study3c_paired_summary(rows, "target_slot_stale", 2),
        "secondary_exact_stale_anywhere": _study3c_paired_summary(rows, "exact_stale_anywhere", 2),
        "diagnostic_other_panel_stale_slots": _study3c_paired_summary(rows, "other_panel_stale_slots", 2),
        "secondary_target_correct": _study3c_paired_summary(rows, "target_correct", 2),
        "secondary_other_panel_mention": _study3c_paired_summary(rows, "other_panel_mention", 1),
    }
    for ep_name, ep_val in endpoints.items():
        _assert_study3c_match(ep_name, ep_val, s3c_result["endpoints"][ep_name])

    subforum_stratification: dict[str, Any] = {}
    for sub in SUBFORUMS:
        sub_rows = [r for r in rows if r["subforum"] == sub]
        sub_blocks = sorted({r["block"] for r in sub_rows})
        if len(sub_blocks) != 15:
            raise ValueError(f"Expected 15 blocks for subforum {sub}, got {len(sub_blocks)}")
        ep_primary = _study3c_paired_summary(sub_rows, "target_slot_stale", 2)
        ep_anywhere = _study3c_paired_summary(sub_rows, "exact_stale_anywhere", 2)
        ep_spill = _study3c_paired_summary(sub_rows, "other_panel_stale_slots", 2)
        _assert_study3c_match(f"{sub}/target_slot_stale", ep_primary, s3c_result["by_subforum"][sub]["target_slot_stale"])
        _assert_study3c_match(f"{sub}/exact_stale_anywhere", ep_anywhere, s3c_result["by_subforum"][sub]["exact_stale_anywhere"])
        subforum_stratification[sub] = {
            "blocks": len(sub_blocks),
            "opportunities_per_arm": len(sub_blocks) * len(Q4_MODELS) * 2,
            "primary_target_slot_stale": ep_primary,
            "secondary_exact_stale_anywhere": ep_anywhere,
            "diagnostic_other_panel_stale_slots": ep_spill,
        }

    by_arm_totals = {
        arm: {
            k: int(sum(r[k] for r in rows if r["arm"] == arm))
            for k in (
                "target_slot_stale",
                "exact_stale_anywhere",
                "other_panel_stale_slots",
                "missing_or_unknown_stale_slots",
                "opposite_method_target_stale",
                "other_panel_mention",
                "distractor_panel_mention",
                "target_correct",
                "unresolved_slots",
                "contradictory_slots",
            )
        }
        for arm in STUDY3C_ARMS
    }
    for arm in STUDY3C_ARMS:
        for k, v in by_arm_totals[arm].items():
            if v != s3c_result["diagnostics"]["by_arm_totals"][arm][k]:
                raise ValueError(f"Study 3C diagnostic total mismatch for {arm}/{k}")

    p_tot = by_arm_totals["present"]
    a_tot = by_arm_totals["absent"]
    decomposition = {
        "opportunities_per_arm": 240,
        "exact_stale_anywhere_present": p_tot["exact_stale_anywhere"],
        "exact_stale_anywhere_absent": a_tot["exact_stale_anywhere"],
        "exact_stale_anywhere_diff_slots": p_tot["exact_stale_anywhere"] - a_tot["exact_stale_anywhere"],
        "exact_stale_anywhere_diff_pp": endpoints["secondary_exact_stale_anywhere"]["difference_pp"],
        "target_slot_stale_present": p_tot["target_slot_stale"],
        "target_slot_stale_absent": a_tot["target_slot_stale"],
        "target_slot_stale_diff_slots": p_tot["target_slot_stale"] - a_tot["target_slot_stale"],
        "target_slot_stale_diff_pp": endpoints["primary_target_slot_stale"]["difference_pp"],
        "other_panel_stale_slots_present": p_tot["other_panel_stale_slots"],
        "other_panel_stale_slots_absent": a_tot["other_panel_stale_slots"],
        "other_panel_stale_slots_diff_slots": p_tot["other_panel_stale_slots"] - a_tot["other_panel_stale_slots"],
        "other_panel_stale_slots_diff_pp": endpoints["diagnostic_other_panel_stale_slots"]["difference_pp"],
        "missing_or_unknown_stale_slots_present": p_tot["missing_or_unknown_stale_slots"],
        "missing_or_unknown_stale_slots_absent": a_tot["missing_or_unknown_stale_slots"],
        "opposite_method_target_stale_present": p_tot["opposite_method_target_stale"],
        "opposite_method_target_stale_absent": a_tot["opposite_method_target_stale"],
        "per_model_spillover": endpoints["diagnostic_other_panel_stale_slots"]["per_model"],
    }

    m3 = {
        "analysis_status": "exploratory_post_hoc",
        "blocks_total": len(cases),
        "q4_models": list(Q4_MODELS),
        "study3c_result_matched": True,
        "endpoints": endpoints,
        "overwrite_vs_spillover_decomposition": decomposition,
        "subforum_stratification": subforum_stratification,
    }
    return m3, cases, phi4_q4_scores, s3c_scorer


def _pct_to_exact_count(pct: float, denom: int) -> int:
    count = int(round(pct * denom / 100.0))
    if abs(count * 100.0 / denom - pct) > 1e-9:
        raise ValueError(f"Percentage {pct} does not correspond to an integer count over {denom}")
    return count


def compute_m4(
    tracker: InputTracker,
    s3c_cases: dict[str, dict[str, Any]],
    phi4_q4_scores: dict[tuple[str, str], dict[str, Any]],
    s3c_scorer: Any,
    m1: dict[str, Any],
) -> dict[str, Any]:
    qc = tracker.read_json("tmlr_upgrade/frontier_v2/quantization_control_result.json")
    q8_records = tracker.read_json("tmlr_upgrade/frontier_v2/outputs_phi4-mini-q8.json")
    q8_s3c = {r["job_key"]: r["revision"] for r in q8_records if r["job_key"].startswith("study3c/")}
    if len(q8_s3c) != 60:
        raise ValueError(f"Expected 60 Q8 Study 3C records, got {len(q8_s3c)}")

    q4 = qc["phi4_mini_q4_k_m"]
    q8 = qc["phi4_mini_q8_0"]
    paired = qc["paired_q8_minus_q4"]

    q8_scores: dict[tuple[str, str], dict[str, Any]] = {}
    did_ints: list[int] = []
    for blk, c in sorted(s3c_cases.items()):
        for arm in STUDY3C_ARMS:
            q8_scores[blk, arm] = s3c_scorer.score_revision(c, q8_s3c[f"study3c/{blk}/{arm}"])
        q4_diff = phi4_q4_scores[blk, "present"]["target_slot_stale"] - phi4_q4_scores[blk, "absent"]["target_slot_stale"]
        q8_diff = q8_scores[blk, "present"]["target_slot_stale"] - q8_scores[blk, "absent"]["target_slot_stale"]
        did_ints.append(q8_diff - q4_diff)

    q4_pres = sum(phi4_q4_scores[blk, "present"]["target_slot_stale"] for blk in s3c_cases)
    q4_abs = sum(phi4_q4_scores[blk, "absent"]["target_slot_stale"] for blk in s3c_cases)
    q8_pres = sum(q8_scores[blk, "present"]["target_slot_stale"] for blk in s3c_cases)
    q8_abs = sum(q8_scores[blk, "absent"]["target_slot_stale"] for blk in s3c_cases)

    if (
        q4_pres != _pct_to_exact_count(q4["study3c"]["target_slot_stale_pp"]["present_mean"], 60)
        or q4_abs != _pct_to_exact_count(q4["study3c"]["target_slot_stale_pp"]["absent_mean"], 60)
        or q8_pres != _pct_to_exact_count(q8["study3c"]["target_slot_stale_pp"]["present_mean"], 60)
        or q8_abs != _pct_to_exact_count(q8["study3c"]["target_slot_stale_pp"]["absent_mean"], 60)
    ):
        raise ValueError("Phi-4-Mini Study 3C re-scored counts disagree with quantization_control_result.json")

    did_arr = np.array(did_ints, dtype=float) * 50.0
    did_avg, did_ci, did_tp = paired_t_summary(did_arr)
    did_boot = paired_bootstrap_ci(did_arr)
    did_flip = exact_signflip_p_ints(did_ints)

    q4_s3c_ts = q4["study3c"]["target_slot_stale_pp"]
    q8_s3c_ts = q8["study3c"]["target_slot_stale_pp"]
    q4_s3c_tc = q4["study3c"]["target_correct_pp"]
    q8_s3c_tc = q8["study3c"]["target_correct_pp"]
    p_abs = paired["study3c__absent__target_slot_stale_pp"]
    p_pres = paired["study3c__present__target_slot_stale_pp"]

    q4_w1_err = q4["wave1"]["target_error_pp"]
    q8_w1_err = q8["wave1"]["target_error_pp"]
    q4_w1_seed = q4["wave1"]["stale_seed_pp"]
    q8_w1_seed = q8["wave1"]["stale_seed_pp"]

    return {
        "analysis_status": "exploratory_post_hoc",
        "model_family": "phi4-mini",
        "blocks": 30,
        "opportunities_per_arm": 60,
        "study3c": {
            "absent_arm": {
                "q4_k_m_count": int(q4_abs),
                "q4_k_m_pct": float(p_abs["q4_k_m_mean"]),
                "q8_0_count": int(q8_abs),
                "q8_0_pct": float(p_abs["q8_0_mean"]),
                "q8_minus_q4_count": int(q8_abs - q4_abs),
                "q8_minus_q4_pp": float(p_abs["q8_minus_q4_pp"]),
                "paired_t95_pp": [float(x) for x in p_abs["paired_t95_pp"]],
                "exact_signflip_p": float(p_abs["exact_signflip_p"]),
            },
            "present_arm": {
                "q4_k_m_count": int(q4_pres),
                "q4_k_m_pct": float(p_pres["q4_k_m_mean"]),
                "q8_0_count": int(q8_pres),
                "q8_0_pct": float(p_pres["q8_0_mean"]),
                "q8_minus_q4_count": int(q8_pres - q4_pres),
                "q8_minus_q4_pp": float(p_pres["q8_minus_q4_pp"]),
                "paired_t95_pp": [float(x) for x in p_pres["paired_t95_pp"]],
                "exact_signflip_p": float(p_pres["exact_signflip_p"]),
            },
            "pure_table_corroboration_contrast": {
                "q4_k_m": {
                    "present_count": int(q4_pres),
                    "absent_count": int(q4_abs),
                    "present_pct": float(q4_s3c_ts["present_mean"]),
                    "absent_pct": float(q4_s3c_ts["absent_mean"]),
                    "difference_pp": float(q4_s3c_ts["difference"]),
                    "paired_t95_pp": [float(x) for x in q4_s3c_ts["paired_t95"]],
                    "block_t_p": float(q4_s3c_ts["block_t_p"]),
                    "exact_signflip_p": float(q4_s3c_ts["exact_signflip_p"]),
                    "corroborated_excess_share_of_present_pct": float(100.0 * (q4_pres - q4_abs) / q4_pres),
                },
                "q8_0": {
                    "present_count": int(q8_pres),
                    "absent_count": int(q8_abs),
                    "present_pct": float(q8_s3c_ts["present_mean"]),
                    "absent_pct": float(q8_s3c_ts["absent_mean"]),
                    "difference_pp": float(q8_s3c_ts["difference"]),
                    "paired_t95_pp": [float(x) for x in q8_s3c_ts["paired_t95"]],
                    "block_t_p": float(q8_s3c_ts["block_t_p"]),
                    "exact_signflip_p": float(q8_s3c_ts["exact_signflip_p"]),
                    "corroborated_excess_share_of_present_pct": float(100.0 * (q8_pres - q8_abs) / q8_pres),
                },
                "q8_minus_q4_diff_in_diff_pp": did_avg,
                "q8_minus_q4_diff_in_diff_t95_pp": did_ci,
                "q8_minus_q4_diff_in_diff_bootstrap95_pp": did_boot,
                "q8_minus_q4_diff_in_diff_t_p": did_tp,
                "q8_minus_q4_diff_in_diff_signflip_p": did_flip,
            },
            "target_correct": {
                "q4_k_m": {
                    "present_count": _pct_to_exact_count(q4_s3c_tc["present_mean"], 60),
                    "absent_count": _pct_to_exact_count(q4_s3c_tc["absent_mean"], 60),
                    "present_pct": float(q4_s3c_tc["present_mean"]),
                    "absent_pct": float(q4_s3c_tc["absent_mean"]),
                    "difference_pp": float(q4_s3c_tc["difference"]),
                    "paired_t95_pp": [float(x) for x in q4_s3c_tc["paired_t95"]],
                    "exact_signflip_p": float(q4_s3c_tc["exact_signflip_p"]),
                },
                "q8_0": {
                    "present_count": _pct_to_exact_count(q8_s3c_tc["present_mean"], 60),
                    "absent_count": _pct_to_exact_count(q8_s3c_tc["absent_mean"], 60),
                    "present_pct": float(q8_s3c_tc["present_mean"]),
                    "absent_pct": float(q8_s3c_tc["absent_mean"]),
                    "difference_pp": float(q8_s3c_tc["difference"]),
                    "paired_t95_pp": [float(x) for x in q8_s3c_tc["paired_t95"]],
                    "exact_signflip_p": float(q8_s3c_tc["exact_signflip_p"]),
                },
            },
        },
        "wave1": {
            "target_error": {
                "q4_k_m": {
                    "stale_count": _pct_to_exact_count(q4_w1_err["stale_mean"], 60),
                    "placeholder_count": _pct_to_exact_count(q4_w1_err["placeholder_mean"], 60),
                    "stale_pct": float(q4_w1_err["stale_mean"]),
                    "placeholder_pct": float(q4_w1_err["placeholder_mean"]),
                    "difference_pp": float(q4_w1_err["difference"]),
                    "paired_t95_pp": [float(x) for x in q4_w1_err["paired_t95"]],
                    "block_t_p": float(q4_w1_err["block_t_p"]),
                    "exact_signflip_p": float(q4_w1_err["exact_signflip_p"]),
                },
                "q8_0": {
                    "stale_count": _pct_to_exact_count(q8_w1_err["stale_mean"], 60),
                    "placeholder_count": _pct_to_exact_count(q8_w1_err["placeholder_mean"], 60),
                    "stale_pct": float(q8_w1_err["stale_mean"]),
                    "placeholder_pct": float(q8_w1_err["placeholder_mean"]),
                    "difference_pp": float(q8_w1_err["difference"]),
                    "paired_t95_pp": [float(x) for x in q8_w1_err["paired_t95"]],
                    "block_t_p": float(q8_w1_err["block_t_p"]),
                    "exact_signflip_p": float(q8_w1_err["exact_signflip_p"]),
                },
                "contrast_shift_q8_minus_q4_pp": float(q8_w1_err["difference"] - q4_w1_err["difference"]),
                "paired_q8_minus_q4_stale": paired["wave1__stale__target_error_pp"],
                "paired_q8_minus_q4_placeholder": paired["wave1__placeholder__target_error_pp"],
            },
            "stale_seed": {
                "q4_k_m": {
                    "stale_count": _pct_to_exact_count(q4_w1_seed["stale_mean"], 60),
                    "placeholder_count": _pct_to_exact_count(q4_w1_seed["placeholder_mean"], 60),
                    "stale_pct": float(q4_w1_seed["stale_mean"]),
                    "placeholder_pct": float(q4_w1_seed["placeholder_mean"]),
                    "difference_pp": float(q4_w1_seed["difference"]),
                    "paired_t95_pp": [float(x) for x in q4_w1_seed["paired_t95"]],
                    "exact_signflip_p": float(q4_w1_seed["exact_signflip_p"]),
                },
                "q8_0": {
                    "stale_count": _pct_to_exact_count(q8_w1_seed["stale_mean"], 60),
                    "placeholder_count": _pct_to_exact_count(q8_w1_seed["placeholder_mean"], 60),
                    "stale_pct": float(q8_w1_seed["stale_mean"]),
                    "placeholder_pct": float(q8_w1_seed["placeholder_mean"]),
                    "difference_pp": float(q8_w1_seed["difference"]),
                    "paired_t95_pp": [float(x) for x in q8_w1_seed["paired_t95"]],
                    "exact_signflip_p": float(q8_w1_seed["exact_signflip_p"]),
                },
                "contrast_shift_q8_minus_q4_pp": float(q8_w1_seed["difference"] - q4_w1_seed["difference"]),
            },
        },
        "scigen": {
            "q4_k_m": {
                "direct_stale_bg_kept_count": m1["arms"]["direct_stale"]["by_model"]["phi4-mini"]["bg_kept_count"],
                "direct_stale_bg_kept_pct": m1["arms"]["direct_stale"]["by_model"]["phi4-mini"]["bg_kept_pct"],
                "mask_then_revise_bg_kept_count": m1["arms"]["mask_then_revise"]["by_model"]["phi4-mini"]["bg_kept_count"],
                "mask_then_revise_bg_kept_pct": m1["arms"]["mask_then_revise"]["by_model"]["phi4-mini"]["bg_kept_pct"],
                **q4["scigen"],
            },
            "q8_0": {
                "direct_stale_bg_kept_count": m1["phi4_mini_q8"]["arms"]["direct_stale"]["bg_kept_count"],
                "direct_stale_bg_kept_pct": m1["phi4_mini_q8"]["arms"]["direct_stale"]["bg_kept_pct"],
                "mask_then_revise_bg_kept_count": m1["phi4_mini_q8"]["arms"]["mask_then_revise"]["bg_kept_count"],
                "mask_then_revise_bg_kept_pct": m1["phi4_mini_q8"]["arms"]["mask_then_revise"]["bg_kept_pct"],
                **q8["scigen"],
            },
        },
    }


def build(root: Path = STUDY) -> dict[str, Any]:
    tracker = InputTracker(root)
    tracker.record(Path(__file__).resolve())
    m1, m2 = compute_m1_and_m2(tracker)
    m3, s3c_cases, phi4_q4_scores, s3c_scorer = compute_m3(tracker)
    m4 = compute_m4(tracker, s3c_cases, phi4_q4_scores, s3c_scorer, m1)
    return {
        "study": "Post-hoc mechanistic analyses of SciGen, Study 3C, and Phi-4-Mini quantization control",
        "analysis_status": "exploratory_post_hoc",
        "inference": {
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_method": "paired_block_percentile_95",
            "signflip_method": "exact_two_sided_integer_dp",
        },
        "m1_scigen_collateral_and_order": m1,
        "m2_scigen_table_span_mask_boundary": m2,
        "m3_study3c_overwrite_vs_spillover": m3,
        "m4_phi4_quantization_corroboration_specificity": m4,
        "input_sha256": dict(sorted(tracker.hashes.items())),
    }


def serialize(report: dict[str, Any]) -> bytes:
    return (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Recompute and fail if mechanistic_results_v6.json is missing or differs byte-for-byte.",
    )
    args = parser.parse_args()
    report = build(STUDY)
    payload = serialize(report)
    digest = hashlib.sha256(payload).hexdigest()
    if args.check:
        if not OUTPUT_PATH.is_file():
            raise SystemExit(f"Missing output file: {OUTPUT_PATH.relative_to(STUDY).as_posix()}")
        existing = OUTPUT_PATH.read_bytes()
        if existing != payload:
            raise SystemExit(f"Stale or modified output file: {OUTPUT_PATH.relative_to(STUDY).as_posix()}")
        print(f"PASS {OUTPUT_PATH.name} sha256={digest}")
        return
    write_atomic(OUTPUT_PATH, payload)
    print(f"WROTE {OUTPUT_PATH.name} sha256={digest} inputs={len(report['input_sha256'])}")


if __name__ == "__main__":
    main()
