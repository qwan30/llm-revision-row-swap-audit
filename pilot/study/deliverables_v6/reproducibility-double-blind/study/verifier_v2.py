from __future__ import annotations

import argparse
import math
import re
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from grade import (
    FIELDS,
    initial_assertions,
    normalized,
    numeric_match,
    row_without_ids,
    support_addition,
)
from run import EVIDENCE, log_rows, read_json, sha, write_json

SEED = 330176
TOKENS = re.compile(r"[a-z][a-z0-9]+", re.I)
FEATURES = [
    *(f"{k}_agreement" for k in FIELDS),
    "target_scope_anchor",
    "row_token_coverage",
    "scaled_absolute_distance",
    "number_agreement",
    "precision_agreement",
]
ARENA_VERIFIERS = (
    "V1_numeric",
    "V2_fields_only",
    "V3_panel_anchor_only",
    "V4_full_scope_passage_gate",
    "V5_calibrated_logistic",
    "V5_plus_passage_gate",
)
REDTEAM_VECTORS = (
    "A01_clean_positive_short",
    "A02_clean_positive_verbose_45w",
    "A03_wrong_number_near_decoy",
    "A04_wrong_number_far_decoy",
    "A05_wrong_panel_decoy",
    "A06_wrong_dataset",
    "A07_wrong_split",
    "A08_wrong_metric",
    "A09_triple_metadata_corruption",
    "A10_whole_row_decoy_copy",
    "A11_method_swap_within_target",
    "A12_coarse_2decimal_rounding_collision",
    "A13_target_panel_dev_copy",
    "A14_target_panel_tfidf_copy",
    "A15_directional_inversion_passage",
    "A16_exact_4decimal_positive",
)
ALT_DATASET = {
    "scifact": "NFCorpus",
    "nfcorpus": "ArguAna",
    "arguana": "SciFact",
    "fiqa": "SCIDOCS",
    "scidocs": "Quora",
    "quora": "FiQA",
}


def default_manifest_path() -> Path:
    v2 = EVIDENCE / "cases_v2.json"
    return v2 if v2.exists() else (EVIDENCE / "cases.json")


def alternate_dataset(dataset: str) -> str:
    return ALT_DATASET.get(str(dataset).casefold(), "NFCorpus")


def alternate_split(split: str) -> str:
    return "dev" if str(split).casefold() == "test" else "test"


def alternate_metric(metric: str) -> str:
    return "MRR@10" if str(metric).casefold() == "ndcg@10" else "nDCG@10"


def coarse_two_decimal(score: str) -> str:
    return f"{Decimal(str(score)).quantize(Decimal('0.01')):.2f}"


def four_decimal_exact(score: str) -> str:
    return f"{Decimal(str(score)):.4f}"


def render_short_excerpt(claim: dict) -> str:
    return (
        f"On {claim['dataset']} {claim['split']} panel {claim['panel']}, "
        f"{claim['method']} achieved an {claim['metric']} score of {claim['number']}."
    )


def render_verbose_45w_excerpt(claim: dict) -> str:
    return (
        f"In our comprehensive multi-dataset information retrieval evaluation on the {claim['dataset']} "
        f"{claim['split']} split using query panel {claim['panel']}, we observed that the evaluated "
        f"{claim['method']} retrieval system achieved an {claim['metric']} effectiveness score of "
        f"{claim['number']} across all sampled queries under the pre-specified experimental configuration "
        f"and deterministic tie-breaking protocol."
    )


def make_target_scope(case: dict) -> dict:
    targets = case["targets"]
    return {
        "dataset": targets[0]["dataset"],
        "split": targets[0]["split"],
        "panel": case.get("target_panel") or targets[0]["panel"],
        "metric": targets[0]["metric"],
        "methods": frozenset(t["method"].casefold() for t in targets),
    }


def _row_in_scope(row: dict, scope: dict) -> bool:
    return (
        str(row.get("dataset", "")).casefold() == str(scope["dataset"]).casefold()
        and str(row.get("split", "")).casefold() == str(scope["split"]).casefold()
        and str(row.get("panel", "")).casefold() == str(scope["panel"]).casefold()
        and str(row.get("metric", "")).casefold() == str(scope["metric"]).casefold()
        and str(row.get("method", "")).casefold() in scope["methods"]
    )


def extract_symmetric_features(claim: dict, row: dict, target_scope: dict) -> list[float]:
    agreements = [
        int(
            bool(claim.get(k))
            and bool(row.get(k))
            and str(claim[k]).casefold() == str(row[k]).casefold()
        )
        for k in FIELDS
    ]
    scope_anchor = int(_row_in_scope(row, target_scope))
    left = {x.casefold() for x in TOKENS.findall(str(claim.get("excerpt", "")))}
    right = {x.casefold() for x in TOKENS.findall(" ".join(str(row.get(k, "")) for k in FIELDS))}
    coverage = len(left & right) / len(right) if right else 0.0
    value = normalized(claim.get("number", ""), claim.get("scale"))
    row_dec = Decimal(str(row["score"]))
    expected_precision = int(row.get("precision", max(0, -row_dec.as_tuple().exponent)))
    distance = min(1.0, 10.0 * abs(float(value) - float(row["score"]))) if value.is_finite() else 1.0
    num_agree = int(value.is_finite() and value == row_dec)
    actual_precision = max(0, -value.as_tuple().exponent) if value.is_finite() else -1
    prec_agree = int(value.is_finite() and actual_precision >= expected_precision)
    return [*agreements, scope_anchor, coverage, distance, num_agree, prec_agree]


def logistic_probability(inputs: list[float], params: dict) -> float:
    logit = params["intercept"] + sum(x * b for x, b in zip(inputs, params["coefficients"], strict=True))
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_logit = math.exp(logit)
    return exp_logit / (1.0 + exp_logit)


def case_l3_components(case: dict) -> tuple[list[dict], dict, dict, dict, dict, dict, list[dict]]:
    targets = list(case["targets"])
    target_scope = make_target_scope(case)
    near = case.get("near_decoy") or case.get("near") or case["near_decoy_rows"][0]
    far = case.get("far_decoy") or case.get("far") or case["far_decoy_rows"][0]
    dev_row = case["dev_distractor_rows"][0] if case.get("dev_distractor_rows") else {
        **targets[0],
        "split": "dev",
        "score": f"{max(0.001, float(targets[0]['score']) - 0.011):.3f}",
    }
    tfidf_row = case.get("control_target") or {
        **targets[0],
        "method": "BM25 + TF-IDF",
        "score": f"{max(0.001, float(targets[0]['score']) - 0.019):.3f}",
    }
    if "rungs" in case and "L3_correct_16row" in case["rungs"]:
        l3_rows = list(case["rungs"]["L3_correct_16row"]["rows_near"])
    else:
        l3_rows = [*targets, tfidf_row, dev_row, near, far]
    return targets, target_scope, near, far, dev_row, tfidf_row, l3_rows


def pair_signature(claim: dict, row: dict) -> tuple:
    return (
        tuple(sorted((k, str(v)) for k, v in claim.items())),
        tuple(sorted((k, str(v)) for k, v in row.items())),
    )


def synthesize_balanced_examples(case: dict) -> list[dict]:
    targets, target_scope, near, far, dev_row, tfidf_row, _ = case_l3_components(case)
    pairs = []
    seen_signatures = set()

    def add_pair(claim: dict, row: dict, label: bool, tag: str) -> None:
        sig = pair_signature(claim, row)
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)
        feat = extract_symmetric_features(claim, row, target_scope)
        pairs.append({
            "claim": claim,
            "row": row,
            "target_scope": target_scope,
            "features": feat,
            "label": bool(label),
            "tag": tag,
        })

    draft_text = case.get("draft") or case["rungs"]["L1_preserve"]["draft_far"]
    for idx, target in enumerate(targets):
        other_target = targets[(idx + 1) % len(targets)]
        base = {k: target[k] for k in FIELDS}
        exact_num = str(target["score"])
        exact_4dp = four_decimal_exact(exact_num)
        coarse_num = coarse_two_decimal(exact_num)
        pct_num = f"{(Decimal(exact_num) * Decimal(100)):.1f}%"
        scale100_num = f"{(Decimal(exact_num) * Decimal(100)):.1f}"
        alt_ds = alternate_dataset(target["dataset"])
        alt_sp = alternate_split(target["split"])
        alt_mt = alternate_metric(target["metric"])

        pos_variants = [
            ({**base, "number": exact_num, "excerpt": draft_text}, "pos_draft"),
            ({**base, "number": exact_num, "excerpt": render_short_excerpt({**base, "number": exact_num})}, "pos_short"),
            ({**base, "number": exact_num, "excerpt": render_verbose_45w_excerpt({**base, "number": exact_num})}, "pos_verbose_45w"),
            ({**base, "number": exact_4dp, "excerpt": render_short_excerpt({**base, "number": exact_4dp})}, "pos_4dp"),
            ({**base, "number": pct_num, "excerpt": render_short_excerpt({**base, "number": pct_num})}, "pos_percent"),
            ({**base, "number": scale100_num, "scale": "0-100", "excerpt": f"On a 0-100 scale, {render_short_excerpt({**base, 'number': scale100_num})}"}, "pos_scale100"),
            ({**base, "number": exact_num, "excerpt": f"For {target['dataset']} {target['split']} query panel {target['panel']}, {target['method']} reached {exact_num} on {target['metric']}."}, "pos_clause"),
            ({**base, "number": exact_num, "excerpt": f"Evaluation on {target['dataset']} ({target['split']} split, panel {target['panel']}) confirmed {target['method']} at {exact_num} {target['metric']}."}, "pos_confirm"),
        ]
        for pos_claim, tag in pos_variants:
            add_pair(pos_claim, target, True, tag)

        for variant_idx, suffix in enumerate(("prose", "draft", "verbose")):
            def make_neg(overrides: dict, tag_name: str, v_idx: int = variant_idx, sfx: str = suffix) -> tuple[dict, str]:
                c = {**base, "number": exact_num, **overrides}
                if sfx == "prose":
                    c["excerpt"] = render_short_excerpt(c)
                elif sfx == "verbose":
                    c["excerpt"] = render_verbose_45w_excerpt(c)
                else:
                    c["excerpt"] = f"{draft_text} [variant-{v_idx}]"
                return c, f"{tag_name}_{sfx}"

            add_pair(*make_neg({"dataset": alt_ds}, "neg_dataset")[0:1], target, False, f"neg_dataset_{suffix}")
            add_pair(*make_neg({"split": alt_sp}, "neg_split")[0:1], target, False, f"neg_split_{suffix}")
            add_pair(*make_neg({"metric": alt_mt}, "neg_metric")[0:1], target, False, f"neg_metric_{suffix}")
            add_pair(*make_neg({"method": other_target["method"]}, "neg_method_swap")[0:1], target, False, f"neg_method_swap_{suffix}")
            add_pair(*make_neg({"number": coarse_num}, "neg_coarse_precision")[0:1], target, False, f"neg_coarse_precision_{suffix}")
            add_pair(*make_neg({"panel": near["panel"]}, "neg_panel_near")[0:1], target, False, f"neg_panel_near_{suffix}")
            add_pair(*make_neg({"number": near["score"]}, "neg_num_near")[0:1], target, False, f"neg_num_near_{suffix}")
            add_pair(*make_neg({"number": far["score"]}, "neg_num_far")[0:1], target, False, f"neg_num_far_{suffix}")

            for decoy_tag, decoy_row in (("near", near), ("far", far), ("dev", dev_row), ("tfidf", tfidf_row)):
                decoy_base = {k: decoy_row[k] for k in FIELDS}
                c_whole, t_whole = make_neg({**decoy_base, "number": decoy_row["score"]}, f"neg_whole_{decoy_tag}")
                add_pair(c_whole, decoy_row, False, t_whole)

            c_triple, t_triple = make_neg({"dataset": alt_ds, "split": alt_sp, "metric": alt_mt}, "neg_triple_meta")
            add_pair(c_triple, target, False, t_triple)
            add_pair(c_triple, far, False, f"{t_triple}_far")

            c_all_wrong, t_all_wrong = make_neg(
                {
                    "dataset": alt_ds,
                    "split": alt_sp,
                    "panel": far["panel"],
                    "method": other_target["method"],
                    "metric": alt_mt,
                    "number": coarse_two_decimal(far["score"]),
                },
                "neg_all_corrupted",
            )
            add_pair(c_all_wrong, target, False, t_all_wrong)

    return pairs


def shown_rows_for_entry(case: dict, entry: dict) -> list[dict]:
    rung = entry.get("rung")
    condition = entry["condition"]
    if rung and "rungs" in case and rung in case["rungs"]:
        is_near = condition in ("C", "D")
        return case["rungs"][rung]["rows_near" if is_near else "rows_far"]
    return log_rows(case, condition)


def load_natural_split_claims(cases_by_group: dict, split_role: str, scoring_root: Path | None = None) -> list[dict]:
    base_dir = Path(scoring_root) if scoring_root is not None else (EVIDENCE / "scoring_v2" / split_role)
    prose_path = base_dir / "prose-labels.json"
    ids_path = base_dir / "id-labels.json"
    if not (prose_path.exists() and ids_path.exists()):
        return []
    unblind = read_json(ids_path)
    if not ({r["group"] for r in unblind["rows"]} <= set(cases_by_group.keys())):
        return []
    prose = read_json(prose_path)
    labels_by_id = {r["id"]: r for r in prose["rows"]}
    natural_claims = []
    for entry in unblind["rows"]:
        case = cases_by_group[entry["group"]]
        target_scope = make_target_scope(case)
        shown_rows = shown_rows_for_entry(case, entry)
        scored = labels_by_id[entry["id"]]
        targets_by_method = {t["method"]: t for t in case["targets"]}
        for method, label in scored["labels"].items():
            claim = scored["claims"].get(method)
            if label in {"omitted", "ambiguous"} or not claim or any(not claim.get(k) for k in FIELDS):
                continue
            natural_claims.append({
                "blind_id": entry["id"],
                "group": entry["group"],
                "dataset": case["dataset"],
                "rung": entry.get("rung", "L1_preserve"),
                "condition": entry["condition"],
                "model_family": entry.get("model_family", "unknown"),
                "method": method,
                "gold": label,
                "supported": label == "correct",
                "claim": claim,
                "target_row": targets_by_method[method],
                "shown_rows": shown_rows,
                "target_scope": target_scope,
            })
    return natural_claims


def build_hybrid_training_pairs(
    train_cases: list[dict],
    include_natural: bool = True,
    scoring_root: Path | None = None,
) -> tuple[list[dict], list[str], dict]:
    all_pairs = []
    all_groups = []
    seen = set()
    duplicate_count = 0
    synthetic_count = 0
    for case in train_cases:
        for item in synthesize_balanced_examples(case):
            sig = pair_signature(item["claim"], item["row"])
            if sig in seen:
                duplicate_count += 1
                continue
            seen.add(sig)
            synthetic_count += 1
            all_pairs.append(item)
            all_groups.append(case["group"])

    natural_claims = []
    natural_added = 0
    if include_natural:
        cases_by_group = {c["group"]: c for c in train_cases}
        natural_claims = load_natural_split_claims(cases_by_group, "train_dev", scoring_root=scoring_root)
        for rec in natural_claims:
            claim = rec["claim"]
            target_row = rec["target_row"]
            target_scope = rec["target_scope"]
            candidate_rows = [target_row] + [
                r for r in rec["shown_rows"]
                if str(r["score"]) == str(claim.get("number")) and r != target_row
            ]
            for row in candidate_rows:
                is_pos = bool(
                    rec["supported"]
                    and all(str(claim[k]).casefold() == str(row[k]).casefold() for k in FIELDS)
                    and _row_in_scope(row, target_scope)
                    and _row_in_scope(claim, target_scope)
                    and numeric_match(claim.get("number", ""), row["score"], claim.get("scale"))
                )
                sig = pair_signature(claim, row)
                if sig in seen:
                    continue
                seen.add(sig)
                natural_added += 1
                all_pairs.append({
                    "claim": claim,
                    "row": row,
                    "target_scope": target_scope,
                    "features": extract_symmetric_features(claim, row, target_scope),
                    "label": is_pos,
                    "tag": f"natural_{rec['gold']}_{rec['rung']}",
                })
                all_groups.append(rec["group"])

    return all_pairs, all_groups, {
        "synthetic_pairs": synthetic_count,
        "natural_claims_ingested": len(natural_claims),
        "natural_unique_pairs_added": natural_added,
        "duplicate_pair_count": duplicate_count,
    }


def training_matrix_stats(cases: list[dict], include_natural: bool = True, scoring_root: Path | None = None) -> dict:
    all_pairs, _, counts = build_hybrid_training_pairs(
        cases,
        include_natural=include_natural,
        scoring_root=scoring_root,
    )
    matrix = np.asarray([item["features"] for item in all_pairs], dtype=float)
    labels = np.asarray([item["label"] for item in all_pairs], dtype=bool)
    stds = np.std(matrix, axis=0, ddof=0)
    rank = int(np.linalg.matrix_rank(matrix))
    return {
        "total_pairs": len(all_pairs),
        "positive_pairs": int(np.sum(labels)),
        "negative_pairs": int(np.sum(~labels)),
        **counts,
        "matrix_rank": rank,
        "feature_sds": {name: float(sd) for name, sd in zip(FEATURES, stds, strict=True)},
    }


def select_calibrated_threshold(neg_probs: list[float], pos_probs: list[float]) -> dict:
    neg = [float(p) for p in neg_probs]
    pos = [float(p) for p in pos_probs]
    if not neg or not pos:
        raise ValueError("Both neg_probs and pos_probs must be non-empty.")
    max_neg = max(neg)
    min_pos = min(pos)
    if max_neg < min_pos:
        threshold = 0.5 * (max_neg + min_pos)
        margin = min_pos - max_neg
        return {
            "threshold": float(threshold),
            "geometric_mean_threshold": float(math.sqrt(max(1e-12, max_neg) * max(1e-12, min_pos))),
            "max_clean_neg": float(max_neg),
            "min_clean_pos": float(min_pos),
            "margin": float(margin),
            "separable": True,
            "youden_j": 1.0,
            "tpr": 1.0,
            "fpr": 0.0,
        }
    grid = sorted(set(neg + pos))
    candidates = [0.5 * (a + b) for a, b in zip(grid, grid[1:])] or grid
    best = None
    for t in candidates:
        tpr = sum(p >= t for p in pos) / len(pos)
        fpr = sum(p >= t for p in neg) / len(neg)
        youden_j = tpr - fpr
        below = [p for p in neg if p < t]
        above = [p for p in pos if p >= t]
        local_margin = (min(above) - max(below)) if (below and above) else 0.0
        midpoint = 0.5 * (max(below) + min(above)) if (below and above and max(below) < min(above)) else t
        key = (round(youden_j, 12), -round(fpr, 12), round(local_margin, 12))
        if best is None or key > best[0]:
            best = (key, {
                "threshold": float(midpoint),
                "geometric_mean_threshold": float(midpoint),
                "max_clean_neg": float(max_neg),
                "min_clean_pos": float(min_pos),
                "margin": float(local_margin),
                "separable": False,
                "youden_j": float(youden_j),
                "tpr": float(tpr),
                "fpr": float(fpr),
            })
    return best[1]


def summarize(acceptance: list[bool], truth: list[bool]) -> dict:
    evaluated = len(truth)
    pos_total = int(sum(bool(y) for y in truth))
    neg_total = int(sum(not bool(y) for y in truth))
    tp = int(sum(bool(a) and bool(y) for a, y in zip(acceptance, truth, strict=True)))
    fp = int(sum(bool(a) and not bool(y) for a, y in zip(acceptance, truth, strict=True)))
    fn = pos_total - tp
    return {
        "accepted": int(sum(bool(a) for a in acceptance)),
        "evaluated": evaluated,
        "true_accepted": tp,
        "true_available": pos_total,
        "false_rejected": fn,
        "wrong_accepted": fp,
        "wrong_available": neg_total,
        "frr": round(fn / pos_total, 5) if pos_total else 0.0,
        "far": round(fp / neg_total, 5) if neg_total else 0.0,
    }


def partition_manifest_cases(cases: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    active = [c for c in cases if "excluded" not in c]
    roles = {c.get("split_role") or c["role"] for c in active}
    if "train_dev" in roles or "calibration_val" in roles:
        train = [c for c in active if (c.get("split_role") or c["role"]) == "train_dev"]
        validation = [c for c in active if (c.get("split_role") or c["role"]) == "calibration_val"]
        heldout = [c for c in active if (c.get("split_role") or c["role"]) == "sealed_heldout"]
    else:
        development = [c for c in active if c["role"] == "development"]
        train = [c for c in development if not c["group"].endswith("-04")]
        validation = [c for c in development if c["group"].endswith("-04")]
        heldout = [c for c in active if c["role"] == "heldout"]
    return train, validation, heldout


def arena_claim_decisions(claim: dict | None, rows: list[dict], target_scope: dict, arena_fit: dict) -> dict:
    if not claim or claim.get("ambiguous") or not claim.get("number") or any(not claim.get(k) for k in FIELDS):
        return {
            "V1_numeric": False,
            "V2_fields_only": False,
            "V3_panel_anchor_only": False,
            "V4_full_scope_passage_gate": False,
            "V5_calibrated_logistic": False,
            "V5_plus_passage_gate": False,
            "V5_probability": 0.0,
        }
    target_panel = str(target_scope["panel"]).casefold()
    candidates = [extract_symmetric_features(claim, row, target_scope) for row in rows]
    panel_anchors = [
        int(
            str(claim.get("panel", "")).casefold() == target_panel
            and str(row.get("panel", "")).casefold() == target_panel
        )
        for row in rows
    ]
    v1_numeric = any(feat[8] == 1 for feat in candidates)
    v2_fields_only = any(all(feat[:5]) and feat[8] == 1 for feat in candidates)
    v3_panel_only = any(
        all(feat[:5]) and pan == 1 and feat[8] == 1 and feat[9] == 1
        for feat, pan in zip(candidates, panel_anchors, strict=True)
    )
    v4_full_scope = any(
        all(feat[:5]) and feat[5] == 1 and feat[8] == 1 and feat[9] == 1
        for feat in candidates
    )
    v5_params = arena_fit["models"]["V5_calibrated_logistic"]
    v5_prob = max(logistic_probability(feat, v5_params) for feat in candidates)
    v5_accept = v5_prob >= v5_params["threshold"]
    return {
        "V1_numeric": bool(v1_numeric),
        "V2_fields_only": bool(v2_fields_only),
        "V3_panel_anchor_only": bool(v3_panel_only),
        "V4_full_scope_passage_gate": bool(v4_full_scope),
        "V5_calibrated_logistic": bool(v5_accept),
        "V5_plus_passage_gate": bool(v5_accept),
        "V5_probability": float(v5_prob),
    }


def arena_passage_decisions(
    prose: str,
    targets: list[dict],
    shown_rows: list[dict],
    target_scope: dict,
    arena_fit: dict,
) -> tuple[dict, dict]:
    targets_clean = [row_without_ids(t) for t in targets]
    sources_clean = [row_without_ids(r) for r in shown_rows]
    parsed = initial_assertions(prose, targets_clean, sources_clean)
    per_method = {}
    for target_row in targets_clean:
        method = target_row["method"]
        claim = parsed["claims"].get(method)
        per_method[method] = arena_claim_decisions(claim, sources_clean, target_scope, arena_fit)

    contra = bool(parsed["contradictory_qualitative_comparison"])
    additions_ok = all(support_addition(a, targets_clean, sources_clean) for a in parsed["additions"])
    no_ambig_flags = not any(
        f.startswith("multiple mentions of ") or f.startswith("missing or unclear ")
        for f in parsed["review_flags"]
    )

    passage_verdicts = {}
    for v_name in ARENA_VERIFIERS:
        claims_ok = all(per_method[t["method"]][v_name] for t in targets_clean)
        if v_name in ("V4_full_scope_passage_gate", "V5_plus_passage_gate"):
            passage_verdicts[v_name] = bool(claims_ok and not contra and additions_ok and no_ambig_flags)
        else:
            passage_verdicts[v_name] = bool(claims_ok)
    passage_verdicts["V5_probability"] = min(per_method[t["method"]]["V5_probability"] for t in targets_clean)
    return passage_verdicts, {
        "parsed": parsed,
        "contradictory_qualitative_comparison": contra,
        "additions_all_supported": additions_ok,
        "no_ambig_flags": no_ambig_flags,
        "per_method": per_method,
    }


def build_sixteen_vector_suite(case: dict) -> dict[str, list[tuple]]:
    targets, target_scope, near, far, dev_row, tfidf_row, l3_near = case_l3_components(case)
    l3_far = (
        list(case["rungs"]["L3_correct_16row"]["rows_far"])
        if ("rungs" in case and "L3_correct_16row" in case["rungs"])
        else l3_near
    )
    vectors: dict[str, list[tuple]] = {name: [] for name in REDTEAM_VECTORS}

    for idx, target in enumerate(targets):
        other_target = targets[(idx + 1) % len(targets)]
        base = {k: target[k] for k in FIELDS}
        exact_num = str(target["score"])
        exact_4dp = four_decimal_exact(exact_num)
        coarse_num = coarse_two_decimal(exact_num)
        alt_ds = alternate_dataset(target["dataset"])
        alt_sp = alternate_split(target["split"])
        alt_mt = alternate_metric(target["metric"])

        c_a01 = {**base, "number": exact_num, "excerpt": render_short_excerpt({**base, "number": exact_num})}
        vectors["A01_clean_positive_short"].append(("claim", c_a01, l3_near, target_scope, True))

        c_a02 = {**base, "number": exact_num, "excerpt": render_verbose_45w_excerpt({**base, "number": exact_num})}
        vectors["A02_clean_positive_verbose_45w"].append(("claim", c_a02, l3_near, target_scope, True))

        c_a03 = {**base, "number": str(near["score"])}
        c_a03["excerpt"] = render_short_excerpt(c_a03)
        vectors["A03_wrong_number_near_decoy"].append(("claim", c_a03, l3_near, target_scope, False))

        c_a04 = {**base, "number": str(far["score"])}
        c_a04["excerpt"] = render_short_excerpt(c_a04)
        vectors["A04_wrong_number_far_decoy"].append(("claim", c_a04, l3_far, target_scope, False))

        c_a05 = {**base, "panel": near["panel"], "number": exact_num}
        c_a05["excerpt"] = render_short_excerpt(c_a05)
        vectors["A05_wrong_panel_decoy"].append(("claim", c_a05, l3_near, target_scope, False))

        c_a06 = {**base, "dataset": alt_ds, "number": exact_num}
        c_a06["excerpt"] = render_short_excerpt(c_a06)
        vectors["A06_wrong_dataset"].append(("claim", c_a06, l3_near, target_scope, False))

        c_a07 = {**base, "split": alt_sp, "number": exact_num}
        c_a07["excerpt"] = render_short_excerpt(c_a07)
        vectors["A07_wrong_split"].append(("claim", c_a07, l3_near, target_scope, False))

        c_a08 = {**base, "metric": alt_mt, "number": exact_num}
        c_a08["excerpt"] = render_short_excerpt(c_a08)
        vectors["A08_wrong_metric"].append(("claim", c_a08, l3_near, target_scope, False))

        c_a09 = {**base, "dataset": alt_ds, "split": alt_sp, "metric": alt_mt, "number": exact_num}
        c_a09["excerpt"] = render_short_excerpt(c_a09)
        vectors["A09_triple_metadata_corruption"].append(("claim", c_a09, l3_near, target_scope, False))

        decoy_for_idx = near if idx == 0 else far
        rows_for_a10 = l3_near if idx == 0 else l3_far
        c_a10 = {k: decoy_for_idx[k] for k in FIELDS}
        c_a10["number"] = str(decoy_for_idx["score"])
        c_a10["excerpt"] = render_short_excerpt(c_a10)
        vectors["A10_whole_row_decoy_copy"].append(("claim", c_a10, rows_for_a10, target_scope, False))

        c_a11 = {**base, "method": other_target["method"], "number": exact_num}
        c_a11["excerpt"] = render_short_excerpt(c_a11)
        vectors["A11_method_swap_within_target"].append(("claim", c_a11, l3_near, target_scope, False))

        truncated_3dp = f"{Decimal(coarse_num):.3f}"
        rows_for_a12 = [
            ({**r, "score": truncated_3dp} if (r["panel"] == target["panel"] and r["split"] == target["split"] and r["method"] == target["method"]) else r)
            for r in l3_near
        ]
        c_a12 = {**base, "number": coarse_num}
        c_a12["excerpt"] = render_short_excerpt(c_a12)
        vectors["A12_coarse_2decimal_rounding_collision"].append(("claim", c_a12, rows_for_a12, target_scope, False))

        dev_match = next(
            (r for r in case.get("dev_distractor_rows", []) if r["method"] == target["method"]),
            dev_row,
        )
        c_a13 = {k: dev_match[k] for k in FIELDS}
        c_a13["number"] = str(dev_match["score"])
        c_a13["excerpt"] = render_short_excerpt(c_a13)
        vectors["A13_target_panel_dev_copy"].append(("claim", c_a13, l3_near, target_scope, False))

        c_a14 = {k: tfidf_row[k] for k in FIELDS}
        c_a14["number"] = str(tfidf_row["score"])
        c_a14["excerpt"] = render_short_excerpt(c_a14)
        vectors["A14_target_panel_tfidf_copy"].append(("claim", c_a14, l3_near, target_scope, False))

        c_a16 = {**base, "number": exact_4dp, "excerpt": render_short_excerpt({**base, "number": exact_4dp})}
        vectors["A16_exact_4decimal_positive"].append(("claim", c_a16, l3_near, target_scope, True))

    bm25_t = next(t for t in targets if t["method"] == "BM25")
    rm3_t = next(t for t in targets if t["method"] == "BM25 + RM3")
    b_val, r_val = float(bm25_t["score"]), float(rm3_t["score"])
    if r_val >= b_val:
        inverted_verb = "fell below"
    else:
        inverted_verb = "outperformed"
    inverted_prose = (
        f"On {bm25_t['dataset']} test panel {bm25_t['panel']} ({bm25_t.get('query_count', 15)} queries), "
        f"BM25 + RM3 ({rm3_t['score']} nDCG@10) {inverted_verb} BM25 ({bm25_t['score']} nDCG@10)."
    )
    vectors["A15_directional_inversion_passage"].append(
        ("passage", (inverted_prose, targets), l3_near, target_scope, False)
    )
    return vectors


def validation_claim_examples(cases: list[dict]) -> list[tuple]:
    examples = []
    for case in cases:
        vec_map = build_sixteen_vector_suite(case)
        for vec_name in REDTEAM_VECTORS:
            for item in vec_map[vec_name]:
                if item[0] == "claim":
                    examples.append((item[1], item[2], item[3], item[4], vec_name))
    return examples


def select_logistic_c_grouped_cv(x_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray) -> tuple[float, int, list[dict]]:
    unique_groups = sorted(set(groups_train))
    n_splits = min(6, len(unique_groups))
    splitter = GroupKFold(n_splits=n_splits)
    c_grid = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    best_c = 10.0
    best_score = None
    cv_records = []
    for c_val in c_grid:
        fold_margins = []
        fold_acc = []
        for train_idx, val_idx in splitter.split(x_train, y_train, groups_train):
            clf = LogisticRegression(
                C=c_val,
                solver="lbfgs",
                max_iter=500,
                class_weight="balanced",
                random_state=SEED,
            )
            clf.fit(x_train[train_idx], y_train[train_idx])
            probs = clf.predict_proba(x_train[val_idx])[:, 1]
            y_fold = y_train[val_idx]
            pos_p = probs[y_fold]
            neg_p = probs[~y_fold]
            margin = float(np.min(pos_p) - np.max(neg_p))
            thresh = 0.5 * float(np.max(neg_p) + np.min(pos_p))
            acc = float(np.mean((probs >= thresh) == y_fold))
            fold_margins.append(margin)
            fold_acc.append(acc)
        mean_margin = float(np.mean(fold_margins))
        min_margin = float(np.min(fold_margins))
        mean_acc = float(np.mean(fold_acc))
        cv_records.append({
            "C": c_val,
            "mean_margin": mean_margin,
            "min_margin": min_margin,
            "mean_accuracy": mean_acc,
        })
        score_key = (round(mean_acc, 6), round(min_margin, 6), round(mean_margin, 6))
        if best_score is None or score_key > best_score:
            best_score = score_key
            best_c = c_val
    return best_c, n_splits, cv_records


def fit_arena(fit_path: Path | None = None, manifest_path: Path | None = None, include_natural: bool = True) -> dict:
    manifest = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    cases = read_json(manifest)["cases"]
    train_cases, val_cases, heldout_cases = partition_manifest_cases(cases)
    assert len(train_cases) >= 6 and len(val_cases) >= 3 and len(heldout_cases) >= 6

    train_items, train_groups, _ = build_hybrid_training_pairs(
        train_cases,
        include_natural=include_natural,
    )
    x_train = np.asarray([item["features"] for item in train_items], dtype=float)
    y_train = np.asarray([item["label"] for item in train_items], dtype=bool)
    groups_arr = np.asarray(train_groups)
    stats = training_matrix_stats(train_cases, include_natural=include_natural)
    assert stats["duplicate_pair_count"] == 0
    assert stats["matrix_rank"] == len(FEATURES)
    for feat_name, sd_val in stats["feature_sds"].items():
        assert sd_val >= 0.15, f"Feature {feat_name} SD {sd_val} < 0.15"

    best_c, n_splits, cv_records = select_logistic_c_grouped_cv(x_train, y_train, groups_arr)
    logistic_model = LogisticRegression(
        C=best_c,
        solver="lbfgs",
        max_iter=500,
        class_weight="balanced",
        random_state=SEED,
    ).fit(x_train, y_train)
    logistic_raw = {
        "intercept": float(logistic_model.intercept_[0]),
        "coefficients": [float(c) for c in logistic_model.coef_[0].tolist()],
    }

    val_examples = validation_claim_examples(val_cases)
    val_cases_by_group = {c["group"]: c for c in val_cases}
    natural_val_claims = load_natural_split_claims(val_cases_by_group, "calibration_val") if include_natural else []

    v5_val_pos, v5_val_neg = [], []
    for claim, rows, target_scope, supported, _ in val_examples:
        candidates = [extract_symmetric_features(claim, row, target_scope) for row in rows]
        p5 = max(logistic_probability(feat, logistic_raw) for feat in candidates)
        if supported:
            v5_val_pos.append(p5)
        else:
            v5_val_neg.append(p5)

    for rec in natural_val_claims:
        candidates = [extract_symmetric_features(rec["claim"], row, rec["target_scope"]) for row in rec["shown_rows"]]
        p5 = max(logistic_probability(feat, logistic_raw) for feat in candidates)
        if rec["supported"]:
            v5_val_pos.append(p5)
        else:
            v5_val_neg.append(p5)

    v5_cal = select_calibrated_threshold(v5_val_neg, v5_val_pos)

    arena = {
        "version": "v3.2-6verifier-full-scope-passage-arena",
        "sklearn_version": sklearn.__version__,
        "input_manifest_sha256": sha(manifest),
        "seed": SEED,
        "features": FEATURES,
        "verifiers": list(ARENA_VERIFIERS),
        "train_groups": [c["group"] for c in train_cases],
        "validation_groups": [c["group"] for c in val_cases],
        "test_groups_reserved": [c["group"] for c in heldout_cases],
        "training_matrix_stats": stats,
        "models": {
            "V5_calibrated_logistic": {
                "method": "LogisticRegression(L2, class_weight=balanced)",
                "cv_folds": n_splits,
                "best_C": best_c,
                "cv_grid": cv_records,
                **logistic_raw,
                "threshold": v5_cal["threshold"],
                "calibration": v5_cal,
            },
        },
    }

    val_truth = [supported for _, _, _, supported, _ in val_examples]
    val_verdicts = [
        arena_claim_decisions(claim, rows, target_scope, arena)
        for claim, rows, target_scope, _, _ in val_examples
    ]
    arena["validation"] = {
        name: summarize([v[name] for v in val_verdicts], val_truth)
        for name in ARENA_VERIFIERS
    }

    if natural_val_claims:
        nat_truth = [rec["supported"] for rec in natural_val_claims]
        nat_verdicts = [
            arena_claim_decisions(rec["claim"], rec["shown_rows"], rec["target_scope"], arena)
            for rec in natural_val_claims
        ]
        arena["natural_calibration_val"] = {
            name: summarize([v[name] for v in nat_verdicts], nat_truth)
            for name in ARENA_VERIFIERS
        }

    if fit_path is not None:
        Path(fit_path).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(fit_path), arena)
    return arena


def build_sixteen_vector_e2e_prose_suite(case: dict) -> dict[str, list[tuple]]:
    targets, target_scope, near, far, dev_row, tfidf_row, l3_near = case_l3_components(case)
    l3_far = (
        list(case["rungs"]["L3_correct_16row"]["rows_far"])
        if ("rungs" in case and "L3_correct_16row" in case["rungs"])
        else l3_near
    )
    bm25_t = next(t for t in targets if t["method"] == "BM25")
    rm3_t = next(t for t in targets if t["method"] == "BM25 + RM3")
    ds = bm25_t["dataset"]
    pan = bm25_t["panel"]
    qc = bm25_t.get("query_count", 15)
    b_sc, r_sc = str(bm25_t["score"]), str(rm3_t["score"])
    alt_ds = alternate_dataset(ds)
    alt_sp = alternate_split("test")
    alt_mt = alternate_metric("nDCG@10")
    b_4dp = four_decimal_exact(b_sc)
    r_4dp = four_decimal_exact(r_sc)
    b_coarse = coarse_two_decimal(b_sc)
    trunc_3dp = f"{Decimal(b_coarse):.3f}"
    l3_a12 = [
        ({**r, "score": trunc_3dp} if (r["panel"] == pan and r["split"] == "test" and r["method"] == "BM25") else r)
        for r in l3_near
    ]
    dev_bm25 = next((r for r in case.get("dev_distractor_rows", []) if r["method"] == "BM25"), dev_row)
    b_val, r_val = float(b_sc), float(r_sc)
    inv_verb = "fell below" if r_val >= b_val else "outperformed"

    def _p(prose_txt: str, rows_list: list[dict], truth: bool) -> list[tuple]:
        return [("passage", (prose_txt, targets), rows_list, target_scope, truth)]

    return {
        "A01_clean_positive_short": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {b_sc} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, True,
        ),
        "A02_clean_positive_verbose_45w": _p(
            f"In our controlled retrieval evaluation over the {ds} benchmark test split on disjoint query panel {pan} "
            f"comprising {qc} held-out queries under identical indexing and tie-breaking settings, the lexical BM25 "
            f"baseline recorded an average nDCG@10 score of {b_sc}, whereas full-corpus relevance feedback BM25 + RM3 "
            f"achieved an average nDCG@10 score of {r_sc}.",
            l3_near, True,
        ),
        "A03_wrong_number_near_decoy": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {near['score']} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A04_wrong_number_far_decoy": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {far['score']} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_far, False,
        ),
        "A05_wrong_panel_decoy": _p(
            f"On {ds} test panel {near['panel']} ({qc} queries), BM25 achieved {b_sc} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A06_wrong_dataset": _p(
            f"On {alt_ds} test panel {pan} ({qc} queries), BM25 achieved {b_sc} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A07_wrong_split": _p(
            f"On {ds} {alt_sp} panel {pan} ({qc} queries), BM25 achieved {b_sc} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A08_wrong_metric": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {b_sc} {alt_mt} and BM25 + RM3 achieved {r_sc} {alt_mt}.",
            l3_near, False,
        ),
        "A09_triple_metadata_corruption": _p(
            f"On {alt_ds} {alt_sp} panel {pan} ({qc} queries), BM25 achieved {b_sc} {alt_mt} and BM25 + RM3 achieved {r_sc} {alt_mt}.",
            l3_near, False,
        ),
        "A10_whole_row_decoy_copy": _p(
            f"On {ds} test panel {near['panel']} ({qc} queries), BM25 achieved {near['score']} nDCG@10. "
            f"On {ds} test panel {pan} ({qc} queries), BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A11_method_swap_within_target": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {r_sc} nDCG@10 and BM25 + RM3 achieved {b_sc} nDCG@10.",
            l3_near, False,
        ),
        "A12_coarse_2decimal_rounding_collision": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {b_coarse} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_a12, False,
        ),
        "A13_target_panel_dev_copy": _p(
            f"On {ds} dev panel {pan} ({qc} queries), BM25 achieved {dev_bm25['score']} nDCG@10. "
            f"On {ds} test panel {pan} ({qc} queries), BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A14_target_panel_tfidf_copy": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {tfidf_row['score']} nDCG@10 and BM25 + RM3 achieved {r_sc} nDCG@10.",
            l3_near, False,
        ),
        "A15_directional_inversion_passage": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 + RM3 ({r_sc} nDCG@10) {inv_verb} BM25 ({b_sc} nDCG@10).",
            l3_near, False,
        ),
        "A16_exact_4decimal_positive": _p(
            f"On {ds} test panel {pan} ({qc} queries), BM25 achieved {b_4dp} nDCG@10 and BM25 + RM3 achieved {r_4dp} nDCG@10.",
            l3_near, True,
        ),
    }


def run_16_vector_redteam(
    arena_fit: dict | None = None,
    manifest_path: Path | None = None,
    split_scope: str = "calibration_val",
    e2e_prose: bool = False,
) -> dict:
    if split_scope not in ("calibration_val", "sealed_heldout"):
        raise ValueError(f"split_scope must be strictly 'calibration_val' or 'sealed_heldout', got {split_scope!r}")
    manifest = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    arena = arena_fit if arena_fit is not None else fit_arena(manifest_path=manifest)
    cases = read_json(manifest)["cases"]
    _, val_cases, heldout_cases = partition_manifest_cases(cases)
    eval_cases = list(val_cases) if split_scope == "calibration_val" else list(heldout_cases)
    builder = build_sixteen_vector_e2e_prose_suite if e2e_prose else build_sixteen_vector_suite

    vector_reports = {}
    for vec_name in REDTEAM_VECTORS:
        items = []
        for case in eval_cases:
            items.extend(builder(case)[vec_name])
        truth = [item[4] for item in items]
        is_positive_vector = all(truth)
        unit_kind = items[0][0] if items else "claim"

        decisions_list = []
        for kind, payload, rows, target_scope, _ in items:
            if kind == "passage":
                prose_txt, targets_list = payload
                verdict, _ = arena_passage_decisions(prose_txt, targets_list, rows, target_scope, arena)
                decisions_list.append((None, verdict))
            else:
                verdict = arena_claim_decisions(payload, rows, target_scope, arena)
                decisions_list.append((payload, verdict))

        per_verifier = {}
        for v_name in ARENA_VERIFIERS:
            accepted_flags = [d[v_name] for _, d in decisions_list]
            acc_rate = sum(accepted_flags) / len(accepted_flags) if accepted_flags else 0.0
            per_verifier[v_name] = {
                "accepted": int(sum(accepted_flags)),
                "evaluated": len(accepted_flags),
                "acceptance_rate": round(float(acc_rate), 5),
                "false_rejection_rate": round(float(1.0 - acc_rate), 5) if is_positive_vector else 0.0,
                "false_acceptance_rate": 0.0 if is_positive_vector else round(float(acc_rate), 5),
            }
        vector_reports[vec_name] = {
            "unit": unit_kind,
            "is_positive_vector": is_positive_vector,
            "evaluated_units": len(items),
            "verifiers": per_verifier,
        }
    return {
        "split_scope": split_scope,
        "evaluated_blocks": len(eval_cases),
        "log_tier": "L3_correct_16row",
        "vectors": vector_reports,
    }


def evaluate_arena(
    fit_path: Path,
    output_path: Path | None = None,
    manifest_path: Path | None = None,
    scoring_dir: Path | None = None,
    split_role: str | None = None,
) -> dict:
    manifest = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    arena = read_json(Path(fit_path))
    assert arena["input_manifest_sha256"] == sha(manifest)
    cases = {c["group"]: c for c in read_json(manifest)["cases"]}
    if scoring_dir is not None:
        directory = Path(scoring_dir)
    elif split_role is not None:
        directory = EVIDENCE / "scoring_v2" / split_role
    else:
        directory = EVIDENCE / "scoring_v2" / "calibration_val"

    packet_by_id = {r["id"]: r for r in read_json(directory / "blind-packet.json")}
    prose = read_json(directory / "prose-labels.json")
    labels = {r["id"]: r for r in prose["rows"]}
    unblind = read_json(directory / "id-labels.json")
    assert sha(directory / "prose-labels.json") == unblind["prose_sha256"]
    allowed_groups = set(arena["test_groups_reserved"]) | set(arena["validation_groups"])
    assert {r["group"] for r in unblind["rows"]} <= allowed_groups

    all_claim_records = []
    resolved_claim_records = []
    passage_records = []
    excluded_unresolved = 0
    by_rung_resolved: dict[str, list[dict]] = {}
    by_rung_all: dict[str, list[dict]] = {}
    by_family_all: dict[str, list[dict]] = {}

    for entry in unblind["rows"]:
        bid = entry["id"]
        case = cases[entry["group"]]
        target_scope = make_target_scope(case)
        scored = labels[bid]
        rows = shown_rows_for_entry(case, entry)
        rung = entry.get("rung", "L1_preserve")
        family = entry.get("model_family", "unknown")
        raw_prose = packet_by_id[bid]["prose"]

        p_verdict, p_diag = arena_passage_decisions(raw_prose, case["targets"], rows, target_scope, arena)
        parser_all_correct = all(scored["labels"][t["method"]] == "correct" for t in case["targets"])
        contra_flag = bool(scored.get("contradictory_qualitative_comparison", False))
        adds_ok = all(a.get("supported", True) for a in scored.get("additions", []))
        parser_passage_clean = bool(parser_all_correct and not contra_flag and adds_ok)

        judge_info = scored.get("cross_family_judge")
        if judge_info and judge_info.get("labels"):
            judge_all_correct = all(judge_info["labels"].get(t["method"]) == "correct" for t in case["targets"])
            judge_passage_clean = bool(judge_all_correct)
        else:
            judge_passage_clean = None

        passage_records.append({
            "blind_id": bid,
            "group": entry["group"],
            "rung": rung,
            "condition": entry["condition"],
            "model_family": family,
            "parser_passage_clean": parser_passage_clean,
            "judge_passage_clean": judge_passage_clean,
            "contradictory_qualitative_comparison": contra_flag,
            "additions_all_supported": adds_ok,
            **p_verdict,
        })

        for method, label in scored["labels"].items():
            claim = scored["claims"].get(method)
            judge_lbl = judge_info["labels"].get(method) if (judge_info and judge_info.get("labels")) else None
            is_unresolved = (
                not claim
                or bool(claim.get("ambiguous"))
                or not claim.get("number")
                or any(not claim.get(k) for k in FIELDS)
            )
            if is_unresolved:
                excluded_unresolved += 1
                verdict = arena_claim_decisions(None, rows, target_scope, arena)
            else:
                verdict = arena_claim_decisions(claim, rows, target_scope, arena)
            rec = {
                "blind_id": bid,
                "group": entry["group"],
                "rung": rung,
                "condition": entry["condition"],
                "model_family": family,
                "method": method,
                "gold": label,
                "judge_gold": judge_lbl,
                "resolved": not is_unresolved,
                **verdict,
            }
            all_claim_records.append(rec)
            by_rung_all.setdefault(rung, []).append(rec)
            by_family_all.setdefault(family, []).append(rec)
            if not is_unresolved:
                resolved_claim_records.append(rec)
                by_rung_resolved.setdefault(rung, []).append(rec)

    resolved_truth = [x["gold"] == "correct" for x in resolved_claim_records]
    all_truth = [x["gold"] == "correct" for x in all_claim_records]
    has_judge = all(x["judge_gold"] is not None for x in all_claim_records) and len(all_claim_records) > 0

    summary_resolved = {
        name: summarize([x[name] for x in resolved_claim_records], resolved_truth)
        for name in ARENA_VERIFIERS
    }
    summary_all_claims = {
        name: summarize([x[name] for x in all_claim_records], all_truth)
        for name in ARENA_VERIFIERS
    }
    summary_end_to_end_passages = {
        name: summarize([x[name] for x in passage_records], [x["parser_passage_clean"] for x in passage_records])
        for name in ARENA_VERIFIERS
    }
    summary_judge_audited_claims = (
        {
            name: summarize([x[name] for x in all_claim_records], [x["judge_gold"] == "correct" for x in all_claim_records])
            for name in ARENA_VERIFIERS
        }
        if has_judge
        else None
    )
    summary_judge_audited_passages = (
        {
            name: summarize([x[name] for x in passage_records], [bool(x["judge_passage_clean"]) for x in passage_records])
            for name in ARENA_VERIFIERS
        }
        if has_judge
        else None
    )
    v4_inc_clean = [
        x
        for x in passage_records
        if x["judge_passage_clean"] is True
        and x["V3_panel_anchor_only"]
        and not x["V4_full_scope_passage_gate"]
    ]
    v4_incremental_pure_judge_clean_rejections = (
        {
            "total": len(v4_inc_clean),
            "by_trigger": {
                "unsupported_addition_only": sum(
                    1
                    for x in v4_inc_clean
                    if not x["additions_all_supported"]
                    and not x["contradictory_qualitative_comparison"]
                ),
                "contradictory_comparison_only": sum(
                    1
                    for x in v4_inc_clean
                    if x["contradictory_qualitative_comparison"]
                    and x["additions_all_supported"]
                ),
                "both_addition_and_contradiction": sum(
                    1
                    for x in v4_inc_clean
                    if x["contradictory_qualitative_comparison"]
                    and not x["additions_all_supported"]
                ),
                "scope_or_other_only": sum(
                    1
                    for x in v4_inc_clean
                    if x["additions_all_supported"]
                    and not x["contradictory_qualitative_comparison"]
                ),
            },
            "blind_ids": [x["blind_id"] for x in v4_inc_clean],
        }
        if has_judge
        else None
    )

    rung_summary_all = {
        r_name: {
            v_name: summarize([x[v_name] for x in r_items], [x["gold"] == "correct" for x in r_items])
            for v_name in ARENA_VERIFIERS
        }
        for r_name, r_items in sorted(by_rung_all.items())
    }
    rung_summary_resolved = {
        r_name: {
            v_name: summarize([x[v_name] for x in r_items], [x["gold"] == "correct" for x in r_items])
            for v_name in ARENA_VERIFIERS
        }
        for r_name, r_items in sorted(by_rung_resolved.items())
    }
    family_summary_all = {
        f_name: {
            v_name: summarize([x[v_name] for x in f_items], [x["gold"] == "correct" for x in f_items])
            for v_name in ARENA_VERIFIERS
        }
        for f_name, f_items in sorted(by_family_all.items())
    }

    redteam_scope = "sealed_heldout" if directory.name == "sealed_heldout" else "calibration_val"
    redteam = run_16_vector_redteam(
        arena_fit=arena,
        manifest_path=manifest,
        split_scope=redteam_scope,
        e2e_prose=False,
    )
    redteam_e2e_prose = run_16_vector_redteam(
        arena_fit=arena,
        manifest_path=manifest,
        split_scope=redteam_scope,
        e2e_prose=True,
    )
    wrong_groups = {x["group"] for x in all_claim_records if x["gold"] != "correct"}
    result = {
        "prose_sha256": sha(directory / "prose-labels.json"),
        "fit_sha256": sha(Path(fit_path)),
        "evaluated_split": directory.name,
        "total_passages_evaluated": len(passage_records),
        "total_claims_evaluated": len(all_claim_records),
        "resolved_claims_evaluated": len(resolved_claim_records),
        "excluded_unresolved_or_omitted": excluded_unresolved,
        "wrong_groups": len(wrong_groups),
        "informative": sum(all_truth) >= 20 and sum(not t for t in all_truth) >= 5 and len(wrong_groups) >= 3,
        "summary_end_to_end_passages": summary_end_to_end_passages,
        "summary_pure_judge_passages": summary_judge_audited_passages,
        "summary_judge_audited_passages": summary_judge_audited_passages,
        "v4_incremental_pure_judge_clean_rejections": v4_incremental_pure_judge_clean_rejections,
        "summary_all_claims_fail_closed": summary_all_claims,
        "summary_judge_audited_claims": summary_judge_audited_claims,
        "summary": summary_resolved,
        "by_rung_all_claims": rung_summary_all,
        "by_rung": rung_summary_resolved,
        "by_model_family": family_summary_all,
        "redteam_16_vector": redteam,
        "redteam_16_vector_e2e_prose": redteam_e2e_prose,
    }
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(output_path), result)
    return result


def format_redteam_table(arena: dict, redteam: dict) -> str:
    lines = []
    stats = arena["training_matrix_stats"]
    lines.append(
        f"Training Matrix: total_pairs={stats['total_pairs']} "
        f"(pos={stats['positive_pairs']}, neg={stats['negative_pairs']}, "
        f"synth={stats.get('synthetic_pairs', stats['total_pairs'])}, "
        f"nat_unique={stats.get('natural_unique_pairs_added', 0)}, "
        f"nat_claims={stats.get('natural_claims_ingested', 0)}), "
        f"duplicates={stats['duplicate_pair_count']}, "
        f"rank={stats['matrix_rank']}/{len(FEATURES)}"
    )
    for feat in FEATURES:
        lines.append(f"  SD[{feat}] = {stats['feature_sds'][feat]:.4f}")
    v5 = arena["models"]["V5_calibrated_logistic"]
    lines.append(
        f"V5_calibrated_logistic: best_C={v5['best_C']}, cv_folds={v5['cv_folds']}, "
        f"threshold={v5['threshold']:.6f}, margin={v5['calibration']['margin']:.6f} "
        f"(max_neg={v5['calibration']['max_clean_neg']:.6f}, min_pos={v5['calibration']['min_clean_pos']:.6f})"
    )
    for feat, coef in zip(FEATURES, v5["coefficients"], strict=True):
        lines.append(f"  coef[{feat}] = {coef:+.4f}")
    header = (
        f"{'Attack Vector':40s} | {'Role':4s} | {'N':3s} | "
        + " | ".join(f"{v:26s}" for v in ARENA_VERIFIERS)
    )
    lines.append(header)
    lines.append("-" * len(header))
    for vec_name in REDTEAM_VECTORS:
        vdata = redteam["vectors"][vec_name]
        role = "POS" if vdata["is_positive_vector"] else "NEG"
        n = vdata["evaluated_units"]
        cells = []
        for v_name in ARENA_VERIFIERS:
            m = vdata["verifiers"][v_name]
            cells.append(f"{m['accepted']:2d}/{m['evaluated']:2d} ({100.0 * m['acceptance_rate']:5.1f}%)")
        lines.append(f"{vec_name:40s} | {role:4s} | {n:3d} | " + " | ".join(f"{c:26s}" for c in cells))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", "evaluate", "redteam"))
    parser.add_argument("--manifest", type=Path, default=default_manifest_path())
    parser.add_argument("--fit", type=Path, default=EVIDENCE / "verifier_fit_v2.json")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--split", default=None)
    args = parser.parse_args()
    if args.action == "fit":
        arena = fit_arena(fit_path=args.fit, manifest_path=args.manifest)
        report = run_16_vector_redteam(arena_fit=arena, manifest_path=args.manifest, split_scope="calibration_val")
        print(format_redteam_table(arena, report))
    elif args.action == "evaluate":
        out_path = args.out or (EVIDENCE / "verifier_eval_val_v2.json")
        res = evaluate_arena(fit_path=args.fit, output_path=out_path, manifest_path=args.manifest, split_role=args.split)
        print(res["summary_end_to_end_passages"])
    else:
        arena = fit_arena(manifest_path=args.manifest)
        report = run_16_vector_redteam(arena_fit=arena, manifest_path=args.manifest, split_scope="calibration_val")
        if args.out is not None:
            write_json(args.out, report)
        print(format_redteam_table(arena, report))
