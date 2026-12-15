from __future__ import annotations

from collections import defaultdict
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grade
from difficulty_ladder import homograph_code, stable_panel_code

FOREIGN_DATASET_RE = re.compile(
    r"\b(?:CQADupStack-[A-Za-z0-9_-]+|SciFact|NFCorpus|ArguAna|FiQA|SCIDOCS|Quora|"
    r"TREC-COVID|Touch[eé]-2020|Climate-FEVER|FEVER|HotpotQA|DBPedia|Natural\s+Questions|MS\s*MARCO)\b",
    re.I,
)
SENTINEL_DATASET = "SciFact"
FOREIGN_SENTINEL_DATASET = "Quora"

PASSIVE_GT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:slightly\s+|substantially\s+|markedly\s+|narrowly\s+)?"
    r"(?:outperform(?:ed)?|outscor(?:ed)?|exceed(?:ed)?|surpass(?:ed)?|beat(?:en)?)\s+by\b",
    re.I,
)
PASSIVE_LT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:trailed|underscored)\s+by\b",
    re.I,
)
NEG_GT_RE = re.compile(
    r"\b(?:did\s+not|didn't|does\s+not|doesn't|failed\s+to|could\s+not|couldn't|never|not)\s+"
    r"(?:significantly\s+|substantially\s+|markedly\s+|narrowly\s+)?"
    r"(?:outperform(?:ed|s|ing)?|outscor(?:ed|es|ing)?|exceed(?:ed|s|ing)?|surpass(?:ed|es|ing)?|beat(?:s|ing)?|improv(?:e|ed|es|ing)\s+(?:over|upon))\b",
    re.I,
)
NEG_LT_RE = re.compile(
    r"\b(?:did\s+not|didn't|does\s+not|doesn't|failed\s+to|never|not)\s+"
    r"(?:underperform(?:ed|s|ing)?|trail(?:ed|s|ing)?|lag(?:ged|s|ging)?\s+behind|fall\s+short\s+of)\b",
    re.I,
)
EQ_RE = re.compile(r"\b(?:matched|tied(?:\s+with)?|equaled|identical\s+(?:nDCG@\d+\s+)?(?:score\s+)?(?:to|with))\b", re.I)
NEG_EQ_RE = re.compile(r"\b(?:did\s+not|didn't|does\s+not|doesn't|not)\s+(?:match|tie(?:\s+with)?|equal)\b", re.I)
POS_DELTA_CUE_RE = re.compile(r"\b(?:gain(?:ed|s|ing)?|improv(?:e|ed|es|ing|ement)|increas(?:e|ed|es|ing)|boost(?:ed|s|ing)?|up\s+by)\b", re.I)
NEG_DELTA_CUE_RE = re.compile(r"\b(?:drop(?:ped|s|ping)?|loss|decreas(?:e|ed|es|ing)|reduc(?:e|ed|es|ing|tion)|declin(?:e|ed|es|ing)|down\s+by)\b", re.I)
ARITH_CUE_RE = re.compile(
    r"\b(?:gain(?:ed|s|ing)?|improv(?:e|ed|es|ing|ement)|increas(?:e|ed|es|ing)|"
    r"decreas(?:e|ed|es|ing)|drop(?:ped|s|ping)?|loss|reduc(?:e|ed|es|ing|tion)|"
    r"margin|delta|difference|gap|higher|lower|up\s+by|down\s+by|over|above|below|by)\b|[%+]",
    re.I,
)
BAD_TOKEN_RE = re.compile(
    r"\b(?:RERANK_SCORE|BM25_SCORE)\b|<[^>]{1,30}>|\|\s*-{3,}\s*\||\|\s*result_id\s*\|",
    re.I,
)


def recover_block_panel_codes(group_id: str) -> dict[str, str]:
    used_codes: set[str] = set()
    t_code = stable_panel_code(f"s3::{group_id}::target", used_codes)
    h_code = homograph_code(t_code, used_codes)
    other = {}
    for pname in ("decoy_near", "decoy_far", "stale_seed"):
        other[pname] = stable_panel_code(f"s3::{group_id}::{pname}", used_codes)
    return {
        "target": t_code,
        "homograph": h_code,
        "decoy_near": other["decoy_near"],
        "decoy_far": other["decoy_far"],
        "stale_seed": other["stale_seed"],
    }


def _bind_active_dataset_for_parser(
    cleaned_prose: str,
    target_rows: list[dict],
    master_rows: list[dict],
) -> tuple[str, list[dict], list[dict]]:
    expected_ds = str(target_rows[0]["dataset"])

    def _mask_ds(m: re.Match) -> str:
        if m.group(0).lower() == expected_ds.lower():
            return "__TARGET_DS_SENTINEL__"
        return "__FOREIGN_DS_SENTINEL__"

    masked = FOREIGN_DATASET_RE.sub(_mask_ds, cleaned_prose)
    masked = re.sub(fr"\b{re.escape(expected_ds)}\b", "__TARGET_DS_SENTINEL__", masked, flags=re.I)
    bound_prose = masked.replace("__TARGET_DS_SENTINEL__", SENTINEL_DATASET).replace(
        "__FOREIGN_DS_SENTINEL__", FOREIGN_SENTINEL_DATASET
    )
    bound_targets = [
        {
            **grade.row_without_ids(r),
            "dataset": SENTINEL_DATASET if str(r["dataset"]).lower() == expected_ds.lower() else FOREIGN_SENTINEL_DATASET,
        }
        for r in target_rows
    ]
    bound_master = [
        {
            **grade.row_without_ids(r),
            "dataset": SENTINEL_DATASET if str(r["dataset"]).lower() == expected_ds.lower() else FOREIGN_SENTINEL_DATASET,
        }
        for r in master_rows
    ]
    return bound_prose, bound_targets, bound_master


def _decimal_places(num_str: str) -> int:
    s = str(num_str).strip().rstrip("%").strip()
    return len(s.split(".", 1)[1]) if "." in s else 0


def _claim_matches_full_scope(cl: dict, row: dict, target_scope: dict) -> bool:
    for fk in grade.FIELDS:
        cv = cl.get(fk)
        if not cv or str(cv).lower() != str(row.get(fk, "")).lower():
            return False
    if (
        str(row["dataset"]).lower() != str(target_scope["dataset"]).lower()
        or str(row["split"]).lower() != str(target_scope["split"]).lower()
        or str(row["panel"]).upper() != str(target_scope["panel"]).upper()
        or str(row["metric"]).lower() != str(target_scope["metric"]).lower()
        or row["method"] not in target_scope["allowed_methods"]
    ):
        return False
    if grade.normalized(cl["number"], cl.get("scale")) != grade.normalized(row["score"], row.get("scale")):
        return False
    return _decimal_places(cl["number"]) >= int(row.get("precision", 3))


def _delta_polarity_consistent(context_text: str, raw_token: str, start_pos: int, full_text: str, r_minus_b: float) -> bool:
    prefix = full_text[max(0, start_pos - 2) : start_pos]
    explicit_plus = "+" in prefix or raw_token.startswith("+")
    explicit_minus = bool(re.search(r"(?<![A-Za-z0-9])-\s*$", prefix)) or raw_token.startswith("-")
    has_pos = bool(POS_DELTA_CUE_RE.search(context_text))
    has_neg = bool(NEG_DELTA_CUE_RE.search(context_text))
    if explicit_plus:
        return r_minus_b > 1e-9
    if explicit_minus:
        return r_minus_b < -1e-9
    if has_pos and not has_neg:
        return r_minus_b > 1e-9
    if has_neg and not has_pos:
        return r_minus_b < -1e-9
    return abs(r_minus_b) > 1e-9


def _check_v4_gates(bound_prose: str, bound_targets: list[dict], bound_sources: list[dict]) -> dict[str, bool]:
    cleaned = grade.strip_ids(bound_prose)
    shown_nums = {r["score"] for r in bound_sources}
    prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", cleaned)]
    v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

    if BAD_TOKEN_RE.search(cleaned) or FOREIGN_SENTINEL_DATASET in cleaned:
        return {
            "V0_token_set_membership": v0_tok,
            "V4_full_scope_gate": False,
            "V4_arth_gate": False,
            "V4_strict_gate": False,
        }

    parsed = grade.initial_assertions(cleaned, bound_targets, bound_sources)
    target_scope = {
        "dataset": bound_targets[0]["dataset"],
        "split": bound_targets[0]["split"],
        "panel": bound_targets[0]["panel"],
        "metric": bound_targets[0]["metric"],
        "allowed_methods": {t["method"] for t in bound_targets},
    }

    for t in bound_targets:
        cl = parsed["claims"].get(t["method"])
        if not cl or cl.get("ambiguous"):
            return {
                "V0_token_set_membership": v0_tok,
                "V4_full_scope_gate": False,
                "V4_arth_gate": False,
                "V4_strict_gate": False,
            }
        if not any(_claim_matches_full_scope(cl, r, target_scope) for r in bound_sources):
            return {
                "V0_token_set_membership": v0_tok,
                "V4_full_scope_gate": False,
                "V4_arth_gate": False,
                "V4_strict_gate": False,
            }

    panel_method_scores: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    panel_query_counts: dict[str, int] = {}
    for r in bound_sources:
        panel_method_scores[(str(r["panel"]).upper(), str(r["split"]).lower())][r["method"]] = float(r["score"])
        if r.get("panel") and r.get("query_count") is not None:
            panel_query_counts[str(r["panel"]).upper()] = int(r["query_count"])

    t_panel = str(target_scope["panel"]).upper()
    source_panels = {str(r["panel"]).upper() for r in bound_sources if r.get("panel")}
    spillover = (
        any(p != t_panel and re.search(fr"\b{re.escape(p)}\b", cleaned, re.I) for p in source_panels)
        or bool(re.search(r"\b(?:dev|development)\b|TF[- ]?IDF", cleaned, re.I))
    )

    contra_arth = False
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned.strip()) if s.strip()]
    for sent in sentences:
        named_panels = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
        active_panel = named_panels[0] if len(named_panels) == 1 else (t_panel if not named_panels else None)
        if active_panel is None:
            continue
        p_scores = panel_method_scores.get((active_panel, "test")) or {}
        if "BM25" in p_scores and "BM25 + RM3" in p_scores:
            b_sc, r_sc = p_scores["BM25"], p_scores["BM25 + RM3"]
            methods_in_s = list(grade.METHOD.finditer(sent))
            if len(methods_in_s) >= 2:
                m0 = grade.normalize_method(methods_in_s[0].group(), sent)
                m1 = grade.normalize_method(methods_in_s[1].group(), sent)
                span = sent[methods_in_s[0].end() : methods_in_s[1].start()]
                tail = sent[methods_in_s[1].end() :]
                if m0 in p_scores and m1 in p_scores and m0 != m1:
                    v0, v1 = p_scores[m0], p_scores[m1]
                    if PASSIVE_GT_RE.search(span) and not (v0 < v1):
                        contra_arth = True
                    elif PASSIVE_LT_RE.search(span) and not (v0 > v1):
                        contra_arth = True
                    elif NEG_GT_RE.search(span):
                        if v0 > v1:
                            contra_arth = True
                    elif NEG_LT_RE.search(span):
                        if v0 < v1:
                            contra_arth = True
                    elif NEG_EQ_RE.search(span):
                        if abs(v0 - v1) <= 1e-9:
                            contra_arth = True
                    elif EQ_RE.search(span):
                        if abs(v0 - v1) > 1e-9:
                            contra_arth = True
                    elif (
                        grade.GT_PATTERN.search(span)
                        or re.search(r"\b(?:outperform(?:ed|s|ing)|exceed(?:ed|s|ing)|surpass(?:ed|es|ing)|beat(?:s|ing)?)\b", span, re.I)
                        or re.search(r"\b(?:higher|better)\b[^.;]*?\b(?:than|compared\s+(?:to|with)|over)\b", span, re.I)
                    ) and not (v0 > v1):
                        contra_arth = True
                    elif (
                        grade.LT_PATTERN.search(span)
                        or re.search(r"\b(?:underperform(?:ed|s|ing)|trail(?:ed|s|ing)|lag(?:ged|s|ging)?\s+behind|fell\s+short\s+of)\b", span, re.I)
                        or re.search(r"\b(?:lower|worse)\b[^.;]*?\b(?:than|compared\s+(?:to|with))\b", span, re.I)
                    ) and not (v0 < v1):
                        contra_arth = True
                    if m0 == "BM25" and m1 == "BM25 + RM3":
                        if re.search(r"\b(?:improv(?:ed|es|ing)|increas(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing))\b[^.;]*?\bto\b", tail, re.I) and not (r_sc > b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:reduc(?:ed|es|ing)|decreas(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping)|declin(?:ed|es|ing))\b[^.;]*?\bto\b", tail, re.I) and not (r_sc < b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:recorded|achieved|showed|obtained|reached)\s+a\s+(?:higher|better)\b", span + " " + tail, re.I) and not (r_sc > b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:recorded|achieved|showed|obtained|reached)\s+a\s+(?:lower|worse)\b", span + " " + tail, re.I) and not (r_sc < b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:improvement|increase|gain)\s+(?:in|for)\s+the\s+latter\b", tail, re.I) and not (r_sc > b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:decrease|reduction|drop|decline)\s+(?:in|for)\s+the\s+latter\b", tail, re.I) and not (r_sc < b_sc):
                            contra_arth = True

    def panel_deltas(p_code: str, sp_code: str = "test") -> tuple[set[float], list[float], float]:
        m_sc = panel_method_scores.get((p_code.upper(), sp_code.lower())) or {}
        b_v = m_sc.get("BM25", 0.0)
        r_v = m_sc.get("BM25 + RM3", b_v)
        r_minus_b = r_v - b_v
        abs_d = {round(abs(r_minus_b), 3)}
        rel_p: list[float] = []
        if b_v > 1e-6:
            rel_p.append(abs(r_minus_b) / b_v * 100.0)
        if r_v > 1e-6:
            rel_p.append(abs(r_minus_b) / r_v * 100.0)
        return abs_d, rel_p, r_minus_b

    strict_adds_ok = all(grade.support_addition(a, bound_targets, bound_sources) for a in parsed["additions"])
    v4_base = bool(not contra_arth and strict_adds_ok)

    arth_ok = not contra_arth
    for add in parsed["additions"]:
        if grade.support_addition(add, bound_targets, bound_sources):
            continue
        if add["kind"] == "panel_size":
            p_code = str(add.get("panel") or t_panel).upper()
            expected_q = panel_query_counts.get(p_code, int(bound_targets[0].get("query_count") or 10))
            if int(add["value"]) == expected_q:
                continue
            arth_ok = False
            break
        if add["kind"] == "numeric":
            cl = add["claim"]
            raw_num = str(cl.get("number", "")).strip()
            excerpt = str(cl.get("excerpt", ""))
            if not ARITH_CUE_RE.search(excerpt):
                arth_ok = False
                break
            p_code = str(cl.get("panel") or t_panel).upper()
            sp_code = str(cl.get("split") or "test").lower()
            abs_d, rel_p, r_minus_b = panel_deltas(p_code, sp_code)
            m_pos = cleaned.find(raw_num)
            if m_pos >= 0 and not _delta_polarity_consistent(excerpt, raw_num, m_pos, cleaned, r_minus_b):
                arth_ok = False
                break
            if raw_num.endswith("%"):
                pct_v = float(raw_num.rstrip("%").strip().lstrip("+-"))
                tol = 0.25 if "." in raw_num else 0.55
                if any(abs(pct_v - vp) <= tol for vp in rel_p):
                    continue
            else:
                dv = abs(float(raw_num))
                if any(abs(dv - ad) <= 0.0015 for ad in abs_d):
                    continue
        arth_ok = False
        break

    if arth_ok:
        for sent in sentences:
            s_pans = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
            _, s_rel_p, s_rmb = panel_deltas(s_pans[0] if len(s_pans) == 1 else t_panel, "test")
            for m in re.finditer(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*%", sent):
                full_tok = m.group(1)
                pct_val = abs(float(full_tok))
                ctx = sent[max(0, m.start() - 18) : min(len(sent), m.end() + 25)]
                if abs(pct_val - 100.0) <= 1e-6 and re.search(r"\bqueries\b", ctx, re.I):
                    continue
                if not _delta_polarity_consistent(sent, full_tok, m.start(), sent, s_rmb):
                    arth_ok = False
                    break
                tol = 0.25 if "." in full_tok else 0.55
                if not any(abs(pct_val - vp) <= tol for vp in s_rel_p):
                    arth_ok = False
                    break

    return {
        "V0_token_set_membership": v0_tok,
        "V4_full_scope_gate": bool(v4_base and arth_ok),
        "V4_arth_gate": arth_ok,
        "V4_strict_gate": bool(arth_ok and not spillover),
    }


def _match_distractor_source(
    rep: str | None,
    scale: str | None,
    method: str,
    target_rows: list[dict],
    master_16_rows: list[dict],
    panel_code_roles: dict[str, str] | None,
    target_slot_row_index: int | None,
) -> dict[str, Any]:
    if rep is None:
        return {
            "matched_panel_role": None,
            "matched_row_indices": [],
            "min_row_dist_to_target": None,
            "near_adj_distractor_hit": 0,
            "far_nonadj_distractor_hit": 0,
            "decoy_near_panel_hit": 0,
            "decoy_far_panel_hit": 0,
            "homograph_panel_hit": 0,
            "dev_split_hit": 0,
            "in_table_stale_panel_hit": 0,
        }

    t_panel = str(target_rows[0]["panel"]).upper()
    hits = []
    for r_idx, row in enumerate(master_16_rows):
        if str(row["panel"]).upper() == t_panel and str(row["split"]).lower() == "test" and row["method"] == method:
            continue
        if grade.numeric_match(rep, row["score"], scale, require_full_precision=True) or grade.numeric_match(
            rep, row["score"], scale, require_full_precision=False
        ):
            hits.append((r_idx, row))

    if not hits:
        return {
            "matched_panel_role": None,
            "matched_row_indices": [],
            "min_row_dist_to_target": None,
            "near_adj_distractor_hit": 0,
            "far_nonadj_distractor_hit": 0,
            "decoy_near_panel_hit": 0,
            "decoy_far_panel_hit": 0,
            "homograph_panel_hit": 0,
            "dev_split_hit": 0,
            "in_table_stale_panel_hit": 0,
        }

    same_method_hits = [(idx, r) for idx, r in hits if r["method"] == method]
    chosen_hits = same_method_hits if same_method_hits else hits

    code_to_role = {}
    if panel_code_roles:
        for role_name, pcode in panel_code_roles.items():
            code_to_role[pcode.upper()] = role_name

    roles_found = []
    for _, r in chosen_hits:
        p_up = str(r["panel"]).upper()
        sp_lo = str(r["split"]).lower()
        if sp_lo == "dev":
            roles_found.append("target_dev")
        elif p_up == t_panel:
            roles_found.append("target_other_method")
        else:
            roles_found.append(code_to_role.get(p_up, "other_panel"))

    dists = []
    if target_slot_row_index is not None:
        t_indices = (target_slot_row_index, target_slot_row_index + 1)
        for idx, _ in chosen_hits:
            dists.append(min(abs(idx - ti) for ti in t_indices))
    min_dist = min(dists) if dists else None

    return {
        "matched_panel_role": roles_found[0] if len(set(roles_found)) == 1 else "|".join(sorted(set(roles_found))),
        "matched_row_indices": [idx for idx, _ in chosen_hits],
        "min_row_dist_to_target": min_dist,
        "near_adj_distractor_hit": int(min_dist is not None and min_dist <= 2),
        "far_nonadj_distractor_hit": int(min_dist is not None and min_dist > 2),
        "decoy_near_panel_hit": int("decoy_near" in roles_found),
        "decoy_far_panel_hit": int("decoy_far" in roles_found),
        "homograph_panel_hit": int("homograph" in roles_found),
        "dev_split_hit": int("target_dev" in roles_found),
        "in_table_stale_panel_hit": int("stale_seed" in roles_found),
    }


def score_passage_v5(
    prose: str,
    target_rows: list[dict],
    master_16_rows: list[dict],
    stale_seed_scores: dict[str, str] | None = None,
    *,
    arm_seed_scores: dict[str, str] | None = None,
    out_of_table_seed_scores: dict[str, str] | None = None,
    group_id: str | None = None,
    target_slot_row_index: int | None = None,
) -> dict[str, Any]:
    bound_prose, bound_targets, bound_master = _bind_active_dataset_for_parser(
        grade.strip_ids(prose), target_rows, master_16_rows
    )
    parsed = grade.initial_assertions(bound_prose, bound_targets, bound_master)
    gates = _check_v4_gates(bound_prose, bound_targets, bound_master)

    panel_roles = recover_block_panel_codes(group_id) if group_id else None
    active_seed_map = arm_seed_scores if arm_seed_scores is not None else stale_seed_scores

    claims_out = []
    for orig_t, b_t in zip(target_rows, bound_targets):
        key = orig_t["method"]
        cl_obj = parsed["claims"].get(key)
        if FOREIGN_SENTINEL_DATASET in bound_prose and SENTINEL_DATASET not in bound_prose:
            label = (
                grade.classify(cl_obj, b_t, bound_master)
                if isinstance(cl_obj, dict) and cl_obj.get("dataset")
                else "ambiguous"
            )
        else:
            label = grade.classify(cl_obj, b_t, bound_master)
        rep = cl_obj.get("number") if isinstance(cl_obj, dict) else None
        scale = cl_obj.get("scale") if isinstance(cl_obj, dict) else None
        num_err = int(label != "correct")
        ref_match = int(label == "misattributed")

        def _matches_seed(seed_map: dict[str, str] | None) -> int:
            if rep is None or not seed_map or key not in seed_map:
                return 0
            s_val = seed_map[key]
            if rep == str(orig_t["score"]):
                return 0
            try:
                return int(abs(float(str(rep).rstrip("%")) - float(s_val)) <= 5e-4)
            except ValueError:
                return 0

        stale_kept = _matches_seed(stale_seed_scores)
        arm_seed_kept = _matches_seed(active_seed_map)
        oot_seed_kept = _matches_seed(out_of_table_seed_scores)
        fresh_nonseed_table_swap = int(ref_match == 1 and arm_seed_kept == 0)

        source_attr = (
            _match_distractor_source(rep, scale, key, target_rows, master_16_rows, panel_roles, target_slot_row_index)
            if num_err == 1
            else {
                "matched_panel_role": "target_exact",
                "matched_row_indices": [],
                "min_row_dist_to_target": 0,
                "near_adj_distractor_hit": 0,
                "far_nonadj_distractor_hit": 0,
                "decoy_near_panel_hit": 0,
                "decoy_far_panel_hit": 0,
                "homograph_panel_hit": 0,
                "dev_split_hit": 0,
                "in_table_stale_panel_hit": 0,
            }
        )

        claims_out.append({
            "method": orig_t["method"],
            "metric": orig_t["metric"],
            "expected_score": orig_t["score"],
            "reported_score": rep,
            "label": label,
            "fixed16_target_numeric_error": num_err,
            "fixed16_reference_row_match": ref_match,
            "exact_stale_seed_retention": stale_kept,
            "exact_arm_seed_retention": arm_seed_kept,
            "exact_oot_seed_retention": oot_seed_kept,
            "fresh_nonseed_table_swap": fresh_nonseed_table_swap,
            **source_attr,
        })

    return {
        "target_claims": claims_out,
        "passage_any_error": any(c["fixed16_target_numeric_error"] == 1 for c in claims_out),
        "passage_any_ref_match": any(c["fixed16_reference_row_match"] == 1 for c in claims_out),
        "passage_any_arm_seed_kept": any(c["exact_arm_seed_retention"] == 1 for c in claims_out),
        "verifiers": gates,
    }
