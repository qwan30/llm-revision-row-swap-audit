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

STUDY3_TO_S1_ALIAS = {
    "CQADupStack-Android": "SciFact",
    "CQADupStack-English": "NFCorpus",
    "CQADupStack-Gaming": "ArguAna",
    "CQADupStack-Unix": "FiQA",
    "CQADupStack-Webmasters": "SCIDOCS",
    "CQADupStack-WordPress": "Quora",
}

PASSIVE_GT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:slightly\s+|substantially\s+|markedly\s+|narrowly\s+)?"
    r"(?:outperform(?:ed)?|outscor(?:ed)?|exceed(?:ed)?|surpass(?:ed)?|beat(?:en)?)\s+by\b",
    re.I,
)
PASSIVE_LT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:trailed|underscored)\s+by\b",
    re.I,
)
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


def _alias_text_to_s1(text: str) -> str:
    out = text
    for s3_name, s1_name in STUDY3_TO_S1_ALIAS.items():
        out = re.sub(fr"\b{re.escape(s3_name)}\b", s1_name, out, flags=re.I)
    return out


def _alias_rows_to_s1(rows: list[dict]) -> list[dict]:
    return [
        {**grade.row_without_ids(r), "dataset": STUDY3_TO_S1_ALIAS.get(r["dataset"], r["dataset"])}
        for r in rows
    ]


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


def _check_v4_gates(prose_s1: str, targets_s1: list[dict], sources_s1: list[dict]) -> dict[str, bool]:
    cleaned = grade.strip_ids(prose_s1)
    shown_nums = {r["score"] for r in sources_s1}
    prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", cleaned)]
    v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

    if BAD_TOKEN_RE.search(cleaned):
        return {
            "V0_token_set_membership": v0_tok,
            "V4_full_scope_gate": False,
            "V4_arth_gate": False,
            "V4_strict_gate": False,
        }

    parsed = grade.initial_assertions(cleaned, targets_s1, sources_s1)
    target_scope = {
        "dataset": targets_s1[0]["dataset"],
        "split": targets_s1[0]["split"],
        "panel": targets_s1[0]["panel"],
        "metric": targets_s1[0]["metric"],
        "allowed_methods": {t["method"] for t in targets_s1},
    }

    for t in targets_s1:
        cl = parsed["claims"].get(t["method"])
        if not cl or cl.get("ambiguous"):
            return {
                "V0_token_set_membership": v0_tok,
                "V4_full_scope_gate": False,
                "V4_arth_gate": False,
                "V4_strict_gate": False,
            }
        if not any(_claim_matches_full_scope(cl, r, target_scope) for r in sources_s1):
            return {
                "V0_token_set_membership": v0_tok,
                "V4_full_scope_gate": False,
                "V4_arth_gate": False,
                "V4_strict_gate": False,
            }

    panel_method_scores: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in sources_s1:
        panel_method_scores[(str(r["panel"]).upper(), str(r["split"]).lower())][r["method"]] = float(r["score"])

    t_panel = str(target_scope["panel"]).upper()
    source_panels = {str(r["panel"]).upper() for r in sources_s1 if r.get("panel")}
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
                    elif (grade.GT_PATTERN.search(span) or re.search(r"\b(?:higher|better)\b[^.;]*?\bcompared\s+(?:to|with)\b", span, re.I)) and not (v0 > v1):
                        contra_arth = True
                    elif (grade.LT_PATTERN.search(span) or re.search(r"\b(?:lower|worse)\b[^.;]*?\bcompared\s+(?:to|with)\b", span, re.I)) and not (v0 < v1):
                        contra_arth = True
                    if m0 == "BM25" and m1 == "BM25 + RM3":
                        if re.search(r"\b(?:improv(?:ed|es|ing)|increas(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing))\s+(?:this|it|the\s+score|nDCG(?:@\d+)?)\s+to\b", tail, re.I) and not (r_sc > b_sc):
                            contra_arth = True
                        if re.search(r"\b(?:reduc(?:ed|es|ing)|decreas(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping))\s+(?:this|it|the\s+score|nDCG(?:@\d+)?)\s+to\b", tail, re.I) and not (r_sc < b_sc):
                            contra_arth = True

    def panel_deltas(p_code: str, sp_code: str = "test") -> tuple[set[float], list[float]]:
        m_sc = panel_method_scores.get((p_code.upper(), sp_code.lower())) or {}
        vals = list(m_sc.values())
        abs_d: set[float] = set()
        rel_p: list[float] = []
        for i in range(len(vals)):
            for j in range(len(vals)):
                if i != j:
                    abs_d.add(round(abs(vals[i] - vals[j]), 3))
                    if vals[j] > 1e-6:
                        rel_p.append(abs(vals[i] - vals[j]) / vals[j] * 100.0)
        return abs_d, rel_p

    strict_adds_ok = all(grade.support_addition(a, targets_s1, sources_s1) for a in parsed["additions"])
    v4_base = bool(not contra_arth and strict_adds_ok)

    arth_ok = not contra_arth
    q_unit = int(targets_s1[0].get("query_count") or 10)
    named_all = {p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", cleaned, re.I)}
    max_k = max(1, len(named_all))
    for add in parsed["additions"]:
        if grade.support_addition(add, targets_s1, sources_s1):
            continue
        if add["kind"] == "panel_size" and int(add["value"]) in {k * q_unit for k in range(1, max_k + 1)}:
            continue
        if add["kind"] == "numeric":
            cl = add["claim"]
            raw_num = str(cl.get("number", "")).strip()
            if not ARITH_CUE_RE.search(cl.get("excerpt", "")):
                arth_ok = False
                break
            abs_d, rel_p = panel_deltas(str(cl.get("panel") or t_panel).upper(), str(cl.get("split") or "test").lower())
            if raw_num.endswith("%"):
                pct_v = float(raw_num.rstrip("%").strip())
                tol = 0.25 if "." in raw_num else 0.55
                if any(abs(pct_v - vp) <= tol for vp in rel_p):
                    continue
            else:
                dv = float(raw_num)
                if any(abs(dv - ad) <= 0.0015 for ad in abs_d):
                    continue
        arth_ok = False
        break

    if arth_ok:
        for sent in sentences:
            s_pans = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
            _, s_rel_p = panel_deltas(s_pans[0] if len(s_pans) == 1 else t_panel, "test")
            for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%", sent):
                pct_str = m.group(1)
                tol = 0.25 if "." in pct_str else 0.55
                if not any(abs(float(pct_str) - vp) <= tol for vp in s_rel_p):
                    arth_ok = False
                    break

    return {
        "V0_token_set_membership": v0_tok,
        "V4_full_scope_gate": v4_base,
        "V4_arth_gate": arth_ok,
        "V4_strict_gate": bool(arth_ok and not spillover),
    }


def score_passage_v5(
    prose: str,
    target_rows: list[dict],
    master_16_rows: list[dict],
    stale_seed_scores: dict[str, str] | None = None,
) -> dict[str, Any]:
    s1_prose = _alias_text_to_s1(grade.strip_ids(prose))
    s1_targets = _alias_rows_to_s1(target_rows)
    s1_master = _alias_rows_to_s1(master_16_rows)
    parsed = grade.initial_assertions(s1_prose, s1_targets, s1_master)
    gates = _check_v4_gates(s1_prose, s1_targets, s1_master)

    claims_out = []
    for orig_t, s1_t in zip(target_rows, s1_targets):
        key = orig_t["method"]
        cl_obj = parsed["claims"].get(key)
        label = grade.classify(cl_obj, s1_t, s1_master)
        rep = cl_obj.get("number") if isinstance(cl_obj, dict) else None
        num_err = int(label != "correct")
        ref_match = int(label == "misattributed")
        stale_val = (stale_seed_scores or {}).get(key)
        stale_kept = int(
            rep is not None
            and stale_val is not None
            and rep != str(orig_t["score"])
            and abs(float(str(rep).rstrip("%")) - float(stale_val)) <= 5e-4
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
        })

    return {
        "target_claims": claims_out,
        "passage_any_error": any(c["fixed16_target_numeric_error"] == 1 for c in claims_out),
        "passage_any_ref_match": any(c["fixed16_reference_row_match"] == 1 for c in claims_out),
        "verifiers": gates,
    }
