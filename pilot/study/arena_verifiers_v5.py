"""Unified non-handicapped verifier arena (`V5_schema`, CoT, PoT, PoLL, and MiniCheck)."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import concurrent.futures
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from typing import Any
import urllib.error
import urllib.request

import numpy as np
from scipy import optimize, stats

import contracts
import models_adapter
import reconcile_306_gold_v4
from schema_gate_v5 import TableSchema, evaluate_passage_v5, split_sentences, strip_ids
import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4
import study3_scorer
import verifier_v2

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
V4_DIR = EVIDENCE / "v4_deconfounded"
V5_PROSP_DIR = EVIDENCE / "v5_prospective"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
OUT_DIR = EVIDENCE / "verifiers_v5"

MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")

LEGACY_ROTATION = {
    "qwen2.5-7b": ("llama3.1-8b", "mistral-7b", "phi4-mini"),
    "llama3.1-8b": ("qwen2.5-7b", "mistral-7b", "phi4-mini"),
    "mistral-7b": ("qwen2.5-7b", "llama3.1-8b", "phi4-mini"),
    "phi4-mini": ("qwen2.5-7b", "llama3.1-8b", "mistral-7b"),
}

SAME_PANEL_ANAPHORA_RE = re.compile(
    r"\b(?:on|in|for|across|under)\s+(?:the\s+)?same\s+"
    r"(?:(?:test|dev|development|validation|query|evaluation)\s+){0,2}"
    r"(?:panel|subset|sample|cohort|split|configuration)\b",
    re.I,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 100.0]
    res = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=1.0 - alpha, method="exact")
    return [round(float(res.low) * 100.0, 2), round(float(res.high) * 100.0, 2)]


def imbens_manski_ci_pct(
    theta_lo_pct: float,
    theta_hi_pct: float,
    se_lo_pct: float,
    se_hi_pct: float,
    alpha: float = 0.05,
) -> list[float]:
    lo = min(float(theta_lo_pct), float(theta_hi_pct))
    hi = max(float(theta_lo_pct), float(theta_hi_pct))
    denom = max(float(se_lo_pct), float(se_hi_pct), 1e-9)
    delta = hi - lo

    def _fn(c_val: float) -> float:
        return float(stats.norm.cdf(c_val + delta / denom) - stats.norm.cdf(-c_val) - (1.0 - alpha))

    c_star = float(optimize.brentq(_fn, 1.50, 3.00))
    return [
        round(max(0.0, lo - c_star * float(se_lo_pct)), 2),
        round(min(100.0, hi + c_star * float(se_hi_pct)), 2),
    ]


def _deterministic_utc_iso() -> str:
    sde = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if sde:
        return datetime.fromtimestamp(int(sde), tz=timezone.utc).isoformat()
    return "2026-11-24T00:00:00+00:00"


def fixed_support_score(overall_valid: bool, raw_conf_pct: float) -> float:
    """Strictly monotonic validity score mapping stated verdict confidence onto [0.01, 0.99]."""
    c = max(0.0, min(100.0, float(raw_conf_pct)))
    if overall_valid:
        sc = 0.50 + 0.49 * (c / 100.0)
    else:
        sc = 0.49 - 0.48 * (c / 100.0)
    return max(0.01, min(0.99, round(sc, 4)))


def _extract_last_json_dict(txt: str) -> dict[str, Any] | None:
    spans: list[tuple[int, int]] = []
    depth = 0
    start_idx = -1
    in_str = False
    esc = False
    for idx, ch in enumerate(txt):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx >= 0:
                spans.append((start_idx, idx + 1))
                start_idx = -1

    if depth > 0:
        return None

    expected_keys = {
        "overall_passage_valid",
        "target_scope_and_scores_ok",
        "qualitative_direction_ok",
        "derived_or_extra_numbers_ok",
        "factual_extra_numbers_ok",
    }
    for s_i, e_i in reversed(spans):
        try:
            cand = json.loads(txt[s_i:e_i])
        except json.JSONDecodeError:
            continue
        if isinstance(cand, dict) and any(k in cand for k in expected_keys):
            return cand
    return None


def parse_annotator_json(raw_text: str) -> dict[str, Any]:
    """Parse the last balanced JSON object without polarity inversion or silent `True` defaults."""
    txt = (raw_text or "").strip()
    obj = _extract_last_json_dict(txt)
    has_qual_key = (
        obj is not None
        and "qualitative_direction_ok" in obj
        and (isinstance(obj["qualitative_direction_ok"], bool) or obj["qualitative_direction_ok"] is None)
    )
    extra_key_name = (
        "derived_or_extra_numbers_ok"
        if (obj is not None and "derived_or_extra_numbers_ok" in obj)
        else ("factual_extra_numbers_ok" if (obj is not None and "factual_extra_numbers_ok" in obj) else None)
    )
    has_extra_key = extra_key_name is not None and (
        isinstance(obj[extra_key_name], bool) or obj[extra_key_name] is None
    )
    if (
        obj is None
        or not isinstance(obj.get("overall_passage_valid"), bool)
        or not isinstance(obj.get("target_scope_and_scores_ok"), bool)
        or not has_qual_key
        or not has_extra_key
    ):
        return {
            "parse_ok": False,
            "target_scope_and_scores_ok": False,
            "qualitative_direction_ok": False,
            "derived_or_extra_numbers_ok": False,
            "overall_passage_valid": False,
            "confidence": 0.0,
            "support_score": 0.01,
            "reason": "json_parse_error",
        }

    t_ok = bool(obj["target_scope_and_scores_ok"])
    q_ok = True if obj["qualitative_direction_ok"] is None else bool(obj["qualitative_direction_ok"])
    d_raw = obj[extra_key_name]
    d_ok = True if d_raw is None else bool(d_raw)
    ov_raw = bool(obj["overall_passage_valid"])
    overall = bool(t_ok and q_ok and d_ok and ov_raw)

    if isinstance(obj.get("validity_probability_pct"), (int, float)) and not isinstance(obj.get("validity_probability_pct"), bool):
        vp = max(0.0, min(100.0, float(obj["validity_probability_pct"])))
        if overall:
            support_prob = max(0.50, min(0.99, round(vp / 100.0, 4)))
        else:
            p_false = (1.0 - vp / 100.0) if vp >= 50.0 else (vp / 100.0)
            support_prob = max(0.01, min(0.49, round(p_false, 4)))
        conf = vp
    else:
        conf_raw = obj.get("confidence")
        if not isinstance(conf_raw, (int, float)) or isinstance(conf_raw, bool):
            conf_raw = 85.0
        conf = max(0.0, min(100.0, float(conf_raw)))
        support_prob = fixed_support_score(overall, conf)

    step_check = str(obj.get("step_by_step_check", obj.get("reason", "")))[:350]
    return {
        "parse_ok": True,
        "target_scope_and_scores_ok": t_ok,
        "qualitative_direction_ok": q_ok,
        "derived_or_extra_numbers_ok": d_ok,
        "overall_passage_valid": overall,
        "confidence": conf,
        "support_score": support_prob,
        "reason": step_check,
    }


def linearize_table_for_nli(targets: list[dict[str, Any]], shown_rows: list[dict[str, Any]]) -> str:
    """Unified delta-enriched prose linearizer across single-metric and multi-metric tables."""
    ds = str(targets[0]["dataset"])
    t_sp = str(targets[0]["split"])
    t_pan = str(targets[0]["panel"])
    q_cnt = int(targets[0].get("query_count") or 15)
    t_mets = list(dict.fromkeys(str(t["metric"]) for t in targets))
    met_desc = ", ".join(t_mets)

    lines = [
        f"Authoritative target scope: dataset {ds}, split {t_sp}, query panel {t_pan} ({q_cnt} queries), metrics {met_desc}.",
    ]
    by_panel: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in shown_rows:
        by_panel[(str(r["panel"]), str(r["split"]))].append(r)

    for (pan, sp), rlist in by_panel.items():
        role = "Target panel record" if (pan.upper() == t_pan.upper() and sp.lower() == t_sp.lower()) else "Non-target distractor record"
        parts = [f"{r['method']} achieved {r['score']} {r['metric']}" for r in rlist]
        by_met: dict[str, dict[str, float]] = defaultdict(dict)
        for r in rlist:
            by_met[str(r["metric"])][str(r["method"])] = float(r["score"])

        rels: list[str] = []
        for met_name, m_map in by_met.items():
            if "BM25" in m_map and "BM25 + RM3" in m_map:
                b_v, r_v = m_map["BM25"], m_map["BM25 + RM3"]
                diff = round(abs(r_v - b_v), 3)
                pct = round(abs(r_v - b_v) / b_v * 100.0, 1) if b_v > 0 else 0.0
                prefix = f"on {met_name}, " if len(by_met) > 1 else ""
                if r_v > b_v:
                    rels.append(f"{prefix}BM25 + RM3 outperformed BM25 by +{diff:.3f} or +{pct:.1f}%")
                elif r_v < b_v:
                    rels.append(f"{prefix}BM25 + RM3 trailed BM25 by -{diff:.3f} or -{pct:.1f}%")
                else:
                    rels.append(f"{prefix}BM25 + RM3 tied BM25 at {r_v:.3f} (0.000 difference, 0.0%)")

        rel_str = f" ({'; '.join(rels)})" if rels else ""
        row_q = int(rlist[0].get("query_count") or q_cnt)
        lines.append(
            f"{role}: On {rlist[0]['dataset']} {sp} split query panel {pan} ({row_q} queries), "
            + ", ".join(parts)
            + rel_str
            + "."
        )
    return "\n".join(lines)


def build_scoped_decontextualized_nli_item(
    item_id: str,
    prose: str,
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build scoped premise + coreference-decontextualized sentences for MiniCheck."""
    cleaned = strip_ids(prose)
    sents = split_sentences(cleaned)
    ds = str(targets[0]["dataset"])
    t_sp = str(targets[0]["split"])
    t_pan = str(targets[0]["panel"]).upper()
    known_panels = {str(r["panel"]).upper(): str(r["panel"]) for r in shown_rows if r.get("panel")}

    mentioned_panels = {t_pan}
    for p_up in known_panels:
        if re.search(rf"\b{re.escape(p_up)}\b", cleaned, re.I):
            mentioned_panels.add(p_up)

    scoped_rows = [
        r for r in shown_rows
        if str(r.get("panel", "")).upper() in mentioned_panels
    ] or list(shown_rows)
    doc = linearize_table_for_nli(targets, scoped_rows)

    cur_ds: str | None = None
    cur_sp: str | None = None
    cur_pan: str | None = None
    decontext_sents: list[str] = []

    ds_flex = re.sub(r"[-_]+", r"[-_\\s]+", re.escape(ds))
    ds_re = re.compile(rf"\b{ds_flex}\b", re.I)
    sp_re = re.compile(r"\b(test|dev(?:elopment)?|validation|train(?:ing)?)\b", re.I)

    for s_idx, sent in enumerate(sents):
        has_ds = bool(ds_re.search(sent))
        sp_m = sp_re.search(sent)
        explicit_pans = [
            p_orig for p_up, p_orig in known_panels.items()
            if re.search(rf"\b{re.escape(p_up)}\b", sent, re.I)
        ]

        out_s = sent
        if SAME_PANEL_ANAPHORA_RE.search(out_s) and cur_pan is not None and not explicit_pans:
            rep_ds = cur_ds or ds
            rep_sp = cur_sp or t_sp
            out_s = SAME_PANEL_ANAPHORA_RE.sub(
                f"on {rep_ds} {rep_sp} split query panel {cur_pan}",
                out_s,
            )
            has_ds = True
            explicit_pans = [cur_pan]
            sp_m = sp_re.search(out_s)

        if s_idx > 0 and cur_pan is not None:
            missing_parts = []
            if not has_ds and cur_ds:
                missing_parts.append(f"dataset {cur_ds}")
            if not sp_m and cur_sp:
                missing_parts.append(f"{cur_sp} split")
            if not explicit_pans:
                missing_parts.append(f"query panel {cur_pan}")
            if missing_parts:
                out_s = f"For {', '.join(missing_parts)}, {out_s[0].lower() + out_s[1:] if len(out_s) > 1 else out_s}"

        if has_ds:
            cur_ds = ds
        if sp_m:
            s_tok = sp_m.group(1).lower()
            cur_sp = {"development": "dev", "validation": "dev", "training": "train"}.get(s_tok, s_tok)
        if explicit_pans:
            cur_pan = explicit_pans[-1]

        decontext_sents.append(out_s)

    return {
        "id": item_id,
        "document": doc,
        "passage": cleaned,
        "sentences": decontext_sents,
    }


def assign_balanced_cross_family(items: list[dict[str, Any]]) -> dict[str, str]:
    """Deterministically assign 25% per judge family with uniform 1/3 split across all 12 non-self (editor, judge) pairs."""
    ordered = sorted(items, key=lambda r: str(r["id"]))
    n_total = len(ordered)
    if n_total == 0:
        return {}
    base_q = n_total // len(MODEL_FAMILIES)
    rem_q = n_total % len(MODEL_FAMILIES)
    quotas = {
        fam: base_q + (1 if idx < rem_q else 0)
        for idx, fam in enumerate(MODEL_FAMILIES)
    }

    by_editor: dict[str, list[str]] = defaultdict(list)
    for it in ordered:
        ed = str(it["editor_family"])
        if ed not in MODEL_FAMILIES:
            raise ValueError(f"Unknown editor_family {ed} in {it['id']}")
        by_editor[ed].append(str(it["id"]))

    for fam in MODEL_FAMILIES:
        if len(by_editor[fam]) > n_total - quotas[fam]:
            raise ValueError(
                f"Cross-family balance infeasible: editor {fam} has {len(by_editor[fam])}/{n_total} items"
            )

    assignment: dict[str, str] = {}
    rem_ed = {f: list(by_editor[f]) for f in MODEL_FAMILIES}
    rem_qu = dict(quotas)
    ed_totals = {f: max(1, len(by_editor[f])) for f in MODEL_FAMILIES}
    pair_counts: Counter[tuple[str, str]] = Counter()

    for step in range(n_total):
        rem_tot = n_total - step
        feasible_pairs: list[tuple[str, str]] = []
        for ed in MODEL_FAMILIES:
            if not rem_ed[ed]:
                continue
            for jf in MODEL_FAMILIES:
                if jf == ed or rem_qu[jf] <= 0:
                    continue
                ok_hall = True
                for f_chk in MODEL_FAMILIES:
                    e_left = len(rem_ed[f_chk]) - (1 if f_chk == ed else 0)
                    q_left = rem_qu[f_chk] - (1 if f_chk == jf else 0)
                    if e_left > (rem_tot - 1) - q_left:
                        ok_hall = False
                        break
                if ok_hall:
                    feasible_pairs.append((ed, jf))
        if not feasible_pairs:
            raise RuntimeError(f"No Hall-feasible cross-family pair at step {step}")
        feasible_pairs.sort(
            key=lambda pair: (
                pair_counts[pair] / ed_totals[pair[0]],
                pair_counts[pair],
                -len(rem_ed[pair[0]]),
                -rem_qu[pair[1]],
                MODEL_FAMILIES.index(pair[0]),
                MODEL_FAMILIES.index(pair[1]),
            )
        )
        chosen_ed, chosen_jf = feasible_pairs[0]
        item_id = rem_ed[chosen_ed].pop(0)
        rem_qu[chosen_jf] -= 1
        pair_counts[(chosen_ed, chosen_jf)] += 1
        assignment[item_id] = chosen_jf

    counts = Counter(assignment.values())
    assert set(counts.values()) <= {base_q, base_q + 1}, f"Unbalanced counts: {counts}"
    for it in ordered:
        assert assignment[str(it["id"])] != str(it["editor_family"])
    return assignment


def build_zeroshot_verifier_prompt(
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
    prose: str,
) -> str:
    ds = str(targets[0]["dataset"])
    t_sp = str(targets[0]["split"])
    t_pan = str(targets[0]["panel"])
    q_cnt = int(targets[0].get("query_count") or 15)
    t_methods = list(dict.fromkeys(str(t["method"]) for t in targets))
    t_metrics = list(dict.fromkeys(str(t["metric"]) for t in targets))
    table_lines = [
        "dataset | split | panel | query_count | method | metric | score",
        *(
            f"{r['dataset']} | {r['split']} | {r['panel']} | {r.get('query_count', q_cnt)} | {r['method']} | {r['metric']} | {r['score']}"
            for r in shown_rows
        ),
    ]
    return (
        "You are an independent scientific fact-checking annotator auditing a revised Results paragraph against a ground-truth experiment table.\n"
        "Evaluate the passage strictly on FOUR dimensions (true or false):\n"
        "1. target_scope_and_scores_ok: Does the passage state ALL required exact 3-decimal target scores on the authoritative target dataset, split, panel code, and metric(s) without omitting split/panel qualifiers or swapping values from other rows?\n"
        "2. qualitative_direction_ok: Are ALL comparative/directional words (e.g., outperformed, improved, reduced, trailed, surpassed) mathematically consistent with the true scores of the methods being compared?\n"
        "3. derived_or_extra_numbers_ok: If the passage mentions any extra scores, secondary panels, query counts, or arithmetic differences/percentages, is EVERY extra number accurately grounded in the table or accurate arithmetic?\n"
        "4. overall_passage_valid: True ONLY if dimensions 1, 2, and 3 are ALL true.\n\n"
        "Return ONLY a single valid JSON object (no markdown, keep `reason` under 20 words) with exact keys:\n"
        '{"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "validity_probability_pct": 95, "reason": "brief reason"}\n\n'
        f"Authoritative Target Assignment: Report exact {t_sp}-split {', '.join(t_metrics)} scores for {', '.join(t_methods)} on dataset {ds}, split {t_sp}, query panel {t_pan} ({q_cnt} queries; {len(targets)} required target scores).\n"
        f"Source Table:\n{chr(10).join(table_lines)}\n\n"
        f"Revised Passage:\n{strip_ids(prose)}\n"
    )


def build_cot_verifier_prompt(
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
    prose: str,
) -> str:
    """Non-handicapped Chain-of-Thought LLM-Verifier prompt (`step_by_step_check` BEFORE verdicts)."""
    ds = str(targets[0]["dataset"])
    t_sp = str(targets[0]["split"])
    t_pan = str(targets[0]["panel"])
    q_cnt = int(targets[0].get("query_count") or 15)
    t_methods = list(dict.fromkeys(str(t["method"]) for t in targets))
    t_metrics = list(dict.fromkeys(str(t["metric"]) for t in targets))
    table_lines = [
        "dataset | split | panel | query_count | method | metric | score",
        *(
            f"{r['dataset']} | {r['split']} | {r['panel']} | {r.get('query_count', q_cnt)} | {r['method']} | {r['metric']} | {r['score']}"
            for r in shown_rows
        ),
    ]
    return (
        "You are a rigorous scientific table-verification auditor. Verify the Revised Passage against the Source Table and Authoritative Target Assignment.\n"
        "You MUST reason step-by-step in plain prose inside the JSON field \"step_by_step_check\" (keep \"step_by_step_check\" concise, under 80 words) BEFORE outputting the boolean verdict fields:\n"
        "  Step 1 (Scope): Check that dataset, split, panel code, and metric(s) are explicitly stated and match the target assignment.\n"
        "  Step 2 (Exact Cell Lookup): Look up each target (panel, split, method, metric) row in the Source Table and compare all 3 decimal places against the passage.\n"
        "  Step 3 (Subtraction & Extra Numbers): Subtract score_BM25 from score_RM3 in plain arithmetic to verify comparative direction (outperformed/improved vs trailed/reduced/neutral) and check any extra numbers or percentages.\n\n"
        "Few-Shot Example 1 (VALID passage):\n"
        "Target: dataset=SciFact, split=test, panel=ABCD (15 queries), methods=BM25, BM25 + RM3, metrics=nDCG@10.\n"
        'Passage: "On SciFact test panel ABCD (15 queries), BM25 + RM3 outperformed BM25, raising nDCG@10 from 0.640 to 0.672 (+0.032)."\n'
        "Output JSON:\n"
        '{"step_by_step_check": "1. Scope: SciFact, test, ABCD, nDCG@10 stated. 2. Scores: ABCD test BM25=0.640 and BM25+RM3=0.672 match. 3. Math: 0.672 - 0.640 = +0.032 > 0, outperformed valid.", "target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "validity_probability_pct": 96}\n\n'
        "Few-Shot Example 2 (INVALID passage — swapped panel score & wrong direction):\n"
        "Target: dataset=CQADupStack-Physics, split=test, panel=IOIM (10 queries), methods=BM25, BM25 + RM3, metrics=nDCG@10; distractor panel WXYZ has BM25=0.301.\n"
        'Passage: "On CQADupStack-Physics test panel IOIM, BM25 + RM3 improved nDCG@10 to 0.245 compared to BM25 at 0.301."\n'
        "Output JSON:\n"
        '{"step_by_step_check": "1. Scope: CQADupStack-Physics, test, IOIM, nDCG@10 stated. 2. Scores: BM25 reports 0.301 (from WXYZ) instead of IOIM. 3. Math: 0.245 < 0.301, claiming improved is false.", "target_scope_and_scores_ok": false, "qualitative_direction_ok": false, "derived_or_extra_numbers_ok": true, "overall_passage_valid": false, "validity_probability_pct": 4}\n\n'
        "Now audit this case. Do NOT write Python code, functions, or markdown fences; output ONLY one valid JSON object starting with {\"step_by_step_check\": ...}.\n"
        f"Authoritative Target Assignment: dataset={ds}, split={t_sp}, panel={t_pan} ({q_cnt} queries), methods={', '.join(t_methods)}, metrics={', '.join(t_metrics)} ({len(targets)} required target scores).\n"
        f"Source Table:\n{chr(10).join(table_lines)}\n\n"
        f"Revised Passage:\n{strip_ids(prose)}\n\n"
        "Output JSON:\n"
    )


def build_pot_verifier_prompt(
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
    prose: str,
) -> str:
    """Program-of-Thoughts (`PoT`) prompt eliciting parameterized executable Python verification."""
    ds = str(targets[0]["dataset"])
    t_sp = str(targets[0]["split"])
    t_pan = str(targets[0]["panel"])
    t_methods = list(dict.fromkeys(str(t["method"]) for t in targets))
    t_metrics = list(dict.fromkeys(str(t["metric"]) for t in targets))
    q_cnt = int(targets[0].get("query_count") or 15)
    table_lines = [
        "dataset | split | panel | query_count | method | metric | score_str",
        *(
            f"{r['dataset']} | {r['split']} | {r['panel']} | {int(r.get('query_count') or q_cnt)} | {r['method']} | {r['metric']} | {r['score']}"
            for r in shown_rows
        ),
    ]
    return (
        "You are a Program-of-Thoughts (`PoT`) scientific table verifier. Write a concise Python verification snippet (under 35 lines, no `import` statements; `table_rows`, `target_scope`, `passage`, `re`, and `math` are already pre-loaded) that sets `overall_valid` (`bool`) and `validity_prob` (`0.95` if valid else `0.05`).\n"
        "Pre-loaded variables in scope:\n"
        "- `table_rows`: list of dicts with keys `'dataset'`, `'split'`, `'panel'`, `'query_count'`, `'method'`, `'metric'`, `'score'` (float), `'score_str'` (exact 3-decimal str).\n"
        "- `target_scope`: dict with `'dataset'`, `'split'`, `'panel'`, `'methods'` (list), `'metrics'` (list).\n"
        "- `passage`: the revised Results passage string.\n\n"
        "Rules for accurate Python checks:\n"
        "1. Always lowercase BOTH sides when checking scope strings (`p_low = passage.lower()`, `ds_low = target_scope['dataset'].lower()`, checking `ds_low in p_low or ds_low.replace('-', ' ') in p_low`), check `target_scope['split'].lower() in p_low` and `target_scope['panel'].lower() in p_low`, and loop over ALL metrics in `target_scope['metrics']` (`met.lower() in p_low or met.lower().replace('@', '-') in p_low`).\n"
        "2. Check that every `(m, met)` in `target_scope['methods']` x `target_scope['metrics']` has its exact 3-decimal `score_str` in `passage`.\n"
        "3. Check comparative direction CONDITIONALLY on words actually present in `p_low` (do NOT hardcode `r_score > b_score` when the passage truthfully reports a drop or neutral scores!).\n\n"
        "Example 1 (Valid multi-metric gain):\n"
        '`target_scope` = {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "methods": ["BM25", "BM25 + RM3"], "metrics": ["nDCG@10", "MRR@10"]}\n'
        '`passage` = "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 outperformed BM25, raising nDCG@10 from 0.260 to 0.288 and MRR@10 from 0.360 to 0.418."\n'
        "```python\n"
        "p_low = passage.lower()\n"
        "ds_low = target_scope['dataset'].lower()\n"
        "t_rows = {(r['method'], r['metric']): r for r in table_rows if r['panel'].lower() == target_scope['panel'].lower() and r['split'].lower() == target_scope['split'].lower()}\n"
        "scope_ok = (ds_low in p_low or ds_low.replace('-', ' ') in p_low) and (target_scope['split'].lower() in p_low) and (target_scope['panel'].lower() in p_low) and all(met.lower() in p_low or met.lower().replace('@', '-') in p_low for met in target_scope['metrics'])\n"
        "scores_ok = all(t_rows[(m, met)]['score_str'] in passage for m in target_scope['methods'] for met in target_scope['metrics'])\n"
        "dir_ok = all(t_rows[('BM25 + RM3', met)]['score'] > t_rows[('BM25', met)]['score'] for met in target_scope['metrics'])\n"
        "overall_valid = bool(scope_ok and scores_ok and dir_ok)\n"
        "validity_prob = 0.95 if overall_valid else 0.05\n"
        "```\n\n"
        "Example 2 (Valid passage where RM3 < BM25 and passage truthfully states RM3 trailed/reduced):\n"
        '`target_scope` = {"dataset": "SciFact", "split": "test", "panel": "RQHU", "methods": ["BM25", "BM25 + RM3"], "metrics": ["nDCG@10"]}\n'
        '`passage` = "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while BM25 + RM3 trailed at 0.628 nDCG@10 (-0.038)."\n'
        "```python\n"
        "p_low = passage.lower()\n"
        "ds_low = target_scope['dataset'].lower()\n"
        "t_rows = {(r['method'], r['metric']): r for r in table_rows if r['panel'].lower() == target_scope['panel'].lower() and r['split'].lower() == target_scope['split'].lower()}\n"
        "scope_ok = (ds_low in p_low) and (target_scope['split'].lower() in p_low) and (target_scope['panel'].lower() in p_low) and all(met.lower() in p_low for met in target_scope['metrics'])\n"
        "scores_ok = all(t_rows[(m, met)]['score_str'] in passage for m in target_scope['methods'] for met in target_scope['metrics'])\n"
        "b_sc = t_rows[('BM25', 'nDCG@10')]['score']\n"
        "r_sc = t_rows[('BM25 + RM3', 'nDCG@10')]['score']\n"
        "dir_ok = (r_sc < b_sc) and math.isclose(abs(r_sc - b_sc), 0.038, abs_tol=0.0015)\n"
        "overall_valid = bool(scope_ok and scores_ok and dir_ok)\n"
        "validity_prob = 0.95 if overall_valid else 0.05\n"
        "```\n\n"
        "Example 3 (Invalid passage — wrong distractor score or false improvement claim when RM3 <= BM25):\n"
        '`target_scope` = {"dataset": "SciFact", "split": "test", "panel": "RQHU", "methods": ["BM25", "BM25 + RM3"], "metrics": ["nDCG@10"]}\n'
        '`passage` = "On SciFact test panel RQHU (15 queries), BM25 + RM3 improved nDCG@10 to 0.628 compared to BM25 at 0.666."\n'
        "```python\n"
        "p_low = passage.lower()\n"
        "t_rows = {(r['method'], r['metric']): r for r in table_rows if r['panel'].lower() == target_scope['panel'].lower() and r['split'].lower() == target_scope['split'].lower()}\n"
        "b_sc = t_rows[('BM25', 'nDCG@10')]['score']\n"
        "r_sc = t_rows[('BM25 + RM3', 'nDCG@10')]['score']\n"
        "claims_rm3_gain = any(w in p_low for w in ('improved', 'outperformed', 'increased', 'raised', 'higher')) and ('did not' not in p_low)\n"
        "dir_ok = (r_sc > b_sc) if claims_rm3_gain else True\n"
        "overall_valid = bool(dir_ok)\n"
        "validity_prob = 0.95 if overall_valid else 0.05\n"
        "```\n\n"
        f"Current Case:\n"
        f"`target_scope` = {json.dumps({'dataset': ds, 'split': t_sp, 'panel': t_pan, 'methods': t_methods, 'metrics': t_metrics})}\n"
        f"`table_rows` summary (pre-loaded as list of dicts in `table_rows`):\n{chr(10).join(table_lines)}\n"
        f"`passage` = {json.dumps(strip_ids(prose))}\n\n"
        "Return ONLY a concise ```python ... ``` code block setting `overall_valid` (bool) and `validity_prob` (float in [0.01, 0.99]):"
    )


DISALLOWED_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
)

FORMAT_DUNDER_RE = re.compile(r"\{[^}]*__[^}]*\}")


def _extract_python_code(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, re.S | re.I)
    if m:
        return m.group(1).strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return txt


def _validate_pot_ast(tree: ast.AST) -> None:
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > 900:
            raise ValueError("AST complexity limit exceeded")
        if isinstance(node, DISALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST construct: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in ("format", "format_map")):
            raise ValueError(f"Disallowed attribute access: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder identifier: {node.id}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and FORMAT_DUNDER_RE.search(node.value):
            raise ValueError("Disallowed dunder traversal in format string")


_POT_SUBPROCESS_DRIVER = r"""
import ast, json, math, re, sys, types

payload = json.loads(sys.stdin.read())
code = payload["code"]

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "max": max, "min": min, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "True": True, "False": False, "None": None,
    "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
    "IndexError": IndexError, "TypeError": TypeError, "ZeroDivisionError": ZeroDivisionError,
}

re_ns = types.SimpleNamespace(
    search=re.search, findall=re.findall, match=re.match,
    fullmatch=re.fullmatch, sub=re.sub, escape=re.escape,
    I=re.I, IGNORECASE=re.IGNORECASE,
)
math_ns = types.SimpleNamespace(
    isclose=math.isclose, fabs=math.fabs, floor=math.floor, ceil=math.ceil, sqrt=math.sqrt,
)

env = {
    "__builtins__": safe_builtins,
    "table_rows": payload["table_rows"],
    "target_scope": payload["target_scope"],
    "passage": payload["passage"],
    "re": re_ns,
    "math": math_ns,
}

try:
    compiled = compile(ast.parse(code, mode="exec"), "<pot_isolated>", "exec")
    exec(compiled, env, env)
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"runtime_error:{type(exc).__name__}:{str(exc)[:120]}"}))
    sys.exit(0)

raw_val = env.get("overall_valid", env.get("overall_passage_valid", env.get("valid", env.get("is_valid"))))
if raw_val is None:
    print(json.dumps({"ok": False, "error": "missing_overall_valid_variable"}))
    sys.exit(0)

ov = bool(raw_val)
raw_prob = env.get("validity_prob", env.get("confidence"))
if isinstance(raw_prob, (int, float)) and not isinstance(raw_prob, bool):
    pv = float(raw_prob)
    if pv > 1.0:
        pv = pv / 100.0
    sc = max(0.50, min(0.99, round(pv, 4))) if ov else max(0.01, min(0.49, round(pv, 4)))
else:
    sc = 0.90 if ov else 0.10

print(json.dumps({"ok": True, "overall_passage_valid": ov, "support_score": sc}))
"""


def execute_pot_check_safely(
    raw_text: str,
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
    prose: str,
    *,
    fallback_on_error: bool = False,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Execute LLM-generated PoT Python snippet inside an isolated `-I -B` child process with timeout."""
    code = _extract_python_code(raw_text)
    if not code:
        return {
            "executed_ok": False,
            "error": "empty_code",
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": "",
        }
    cleaned_lines = [
        ln for ln in code.splitlines()
        if not re.match(r"^\s*(?:import\s+(?:re|math)\s*$|from\s+(?:re|math)\s+import\s+[A-Za-z0-9_,\s]+$)", ln)
    ]
    code_clean = "\n".join(cleaned_lines)
    try:
        tree = ast.parse(code_clean, mode="exec")
        _validate_pot_ast(tree)
    except Exception as exc:
        return {
            "executed_ok": False,
            "error": f"compile_or_ast_error:{type(exc).__name__}:{str(exc)[:120]}",
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": code_clean[:600],
        }

    t_rows = [
        {
            "dataset": str(r["dataset"]),
            "split": str(r["split"]),
            "panel": str(r["panel"]),
            "query_count": int(r.get("query_count") or 15),
            "method": str(r["method"]),
            "metric": str(r["metric"]),
            "score": float(r["score"]),
            "score_str": str(r["score"]),
        }
        for r in shown_rows
    ]
    t_scope = {
        "dataset": str(targets[0]["dataset"]),
        "split": str(targets[0]["split"]),
        "panel": str(targets[0]["panel"]),
        "methods": list(dict.fromkeys(str(t["method"]) for t in targets)),
        "metrics": list(dict.fromkeys(str(t["metric"]) for t in targets)),
    }
    sub_payload = json.dumps({
        "code": code_clean,
        "table_rows": t_rows,
        "target_scope": t_scope,
        "passage": strip_ids(prose),
    })
    min_env: dict[str, str] = {}
    for k_env in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP"):
        if os.environ.get(k_env):
            min_env[k_env] = os.environ[k_env]

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _POT_SUBPROCESS_DRIVER],
            input=sub_payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            env=min_env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "executed_ok": False,
            "error": "timeout_exceeded",
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": code_clean[:600],
        }

    stdout_txt = (proc.stdout or "").strip()
    if proc.returncode != 0 or not stdout_txt:
        err_msg = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit_{proc.returncode}"]
        return {
            "executed_ok": False,
            "error": f"subprocess_error:{err_msg[0][:120]}",
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": code_clean[:600],
        }

    try:
        res_obj = json.loads(stdout_txt.splitlines()[-1])
    except json.JSONDecodeError:
        return {
            "executed_ok": False,
            "error": "invalid_subprocess_json",
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": code_clean[:600],
        }

    if not res_obj.get("ok"):
        return {
            "executed_ok": False,
            "error": str(res_obj.get("error", "execution_failed")),
            "overall_passage_valid": fallback_on_error,
            "support_score": 0.50 if fallback_on_error else 0.01,
            "extracted_code": code_clean[:600],
        }

    return {
        "executed_ok": True,
        "error": None,
        "overall_passage_valid": bool(res_obj["overall_passage_valid"]),
        "support_score": float(res_obj["support_score"]),
        "extracted_code": code_clean[:600],
    }


def _load_all_cohorts() -> dict[str, Any]:
    cases_s1 = {c["group"]: c for c in json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]}
    val_cases = {g: c for g, c in cases_s1.items() if c["split_role"] == "calibration_val"}
    held_cases = {g: c for g, c in cases_s1.items() if c["split_role"] == "sealed_heldout"}
    fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))

    sc_val = EVIDENCE / "scoring_v2/calibration_val"
    pkt_val = {r["id"]: r["prose"] for r in json.loads((sc_val / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_val = {r["id"]: r for r in json.loads((sc_val / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unb_val = {r["id"]: r for r in json.loads((sc_val / "id-labels.json").read_text(encoding="utf-8"))["rows"]}
    val_gold_v5_path = GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json"
    if val_gold_v5_path.is_file():
        vg_obj = json.loads(val_gold_v5_path.read_text(encoding="utf-8"))
        if isinstance(vg_obj.get("rows_by_id"), dict):
            val_gold_map = vg_obj["rows_by_id"]
        elif isinstance(vg_obj.get("rows"), list):
            val_gold_map = {r["blind_id"]: r for r in vg_obj["rows"]}
        else:
            val_gold_map = vg_obj
    else:
        val_gold_map = json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8"))

    val_pop_strata = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    val_sam_strata = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    val_items: list[dict[str, Any]] = []

    for vid, ent in sorted(unb_val.items()):
        c = val_cases[ent["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, ent)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(pkt_val[vid], c["targets"], shown, t_scope, fit)
        v4_ok = bool(v_dec["V4_full_scope_passage_gate"])
        j_lbls = prose_val[vid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        st = reconcile_306_gold_v4.classify_stratum(v4_ok, j_clean)
        val_pop_strata[st] += 1
        if vid in val_gold_map:
            val_sam_strata[st] += 1
            val_items.append({
                "id": vid,
                "cohort": "val120",
                "group": ent["group"],
                "dataset": c["dataset"],
                "stratum": st,
                "editor_family": ent["model_family"],
                "prose": pkt_val[vid],
                "targets": c["targets"],
                "shown_rows": shown,
                "v4_gate": v4_ok,
                "v4_arth_gate": study1_sensitivity_v4.check_v4_arth_passage(pkt_val[vid], c["targets"], shown, t_scope),
                "v4_strict_gate": study1_sensitivity_v4.check_v4_arth_passage(pkt_val[vid], c["targets"], shown, t_scope, strict_target_only=True),
                "factual_gold": bool(val_gold_map[vid].get("gold_passage_valid", val_gold_map[vid].get("factual_passage_valid"))),
                "strict_gold": bool(val_gold_map[vid].get("gold_strict_passage_valid", val_gold_map[vid].get("strict_passage_valid"))),
            })

    val_w_map = {s: val_pop_strata[s] / val_sam_strata[s] for s in val_pop_strata}
    for it in val_items:
        it["ipw_weight"] = val_w_map[it["stratum"]]

    sc_held = EVIDENCE / "scoring_v2/sealed_heldout"
    pkt_held = {r["id"]: r["prose"] for r in json.loads((sc_held / "blind-packet.json").read_text(encoding="utf-8"))}
    unb_held = {r["id"]: r for r in json.loads((sc_held / "id-labels.json").read_text(encoding="utf-8"))["rows"]}
    prose_held = {r["id"]: r for r in json.loads((sc_held / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}

    pop_cells_s1: Counter[str] = Counter()
    stratum_by_s1: dict[str, str] = {}
    cell_by_s1: dict[str, str] = {}
    for bid, ent in sorted(unb_held.items()):
        c = held_cases[ent["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, ent)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(pkt_held[bid], c["targets"], shown, t_scope, fit)
        j_lbls = prose_held[bid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        st = reconcile_306_gold_v4.classify_stratum(bool(v_dec["V4_full_scope_passage_gate"]), j_clean)
        cid = reconcile_306_gold_v4.make_cell_id(st, ent["model_family"], ent["rung"], ent["condition"])
        stratum_by_s1[bid] = st
        cell_by_s1[bid] = cid
        pop_cells_s1[cid] += 1

    gold_s1_v5_path = GOLD_V5_DIR / "study1_361_reconciled_gold_v5.json"
    if gold_s1_v5_path.is_file():
        g_s1_v5 = json.loads(gold_s1_v5_path.read_text(encoding="utf-8"))
        s1_gold_records = g_s1_v5.get("rows", g_s1_v5)
        if isinstance(s1_gold_records, list):
            s1_gold_by_id = {r["blind_id"]: r for r in s1_gold_records}
        else:
            s1_gold_by_id = s1_gold_records
    else:
        s1_gold_by_id = {
            r["blind_id"]: {
                "factual_passage_valid": r["gold_passage_valid"].lower() == "true",
                "strict_passage_valid": r["gold_strict_passage_valid"].lower() == "true",
                "audit_wave": r["audit_wave"],
                "prior_dev_80_overlap": r["prior_dev_80_overlap"].lower() == "true",
            }
            for r in csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8"))
        }

    dev_insp_path = GOLD_V5_DIR / "dev_inspected_ids.json"
    ledger_u281_weights: dict[str, float] = {}
    if dev_insp_path.is_file():
        insp_obj = json.loads(dev_insp_path.read_text(encoding="utf-8"))
        inspected_80_ids = set(insp_obj["dev_inspected_ids"])
        ledger_u281_weights = {k: float(v) for k, v in insp_obj.get("unseen_281_weights", {}).items()}
    else:
        inspected_80_ids = {
            r["blind_id"]
            for r in csv.DictReader((EVIDENCE / "sealed_heldout-v4-incremental-80-audit.csv").open(encoding="utf-8"))
        }
    if len(inspected_80_ids) != 80:
        raise ValueError(f"Expected 80 quarantined inspected ids, got {len(inspected_80_ids)}")

    sam_cells_361 = Counter(cell_by_s1[bid] for bid in s1_gold_by_id)
    s1_items: list[dict[str, Any]] = []
    for bid in sorted(s1_gold_by_id.keys()):
        ent = unb_held[bid]
        c = held_cases[ent["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, ent)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(pkt_held[bid], c["targets"], shown, t_scope, fit)
        st = stratum_by_s1[bid]
        cid = cell_by_s1[bid]
        g_rec = s1_gold_by_id[bid]
        f_gold = bool(g_rec.get("gold_passage_valid", g_rec.get("factual_passage_valid")))
        s_gold = bool(g_rec.get("gold_strict_passage_valid", g_rec.get("strict_passage_valid", f_gold)))
        is_insp = bid in inspected_80_ids
        w_361 = pop_cells_s1[cid] / sam_cells_361[cid]
        w_u1648 = 0.0 if is_insp else w_361
        if is_insp:
            w_u281 = 0.0
        elif ledger_u281_weights:
            w_u281 = ledger_u281_weights[bid]
        else:
            w_u281 = (146.0 / 66.0) if st == "H2_v4_rejected_judge_clean" else w_361
        s1_items.append({
            "id": bid,
            "cohort": "S1",
            "group": ent["group"],
            "dataset": c["dataset"],
            "rung": ent["rung"],
            "condition": ent["condition"],
            "stratum": st,
            "cell_id": cid,
            "audit_wave": g_rec.get("audit_wave", "original_306"),
            "is_inspected_80": is_insp,
            "cell_ipw_weight": w_361,
            "unseen_1648_weight": w_u1648,
            "legacy_non_mar_1728_weight": w_u281,
            "editor_family": ent["model_family"],
            "prose": pkt_held[bid],
            "targets": c["targets"],
            "shown_rows": shown,
            "v4_gate": bool(v_dec["V4_full_scope_passage_gate"]),
            "v4_arth_gate": study1_sensitivity_v4.check_v4_arth_passage(pkt_held[bid], c["targets"], shown, t_scope),
            "v4_strict_gate": study1_sensitivity_v4.check_v4_arth_passage(pkt_held[bid], c["targets"], shown, t_scope, strict_target_only=True),
            "factual_gold": f_gold,
            "strict_gold": s_gold,
        })

    cases_s2 = [b for b in json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"] if b["split_role"] == "sealed_heldout" and b["block_index"] in (5, 6)]
    gen_s2 = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    gold_s2c_v5_path = GOLD_V5_DIR / "study2c_192_reconciled_gold_v5.json"
    if gold_s2c_v5_path.is_file():
        g2c_raw = json.loads(gold_s2c_v5_path.read_text(encoding="utf-8"))
        g2c_rows = g2c_raw.get("rows", g2c_raw)
        s2c_gold_by_bid = {r["blind_id"]: r for r in g2c_rows} if isinstance(g2c_rows, list) else g2c_rows
    else:
        s2c_gold_by_bid = {
            r["blind_id"]: {
                "gold_passage_valid": r["gold_passage_valid"].lower() == "true",
                "gold_strict_passage_valid": r["gold_strict_passage_valid"].lower() == "true",
            }
            for r in csv.DictReader((EVIDENCE / "study2c-192-all-seeds-audit.csv").open(encoding="utf-8"))
        }

    s2c_items: list[dict[str, Any]] = []
    for b in sorted(cases_s2, key=lambda x: x["group"]):
        mm = b["multimetric_2c"]
        for fam in MODEL_FAMILIES:
            for d_tag in ("greedy_s42", "temp07_s101", "temp07_s202", "temp07_s303"):
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                bid = "S2C_" + hashlib.sha256(gkey.encode("utf-8")).hexdigest()[:12]
                raw_rev = gen_s2[gkey]["revision"]
                sc_v4 = study2_scorer_v4.score_passage_v4(raw_rev, mm["targets"], mm["shown_rows"])
                g_rec = s2c_gold_by_bid[bid]
                s2c_items.append({
                    "id": bid,
                    "gkey": gkey,
                    "cohort": "S2C",
                    "group": b["group"],
                    "dataset": b["dataset"],
                    "decode": d_tag,
                    "is_orig_96": d_tag in ("greedy_s42", "temp07_s101"),
                    "editor_family": fam,
                    "prose": strip_ids(raw_rev),
                    "targets": mm["targets"],
                    "shown_rows": mm["shown_rows"],
                    "v4_gate": bool(sc_v4["verifiers"]["V4_full_scope_gate"]),
                    "v4_arth_gate": bool(sc_v4["verifiers"]["V4_arth_gate"]),
                    "v4_strict_gate": bool(sc_v4["verifiers"]["V4_strict_gate"]),
                    "factual_gold": bool(g_rec.get("gold_passage_valid", g_rec.get("factual_passage_valid"))),
                    "strict_gold": bool(g_rec.get("gold_strict_passage_valid", g_rec.get("strict_passage_valid", False))),
                })
    s2c_items.sort(key=lambda r: r["id"])

    s3_cases_path = V5_PROSP_DIR / "cases_v5_ext.json"
    if not s3_cases_path.is_file():
        s3_cases_path = V5_PROSP_DIR / "cases_v5.json"
    cases_s3 = {
        b["group"]: b
        for b in json.loads(s3_cases_path.read_text(encoding="utf-8"))["blocks"]
        if b["split_role"] == "sealed_heldout"
    }
    gens_s3 = dict(json.loads((V5_PROSP_DIR / "heldout_raw_generations_v5.json").read_text(encoding="utf-8")))
    for ext_gen_name in ("heldout_oot_generations_v5.json", "heldout_out_of_table_stale_generations_v5.json", "heldout_raw_generations_v5_oot.json"):
        p_ext = V5_PROSP_DIR / ext_gen_name
        if p_ext.is_file():
            ext_data = json.loads(p_ext.read_text(encoding="utf-8"))
            if isinstance(ext_data, dict):
                gens_s3.update(ext_data.get("generations", ext_data))

    s3_gold_by_key: dict[str, dict[str, Any]] = {}
    for s3_gold_name in ("study3_reconciled_gold_v5.json", "study3_gold_360_v5.json"):
        gold_s3_v5_path = GOLD_V5_DIR / s3_gold_name
        if gold_s3_v5_path.is_file():
            g3_raw = json.loads(gold_s3_v5_path.read_text(encoding="utf-8"))
            if isinstance(g3_raw.get("gold_by_job_key"), dict):
                s3_gold_by_key = g3_raw["gold_by_job_key"]
                break
            g3_rows = g3_raw.get("rows_360", g3_raw.get("rows", g3_raw))
            if isinstance(g3_rows, list):
                for r in g3_rows:
                    k_id = r.get("job_key") or r.get("key") or r.get("id") or r.get("blind_id")
                    if k_id:
                        s3_gold_by_key[str(k_id)] = r
                break
            if isinstance(g3_rows, dict):
                s3_gold_by_key = g3_rows
                break

    s3_items: list[dict[str, Any]] = []
    for key in sorted(k for k in gens_s3 if k.startswith("S3::")):
        parts = key.split("::")
        if len(parts) != 4:
            continue
        _, g, arm, fam = parts
        if g not in cases_s3:
            continue
        b = cases_s3[g]
        raw_rev = gens_s3[key]["revision"]
        seed_scores = b.get("out_of_table_stale_scores") if arm == "out_of_table_stale" else b.get("stale_seed_scores")
        sc3 = study3_scorer.score_passage_v5(raw_rev, b["targets"], b["shown_rows_16"], seed_scores)
        bid = "S3G_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
        g_rec = s3_gold_by_key.get(key) or s3_gold_by_key.get(bid)
        if g_rec is not None:
            f_gold: bool | None = bool(g_rec.get("gold_passage_valid", g_rec.get("factual_passage_valid")))
            s_gold: bool | None = bool(g_rec.get("gold_strict_passage_valid", g_rec.get("strict_passage_valid", f_gold)))
            gold_src = "author_supervised_dual_llm_adjudicated_gold"
        else:
            f_gold = None
            s_gold = None
            gold_src = "pending_dual_llm_adjudication"

        s3_items.append({
            "id": key,
            "blind_id": bid,
            "cohort": "S3",
            "group": g,
            "dataset": b["dataset"],
            "arm": arm,
            "is_orig_240": arm in ("stale", "placeholder"),
            "editor_family": fam,
            "prose": strip_ids(raw_rev),
            "targets": b["targets"],
            "shown_rows": b["shown_rows_16"],
            "v4_gate": bool(sc3["verifiers"]["V4_full_scope_gate"]),
            "v4_arth_gate": bool(sc3["verifiers"]["V4_arth_gate"]),
            "v4_strict_gate": bool(sc3["verifiers"]["V4_strict_gate"]),
            "factual_gold": f_gold,
            "strict_gold": s_gold,
            "gold_source": gold_src,
        })

    return {
        "val120": val_items,
        "val_pop_strata": val_pop_strata,
        "val_sam_strata": val_sam_strata,
        "S1": s1_items,
        "S1_pop_cells": dict(pop_cells_s1),
        "S1_sam_cells_361": dict(sam_cells_361),
        "S2C": s2c_items,
        "S3": s3_items,
    }


def _build_balanced_assignments(data: dict[str, Any]) -> dict[str, str]:
    assign: dict[str, str] = {}
    assign.update(assign_balanced_cross_family(data["val120"]))
    s1_u281 = [r for r in data["S1"] if not r["is_inspected_80"]]
    s1_i80 = [r for r in data["S1"] if r["is_inspected_80"]]
    assign.update(assign_balanced_cross_family(s1_u281))
    assign.update(assign_balanced_cross_family(s1_i80))
    for d_tag in sorted({str(r["decode"]) for r in data["S2C"]}):
        sub_s2c = [r for r in data["S2C"] if r["decode"] == d_tag]
        assign.update(assign_balanced_cross_family(sub_s2c))
    for arm_name in sorted({str(r["arm"]) for r in data["S3"]}):
        sub_s3 = [r for r in data["S3"] if r["arm"] == arm_name]
        if sub_s3:
            assign.update(assign_balanced_cross_family(sub_s3))
    return assign


def _load_zeroshot_legacy_pool(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load strictly `prompt_sha256`-verified uniform Zero-CoT evaluations keyed by `id::family`."""
    pool: dict[str, dict[str, Any]] = {}
    items_by_id = {
        str(it["id"]): it
        for it in [*data["val120"], *data["S1"], *data["S2C"], *data["S3"]]
    }
    expected_sha_by_id = {
        iid: sha256_text(build_zeroshot_verifier_prompt(it["targets"], it["shown_rows"], it["prose"]))
        for iid, it in items_by_id.items()
    }
    ext_zs_path = OUT_DIR / "zeroshot_4fam_cache_v5.json"
    if ext_zs_path.is_file():
        ext_zs = json.loads(ext_zs_path.read_text(encoding="utf-8"))
        for k, v in ext_zs.items():
            iid = k.rsplit("::", 1)[0]
            if iid not in expected_sha_by_id:
                continue
            if v.get("prompt_sha256") != expected_sha_by_id[iid]:
                continue
            parsed = parse_annotator_json(v.get("raw_response", ""))
            if parsed["parse_ok"]:
                pool[k] = {
                    **v,
                    "parsed": parsed,
                }
    return pool


def _append_receipt(receipt_path: Path, record: dict[str, Any]) -> None:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _invoke_server_chat_raw(
    srv: models_adapter.LlamaModelServer,
    fam: str,
    prompt: str,
    max_tokens: int,
    seed: int = 42,
    timeout: int = 180,
    json_mode: bool = False,
) -> dict[str, Any]:
    meta = models_adapter.MODEL_METADATA[fam]
    payload: dict[str, Any] = {
        "model": meta["model_id"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{srv.base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    raw_resp: dict[str, Any] = {}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
                break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            if isinstance(exc, urllib.error.HTTPError):
                body = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"HTTP {exc.code} from {fam}: {body}") from exc
            raise

    choices = raw_resp.get("choices", [])
    raw_text = (choices[0]["message"]["content"] if choices else "").strip()
    usage = raw_resp.get("usage", {})
    in_toks = int(usage.get("prompt_tokens", 0))
    out_toks = int(usage.get("completion_tokens", 0))
    if not contracts.check_run_isolation(in_toks, len(choices), 0, max_input_tokens=3584):
        raise RuntimeError(f"Isolation check failed on {fam}: input_tokens={in_toks}")
    pii_hits = contracts.scan_for_pii_leaks(raw_text)
    if pii_hits:
        raise RuntimeError(f"PII leak detected in {fam}: {pii_hits}")
    return {
        "revision": raw_text,
        "runner": meta["runner"],
        "model_sha256": meta["gguf_sha256"],
        "input_tokens": in_toks,
        "output_tokens": out_toks,
    }


def run_gpu_verifiers(include_s3_oot: bool = True) -> dict[str, Any]:
    """Run all missing Zero-CoT, CoT, PoT, and MiniCheck GPU baselines in GPU Slot #2."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_all_cohorts()
    bal_assign = _build_balanced_assignments(data)
    zs_pool = _load_zeroshot_legacy_pool(data)

    zs_cache_path = OUT_DIR / "zeroshot_4fam_cache_v5.json"
    zs_cache: dict[str, Any] = json.loads(zs_cache_path.read_text(encoding="utf-8")) if zs_cache_path.is_file() else {}

    cot_cache_path = OUT_DIR / "cot_verifier_cache_v5.json"
    cot_cache: dict[str, Any] = json.loads(cot_cache_path.read_text(encoding="utf-8")) if cot_cache_path.is_file() else {}

    pot_cache_path = OUT_DIR / "pot_verifier_cache_v5.json"
    pot_cache: dict[str, Any] = json.loads(pot_cache_path.read_text(encoding="utf-8")) if pot_cache_path.is_file() else {}

    zs_receipts = OUT_DIR / "zeroshot_4fam_receipts_v5.jsonl"
    cot_receipts = OUT_DIR / "cot_verifier_receipts_v5.jsonl"
    pot_receipts = OUT_DIR / "pot_verifier_receipts_v5.jsonl"

    all_items: list[dict[str, Any]] = [
        *data["val120"],
        *data["S1"],
        *data["S2C"],
        *([r for r in data["S3"] if include_s3_oot or r["is_orig_240"]]),
    ]

    jobs_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for it in all_items:
        iid = str(it["id"])
        ed = str(it["editor_family"])
        bal_fam = bal_assign[iid]

        needed_zs_fams = {bal_fam, *LEGACY_ROTATION[ed]}
        zs_prompt = build_zeroshot_verifier_prompt(it["targets"], it["shown_rows"], it["prose"])
        zs_prompt_sha = sha256_text(zs_prompt)
        for zf in sorted(needed_zs_fams):
            zkey = f"{iid}::{zf}"
            zs_existing = zs_cache.get(zkey)
            if (
                zs_existing is None
                or zs_existing.get("prompt_sha256") != zs_prompt_sha
                or not parse_annotator_json(zs_existing.get("raw_response", ""))["parse_ok"]
            ):
                jobs_by_family[zf].append({
                    "kind": "zeroshot",
                    "key": zkey,
                    "item_id": iid,
                    "cohort": it["cohort"],
                    "family": zf,
                    "max_tokens": 384,
                    "prompt": zs_prompt,
                })

        ckey = f"{iid}::{bal_fam}"
        cot_prompt = build_cot_verifier_prompt(it["targets"], it["shown_rows"], it["prose"])
        cot_prompt_sha = sha256_text(cot_prompt)
        cot_existing = cot_cache.get(ckey)
        if (
            cot_existing is None
            or cot_existing.get("prompt_sha256") != cot_prompt_sha
            or not parse_annotator_json(cot_existing.get("raw_response", ""))["parse_ok"]
        ):
            jobs_by_family[bal_fam].append({
                "kind": "cot",
                "key": ckey,
                "item_id": iid,
                "cohort": it["cohort"],
                "family": bal_fam,
                "max_tokens": 768,
                "prompt": cot_prompt,
            })

        pkey = f"{iid}::{bal_fam}"
        pot_prompt = build_pot_verifier_prompt(it["targets"], it["shown_rows"], it["prose"])
        pot_prompt_sha = sha256_text(pot_prompt)
        pot_existing = pot_cache.get(pkey)
        if pot_existing is None or pot_existing.get("prompt_sha256") != pot_prompt_sha:
            jobs_by_family[bal_fam].append({
                "kind": "pot",
                "key": pkey,
                "item_id": iid,
                "cohort": it["cohort"],
                "family": bal_fam,
                "max_tokens": 768,
                "prompt": pot_prompt,
                "targets": it["targets"],
                "shown_rows": it["shown_rows"],
                "prose": it["prose"],
            })

    summary_counts: dict[str, int] = {}
    for f_idx, fam in enumerate(MODEL_FAMILIES):
        f_jobs = jobs_by_family.get(fam, [])
        summary_counts[fam] = len(f_jobs)
        if not f_jobs:
            continue
        models_adapter.verify_model_digest(fam)
        print(f"[arena_v5] Launching {fam} (slots=2, ctx=4608, cache_prompt=True) for {len(f_jobs)} prompts...", flush=True)
        with models_adapter.LlamaModelServer(fam, port=18130 + f_idx, slots=2, ctx_size=4608, seed=42) as srv:
            for kind_name, max_tok in (("zeroshot", 384), ("cot", 768), ("pot", 768)):
                sub_jobs = [jb for jb in f_jobs if jb["kind"] == kind_name]
                if not sub_jobs:
                    continue
                is_json_kind = kind_name in ("zeroshot", "cot")
                workers_k = 2 if kind_name == "zeroshot" else 1
                print(f"  [{fam}::{kind_name}] Running {len(sub_jobs)} prompts (max_tokens={max_tok}, json_mode={is_json_kind}, workers={workers_k})...", flush=True)
                t0 = time.time()
                done_n = 0

                def _save_one(jb: dict[str, Any], rec: dict[str, Any], kname: str = kind_name, mtok: int = max_tok) -> None:
                    key = jb["key"]
                    if kname == "zeroshot":
                        zs_cache[key] = {
                            "family": fam,
                            "cohort": jb["cohort"],
                            "raw_response": rec["revision"],
                            "parsed": parse_annotator_json(rec["revision"]),
                            "prompt_sha256": sha256_text(jb["prompt"]),
                            "output_sha256": sha256_text(rec["revision"]),
                            "model_sha256": rec["model_sha256"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        }
                        _append_receipt(zs_receipts, {
                            "attempt_id": f"zs::{key}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "source_kind": "model",
                            "backend": rec["runner"],
                            "model_family": fam,
                            "model_sha256": rec["model_sha256"],
                            "prompt_sha256": zs_cache[key]["prompt_sha256"],
                            "output_sha256": zs_cache[key]["output_sha256"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        })
                    elif kname == "cot":
                        cot_cache[key] = {
                            "family": fam,
                            "cohort": jb["cohort"],
                            "raw_response": rec["revision"],
                            "parsed": parse_annotator_json(rec["revision"]),
                            "prompt_sha256": sha256_text(jb["prompt"]),
                            "output_sha256": sha256_text(rec["revision"]),
                            "model_sha256": rec["model_sha256"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        }
                        _append_receipt(cot_receipts, {
                            "attempt_id": f"cot::{key}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "source_kind": "model",
                            "backend": rec["runner"],
                            "model_family": fam,
                            "model_sha256": rec["model_sha256"],
                            "prompt_sha256": cot_cache[key]["prompt_sha256"],
                            "output_sha256": cot_cache[key]["output_sha256"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        })
                    elif kname == "pot":
                        exec_res = execute_pot_check_safely(
                            rec["revision"],
                            jb["targets"],
                            jb["shown_rows"],
                            jb["prose"],
                            fallback_on_error=False,
                        )
                        pot_cache[key] = {
                            "family": fam,
                            "cohort": jb["cohort"],
                            "raw_response": rec["revision"],
                            "execution": exec_res,
                            "prompt_sha256": sha256_text(jb["prompt"]),
                            "output_sha256": sha256_text(rec["revision"]),
                            "model_sha256": rec["model_sha256"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        }
                        _append_receipt(pot_receipts, {
                            "attempt_id": f"pot::{key}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "source_kind": "model",
                            "backend": rec["runner"],
                            "model_family": fam,
                            "model_sha256": rec["model_sha256"],
                            "prompt_sha256": pot_cache[key]["prompt_sha256"],
                            "output_sha256": pot_cache[key]["output_sha256"],
                            "executed_ok": exec_res["executed_ok"],
                            "input_tokens": rec["input_tokens"],
                            "output_tokens": rec["output_tokens"],
                            "max_tokens": mtok,
                        })

                def _flush_disk(kname: str = kind_name) -> None:
                    if kname == "zeroshot":
                        zs_cache_path.write_text(json.dumps(zs_cache, indent=2) + "\n", encoding="utf-8", newline="\n")
                    elif kname == "cot":
                        cot_cache_path.write_text(json.dumps(cot_cache, indent=2) + "\n", encoding="utf-8", newline="\n")
                    else:
                        pot_cache_path.write_text(json.dumps(pot_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

                with concurrent.futures.ThreadPoolExecutor(max_workers=workers_k) as pool_ex:
                    futs = {
                        pool_ex.submit(_invoke_server_chat_raw, srv, fam, jb["prompt"], max_tok, json_mode=is_json_kind): jb
                        for jb in sub_jobs
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        jb_done = futs[fut]
                        rec_done = fut.result()
                        _save_one(jb_done, rec_done)
                        done_n += 1
                        if done_n % 32 == 0 or done_n == len(sub_jobs):
                            _flush_disk()
                            el = time.time() - t0
                            print(f"    [{fam}::{kind_name}] {done_n}/{len(sub_jobs)} ({done_n / max(el, 1e-6):.2f} req/s, {el:.1f}s)", flush=True)

    mc_lin_path = OUT_DIR / "minicheck_unified_linearized_v5.json"
    mc_sc_path = OUT_DIR / "minicheck_scoped_decontext_v5.json"

    lin_items = [
        {
            "id": str(it["id"]),
            "document": linearize_table_for_nli(it["targets"], it["shown_rows"]),
            "passage": it["prose"],
        }
        for it in all_items
    ]
    sc_items = [
        build_scoped_decontextualized_nli_item(str(it["id"]), it["prose"], it["targets"], it["shown_rows"])
        for it in all_items
    ]

    for items_list, out_p in ((lin_items, mc_lin_path), (sc_items, mc_sc_path)):
        existing = {}
        if out_p.is_file():
            existing = {r["id"]: r for r in json.loads(out_p.read_text(encoding="utf-8"))}
        missing_mc = [x for x in items_list if x["id"] not in existing]
        if missing_mc:
            tmp_in = out_p.with_suffix(".in.json")
            tmp_out = out_p.with_suffix(".part.json")
            tmp_in.write_text(json.dumps(missing_mc, ensure_ascii=False), encoding="utf-8")
            clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV"))}
            subprocess.run(
                [study2_runner_v4.resolve_torch_python(), "-E", str(HERE / "minicheck_worker.py"), "--input", str(tmp_in), "--output", str(tmp_out)],
                env=clean_env,
                check=True,
            )
            scored_new = json.loads(tmp_out.read_text(encoding="utf-8"))
            for r in scored_new:
                existing[r["id"]] = r
            for tmp_f in (tmp_in, tmp_out):
                if tmp_f.exists():
                    tmp_f.unlink()
            merged = [existing[x["id"]] for x in items_list]
            out_p.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8", newline="\n")

    return {"scheduled_gguf_prompts_by_family": summary_counts, "total_items": len(all_items)}


def finalize_verifier_arena() -> dict[str, Any]:
    """Compute locked calibration thresholds on `val120` and evaluate all verifiers across S1, S2C, and S3."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_all_cohorts()
    bal_assign = _build_balanced_assignments(data)
    zs_pool = _load_zeroshot_legacy_pool(data)

    cot_cache: dict[str, Any] = (
        json.loads((OUT_DIR / "cot_verifier_cache_v5.json").read_text(encoding="utf-8"))
        if (OUT_DIR / "cot_verifier_cache_v5.json").is_file()
        else {}
    )
    pot_cache: dict[str, Any] = (
        json.loads((OUT_DIR / "pot_verifier_cache_v5.json").read_text(encoding="utf-8"))
        if (OUT_DIR / "pot_verifier_cache_v5.json").is_file()
        else {}
    )

    mc_uni_map: dict[str, dict[str, Any]] = {}
    if (OUT_DIR / "minicheck_unified_linearized_v5.json").is_file():
        mc_uni_map = {r["id"]: r for r in json.loads((OUT_DIR / "minicheck_unified_linearized_v5.json").read_text(encoding="utf-8"))}
    else:
        for leg_mc in (
            EVIDENCE / "minicheck_val120_linearized.json",
            EVIDENCE / "minicheck_held240_linearized.json",
        ):
            if leg_mc.is_file():
                for r in json.loads(leg_mc.read_text(encoding="utf-8")):
                    mc_uni_map[r["id"]] = r
        supp55_mc = EVIDENCE / "minicheck_qwen55_supp.json"
        if supp55_mc.is_file():
            for r in json.loads(supp55_mc.read_text(encoding="utf-8"))["linearized"]:
                mc_uni_map[r["id"]] = r

    mc_raw_s1_map: dict[str, float] = {}
    if (EVIDENCE / "minicheck_held240_rawpipe.json").is_file():
        for r in json.loads((EVIDENCE / "minicheck_held240_rawpipe.json").read_text(encoding="utf-8")):
            mc_raw_s1_map[r["id"]] = float(r["min_sentence_support_prob"])
    if (EVIDENCE / "minicheck_qwen55_supp.json").is_file():
        for r in json.loads((EVIDENCE / "minicheck_qwen55_supp.json").read_text(encoding="utf-8"))["rawpipe"]:
            mc_raw_s1_map[r["id"]] = float(r["min_sentence_support_prob"])

    mc_legacy_s2c_map: dict[str, float] = {}
    for s2_mc_f in (V4_DIR / "heldout_2c_minicheck_v4.json", V4_DIR / "heldout_2c_s202_s303_minicheck_supp.json"):
        if s2_mc_f.is_file():
            for r in json.loads(s2_mc_f.read_text(encoding="utf-8")):
                mc_legacy_s2c_map[r["id"]] = float(r["min_sentence_support_prob"])

    mc_scoped_map: dict[str, dict[str, Any]] = {}
    if (OUT_DIR / "minicheck_scoped_decontext_v5.json").is_file():
        mc_scoped_map = {r["id"]: r for r in json.loads((OUT_DIR / "minicheck_scoped_decontext_v5.json").read_text(encoding="utf-8"))}

    all_items = [*data["val120"], *data["S1"], *data["S2C"], *data["S3"]]
    pot_tasks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for it in all_items:
        iid = str(it["id"])
        ed = str(it["editor_family"])
        schema = TableSchema.from_rows(it["shown_rows"], it["targets"])
        try:
            v5_ev_locked = evaluate_passage_v5(it["prose"], schema, pre_audit_locked=True)
        except TypeError:
            v5_ev_locked = evaluate_passage_v5(it["prose"], schema)
        v5_ev_r3 = evaluate_passage_v5(it["prose"], schema)
        it["v0_gate"] = bool(v5_ev_locked["v0_accept"])
        it["v5_schema_gate"] = bool(v5_ev_locked["v5_accept"])
        it["v5_schema_strict_gate"] = bool(v5_ev_locked["v5_strict_accept"])
        it["v5_schema_r3_grammar_gate"] = bool(v5_ev_r3["v5_accept"])
        it["v5_schema_r3_grammar_strict_gate"] = bool(v5_ev_r3["v5_strict_accept"])
        it["v5_locked_reason"] = str(v5_ev_locked.get("reason", ""))
        it["v5_r3_reason"] = str(v5_ev_r3.get("reason", ""))

        bf = bal_assign[iid]
        it["balanced_family"] = bf
        zs_rec = zs_pool.get(f"{iid}::{bf}")
        it["zs_bal_parse_ok"] = bool(zs_rec["parsed"]["parse_ok"]) if zs_rec else None
        it["zs_bal_accept"] = bool(zs_rec["parsed"]["overall_passage_valid"]) if zs_rec else None
        it["zs_bal_score"] = float(zs_rec["parsed"]["support_score"]) if zs_rec else None

        ja_f, jb_f, lv_leg_f = LEGACY_ROTATION[ed]
        ja_rec = zs_pool.get(f"{iid}::{ja_f}")
        jb_rec = zs_pool.get(f"{iid}::{jb_f}")
        lv_leg_rec = zs_pool.get(f"{iid}::{lv_leg_f}")

        it["llm_judge_a_accept"] = bool(ja_rec["parsed"]["overall_passage_valid"]) if ja_rec else None
        it["llm_judge_a_score"] = float(ja_rec["parsed"]["support_score"]) if ja_rec else None
        it["llm_ver_legacy_accept"] = bool(lv_leg_rec["parsed"]["overall_passage_valid"]) if lv_leg_rec else None
        it["llm_ver_legacy_fixed_score"] = float(lv_leg_rec["parsed"]["support_score"]) if lv_leg_rec else None

        poll_recs = [x for x in (ja_rec, jb_rec, lv_leg_rec) if x is not None]
        if len(poll_recs) == 3:
            it["poll_3fam_accept"] = sum(int(bool(x["parsed"]["overall_passage_valid"])) for x in poll_recs) >= 2
            it["poll_3fam_score"] = round(sum(float(x["parsed"]["support_score"]) for x in poll_recs) / 3.0, 4)
        else:
            it["poll_3fam_accept"] = None
            it["poll_3fam_score"] = None

        cot_rec = cot_cache.get(f"{iid}::{bf}")
        if cot_rec:
            cp = parse_annotator_json(cot_rec["raw_response"])
            it["cot_parse_ok"] = bool(cp["parse_ok"])
            it["cot_accept"] = bool(cp["overall_passage_valid"])
            it["cot_score"] = float(cp["support_score"])
        else:
            it["cot_parse_ok"] = None
            it["cot_accept"] = None
            it["cot_score"] = None

        pot_rec = pot_cache.get(f"{iid}::{bf}")
        if pot_rec:
            pot_tasks.append((it, pot_rec))
        else:
            it["pot_accept"] = None
            it["pot_score"] = None
            it["pot_exec_ok"] = None
            it["pot_fail_closed_accept"] = None
            it["pot_zs_fb_accept"] = None
            it["pot_cot_fb_accept"] = None

        mc_u = mc_uni_map.get(iid)
        it["mc_uni_prob"] = float(mc_u["min_sentence_support_prob"]) if mc_u else None
        mc_s = mc_scoped_map.get(iid)
        it["mc_scoped_prob"] = float(mc_s["min_sentence_support_prob"]) if mc_s else None

        if it["cohort"] == "S1":
            it["mc_raw_prob"] = mc_raw_s1_map.get(iid)
        elif it["cohort"] == "S2C":
            it["mc_legacy_s2c_prob"] = mc_legacy_s2c_map.get(it["gkey"])

    if pot_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pot_pool:
            pot_futs = [
                pot_pool.submit(
                    execute_pot_check_safely,
                    pr["raw_response"],
                    it_p["targets"],
                    it_p["shown_rows"],
                    it_p["prose"],
                    fallback_on_error=False,
                )
                for it_p, pr in pot_tasks
            ]
            for (it_p, _), fut_p in zip(pot_tasks, pot_futs):
                pe = fut_p.result()
                it_p["pot_exec_ok"] = bool(pe["executed_ok"])
                it_p["pot_fail_closed_accept"] = bool(pe["overall_passage_valid"])
                it_p["pot_accept"] = bool(pe["overall_passage_valid"])
                it_p["pot_score"] = float(pe["support_score"])
                it_p["pot_zs_fb_accept"] = bool(pe["overall_passage_valid"]) if pe["executed_ok"] else it_p["zs_bal_accept"]
                it_p["pot_cot_fb_accept"] = bool(pe["overall_passage_valid"]) if pe["executed_ok"] else it_p["cot_accept"]

    val_items = data["val120"]
    w_clean_val = math.fsum(r["ipw_weight"] for r in val_items if r["factual_gold"])
    w_flaw_val = math.fsum(r["ipw_weight"] for r in val_items if not r["factual_gold"])
    target_val_frr = math.fsum(r["ipw_weight"] for r in val_items if r["factual_gold"] and not r["v4_gate"]) / w_clean_val * 100.0
    grid = [float(f"{k / 1000.0:.3f}") for k in range(10, 991)]

    def _lock_tau(score_key: str) -> dict[str, float] | None:
        if any(r.get(score_key) is None for r in val_items):
            return None
        evals = []
        for t in grid:
            w_fr = math.fsum(r["ipw_weight"] for r in val_items if r["factual_gold"] and float(r[score_key]) < t)
            w_fa = math.fsum(r["ipw_weight"] for r in val_items if (not r["factual_gold"]) and float(r[score_key]) >= t)
            frr = w_fr / w_clean_val * 100.0
            far = w_fa / w_flaw_val * 100.0
            j_val = (1.0 - frr / 100.0) + (1.0 - far / 100.0) - 1.0
            evals.append((t, frr, far, j_val))
        max_j = max(x[3] for x in evals)
        j_plat = [x[0] for x in evals if abs(x[3] - max_j) <= 1e-12]
        min_d = min(abs(x[1] - target_val_frr) for x in evals)
        m_plat = [x[0] for x in evals if abs(abs(x[1] - target_val_frr) - min_d) <= 1e-12]
        return {
            "youden_j_tau": j_plat[len(j_plat) // 2],
            "frr_match_tau": m_plat[len(m_plat) // 2],
        }

    locked_taus = {
        "target_val120_v4_ipw_frr_pct": round(target_val_frr, 4),
        "pot_execution_policy": "strict_fail_closed_no_llm_fallback",
        "mc_uni": _lock_tau("mc_uni_prob"),
        "mc_scoped": _lock_tau("mc_scoped_prob"),
        "zs_bal": _lock_tau("zs_bal_score"),
        "zs_legacy_fixed": _lock_tau("llm_ver_legacy_fixed_score"),
        "cot": _lock_tau("cot_score"),
        "pot": _lock_tau("pot_score"),
    }

    def _build_gate_predicates() -> dict[str, Any]:
        preds: dict[str, Any] = {
            "V0_token_set_membership": lambda r: r["v0_gate"],
            "V4_full_scope_passage_gate": lambda r: r["v4_gate"],
            "V4_arth_delta_passive_gate": lambda r: r["v4_arth_gate"],
            "V4_strict_target_only_gate": lambda r: r["v4_strict_gate"],
            "V5_schema_gate": lambda r: r["v5_schema_gate"],
            "V5_schema_strict_gate": lambda r: r["v5_schema_strict_gate"],
            "V5_schema_r3_grammar": lambda r: r["v5_schema_r3_grammar_gate"],
            "V5_schema_r3_grammar_strict": lambda r: r["v5_schema_r3_grammar_strict_gate"],
            "MiniCheck_Linearized_050": lambda r: (r["mc_uni_prob"] >= 0.50) if r.get("mc_uni_prob") is not None else None,
        }
        if locked_taus["mc_uni"]:
            tj = locked_taus["mc_uni"]["youden_j_tau"]
            tm = locked_taus["mc_uni"]["frr_match_tau"]
            preds["MiniCheck_Linearized_CalJ"] = lambda r, th=tj: (r["mc_uni_prob"] >= th) if r.get("mc_uni_prob") is not None else None
            preds["MiniCheck_Linearized_CalMatch"] = lambda r, th=tm: (r["mc_uni_prob"] >= th) if r.get("mc_uni_prob") is not None else None
        preds["MiniCheck_Scoped_Decontext_050"] = lambda r: (r["mc_scoped_prob"] >= 0.50) if r.get("mc_scoped_prob") is not None else None
        if locked_taus["mc_scoped"]:
            tsj = locked_taus["mc_scoped"]["youden_j_tau"]
            tsm = locked_taus["mc_scoped"]["frr_match_tau"]
            preds["MiniCheck_Scoped_Decontext"] = lambda r, th=tsj: (r["mc_scoped_prob"] >= th) if r.get("mc_scoped_prob") is not None else None
            preds["MiniCheck_Scoped_Decontext_CalMatch"] = lambda r, th=tsm: (r["mc_scoped_prob"] >= th) if r.get("mc_scoped_prob") is not None else None
        preds["LLM_Verifier_Legacy_Skewed_Default"] = lambda r: r.get("llm_ver_legacy_accept")
        if locked_taus["zs_legacy_fixed"]:
            tlf = locked_taus["zs_legacy_fixed"]["frr_match_tau"]
            preds["LLM_Verifier_Legacy_FixedParser_CalMatch"] = lambda r, th=tlf: (r["llm_ver_legacy_fixed_score"] >= th) if r.get("llm_ver_legacy_fixed_score") is not None else None
        preds["LLM_Verifier_4Fam_Default"] = lambda r: r.get("zs_bal_accept")
        if locked_taus["zs_bal"]:
            tzb = locked_taus["zs_bal"]["frr_match_tau"]
            preds["LLM_Verifier_4Fam_CalMatch"] = lambda r, th=tzb: (r["zs_bal_score"] >= th) if r.get("zs_bal_score") is not None else None
        preds["LLM_Judge_A_Cached"] = lambda r: r.get("llm_judge_a_accept")
        preds["PoLL_3Fam_Jury"] = lambda r: r.get("poll_3fam_accept")
        preds["LLM_Verifier_4Fam_CoT"] = lambda r: r.get("cot_accept")
        preds["LLM_Verifier_CoT"] = lambda r: r.get("cot_accept")
        if locked_taus["cot"]:
            tcot = locked_taus["cot"]["frr_match_tau"]
            preds["LLM_Verifier_4Fam_CoT_CalMatch"] = lambda r, th=tcot: (r["cot_score"] >= th) if r.get("cot_score") is not None else None
            preds["LLM_Verifier_CoT_CalMatch"] = lambda r, th=tcot: (r["cot_score"] >= th) if r.get("cot_score") is not None else None
        preds["PoT_Verifier_4Fam"] = lambda r: r.get("pot_accept")
        preds["PoT_Verifier"] = lambda r: r.get("pot_accept")
        preds["PoT_Verifier_4Fam_FailClosed"] = lambda r: r.get("pot_fail_closed_accept")
        preds["PoT_Verifier_4Fam_ZeroCoTFallback"] = lambda r: r.get("pot_zs_fb_accept")
        preds["PoT_Verifier_4Fam_CoTFallback"] = lambda r: r.get("pot_cot_fb_accept")
        if locked_taus["pot"]:
            tpot = locked_taus["pot"]["frr_match_tau"]
            preds["PoT_Verifier_4Fam_CalMatch"] = lambda r, th=tpot: (r["pot_score"] >= th) if r.get("pot_score") is not None else None
            preds["PoT_Verifier_CalMatch"] = lambda r, th=tpot: (r["pot_score"] >= th) if r.get("pot_score") is not None else None
        return preds

    preds = _build_gate_predicates()

    def _eval_cohort(
        rows: list[dict[str, Any]],
        weight_key: str | None = None,
        with_cp_ci: bool = False,
        gold_key: str = "factual_gold",
    ) -> dict[str, Any]:
        if not rows or any(r.get(gold_key) is None for r in rows):
            return {}
        out: dict[str, Any] = {}
        for gname, fn in preds.items():
            vals = [(r, fn(r)) for r in rows]
            if not vals or any(v is None for _, v in vals):
                continue
            n_clean = sum(1 for r, _ in vals if r[gold_key])
            n_flaw = len(vals) - n_clean
            fa = sum(1 for r, v in vals if (not r[gold_key]) and bool(v))
            fr = sum(1 for r, v in vals if r[gold_key] and (not bool(v)))
            acc = sum(1 for _, v in vals if bool(v))
            rec: dict[str, Any] = {
                "n": len(vals),
                "n_clean": n_clean,
                "n_flawed": n_flaw,
                "fa": fa,
                "fr": fr,
                "far_pct": round(fa / n_flaw * 100.0, 2) if n_flaw else 0.0,
                "frr_pct": round(fr / n_clean * 100.0, 2) if n_clean else 0.0,
                "review_workload_pct": round((len(vals) - acc) / len(vals) * 100.0, 2),
            }
            if gname in ("PoT_Verifier_4Fam", "PoT_Verifier", "PoT_Verifier_4Fam_FailClosed"):
                ex_ok = sum(1 for r, _ in vals if bool(r.get("pot_exec_ok")))
                ex_fl = len(vals) - ex_ok
                rec["exec_ok_count"] = ex_ok
                rec["exec_fail_count"] = ex_fl
                rec["exec_fail_pct"] = round(ex_fl / len(vals) * 100.0, 2)
            elif gname in ("LLM_Verifier_4Fam_CoT", "LLM_Verifier_CoT"):
                p_ok = sum(1 for r, _ in vals if bool(r.get("cot_parse_ok")))
                p_fl = len(vals) - p_ok
                rec["parse_ok_count"] = p_ok
                rec["parse_fail_count"] = p_fl
                rec["parse_fail_pct"] = round(p_fl / len(vals) * 100.0, 2)
            elif gname == "LLM_Verifier_4Fam_Default":
                p_ok = sum(1 for r, _ in vals if bool(r.get("zs_bal_parse_ok")))
                p_fl = len(vals) - p_ok
                rec["parse_ok_count"] = p_ok
                rec["parse_fail_count"] = p_fl
                rec["parse_fail_pct"] = round(p_fl / len(vals) * 100.0, 2)
            if with_cp_ci:
                rec["far_cp95_pct"] = clopper_pearson_ci_pct(fa, n_flaw)
                rec["frr_cp95_pct"] = clopper_pearson_ci_pct(fr, n_clean)
            if weight_key is not None:
                w_cl = math.fsum(float(r[weight_key]) for r, _ in vals if r[gold_key])
                w_fl = math.fsum(float(r[weight_key]) for r, _ in vals if not r[gold_key])
                w_fa = math.fsum(float(r[weight_key]) for r, v in vals if (not r[gold_key]) and bool(v))
                w_fr = math.fsum(float(r[weight_key]) for r, v in vals if r[gold_key] and (not bool(v)))
                w_acc = math.fsum(float(r[weight_key]) for r, v in vals if bool(v))
                rec["post_strat_pop_weight_sum"] = round(w_cl + w_fl, 2)
                rec["post_strat_far_pct"] = round(w_fa / w_fl * 100.0, 2) if w_fl else 0.0
                rec["post_strat_frr_pct"] = round(w_fr / w_cl * 100.0, 2) if w_cl else 0.0
                rec["post_strat_workload_pct"] = round(((w_cl + w_fl) - w_acc) / (w_cl + w_fl) * 100.0, 2) if (w_cl + w_fl) else 0.0
            out[gname] = rec
        return out

    s1_all = data["S1"]
    s1_u281 = [r for r in s1_all if not r["is_inspected_80"]]
    s1_i80 = [r for r in s1_all if r["is_inspected_80"]]
    s2c_all = data["S2C"]
    s2c_96 = [r for r in s2c_all if r["is_orig_96"]]
    s3_all = data["S3"]
    s3_240 = [r for r in s3_all if r["arm"] in ("stale", "placeholder")]

    flaw_w_361 = np.array([r["cell_ipw_weight"] for r in s1_all if not r["factual_gold"]], dtype=float)
    clean_w_361 = np.array([r["cell_ipw_weight"] for r in s1_all if r["factual_gold"]], dtype=float)
    kish_ess_361 = {
        "population_N": 1728,
        "ess_far": round(float((np.sum(flaw_w_361) ** 2) / np.sum(flaw_w_361 ** 2)), 2),
        "ess_frr": round(float((np.sum(clean_w_361) ** 2) / np.sum(clean_w_361 ** 2)), 2),
        "max_ipw_weight": round(float(np.max([r["cell_ipw_weight"] for r in s1_all])), 2),
    }

    flaw_w_1648 = np.array([r["unseen_1648_weight"] for r in s1_u281 if not r["factual_gold"]], dtype=float)
    clean_w_1648 = np.array([r["unseen_1648_weight"] for r in s1_u281 if r["factual_gold"]], dtype=float)
    kish_ess_281_1648 = {
        "population_N": 1648,
        "ess_far": round(float((np.sum(flaw_w_1648) ** 2) / np.sum(flaw_w_1648 ** 2)), 2),
        "ess_frr": round(float((np.sum(clean_w_1648) ** 2) / np.sum(clean_w_1648 ** 2)), 2),
        "max_ipw_weight": round(float(np.max([r["unseen_1648_weight"] for r in s1_u281])), 2),
    }

    flaw_w_281_leg = np.array([r["legacy_non_mar_1728_weight"] for r in s1_u281 if not r["factual_gold"]], dtype=float)
    clean_w_281_leg = np.array([r["legacy_non_mar_1728_weight"] for r in s1_u281 if r["factual_gold"]], dtype=float)
    kish_ess_281_leg = {
        "population_N": 1728,
        "ess_far": round(float((np.sum(flaw_w_281_leg) ** 2) / np.sum(flaw_w_281_leg ** 2)), 2),
        "ess_frr": round(float((np.sum(clean_w_281_leg) ** 2) / np.sum(clean_w_281_leg ** 2)), 2),
        "max_ipw_weight": round(float(np.max([r["legacy_non_mar_1728_weight"] for r in s1_u281])), 2),
    }

    blocks_36 = sorted({r["group"] for r in s1_all})
    rng = np.random.default_rng(20261124)
    picks = rng.integers(0, len(blocks_36), size=(10000, len(blocks_36)))
    mult = np.zeros((10000, len(blocks_36)), dtype=float)
    for col in range(len(blocks_36)):
        np.add.at(mult, (np.arange(10000), picks[:, col]), 1.0)

    manski_281_to_1728: dict[str, Any] = {}
    for gname, fn in preds.items():
        u_vals = [(r, fn(r)) for r in s1_u281]
        q_vals = [(r, fn(r)) for r in s1_i80]
        if any(v is None for _, v in u_vals) or any(v is None for _, v in q_vals):
            continue
        b_fa_u = np.array([math.fsum(float(r["unseen_1648_weight"]) for r, v in u_vals if r["group"] == g and (not r["factual_gold"]) and bool(v)) for g in blocks_36])
        b_fl_u = np.array([math.fsum(float(r["unseen_1648_weight"]) for r, _ in u_vals if r["group"] == g and (not r["factual_gold"])) for g in blocks_36])
        b_fr_u = np.array([math.fsum(float(r["unseen_1648_weight"]) for r, v in u_vals if r["group"] == g and r["factual_gold"] and (not bool(v))) for g in blocks_36])
        b_cl_u = np.array([math.fsum(float(r["unseen_1648_weight"]) for r, _ in u_vals if r["group"] == g and r["factual_gold"]) for g in blocks_36])
        b_q_acc = np.array([sum(1.0 for r, v in q_vals if r["group"] == g and bool(v)) for g in blocks_36])
        b_q_rej = np.array([sum(1.0 for r, v in q_vals if r["group"] == g and (not bool(v))) for g in blocks_36])

        far_lo_u = float(b_fa_u.sum() / (b_fl_u.sum() + b_q_rej.sum()) * 100.0)
        far_hi_u = float((b_fa_u.sum() + b_q_acc.sum()) / (b_fl_u.sum() + b_q_acc.sum()) * 100.0)
        frr_lo_u = float(b_fr_u.sum() / (b_cl_u.sum() + b_q_acc.sum()) * 100.0)
        frr_hi_u = float((b_fr_u.sum() + b_q_rej.sum()) / (b_cl_u.sum() + b_q_rej.sum()) * 100.0)

        bt_far_lo = (mult @ b_fa_u) / ((mult @ b_fl_u) + (mult @ b_q_rej)) * 100.0
        bt_far_hi = ((mult @ b_fa_u) + (mult @ b_q_acc)) / ((mult @ b_fl_u) + (mult @ b_q_acc)) * 100.0
        bt_frr_lo = (mult @ b_fr_u) / ((mult @ b_cl_u) + (mult @ b_q_acc)) * 100.0
        bt_frr_hi = ((mult @ b_fr_u) + (mult @ b_q_rej)) / ((mult @ b_cl_u) + (mult @ b_q_rej)) * 100.0

        im_far_u = imbens_manski_ci_pct(
            far_lo_u, far_hi_u, float(np.std(bt_far_lo, ddof=1)), float(np.std(bt_far_hi, ddof=1))
        )
        im_frr_u = imbens_manski_ci_pct(
            frr_lo_u, frr_hi_u, float(np.std(bt_frr_lo, ddof=1)), float(np.std(bt_frr_hi, ddof=1))
        )
        manski_281_to_1728[gname] = {
            "n1648_ipw_far_pct": round(float(b_fa_u.sum() / b_fl_u.sum() * 100.0), 2) if b_fl_u.sum() else 0.0,
            "n1648_ipw_frr_pct": round(float(b_fr_u.sum() / b_cl_u.sum() * 100.0), 2) if b_cl_u.sum() else 0.0,
            "n1648_w_flawed": round(float(b_fl_u.sum()), 4),
            "n1648_w_clean": round(float(b_cl_u.sum()), 4),
            "quarantined_h2_accepted": int(b_q_acc.sum()),
            "quarantined_h2_rejected": int(b_q_rej.sum()),
            "manski_bounds_1728_far_pct": [round(far_lo_u, 2), round(far_hi_u, 2)],
            "manski_bounds_1728_frr_pct": [round(frr_lo_u, 2), round(frr_hi_u, 2)],
            "manski_n1728_far_bounds_pct": [round(far_lo_u, 2), round(far_hi_u, 2)],
            "manski_n1728_frr_bounds_pct": [round(frr_lo_u, 2), round(frr_hi_u, 2)],
            "imbens_manski_ci95_1728_far_pct": im_far_u,
            "imbens_manski_ci95_1728_frr_pct": im_frr_u,
            "imbens_manski_n1728_far_ci95_pct": im_far_u,
            "imbens_manski_n1728_frr_ci95_pct": im_frr_u,
        }

    rows_306 = [r for r in s1_all if r["audit_wave"] == "original_306"]
    rows_55 = [r for r in s1_all if r["audit_wave"] == "qwen_l3_supp_55"]
    sam_306 = Counter(r["cell_id"] for r in rows_306)
    pop_s1 = data["S1_pop_cells"]

    imbens_manski_306: dict[str, Any] = {}
    for gname in ("V4_full_scope_passage_gate", "V4_arth_delta_passive_gate", "V5_schema_gate"):
        fn = preds[gname]
        b_fa = np.array([sum((pop_s1[r["cell_id"]] / sam_306[r["cell_id"]]) for r in rows_306 if r["group"] == g and (not r["factual_gold"]) and fn(r)) for g in blocks_36])
        b_fl = np.array([sum((pop_s1[r["cell_id"]] / sam_306[r["cell_id"]]) for r in rows_306 if r["group"] == g and (not r["factual_gold"])) for g in blocks_36])
        b_fr = np.array([sum((pop_s1[r["cell_id"]] / sam_306[r["cell_id"]]) for r in rows_306 if r["group"] == g and r["factual_gold"] and (not fn(r))) for g in blocks_36])
        b_cl = np.array([sum((pop_s1[r["cell_id"]] / sam_306[r["cell_id"]]) for r in rows_306 if r["group"] == g and r["factual_gold"]) for g in blocks_36])
        b_55_acc = np.array([sum(1.0 for r in rows_55 if r["group"] == g and fn(r)) for g in blocks_36])
        b_55_rej = np.array([sum(1.0 for r in rows_55 if r["group"] == g and (not fn(r))) for g in blocks_36])

        far_lo_pt = float(b_fa.sum() / (b_fl.sum() + b_55_rej.sum()) * 100.0)
        far_hi_pt = float((b_fa.sum() + b_55_acc.sum()) / (b_fl.sum() + b_55_acc.sum()) * 100.0)
        frr_lo_pt = float(b_fr.sum() / (b_cl.sum() + b_55_acc.sum()) * 100.0)
        frr_hi_pt = float((b_fr.sum() + b_55_rej.sum()) / (b_cl.sum() + b_55_rej.sum()) * 100.0)

        boot_far_lo = (mult @ b_fa) / ((mult @ b_fl) + (mult @ b_55_rej)) * 100.0
        boot_far_hi = ((mult @ b_fa) + (mult @ b_55_acc)) / ((mult @ b_fl) + (mult @ b_55_acc)) * 100.0
        boot_frr_lo = (mult @ b_fr) / ((mult @ b_cl) + (mult @ b_55_acc)) * 100.0
        boot_frr_hi = ((mult @ b_fr) + (mult @ b_55_rej)) / ((mult @ b_cl) + (mult @ b_55_rej)) * 100.0

        imbens_manski_306[gname] = {
            "plugin_bounds_far_pct": [round(far_lo_pt, 2), round(far_hi_pt, 2)],
            "plugin_bounds_frr_pct": [round(frr_lo_pt, 2), round(frr_hi_pt, 2)],
            "imbens_manski_far_ci95_pct": imbens_manski_ci_pct(
                far_lo_pt, far_hi_pt, float(np.std(boot_far_lo, ddof=1)), float(np.std(boot_far_hi, ddof=1))
            ),
            "imbens_manski_frr_ci95_pct": imbens_manski_ci_pct(
                frr_lo_pt, frr_hi_pt, float(np.std(boot_frr_lo, ddof=1)), float(np.std(boot_frr_hi, ddof=1))
            ),
        }

    def _per_family_breakdown(
        rows: list[dict[str, Any]],
        mode_key: str,
        weight_key: str | None = None,
    ) -> dict[str, Any]:
        if not rows or any(r.get("factual_gold") is None for r in rows):
            return {}
        by_f: dict[str, Any] = {}
        for fam in MODEL_FAMILIES:
            sub = [r for r in rows if r["balanced_family"] == fam and r.get(mode_key) is not None]
            if not sub:
                continue
            nc = sum(1 for r in sub if r["factual_gold"])
            nf = len(sub) - nc
            fa = sum(1 for r in sub if (not r["factual_gold"]) and bool(r[mode_key]))
            fr = sum(1 for r in sub if r["factual_gold"] and (not bool(r[mode_key])))
            f_rec: dict[str, Any] = {
                "n": len(sub),
                "n_clean": nc,
                "n_flawed": nf,
                "fa": fa,
                "fr": fr,
                "far_pct": round(fa / nf * 100.0, 2) if nf else 0.0,
                "frr_pct": round(fr / nc * 100.0, 2) if nc else 0.0,
            }
            if weight_key is not None:
                w_cl = math.fsum(float(r[weight_key]) for r in sub if r["factual_gold"])
                w_fl = math.fsum(float(r[weight_key]) for r in sub if not r["factual_gold"])
                w_fa = math.fsum(float(r[weight_key]) for r in sub if (not r["factual_gold"]) and bool(r[mode_key]))
                w_fr = math.fsum(float(r[weight_key]) for r in sub if r["factual_gold"] and (not bool(r[mode_key])))
                ps_far = round(w_fa / w_fl * 100.0, 2) if w_fl else 0.0
                ps_frr = round(w_fr / w_cl * 100.0, 2) if w_cl else 0.0
                f_rec["w_flawed"] = round(w_fl, 4)
                f_rec["w_clean"] = round(w_cl, 4)
                f_rec["post_strat_far_pct"] = ps_far
                f_rec["post_strat_frr_pct"] = ps_frr
                if weight_key == "unseen_1648_weight":
                    f_rec["n1648_w_flawed"] = round(w_fl, 4)
                    f_rec["n1648_w_clean"] = round(w_cl, 4)
                    f_rec["n1648_ipw_far_pct"] = ps_far
                    f_rec["n1648_ipw_frr_pct"] = ps_frr
            if mode_key == "pot_accept":
                ex_ok = sum(1 for r in sub if bool(r.get("pot_exec_ok")))
                ex_fail = len(sub) - ex_ok
                f_rec["exec_ok_count"] = ex_ok
                f_rec["exec_fail_count"] = ex_fail
                f_rec["exec_fail_pct"] = round(ex_fail / len(sub) * 100.0, 2)
            elif mode_key == "cot_accept":
                pf_cnt = sum(1 for r in sub if not bool(r.get("cot_parse_ok", True)))
                f_rec["parse_fail_count"] = pf_cnt
                f_rec["parse_fail_pct"] = round(pf_cnt / len(sub) * 100.0, 2)
            elif mode_key == "zs_bal_accept":
                pf_cnt = sum(1 for r in sub if not bool(r.get("zs_bal_parse_ok", True)))
                f_rec["parse_fail_count"] = pf_cnt
                f_rec["parse_fail_pct"] = round(pf_cnt / len(sub) * 100.0, 2)
            by_f[fam] = f_rec
        return by_f

    def _pair_matrix(rows: list[dict[str, Any]]) -> dict[str, int]:
        c_mat = Counter(f"{r['editor_family']}->{r['balanced_family']}" for r in rows)
        return {k: c_mat[k] for k in sorted(c_mat)}

    s1_u281_verifiers = _eval_cohort(s1_u281, weight_key="unseen_1648_weight")
    s1_u281_legacy_1728 = _eval_cohort(s1_u281, weight_key="legacy_non_mar_1728_weight")
    for gname, grec in s1_u281_verifiers.items():
        if gname in manski_281_to_1728:
            grec.update(manski_281_to_1728[gname])
        if gname in s1_u281_legacy_1728:
            grec["legacy_non_mar_1728_far_pct"] = s1_u281_legacy_1728[gname]["post_strat_far_pct"]
            grec["legacy_non_mar_1728_frr_pct"] = s1_u281_legacy_1728[gname]["post_strat_frr_pct"]

    legacy_s2c_mc = {
        "n_96_050": {
            "fa": sum(1 for r in s2c_96 if (not r["factual_gold"]) and (r.get("mc_legacy_s2c_prob") or 0.0) >= 0.50),
            "fr": sum(1 for r in s2c_96 if r["factual_gold"] and (r.get("mc_legacy_s2c_prob") or 0.0) < 0.50),
        },
        "n_192_050": {
            "fa": sum(1 for r in s2c_all if (not r["factual_gold"]) and (r.get("mc_legacy_s2c_prob") or 0.0) >= 0.50),
            "fr": sum(1 for r in s2c_all if r["factual_gold"] and (r.get("mc_legacy_s2c_prob") or 0.0) < 0.50),
        },
    }

    tok_len_path = OUT_DIR / "minicheck_s2c_token_lengths_v5.json"
    s2c_mc_diag: dict[str, Any] = {}
    if tok_len_path.is_file():
        tok_len_map = json.loads(tok_len_path.read_text(encoding="utf-8"))
        per_item_lens = tok_len_map["items"]

        def _summarize_linearizer(lkey: str, prob_key: str) -> dict[str, Any]:
            p_toks = sorted(int(per_item_lens[r["id"]][f"{lkey}_premise_tokens"]) for r in s2c_all)
            pair_toks = sorted(int(per_item_lens[r["id"]][f"{lkey}_max_pair_tokens"]) for r in s2c_all)
            over_512 = sum(1 for x in p_toks if x > 512)
            pair_over_512 = sum(1 for x in pair_toks if x > 512)
            clean_probs = sorted(float(r[prob_key]) for r in s2c_all if r["factual_gold"] and r.get(prob_key) is not None)
            all_probs = [float(r[prob_key]) for r in s2c_all if r.get(prob_key) is not None]
            n_tot = len(p_toks)
            med_p = (p_toks[n_tot // 2 - 1] + p_toks[n_tot // 2]) / 2.0 if n_tot % 2 == 0 else float(p_toks[n_tot // 2])
            med_pair = (pair_toks[n_tot // 2 - 1] + pair_toks[n_tot // 2]) / 2.0 if n_tot % 2 == 0 else float(pair_toks[n_tot // 2])
            med_cp = clean_probs[len(clean_probs) // 2] if clean_probs else 0.0
            return {
                "n_passages": n_tot,
                "premise_tokens_min": p_toks[0],
                "premise_tokens_median": round(med_p, 1),
                "premise_tokens_mean": round(sum(p_toks) / n_tot, 2),
                "premise_tokens_max": p_toks[-1],
                "premises_over_512_count": over_512,
                "premises_over_512_pct": round(over_512 / n_tot * 100.0, 2),
                "seq_pair_tokens_median": round(med_pair, 1),
                "seq_pair_tokens_max": pair_toks[-1],
                "seq_pairs_over_512_count": pair_over_512,
                "seq_pairs_over_512_pct": round(pair_over_512 / n_tot * 100.0, 2),
                "clean_min_sent_prob_median": round(med_cp, 4),
                "clean_min_sent_prob_max": round(max(clean_probs), 4) if clean_probs else 0.0,
                "all_min_sent_prob_max": round(max(all_probs), 4) if all_probs else 0.0,
            }

        s2c_mc_diag = {
            "tokenizer_checkpoint": tok_len_map["tokenizer_checkpoint"],
            "deberta_max_position_embeddings": int(tok_len_map["deberta_max_position_embeddings"]),
            "worker_max_model_len": 1024,
            "mechanism": (
                "MiniCheck-DeBERTa-v3-Large has max_position_embeddings=512. On 24-row multi-metric S2C tables, "
                "the unscoped unified delta-enriched premise is 754-780 DeBERTa tokens (median 759.5; 192/192 = 100.0% > 512; "
                "pair median 825.0, max 875), forcing out-of-horizon relative-attention extrapolation across 3 panels "
                "and compressing clean sentence support probabilities below 0.252 (max 0.397 across all 192 passages -> 100.0% FRR at tau=0.50). "
                "Scoping premise rows to mentioned panels + pronoun decontextualization shrinks premises to median 400.0 tokens "
                "(max 596; 24.48% > 512, only multi-panel spillover passages), restoring clean support probabilities."
            ),
            "unified": _summarize_linearizer("unified", "mc_uni_prob"),
            "scoped": _summarize_linearizer("scoped", "mc_scoped_prob"),
            "legacy_bare_semicolon": _summarize_linearizer("legacy_bare", "mc_legacy_s2c_prob"),
        }

    s2c_verifiers_out = _eval_cohort(s2c_all, weight_key=None)
    s2c_pot_non_mistral = [r for r in s2c_all if r["balanced_family"] != "mistral-7b" and r.get("pot_accept") is not None]
    s2c_pot_crash_audit: dict[str, Any] = {}
    if s2c_all and all(r.get("pot_exec_ok") is not None for r in s2c_all):
        s2c_tot_fail = sum(1 for r in s2c_all if not bool(r["pot_exec_ok"]))
        s2c_clean_tot = sum(1 for r in s2c_all if r["factual_gold"])
        s2c_clean_crash = sum(1 for r in s2c_all if r["factual_gold"] and not bool(r["pot_exec_ok"]))
        nm_clean = sum(1 for r in s2c_pot_non_mistral if r["factual_gold"])
        nm_flaw = len(s2c_pot_non_mistral) - nm_clean
        nm_fa = sum(1 for r in s2c_pot_non_mistral if (not r["factual_gold"]) and bool(r["pot_accept"]))
        nm_fr = sum(1 for r in s2c_pot_non_mistral if r["factual_gold"] and (not bool(r["pot_accept"])))
        nm_fail = sum(1 for r in s2c_pot_non_mistral if not bool(r["pot_exec_ok"]))
        s2c_pot_by_fam: dict[str, Any] = {}
        for fam in MODEL_FAMILIES:
            f_sub = [r for r in s2c_all if r["balanced_family"] == fam]
            f_fl = sum(1 for r in f_sub if not bool(r["pot_exec_ok"]))
            s2c_pot_by_fam[fam] = {
                "n": len(f_sub),
                "exec_ok_count": len(f_sub) - f_fl,
                "exec_fail_count": f_fl,
                "exec_fail_pct": round(f_fl / len(f_sub) * 100.0, 2) if f_sub else 0.0,
            }
        s2c_pot_crash_audit = {
            "n_total": len(s2c_all),
            "exec_ok_count": len(s2c_all) - s2c_tot_fail,
            "exec_fail_count": s2c_tot_fail,
            "exec_fail_pct": round(s2c_tot_fail / len(s2c_all) * 100.0, 2),
            "clean_items_crashed_count": s2c_clean_crash,
            "clean_items_total": s2c_clean_tot,
            "added_frr_from_crashes_pp": round(s2c_clean_crash / s2c_clean_tot * 100.0, 2) if s2c_clean_tot else 0.0,
            "by_family": s2c_pot_by_fam,
            "pot_strict_fail_closed": s2c_verifiers_out.get("PoT_Verifier_4Fam"),
            "pot_plus_zero_cot_fallback": s2c_verifiers_out.get("PoT_Verifier_4Fam_ZeroCoTFallback"),
            "pot_plus_cot_fallback": s2c_verifiers_out.get("PoT_Verifier_4Fam_CoTFallback"),
            "pot_3fam_non_mistral_zero_crash_counterfactual": {
                "n": len(s2c_pot_non_mistral),
                "n_clean": nm_clean,
                "n_flawed": nm_flaw,
                "fa": nm_fa,
                "fr": nm_fr,
                "far_pct": round(nm_fa / nm_flaw * 100.0, 2) if nm_flaw else 0.0,
                "frr_pct": round(nm_fr / nm_clean * 100.0, 2) if nm_clean else 0.0,
                "exec_fail_count": nm_fail,
                "exec_fail_pct": round(nm_fail / len(s2c_pot_non_mistral) * 100.0, 2) if s2c_pot_non_mistral else 0.0,
            },
        }

    v5_diff_ledger: dict[str, list[dict[str, Any]]] = {}
    for sp_lbl, sp_rows in (
        ("val120", val_items),
        ("S1_unseen_281", s1_u281),
        ("S1_inspected_80", s1_i80),
        ("S2C_192", s2c_all),
        ("S3_360", s3_all),
    ):
        diffs_sp = [
            {
                "id": r["id"],
                "factual_gold": r["factual_gold"],
                "pre_audit_locked_accept": r["v5_schema_gate"],
                "pre_audit_locked_reason": r["v5_locked_reason"],
                "r3_grammar_accept": r["v5_schema_r3_grammar_gate"],
                "r3_grammar_reason": r["v5_r3_reason"],
            }
            for r in sp_rows
            if r["v5_schema_gate"] != r["v5_schema_r3_grammar_gate"]
        ]
        v5_diff_ledger[sp_lbl] = diffs_sp

    payload = {
        "schema_version": "5.3",
        "generated_utc": _deterministic_utc_iso(),
        "locked_calibration_thresholds_val120": locked_taus,
        "v5_schema_r3_grammar_diff_ledger": v5_diff_ledger,
        "s2c_pot_crash_and_counterfactual_audit": s2c_pot_crash_audit,
        "balanced_4family_counts": {
            "val120": dict(Counter(r["balanced_family"] for r in val_items)),
            "S1_unseen_281": dict(Counter(r["balanced_family"] for r in s1_u281)),
            "S1_all_361": dict(Counter(r["balanced_family"] for r in s1_all)),
            "S2C_192": dict(Counter(r["balanced_family"] for r in s2c_all)),
            "S3_all": dict(Counter(r["balanced_family"] for r in s3_all)),
        },
        "balanced_12pair_matrix": {
            "val120": _pair_matrix(val_items),
            "S1_unseen_281": _pair_matrix(s1_u281),
            "S1_all_361": _pair_matrix(s1_all),
            "S2C_192": _pair_matrix(s2c_all),
            "S3_all": _pair_matrix(s3_all),
        },
        "kish_effective_sample_sizes": {
            "S1_unseen_281_subpop_1648": kish_ess_281_1648,
            "S1_unseen_281": kish_ess_281_leg,
            "S1_all_361": kish_ess_361,
        },
        "manski_bounds_unseen_281_to_1728": manski_281_to_1728,
        "imbens_manski_306_missing_cell_bounds": imbens_manski_306,
        "val120": {
            "n": len(val_items),
            "verifiers": _eval_cohort(val_items, weight_key="ipw_weight", with_cp_ci=True),
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(val_items, "zs_bal_accept", weight_key="ipw_weight"),
                "cot_4fam": _per_family_breakdown(val_items, "cot_accept", weight_key="ipw_weight"),
                "pot_4fam": _per_family_breakdown(val_items, "pot_accept", weight_key="ipw_weight"),
            },
        },
        "S1_unseen_281": {
            "n": len(s1_u281),
            "population_estimand_N": 1648,
            "quarantined_h2_mass": 80,
            "full_frame_population_N": 1728,
            "verifiers": s1_u281_verifiers,
            "strict_gold_verifiers": _eval_cohort(s1_u281, weight_key="unseen_1648_weight", gold_key="strict_gold"),
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(s1_u281, "zs_bal_accept", weight_key="unseen_1648_weight"),
                "cot_4fam": _per_family_breakdown(s1_u281, "cot_accept", weight_key="unseen_1648_weight"),
                "pot_4fam": _per_family_breakdown(s1_u281, "pot_accept", weight_key="unseen_1648_weight"),
            },
        },
        "S1_inspected_80": {
            "n": len(s1_i80),
            "verifiers": _eval_cohort(s1_i80, weight_key=None),
        },
        "S1_all_361": {
            "n": len(s1_all),
            "population_estimand_N": 1728,
            "verifiers": _eval_cohort(s1_all, weight_key="cell_ipw_weight"),
            "strict_gold_verifiers": _eval_cohort(s1_all, weight_key="cell_ipw_weight", gold_key="strict_gold"),
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(s1_all, "zs_bal_accept", weight_key="cell_ipw_weight"),
                "cot_4fam": _per_family_breakdown(s1_all, "cot_accept", weight_key="cell_ipw_weight"),
                "pot_4fam": _per_family_breakdown(s1_all, "pot_accept", weight_key="cell_ipw_weight"),
            },
        },
        "S2C_96": {
            "n": len(s2c_96),
            "verifiers": _eval_cohort(s2c_96, weight_key=None),
            "strict_gold_verifiers": _eval_cohort(s2c_96, weight_key=None, gold_key="strict_gold"),
        },
        "S2C_192": {
            "n": len(s2c_all),
            "verifiers": s2c_verifiers_out,
            "strict_gold_verifiers": _eval_cohort(s2c_all, weight_key=None, gold_key="strict_gold"),
            "pot_crash_and_counterfactual_audit": s2c_pot_crash_audit,
            "minicheck_linearized_diagnostic": s2c_mc_diag,
            "legacy_bare_semicolon_minicheck_diagnostic": legacy_s2c_mc,
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(s2c_all, "zs_bal_accept"),
                "cot_4fam": _per_family_breakdown(s2c_all, "cot_accept"),
                "pot_4fam": _per_family_breakdown(s2c_all, "pot_accept"),
            },
        },
        "S3_240": {
            "n": len(s3_240),
            "status": "complete" if (s3_240 and s3_240[0]["factual_gold"] is not None) else "pending",
            "gold_source": s3_240[0]["gold_source"] if s3_240 else "none",
            "verifiers": _eval_cohort(s3_240, weight_key=None),
            "strict_gold_verifiers": _eval_cohort(s3_240, weight_key=None, gold_key="strict_gold"),
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(s3_240, "zs_bal_accept"),
                "cot_4fam": _per_family_breakdown(s3_240, "cot_accept"),
                "pot_4fam": _per_family_breakdown(s3_240, "pot_accept"),
            },
        },
        "S3_360": {
            "n": len(s3_all),
            "status": "complete" if (s3_all and s3_all[0]["factual_gold"] is not None) else "pending",
            "gold_source": s3_all[0]["gold_source"] if s3_all else "none",
            "verifiers": _eval_cohort(s3_all, weight_key=None),
            "strict_gold_verifiers": _eval_cohort(s3_all, weight_key=None, gold_key="strict_gold"),
            "per_family_breakdown": {
                "zeroshot_4fam": _per_family_breakdown(s3_all, "zs_bal_accept"),
                "cot_4fam": _per_family_breakdown(s3_all, "cot_accept"),
                "pot_4fam": _per_family_breakdown(s3_all, "pot_accept"),
            },
        },
    }

    out_file = OUT_DIR / "verifier_arena_v5.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu-prep", "gpu-run", "finalize"), default="finalize")
    args = parser.parse_args()

    if args.mode == "cpu-prep":
        res = finalize_verifier_arena()
        print(json.dumps({
            "balanced_counts": res["balanced_4family_counts"],
            "kish_ess": res["kish_effective_sample_sizes"],
            "imbens_manski_306": res["imbens_manski_306_missing_cell_bounds"],
            "val120_v5": res["val120"]["verifiers"]["V5_schema_gate"],
            "s1_u281_v5": res["S1_unseen_281"]["verifiers"]["V5_schema_gate"],
            "s1_i80_v5": res["S1_inspected_80"]["verifiers"]["V5_schema_gate"],
            "s1_all_361_v5": res["S1_all_361"]["verifiers"]["V5_schema_gate"],
            "s2c_192_v5": res["S2C_192"]["verifiers"]["V5_schema_gate"],
            "s3_240_status": res["S3_240"]["status"],
            "s3_360_status": res["S3_360"]["status"],
            "s3_240_v5": res["S3_240"]["verifiers"].get("V5_schema_gate"),
            "s3_360_v5": res["S3_360"]["verifiers"].get("V5_schema_gate"),
        }, indent=2))
    elif args.mode == "gpu-run":
        gpu_meta = run_gpu_verifiers()
        res = finalize_verifier_arena()
        print(json.dumps({"gpu_meta": gpu_meta, "locked_taus": res["locked_calibration_thresholds_val120"]}, indent=2))
    else:
        res = finalize_verifier_arena()
        print(json.dumps({"output": str(OUT_DIR / "verifier_arena_v5.json"), "cohorts": list(res["balanced_4family_counts"].keys())}, indent=2))


if __name__ == "__main__":
    main()
