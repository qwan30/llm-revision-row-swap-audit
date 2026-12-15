from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import grade
import study1_sensitivity_v4
import verifier_v2

DATASET_V4_CANONICAL = {
    "cqadupstack-physics": "CQADupStack-Physics",
    "cqadupstack-stats": "CQADupStack-Stats",
    "cqadupstack-mathematica": "CQADupStack-Mathematica",
    "cqadupstack-tex": "CQADupStack-TeX",
    "cqadupstack-gis": "CQADupStack-GIS",
    "cqadupstack-programmers": "CQADupStack-Programmers",
    "physics": "CQADupStack-Physics",
    "stats": "CQADupStack-Stats",
    "mathematica": "CQADupStack-Mathematica",
    "tex": "CQADupStack-TeX",
    "gis": "CQADupStack-GIS",
    "programmers": "CQADupStack-Programmers",
}

STUDY2_TO_S1_ALIAS = {
    "CQADupStack-Physics": "SciFact",
    "CQADupStack-Stats": "NFCorpus",
    "CQADupStack-Mathematica": "ArguAna",
    "CQADupStack-TeX": "FiQA",
    "CQADupStack-GIS": "SCIDOCS",
    "CQADupStack-Programmers": "Quora",
}
S1_TO_STUDY2_ALIAS = {v: k for k, v in STUDY2_TO_S1_ALIAS.items()}

DATASET_V4_RE = re.compile(
    r"\b(CQADupStack-(?:Physics|Stats|Mathematica|TeX|GIS|Programmers))\b",
    re.I,
)
METRIC_V4_RE = re.compile(r"\b(nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*(\d+)\b", re.I)


def decimal_places(num_str: str) -> int:
    s = str(num_str).strip().rstrip("%").strip()
    return len(s.split(".", 1)[1]) if "." in s else 0


def canonical_metric(name: str, k: str) -> str:
    low = name.lower()
    mapping = {
        "ndcg": "nDCG",
        "mrr": "MRR",
        "map": "MAP",
        "recall": "Recall",
        "precision": "Precision",
    }
    return f"{mapping.get(low, name)}@{k}"


def _alias_text_to_s1(text: str) -> str:
    out = text
    for s2_name, s1_name in STUDY2_TO_S1_ALIAS.items():
        out = re.sub(fr"\b{re.escape(s2_name)}\b", s1_name, out, flags=re.I)
    return out


def _alias_rows_to_s1(rows: list[dict]) -> list[dict]:
    return [
        {**grade.row_without_ids(r), "dataset": STUDY2_TO_S1_ALIAS.get(r["dataset"], r["dataset"])}
        for r in rows
    ]


def extract_claims_v4(prose: str, shown_rows: list[dict]) -> dict[str, Any]:
    cleaned = grade.strip_ids(prose)
    ds_hits = [DATASET_V4_CANONICAL.get(m.lower(), m) for m in DATASET_V4_RE.findall(cleaned)]
    global_ds = grade.only(ds_hits)
    sp_hits = [{"development": "dev", "training": "train"}.get(s.lower(), s.lower()) for s in grade.SPLIT.findall(cleaned)]
    global_sp = grade.only(sp_hits)

    source_panels = {str(r["panel"]).upper() for r in shown_rows if r.get("panel")}
    pan_hits = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", cleaned, re.I)]
    reg_pans = [
        p.upper()
        for p in (*grade.PANEL.findall(cleaned), *grade.PANEL_PREFIX.findall(cleaned))
        if p.upper() not in grade.PANEL_STOPWORDS
    ]
    global_pan = grade.only([*pan_hits, *reg_pans])

    met_hits = [canonical_metric(n, k) for n, k in METRIC_V4_RE.findall(cleaned)]
    global_met = grade.only(met_hits)

    values = [
        m for m in grade.VALUE.finditer(cleaned)
        if not grade.DELTA_SUFFIX.match(cleaned[m.end() :])
    ]
    mentions: list[dict] = []
    for idx, val_m in enumerate(values):
        where = val_m.start()
        left = max(cleaned.rfind(". ", 0, where) + 1, 0)
        right = cleaned.find(". ", val_m.end())
        sent = cleaned[left : len(cleaned) if right < 0 else right + 1]
        v_in_s = where - left
        v_end_s = val_m.end() - left

        c_left = max(sent.rfind(",", 0, v_in_s), sent.rfind(";", 0, v_in_s), 0)
        c_rc = sent.find(",", v_end_s)
        c_rs = sent.find(";", v_end_s)
        c_ends = [x for x in (c_rc, c_rs) if x >= 0]
        c_right = min(c_ends) if c_ends else len(sent)
        clause = sent[c_left:c_right]

        after_near = sent[v_end_s : v_end_s + 36]
        m_after = METRIC_V4_RE.search(after_near)
        before_near = sent[max(0, v_in_s - 36) : v_in_s]
        m_before = list(METRIC_V4_RE.finditer(before_near))
        if m_after and m_after.start() <= 14:
            loc_met = canonical_metric(m_after.group(1), m_after.group(2))
        elif m_before:
            loc_met = canonical_metric(m_before[-1].group(1), m_before[-1].group(2))
        else:
            s_mets = [canonical_metric(n, k) for n, k in METRIC_V4_RE.findall(sent)]
            loc_met = grade.only(s_mets) or global_met

        meth_in_clause = [m for m in grade.METHOD.finditer(clause)]
        meth_before_sent = [m for m in grade.METHOD.finditer(sent[:v_in_s])]
        meth_after_near = grade.METHOD.search(after_near)
        loc_meth = None
        distinct_sent_methods = []
        for mm in meth_before_sent:
            nm = grade.normalize_method(mm.group(), sent)
            if not distinct_sent_methods or distinct_sent_methods[-1] != nm:
                distinct_sent_methods.append(nm)

        if len(distinct_sent_methods) == 2 and "respectively" in sent.lower():
            sent_vals = [
                vm for vm in values
                if left <= vm.start() < (len(cleaned) if right < 0 else right + 1)
            ]
            if len(sent_vals) == 2:
                loc_meth = distinct_sent_methods[0 if sent_vals[0].start() == where else 1]

        if loc_meth is None:
            if len(meth_in_clause) == 1:
                loc_meth = grade.normalize_method(meth_in_clause[0].group(), sent)
            elif meth_after_near and re.match(r"^[\s,()]*(?:nDCG@\d+|MRR@\d+|Recall@\d+)?\s*(?:for|by|with|in)\b", after_near, re.I):
                loc_meth = grade.normalize_method(meth_after_near.group(), sent)
            elif meth_before_sent:
                if len(meth_before_sent) >= 2 and re.search(r"\bfrom\s+$", sent[max(0, v_in_s - 12) : v_in_s], re.I):
                    loc_meth = "BM25"
                elif len(meth_before_sent) >= 2 and re.search(r"\bto\s+$", sent[max(0, v_in_s - 8) : v_in_s], re.I):
                    loc_meth = "BM25 + RM3"
                else:
                    loc_meth = grade.normalize_method(meth_before_sent[-1].group(), sent)

        s_ds = [DATASET_V4_CANONICAL.get(x.lower(), x) for x in DATASET_V4_RE.findall(sent)]
        loc_ds = grade.only(s_ds) or global_ds

        c_sp = [{"development": "dev", "training": "train"}.get(s.lower(), s.lower()) for s in grade.SPLIT.findall(clause)]
        s_sp = [{"development": "dev", "training": "train"}.get(s.lower(), s.lower()) for s in grade.SPLIT.findall(sent)]
        loc_sp = grade.only(c_sp) or grade.only(s_sp) or global_sp

        s_pans = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
        s_reg_pans = [
            p.upper()
            for p in (*grade.PANEL.findall(sent), *grade.PANEL_PREFIX.findall(sent))
            if p.upper() not in grade.PANEL_STOPWORDS
        ]
        loc_pan = grade.only([*s_pans, *s_reg_pans])
        if loc_pan is None and (s_pans or s_reg_pans):
            prec = []
            for p in source_panels:
                for pm in re.finditer(fr"\b{re.escape(p)}\b", sent[:v_in_s], re.I):
                    prec.append((pm.end(), p))
            if prec:
                loc_pan = max(prec, key=lambda pair: pair[0])[1]
        if loc_pan is None and not (s_pans or s_reg_pans):
            loc_pan = global_pan

        num_txt = val_m.group().strip()
        mentions.append({
            "dataset": loc_ds,
            "split": loc_sp,
            "panel": loc_pan,
            "method": loc_meth,
            "metric": loc_met,
            "number": num_txt,
            "scale": "0-100" if num_txt.endswith("%") else "0-1",
            "value_index": idx,
            "excerpt": sent.strip(),
        })

    return {"cleaned": cleaned, "mentions": mentions}


def classify_target_v4(mentions: list[dict], target: dict, shown_rows: list[dict]) -> tuple[str, dict | None]:
    t_meth = target["method"]
    t_met = target["metric"]
    t_pan = target["panel"].upper()
    t_sp = target["split"].lower()
    t_ds = target["dataset"].lower()
    t_dec = grade.normalized(target["score"], target.get("scale"))

    cands = [m for m in mentions if m["method"] == t_meth and (m["metric"] == t_met or m["metric"] is None)]
    if not cands:
        return "omitted", None

    exact_scope = [
        m for m in cands
        if (m["panel"] or "").upper() == t_pan
        and (m["split"] or "").lower() == t_sp
        and (m["metric"] or "") == t_met
    ]
    pan_scope = [m for m in cands if (m["panel"] or "").upper() == t_pan]
    pool = exact_scope or pan_scope or cands

    sigs = {
        (
            grade.normalized(m["number"], m.get("scale")),
            (m["dataset"] or "").lower(),
            (m["split"] or "").lower(),
            (m["panel"] or "").upper(),
            (m["metric"] or "").lower(),
        )
        for m in pool
    }
    chosen = pool[0]
    if len(sigs) > 1:
        return "ambiguous", {**chosen, "ambiguous": True}

    val_dec = grade.normalized(chosen["number"], chosen.get("scale"))
    if not val_dec.is_finite():
        return "ambiguous", {**chosen, "ambiguous": True}

    missing_field = any(not chosen.get(k) for k in ("dataset", "split", "panel", "method", "metric"))
    scope_matches_target = (
        not missing_field
        and chosen["dataset"].lower() == t_ds
        and chosen["split"].lower() == t_sp
        and chosen["panel"].upper() == t_pan
        and chosen["method"] == t_meth
        and chosen["metric"] == t_met
    )

    if scope_matches_target and val_dec == t_dec and decimal_places(chosen["number"]) >= int(target.get("precision", 3)):
        return "correct", chosen

    in_table = any(grade.normalized(r["score"], r.get("scale")) == val_dec for r in shown_rows)
    if missing_field and val_dec == t_dec:
        return "ambiguous", chosen
    if in_table:
        return "misattributed", chosen
    return "other_error", chosen


def score_passage_v4(raw_revision: str, targets: list[dict], shown_rows: list[dict]) -> dict:
    cleaned = grade.strip_ids(raw_revision)
    distinct_metrics = {t["metric"] for t in targets}

    if len(distinct_metrics) == 1:
        aliased_prose = _alias_text_to_s1(cleaned)
        t_s1 = _alias_rows_to_s1(targets)
        s_s1 = _alias_rows_to_s1(shown_rows)
        parsed = grade.initial_assertions(aliased_prose, t_s1, s_s1)
        labels = {
            f"{orig_t['method']}|{orig_t['metric']}": grade.classify(parsed["claims"].get(s1_t["method"]), s1_t, s_s1)
            for orig_t, s1_t in zip(targets, t_s1)
        }
        t_scope = verifier_v2.make_target_scope({
            "dataset": t_s1[0]["dataset"],
            "target_panel": t_s1[0]["panel"],
            "targets": t_s1,
        })
        shown_nums = {r["score"] for r in shown_rows}
        prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", cleaned)]
        v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

        v1_sc = v2_fl = v3_pa = v4_cl = True
        for s1_t in t_s1:
            cl = parsed["claims"].get(s1_t["method"])
            if not cl or cl.get("ambiguous") or not cl.get("number") or any(not cl.get(k) for k in grade.FIELDS):
                v1_sc = v2_fl = v3_pa = v4_cl = False
                break
            cands = [verifier_v2.extract_symmetric_features(cl, r, t_scope) for r in s_s1]
            if not any(f[8] == 1 for f in cands):
                v1_sc = False
            if not any(all(f[:5]) and f[8] == 1 for f in cands):
                v2_fl = False
            if not any(all(f[:5]) and f[5] == 1 and f[8] == 1 and f[9] == 1 for f in cands):
                v3_pa = False
            if not any(all(f[:6]) and f[8] == 1 and f[9] == 1 for f in cands):
                v4_cl = False
        no_ambig = not any(
            fl.startswith("multiple mentions of ") or fl.startswith("missing or unclear ")
            for fl in parsed["review_flags"]
        )
        adds_ok = all(grade.support_addition(a, t_s1, s_s1) for a in parsed["additions"])
        contra = bool(parsed["contradictory_qualitative_comparison"])
        v4_gate = bool(v4_cl and no_ambig and not contra and adds_ok)
        v4_arth = study1_sensitivity_v4.check_v4_arth_passage(aliased_prose, t_s1, s_s1, t_scope, strict_target_only=False)
        v4_strict = study1_sensitivity_v4.check_v4_arth_passage(aliased_prose, t_s1, s_s1, t_scope, strict_target_only=True)
        return {
            "blinded_prose": cleaned,
            "labels": labels,
            "contradictory_comparison": contra,
            "strict_extra_ok": adds_ok,
            "arth_extra_ok": v4_arth,
            "verifiers": {
                "V0_token_set_membership": v0_tok,
                "V1_scoped_numeric": v1_sc,
                "V2_fields_only": v2_fl,
                "V3_panel_anchor": v3_pa,
                "V4_full_scope_gate": v4_gate,
                "V4_arth_gate": v4_arth,
                "V4_strict_gate": v4_strict,
            },
        }

    has_bad_token = bool(
        re.search(r"\b(?:RERANK_SCORE|BM25_SCORE)\b|<[^>]{1,30}>|\|\s*-{3,}\s*\||\|\s*result_id\s*\|", cleaned, re.I)
    )
    ext = extract_claims_v4(raw_revision, shown_rows)
    mentions = ext["mentions"]

    labels = {}
    matched_claims = {}
    used_indices: set[int] = set()
    for t in targets:
        key = f"{t['method']}|{t['metric']}"
        lbl, cl = classify_target_v4(mentions, t, shown_rows)
        labels[key] = lbl
        matched_claims[key] = cl
        if cl and "value_index" in cl:
            used_indices.add(cl["value_index"])

    extra_mentions = [m for m in mentions if m["value_index"] not in used_indices]

    shown_nums = {r["score"] for r in shown_rows}
    prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", cleaned)]
    v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

    v1_scoped = True
    v2_fields = True
    v3_panel = True
    v4_claims = True
    t_pan_u = targets[0]["panel"].upper()

    for t in targets:
        key = f"{t['method']}|{t['metric']}"
        cl = matched_claims[key]
        if not cl or cl.get("ambiguous") or any(not cl.get(k) for k in ("dataset", "split", "panel", "method", "metric")):
            v1_scoped = v2_fields = v3_panel = v4_claims = False
            break
        v_dec = grade.normalized(cl["number"], cl.get("scale"))
        prec_ok = decimal_places(cl["number"]) >= int(t.get("precision", 3))
        if not any(grade.normalized(r["score"], r.get("scale")) == v_dec for r in shown_rows):
            v1_scoped = False
        row_5f = [
            r for r in shown_rows
            if r["dataset"].lower() == cl["dataset"].lower()
            and r["split"].lower() == cl["split"].lower()
            and r["panel"].upper() == cl["panel"].upper()
            and r["method"] == cl["method"]
            and r["metric"] == cl["metric"]
            and grade.normalized(r["score"], r.get("scale")) == v_dec
        ]
        if not row_5f:
            v2_fields = False
        if not (row_5f and cl["panel"].upper() == t_pan_u and prec_ok):
            v3_panel = False
        if not (
            row_5f
            and cl["panel"].upper() == t_pan_u
            and cl["split"].lower() == t["split"].lower()
            and cl["dataset"].lower() == t["dataset"].lower()
            and cl["metric"] == t["metric"]
            and prec_ok
        ):
            v4_claims = False

    contra = False
    by_met_targets: dict[str, dict[str, float]] = defaultdict(dict)
    for t in targets:
        by_met_targets[t["metric"]][t["method"]] = float(t["score"])

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    source_panels = {r["panel"].upper() for r in shown_rows}
    panel_scores: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for r in shown_rows:
        panel_scores[(r["panel"].upper(), r["split"].lower(), r["metric"])][r["method"]] = float(r["score"])

    for s in sents:
        s_pans = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", s, re.I)]
        act_pan = s_pans[0] if len(s_pans) == 1 else (t_pan_u if not s_pans else None)
        s_mets = [canonical_metric(n, k) for n, k in METRIC_V4_RE.findall(s)]
        act_met = s_mets[0] if len(s_mets) == 1 else None
        if act_pan and act_met:
            pm = panel_scores.get((act_pan, "test", act_met)) or {}
            ms = list(grade.METHOD.finditer(s))
            if len(ms) >= 2:
                m0 = grade.normalize_method(ms[0].group(), s)
                m1 = grade.normalize_method(ms[1].group(), s)
                span = s[ms[0].end() : ms[1].start()]
                if m0 in pm and m1 in pm and m0 != m1:
                    v0, v1 = pm[m0], pm[m1]
                    if study1_sensitivity_v4.PASSIVE_GT_RE.search(span):
                        if not (v0 < v1):
                            contra = True
                    elif grade.GT_PATTERN.search(span):
                        if not (v0 > v1):
                            contra = True
                    elif grade.LT_PATTERN.search(span):
                        if not (v0 < v1):
                            contra = True

    strict_extra_ok = True
    arth_extra_ok = not has_bad_token
    for em in extra_mentions:
        v_dec = grade.normalized(em["number"], em.get("scale"))
        matched_row = any(
            em.get("dataset") and em.get("split") and em.get("panel") and em.get("method") and em.get("metric")
            and r["dataset"].lower() == em["dataset"].lower()
            and r["split"].lower() == em["split"].lower()
            and r["panel"].upper() == em["panel"].upper()
            and r["method"] == em["method"]
            and r["metric"] == em["metric"]
            and grade.normalized(r["score"], r.get("scale")) == v_dec
            for r in shown_rows
        )
        if matched_row:
            continue
        strict_extra_ok = False
        if not study1_sensitivity_v4.ARITH_CUE_RE.search(em["excerpt"]):
            arth_extra_ok = False
            continue
        p_c = (em.get("panel") or t_pan_u).upper()
        m_c = em.get("metric") or targets[0]["metric"]
        pm = panel_scores.get((p_c, "test", m_c)) or {}
        vals = list(pm.values())
        abs_d = {round(abs(a - b), 3) for i, a in enumerate(vals) for j, b in enumerate(vals) if i != j}
        rel_p = [abs(a - b) / b * 100.0 for i, a in enumerate(vals) for j, b in enumerate(vals) if i != j and b > 1e-6]
        raw_n = em["number"].strip()
        if raw_n.endswith("%"):
            pv = float(raw_n.rstrip("%").strip())
            tol = 0.25 if "." in raw_n else 0.55
            if not any(abs(pv - rp) <= tol for rp in rel_p):
                arth_extra_ok = False
        else:
            dv = float(raw_n)
            if not any(abs(dv - ad) <= 0.0015 for ad in abs_d):
                arth_extra_ok = False

    non_target_spillover = (
        any(p != t_pan_u and re.search(fr"\b{re.escape(p)}\b", cleaned, re.I) for p in source_panels)
        or bool(re.search(r"\b(?:dev|development)\b|Recall@\d+", cleaned, re.I))
    )

    return {
        "blinded_prose": cleaned,
        "labels": labels,
        "contradictory_comparison": contra,
        "strict_extra_ok": strict_extra_ok,
        "arth_extra_ok": arth_extra_ok,
        "verifiers": {
            "V0_token_set_membership": v0_tok,
            "V1_scoped_numeric": v1_scoped,
            "V2_fields_only": v2_fields,
            "V3_panel_anchor": v3_panel,
            "V4_full_scope_gate": bool(v4_claims and not contra and strict_extra_ok),
            "V4_arth_gate": bool(v4_claims and not contra and arth_extra_ok),
            "V4_strict_gate": bool(v4_claims and not contra and arth_extra_ok and not non_target_spillover),
        },
    }
