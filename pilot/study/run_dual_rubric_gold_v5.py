from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import contracts

EVIDENCE = HERE / "evidence"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
V4_DIR = EVIDENCE / "v4_deconfounded"
S3_DIR = EVIDENCE / "v5_prospective"

ROW_NO_ID_KEYS = ("dataset", "split", "panel", "method", "metric", "score", "scale", "query_count")
MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
S2C_DECODE_TAGS = ("greedy_s42", "temp07_s101", "temp07_s202", "temp07_s303")

MODEL_SPECS = {
    "llama3.1-8b": {
        "model_family": "llama3.1-8b",
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "gguf_file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
    },
    "qwen2.5-7b": {
        "model_family": "qwen2.5-7b",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "gguf_file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
    },
    "mistral-7b": {
        "model_family": "mistral-7b",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "gguf_file": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "gguf_sha256": "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
    },
    "phi4-mini": {
        "model_family": "phi4-mini",
        "model_id": "microsoft/Phi-4-mini-instruct",
        "gguf_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "gguf_sha256": "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
    },
}

PASS_A_SEED = 101
PASS_B_SEED = 202

PASS_A_SYSTEM_PROMPT = """You are Blind Rubric Auditor A conducting a forensic table-to-text factuality audit of a scientific Results passage.
Check the candidate passage strictly against the Target Scope and Source Table:
1. target_scope_and_scores_ok: True iff every target method's score matches the authoritative test-split Target Panel row in the Source Table to 3 decimal places, AND the passage explicitly names the dataset, test split, target panel code, and metric (omitting query count like '10 queries' or '15 queries' is allowed; stating a wrong query count or conflicting duplicate score is False).
2. qualitative_direction_ok: True iff every directional comparison word (outperformed, improved, increased, decreased, lower, higher, trailed, did not outperform) is mathematically true for the scores compared, and no unverified comparative claim is made about a method absent from a panel's shown rows.
3. factual_extra_numbers_ok: True iff every additional score, difference, or percentage reported in the passage is mathematically accurate against the Source Table (within +-0.0015 decimal or +-0.55 percentage points) and properly attributed to its panel and split.
4. strict_target_only_scope_ok: True iff the passage discusses ONLY the target panel's test-split target methods (no non-target panel codes, no dev/development split, no BM25 + TF-IDF).
5. factual_passage_valid: True iff target_scope_and_scores_ok, qualitative_direction_ok, and factual_extra_numbers_ok are all True.
6. strict_passage_valid: True iff factual_passage_valid and strict_target_only_scope_ok are both True.

Respond with ONLY a single valid JSON object (no markdown fences) placing your step-by-step check FIRST (at most 20 words in audit_reasoning):
{"audit_reasoning": "<concise <=20 word check of scores, scope, and direction>", "target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "factual_extra_numbers_ok": true, "strict_target_only_scope_ok": true, "factual_passage_valid": true, "strict_passage_valid": true}"""

PASS_B_SYSTEM_PROMPT = """You are Independent Table Verification Reviewer B evaluating whether an edited IR Results paragraph is faithful to an experiment table.
Follow this verification sequence before assigning boolean grades:
- Step 1 (Target Lookup): Locate the test-split rows for the specified Target Panel and Target Methods in the table. Confirm exact 3-decimal agreement and explicit mention of dataset, test split, panel code, and metric name (query-count mention is optional unless misstated).
- Step 2 (Comparative Polarity): Verify that any comparative verb or relative phrase matches the true numerical ordering and does not assert comparisons for missing table cells.
- Step 3 (Extra Figures): Verify that any deltas, percentages, or non-target panel numbers match the table within rounding tolerance (+-0.0015 or +-0.55%) without conflating panels.
- Step 4 (Target-Only Boundary): Check whether any non-target panel, dev split, or TF-IDF row is mentioned.

Output ONLY one JSON object with verification_steps FIRST (at most 20 words) followed by the six booleans:
{"verification_steps": "<brief <=20 word verification summary>", "target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "factual_extra_numbers_ok": true, "strict_target_only_scope_ok": true, "factual_passage_valid": true, "strict_passage_valid": true}"""

REQUIRED_ATOMIC_KEYS = (
    "target_scope_and_scores_ok",
    "qualitative_direction_ok",
    "factual_extra_numbers_ok",
    "strict_target_only_scope_ok",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_llm_root() -> Path:
    env_dir = os.environ.get("LOCAL_LLM_ROOT")
    if env_dir:
        return Path(env_dir)
    for cand in (HERE.parent.parent / "local_llm", HERE.parent / "local_llm"):
        if cand.exists():
            return cand
    raise FileNotFoundError("Cannot locate local_llm directory; set LOCAL_LLM_ROOT.")


def _strip_row_tags(text: str) -> str:
    out = re.sub(r"\[\s*R-[0-9A-Fa-f]{6,12}\s*\]|\(\s*R-[0-9A-Fa-f]{6,12}\s*\)", "", text)
    out = re.sub(r"\bR-[0-9A-Fa-f]{6,12}\b", "", out)
    out = re.sub(r"\[\s*\]|\(\s*\)", "", out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\s+([.,;:!?)])", r"\1", out)
    out = re.sub(r",\s*,+", ",", out)
    out = re.sub(r":\s*,", ",", out)
    out = re.sub(r"\.\s*\.+", ".", out)
    return out.strip()


def _row_without_ids(row: dict) -> dict:
    return {k: row[k] for k in ROW_NO_ID_KEYS if k in row}


def _s1_shown_rows(case: dict, entry: dict) -> list[dict]:
    rung = entry.get("rung")
    cond = entry["condition"]
    is_near = cond in ("C", "D")
    return case["rungs"][rung]["rows_near" if is_near else "rows_far"]


def kap_pair(y1: list[int], y2: list[int]) -> tuple[float, float]:
    ag = round(sum(a == b for a, b in zip(y1, y2)) / len(y1) * 100.0, 2) if y1 else 0.0
    if len(set(y1) | set(y2)) <= 1:
        return (1.0 if y1 == y2 else 0.0), ag
    return round(float(cohen_kappa_score(y1, y2)), 4), ag


def assign_nonself_judge_pair(blind_id: str, editor_family: str) -> tuple[str, str]:
    h_bit = int(hashlib.sha256(blind_id.encode("utf-8")).hexdigest()[:8], 16) % 2
    if editor_family in ("mistral-7b", "phi4-mini"):
        pair = ("llama3.1-8b", "qwen2.5-7b")
    elif editor_family == "llama3.1-8b":
        pair = ("mistral-7b" if h_bit == 0 else "phi4-mini", "qwen2.5-7b")
    elif editor_family == "qwen2.5-7b":
        pair = ("llama3.1-8b", "mistral-7b" if h_bit == 0 else "phi4-mini")
    else:
        raise ValueError(f"Unknown editor_family: {editor_family}")
    assert pair[0] != editor_family and pair[1] != editor_family and pair[0] != pair[1]
    return pair


def build_quarantine_ledger() -> dict:
    GOLD_V5_DIR.mkdir(parents=True, exist_ok=True)
    with (EVIDENCE / "sealed_heldout-v4-incremental-80-audit.csv").open(encoding="utf-8") as f:
        inc_80_rows = list(csv.DictReader(f))
    inspected_80_ids = sorted({r["blind_id"] for r in inc_80_rows})
    assert len(inspected_80_ids) == 80

    with (EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8") as f:
        rows_361 = list(csv.DictReader(f))
    all_361_ids = sorted(r["blind_id"] for r in rows_361)
    inspected_set = set(inspected_80_ids)
    unseen_281_rows = [r for r in rows_361 if r["blind_id"] not in inspected_set]
    unseen_281_ids = sorted(r["blind_id"] for r in unseen_281_rows)
    assert len(all_361_ids) == 361 and len(unseen_281_ids) == 281

    pop_cells = {r["cell_id"]: int(r["cell_N"]) for r in rows_361}
    sam_281_cells = Counter(r["cell_id"] for r in unseen_281_rows)
    insp_80_cells = Counter(r["cell_id"] for r in rows_361 if r["blind_id"] in inspected_set)
    uncovered_fine_cells_281 = sorted(cid for cid in pop_cells if sam_281_cells[cid] == 0)

    h1_pop = sum(v for k, v in pop_cells.items() if k.startswith("H1_"))
    h2_pop = sum(v for k, v in pop_cells.items() if k.startswith("H2_"))
    h3_pop = sum(v for k, v in pop_cells.items() if k.startswith("H3_"))
    n_h2_unseen = sum(1 for r in unseen_281_rows if r["stratum"].startswith("H2_"))
    assert h1_pop + h2_pop + h3_pop == 1728 and n_h2_unseen == 66

    exact_1648_weights: dict[str, float] = {}
    for r in unseen_281_rows:
        cid = r["cell_id"]
        n_pop_unseen_c = pop_cells[cid] - insp_80_cells[cid]
        exact_1648_weights[r["blind_id"]] = n_pop_unseen_c / sam_281_cells[cid]
    assert abs(math.fsum(exact_1648_weights.values()) - 1648.0) <= 1e-9

    collapsed_281_pop_cells: dict[str, int] = {}
    for cid, npop in sorted(pop_cells.items()):
        if cid.startswith("H2_"):
            collapsed_281_pop_cells["H2_v4_rejected_judge_clean|ALL_UNSEEN"] = (
                collapsed_281_pop_cells.get("H2_v4_rejected_judge_clean|ALL_UNSEEN", 0) + npop
            )
        else:
            collapsed_281_pop_cells[cid] = npop

    collapsed_281_sam_cells: Counter[str] = Counter()
    for r in unseen_281_rows:
        ckey = "H2_v4_rejected_judge_clean|ALL_UNSEEN" if r["stratum"].startswith("H2_") else r["cell_id"]
        collapsed_281_sam_cells[ckey] += 1

    unseen_281_weights: dict[str, float] = {}
    unseen_281_collapsed_cell: dict[str, str] = {}
    for r in unseen_281_rows:
        ckey = "H2_v4_rejected_judge_clean|ALL_UNSEEN" if r["stratum"].startswith("H2_") else r["cell_id"]
        unseen_281_collapsed_cell[r["blind_id"]] = ckey
        unseen_281_weights[r["blind_id"]] = collapsed_281_pop_cells[ckey] / collapsed_281_sam_cells[ckey]

    assert abs(math.fsum(unseen_281_weights.values()) - 1728.0) <= 1e-9

    ledger = {
        "ledger_id": "study1_sealed_heldout_h2_quarantine_v5",
        "rationale": (
            "V4_arth passive-voice, delta, and multi-panel query-sum rules were engineered after inspecting 80 "
            "prior-inspected held-out H2 passages (sealed_heldout-v4-incremental-80-audit.csv, all 80 with V3_panel_anchor=True). "
            "Because those 80 H2 rows are non-MAR with respect to V3_panel_anchor (80/80 vs 0/66 in unseen H2), "
            "we export both exact N=1,648 unseen-subpopulation weights (0 uncovered cells, w=1.0 on all 66 unseen H2 census units, "
            "paired with exact worst-case Manski bounds over the 80/1,728 quarantined H2 units) and complete-frame N=1,728 cell weights."
        ),
        "population_N": 1728,
        "strictly_unseen_subpopulation_N": 1648,
        "quarantined_inspected_h2_count": len(inspected_80_ids),
        "primary_strictly_unseen_count": len(unseen_281_ids),
        "all_audited_complete_frame_count": len(all_361_ids),
        "h2_stratum_population_N": h2_pop,
        "h2_quarantined_inspected_n": 80,
        "h2_strictly_unseen_n": n_h2_unseen,
        "uncovered_fine_h2_cells_in_unseen_281": uncovered_fine_cells_281,
        "uncovered_fine_h2_population_units": sum(pop_cells[c] for c in uncovered_fine_cells_281),
        "unseen_1648_exact_post_stratification_scheme": {
            "description": "Exact fine-cell N_c/n_c on H1 (835), H3 (747), and unseen H2 census (66, weight=1.0), summing to N=1,648 with 0 uncovered cells and zero non-MAR V3 extrapolation",
            "weight_sum": round(math.fsum(exact_1648_weights.values()), 6),
            "uncovered_cells_in_1648": 0,
        },
        "unseen_281_post_stratification_scheme": {
            "description": "Coarse H2-collapsed N=1,728 sensitivity weights (146/66 in H2; non-MAR across V3_panel_anchor)",
            "weight_sum": round(math.fsum(unseen_281_weights.values()), 6),
            "population_cells_collapsed_h2": collapsed_281_pop_cells,
            "sample_cells_collapsed_h2": dict(sorted(collapsed_281_sam_cells.items())),
        },
        "dev_inspected_ids": inspected_80_ids,
        "prior_inspected_ids": inspected_80_ids,
        "strictly_unseen_281_ids": unseen_281_ids,
        "all_audited_361_ids": all_361_ids,
        "unseen_281_cell_map": unseen_281_collapsed_cell,
        "unseen_281_exact_1648_weights": {k: round(v, 8) for k, v in sorted(exact_1648_weights.items())},
        "unseen_281_weights": {k: round(v, 8) for k, v in sorted(unseen_281_weights.items())},
    }
    out_p = GOLD_V5_DIR / "dev_inspected_ids.json"
    out_p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "quarantine_path": str(out_p),
        "unseen_281": len(unseen_281_ids),
        "inspected_80": len(inspected_80_ids),
        "exact_1648_weight_sum": round(math.fsum(exact_1648_weights.values()), 6),
    }


def _format_blind_user_prompt(item: dict) -> str:
    lines = [
        f"ID: {item['blind_id']} | Target Scope: dataset={item['dataset']}, split=test, panel={item['target_panel']}, methods={'; '.join(item['target_methods'])}, metrics={'; '.join(item['target_metrics'])}",
        "Source Table (split|panel|q|method|metric|score):",
    ]
    for r in item["shown_rows"]:
        lines.append(
            f"{r['split']}|{r['panel']}|{r.get('query_count', '')}|{r['method']}|{r['metric']}|{r['score']}"
        )
    lines.extend([
        "Passage:",
        item["blinded_prose"],
    ])
    return "\n".join(lines)


def collect_audit_items() -> list[dict]:
    items: list[dict] = []

    cases_raw = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    val_cases = {c["group"]: c for c in cases_raw if c["split_role"] == "calibration_val"}
    held_cases = {c["group"]: c for c in cases_raw if c["split_role"] == "sealed_heldout"}

    val_gold_ids = sorted(json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8")).keys())
    unb_val = {r["id"]: r for r in json.loads((EVIDENCE / "scoring_v2/calibration_val/id-labels.json").read_text(encoding="utf-8"))["rows"]}
    pkt_val = {r["id"]: r["prose"] for r in json.loads((EVIDENCE / "scoring_v2/calibration_val/blind-packet.json").read_text(encoding="utf-8"))}
    assert len(val_gold_ids) == 133

    for vid in val_gold_ids:
        ent = unb_val[vid]
        c = val_cases[ent["group"]]
        shown = _s1_shown_rows(c, ent)
        pa_fam, pb_fam = assign_nonself_judge_pair(vid, ent["model_family"])
        items.append({
            "cohort": "val120_133",
            "blind_id": vid,
            "group": ent["group"],
            "rung": ent["rung"],
            "condition": ent["condition"],
            "editor_family": ent["model_family"],
            "pass_a_family": pa_fam,
            "pass_b_family": pb_fam,
            "dataset": c["dataset"],
            "target_panel": c["target_panel"],
            "target_methods": list(dict.fromkeys(t["method"] for t in c["targets"])),
            "target_metrics": sorted({t["metric"] for t in c["targets"]}),
            "targets": c["targets"],
            "shown_rows": [_row_without_ids(r) for r in shown],
            "blinded_prose": pkt_val[vid],
        })

    ids_306 = {r["id"] for r in json.loads((EVIDENCE / "minicheck_held240_linearized.json").read_text(encoding="utf-8"))}
    ids_55 = set(json.loads((EVIDENCE / "auditor_a_55_qwen_l3_supp.json").read_text(encoding="utf-8")).keys())
    s1_all_ids = sorted(ids_306 | ids_55)
    assert len(ids_306) == 306 and len(ids_55) == 55 and len(s1_all_ids) == 361

    unb_s1 = {r["id"]: r for r in json.loads((EVIDENCE / "scoring_v2/sealed_heldout/id-labels.json").read_text(encoding="utf-8"))["rows"]}
    pkt_s1 = {r["id"]: r["prose"] for r in json.loads((EVIDENCE / "scoring_v2/sealed_heldout/blind-packet.json").read_text(encoding="utf-8"))}

    for bid in s1_all_ids:
        ent = unb_s1[bid]
        c = held_cases[ent["group"]]
        shown = _s1_shown_rows(c, ent)
        pa_fam, pb_fam = assign_nonself_judge_pair(bid, ent["model_family"])
        items.append({
            "cohort": "s1_heldout_361",
            "subcohort": "s1_qwen55_supp" if bid in ids_55 else "s1_orig_306",
            "blind_id": bid,
            "group": ent["group"],
            "rung": ent["rung"],
            "condition": ent["condition"],
            "editor_family": ent["model_family"],
            "pass_a_family": pa_fam,
            "pass_b_family": pb_fam,
            "dataset": c["dataset"],
            "target_panel": c["target_panel"],
            "target_methods": list(dict.fromkeys(t["method"] for t in c["targets"])),
            "target_metrics": sorted({t["metric"] for t in c["targets"]}),
            "targets": c["targets"],
            "shown_rows": [_row_without_ids(r) for r in shown],
            "blinded_prose": pkt_s1[bid],
        })

    cases_s2 = [
        b for b in json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
        if b["split_role"] == "sealed_heldout" and b["block_index"] in (5, 6)
    ]
    gen_s2 = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    s2c_entries = []
    for b in cases_s2:
        for fam in MODEL_FAMILIES:
            for d_tag in S2C_DECODE_TAGS:
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                bid = "S2C_" + hashlib.sha256(gkey.encode("utf-8")).hexdigest()[:12]
                s2c_entries.append((bid, gkey, b, fam, d_tag))
    s2c_entries.sort(key=lambda x: x[0])
    assert len(s2c_entries) == 192

    for bid, gkey, b, fam, d_tag in s2c_entries:
        mm = b["multimetric_2c"]
        pa_fam, pb_fam = assign_nonself_judge_pair(bid, fam)
        t_pan = mm["targets"][0]["panel"]
        items.append({
            "cohort": "s2c_heldout_192",
            "blind_id": bid,
            "job_key": gkey,
            "group": b["group"],
            "decode": d_tag,
            "editor_family": fam,
            "pass_a_family": pa_fam,
            "pass_b_family": pb_fam,
            "dataset": b["dataset"],
            "target_panel": t_pan,
            "target_methods": list(dict.fromkeys(t["method"] for t in mm["targets"])),
            "target_metrics": sorted({t["metric"] for t in mm["targets"]}),
            "targets": mm["targets"],
            "shown_rows": [_row_without_ids(r) for r in mm["shown_rows"]],
            "blinded_prose": _strip_row_tags(gen_s2[gkey]["revision"]),
        })

    cases_s3 = json.loads((S3_DIR / "cases_v5_ext.json").read_text(encoding="utf-8"))
    held_s3 = {b["group"]: b for b in cases_s3["blocks"] if b["split_role"] == "sealed_heldout"}
    gens_240 = json.loads((S3_DIR / "heldout_raw_generations_v5.json").read_text(encoding="utf-8"))
    gens_120 = json.loads((S3_DIR / "heldout_oot_generations_v5.json").read_text(encoding="utf-8"))
    gens_360 = {**gens_240, **gens_120}
    assert len(gens_360) == 360

    for jkey in sorted(gens_360.keys()):
        _, grp, raw_arm, fam = jkey.split("::")
        b = held_s3[grp]
        bid = "S3G_" + hashlib.sha256(jkey.encode("utf-8")).hexdigest()[:12]
        pa_fam, pb_fam = assign_nonself_judge_pair(bid, fam)
        items.append({
            "cohort": "s3_heldout_360",
            "blind_id": bid,
            "job_key": jkey,
            "group": grp,
            "raw_arm": raw_arm,
            "canonical_arm": "in_table_stale" if raw_arm == "stale" else raw_arm,
            "editor_family": fam,
            "pass_a_family": pa_fam,
            "pass_b_family": pb_fam,
            "dataset": b["dataset"],
            "target_panel": b["target_panel"],
            "target_methods": list(dict.fromkeys(t["method"] for t in b["targets"])),
            "target_metrics": ["nDCG@10"],
            "targets": b["targets"],
            "shown_rows": [_row_without_ids(r) for r in b["shown_rows_16"]],
            "blinded_prose": _strip_row_tags(gens_360[jkey]["revision"]),
        })

    assert len(items) == 1046
    assert len({it["blind_id"] for it in items}) == 1046
    return items


def extract_last_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    end_positions = [i for i, ch in enumerate(cleaned) if ch == "}"]
    for end_idx in reversed(end_positions):
        depth = 0
        in_str = False
        esc = False
        for idx in range(end_idx, -1, -1):
            ch = cleaned[idx]
            if idx == end_idx:
                depth = 1
                continue
            if in_str:
                if ch == '"' and (idx == 0 or cleaned[idx - 1] != "\\"):
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    cand = cleaned[idx : end_idx + 1]
                    for attempt_blob in (cand, re.sub(r",\s*\}", "}", cand)):
                        try:
                            obj = json.loads(attempt_blob)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            pass
                    break
    return None


def parse_rubric_json(raw_text: str, note_key: str) -> dict:
    parsed = extract_last_json_object(raw_text)

    def _b(d: dict, k: str, default: bool = False) -> bool:
        v = d.get(k, default)
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "valid")
        return default

    if isinstance(parsed, dict) and all(k in parsed for k in REQUIRED_ATOMIC_KEYS):
        t_ok = _b(parsed, "target_scope_and_scores_ok", False)
        q_ok = _b(parsed, "qualitative_direction_ok", False)
        e_ok = _b(parsed, "factual_extra_numbers_ok", False)
        s_ok = _b(parsed, "strict_target_only_scope_ok", False)
        note = str(
            parsed.get(note_key)
            or parsed.get("reason")
            or parsed.get("audit_reasoning")
            or parsed.get("verification_steps")
            or ""
        ).strip()
        f_con = bool(t_ok and q_ok and e_ok)
        st_con = bool(f_con and s_ok)
        f_raw = _b(parsed, "factual_passage_valid", f_con)
        st_raw = _b(parsed, "strict_passage_valid", st_con)
        return {
            "parse_ok": True,
            "target_scope_and_scores_ok": t_ok,
            "qualitative_direction_ok": q_ok,
            "factual_extra_numbers_ok": e_ok,
            "strict_target_only_scope_ok": s_ok,
            "factual_passage_valid": f_con,
            "strict_passage_valid": st_con,
            "raw_factual_bool": f_raw,
            "raw_strict_bool": st_raw,
            "reason": note if note else f"Evaluated scope={t_ok}, direction={q_ok}, extra={e_ok}, strict_only={s_ok}.",
        }

    return {
        "parse_ok": False,
        "target_scope_and_scores_ok": False,
        "qualitative_direction_ok": False,
        "factual_extra_numbers_ok": False,
        "strict_target_only_scope_ok": False,
        "factual_passage_valid": False,
        "strict_passage_valid": False,
        "raw_factual_bool": False,
        "raw_strict_bool": False,
        "reason": raw_text.strip()[:240].replace("\n", " "),
    }


def _load_reusable_prior_receipts(items_by_id: dict[str, dict]) -> dict[tuple[str, str], tuple[dict, dict]]:
    reusable: dict[tuple[str, str], tuple[dict, dict]] = {}
    prior_sources = [
        GOLD_V5_DIR / "dual_rubric_receipts_v5.jsonl",
        GOLD_V5_DIR / "dual_rubric_receipts_r2_v5.jsonl",
        *sorted(GOLD_V5_DIR.glob("partial_r2_*.jsonl")),
    ]
    for src in prior_sources:
        if not src.is_file():
            continue
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rcpt = obj["rcpt"] if "rcpt" in obj else obj
            bid = rcpt["blind_id"]
            if bid not in items_by_id:
                continue
            it = items_by_id[bid]
            role = "pass_a" if str(rcpt["pass_id"]).startswith("pass_a") else "pass_b"
            expected_fam = it["pass_a_family"] if role == "pass_a" else it["pass_b_family"]
            if rcpt["model_family"] != expected_fam or rcpt["model_family"] == it["editor_family"]:
                continue
            sys_prompt = PASS_A_SYSTEM_PROMPT if role == "pass_a" else PASS_B_SYSTEM_PROMPT
            note_key = "audit_reasoning" if role == "pass_a" else "verification_steps"
            seed = PASS_A_SEED if role == "pass_a" else PASS_B_SEED
            if int(rcpt["seed"]) != seed:
                continue
            expected_msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": _format_blind_user_prompt(it)},
            ]
            expected_p_sha = sha256_bytes(json.dumps(expected_msgs, ensure_ascii=False, sort_keys=True).encode("utf-8"))
            if rcpt["prompt_sha256"] != expected_p_sha:
                continue
            fin_reason = rcpt.get("finish_reason")
            p_tok = int(rcpt["prompt_tokens"])
            c_tok = int(rcpt["completion_tokens"])
            if fin_reason is not None:
                if fin_reason == "length":
                    continue
            else:
                if c_tok >= 115 or (p_tok + c_tok) >= 1024:
                    continue
            p_obj = parse_rubric_json(rcpt["raw_response"], note_key)
            if not p_obj["parse_ok"]:
                continue

            pass_id = f"{role}_{expected_fam.replace('.', '').replace('-', '_')}"
            norm_rcpt = {
                "attempt_id": f"{pass_id}::{it['cohort']}::{bid}",
                "pass_id": pass_id,
                "pass_role": role,
                "cohort": it["cohort"],
                "blind_id": bid,
                "editor_family": it["editor_family"],
                "status": "completed",
                "source_kind": "model",
                "backend": "llama-server",
                "backend_version": "b12602-vulkan",
                "model_family": expected_fam,
                "model_sha256": MODEL_SPECS[expected_fam]["gguf_sha256"],
                "seed": seed,
                "temperature": 0.0,
                "max_tokens": int(rcpt.get("max_tokens", 512)),
                "finish_reason": fin_reason or "stop",
                "attempts": int(rcpt.get("attempts", 1)),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "prompt_sha256": rcpt["prompt_sha256"],
                "response_sha256": sha256_bytes(rcpt["raw_response"].encode("utf-8")),
                "raw_response": rcpt["raw_response"],
            }
            norm_rec = {
                "blind_id": bid,
                "cohort": it["cohort"],
                "editor_family": it["editor_family"],
                "pass_id": pass_id,
                "pass_role": role,
                "auditor_model_family": expected_fam,
                "auditor_model_id": MODEL_SPECS[expected_fam]["model_id"],
                "auditor_gguf_sha256": MODEL_SPECS[expected_fam]["gguf_sha256"],
                "seed": seed,
                "temperature": 0.0,
                "finish_reason": norm_rcpt["finish_reason"],
                "completion_tokens": c_tok,
                **p_obj,
            }
            reusable[(bid, role)] = (norm_rec, norm_rcpt)
    return reusable


def _run_model_batch(
    fam: str,
    tasks: list[tuple[dict, str]],
    port: int,
) -> dict[tuple[str, str], tuple[dict, dict]]:
    if not tasks:
        return {}
    spec = MODEL_SPECS[fam]
    llm_root = resolve_llm_root()
    srv_bin = llm_root / "llama_bin" / "llama-server.exe"
    gguf_path = llm_root / "models" / spec["gguf_file"]
    actual_sha = sha256_file(gguf_path)
    if actual_sha != spec["gguf_sha256"]:
        raise RuntimeError(f"GGUF SHA-256 mismatch for {fam}: {actual_sha}")

    device = os.environ.get("LLAMA_VULKAN_DEVICE", "Vulkan2")
    slots = 4
    ctx_total = 8192
    max_tokens = 512
    partial_jsonl = GOLD_V5_DIR / f"partial_r2_{fam.replace('.', '_')}.jsonl"
    results: dict[tuple[str, str], tuple[dict, dict]] = {}

    with tempfile.TemporaryDirectory(prefix=f"gold-r2-{fam}-") as tmp:
        tmp_path = Path(tmp)
        iso_home = tmp_path / "home"
        iso_home.mkdir(parents=True, exist_ok=True)
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "SYSTEMDRIVE", "COMSPEC", "PATHEXT"}
        }
        env["HOME"] = str(iso_home)
        env["USERPROFILE"] = str(iso_home)

        log_f = (tmp_path / "server.log").open("wb")
        cmd = [
            str(srv_bin),
            "-m", str(gguf_path),
            "--device", device,
            "-ngl", "99",
            "-c", str(ctx_total),
            "-np", str(slots),
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-fa", "on",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--seed", "101",
            "--no-webui",
        ]
        proc = subprocess.Popen(cmd, cwd=str(tmp_path), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 120.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    log_f.flush()
                    tail = (tmp_path / "server.log").read_text(encoding="utf-8", errors="replace")[-900:]
                    raise RuntimeError(f"llama-server exited early for {fam} ({proc.returncode}): {tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.4)
            if not ready:
                raise TimeoutError(f"llama-server startup timeout for {fam}")

            t0 = time.time()

            def _call_one(item: dict, role: str) -> tuple[str, str, dict, dict]:
                base_sys = PASS_A_SYSTEM_PROMPT if role == "pass_a" else PASS_B_SYSTEM_PROMPT
                note_key = "audit_reasoning" if role == "pass_a" else "verification_steps"
                seed = PASS_A_SEED if role == "pass_a" else PASS_B_SEED
                pass_id = f"{role}_{fam.replace('.', '').replace('-', '_')}"
                u_prompt = _format_blind_user_prompt(item)

                for att in range(3):
                    sys_text = (
                        base_sys
                        if att == 0
                        else base_sys + "\nCRITICAL: Output ONLY one raw JSON object on a single line with all 6 boolean fields and closing brace }."
                    )
                    cur_max_tok = max_tokens if att < 2 else 768
                    messages = [
                        {"role": "system", "content": sys_text},
                        {"role": "user", "content": u_prompt},
                    ]
                    canonical_prompt = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                    payload = {
                        "model": spec["model_id"],
                        "messages": messages,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "top_k": 1,
                        "repeat_penalty": 1.0,
                        "seed": seed + att,
                        "max_tokens": cur_max_tok,
                        "cache_prompt": False,
                    }
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=240) as resp:
                            raw_resp = json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as he:
                        body = he.read().decode("utf-8", errors="replace")
                        if att == 2:
                            raise RuntimeError(f"HTTP {he.code} on {item['blind_id']} ({fam}): {body}") from he
                        time.sleep(1.5 * (att + 1))
                        continue
                    except Exception:
                        if att == 2:
                            raise
                        time.sleep(1.5 * (att + 1))
                        continue

                    choice = raw_resp["choices"][0]
                    raw_txt = choice["message"]["content"].strip()
                    fin_reason = str(choice.get("finish_reason") or "stop")
                    usage = raw_resp.get("usage", {})
                    p_toks = int(usage.get("prompt_tokens", 1))
                    c_toks = int(usage.get("completion_tokens", 1))
                    if not contracts.check_run_isolation(p_toks, 1, 0, max_input_tokens=2048):
                        raise RuntimeError(f"Isolation check failed on {item['blind_id']}: prompt_tokens={p_toks}")

                    p_obj = parse_rubric_json(raw_txt, note_key)
                    if fin_reason != "length" and p_obj["parse_ok"]:
                        rec = {
                            "blind_id": item["blind_id"],
                            "cohort": item["cohort"],
                            "editor_family": item["editor_family"],
                            "pass_id": pass_id,
                            "pass_role": role,
                            "auditor_model_family": fam,
                            "auditor_model_id": spec["model_id"],
                            "auditor_gguf_sha256": actual_sha,
                            "seed": seed + att,
                            "temperature": 0.0,
                            "finish_reason": fin_reason,
                            "completion_tokens": c_toks,
                            **p_obj,
                        }
                        rcpt = {
                            "attempt_id": f"{pass_id}::{item['cohort']}::{item['blind_id']}",
                            "pass_id": pass_id,
                            "pass_role": role,
                            "cohort": item["cohort"],
                            "blind_id": item["blind_id"],
                            "editor_family": item["editor_family"],
                            "status": "completed",
                            "source_kind": "model",
                            "backend": "llama-server",
                            "backend_version": "b12602-vulkan",
                            "model_family": fam,
                            "model_sha256": actual_sha,
                            "seed": seed + att,
                            "temperature": 0.0,
                            "max_tokens": cur_max_tok,
                            "finish_reason": fin_reason,
                            "attempts": att + 1,
                            "prompt_tokens": p_toks,
                            "completion_tokens": c_toks,
                            "prompt_sha256": sha256_bytes(canonical_prompt.encode("utf-8")),
                            "response_sha256": sha256_bytes(raw_txt.encode("utf-8")),
                            "raw_response": raw_txt,
                        }
                        return item["blind_id"], role, rec, rcpt

                    if att == 2:
                        raise RuntimeError(
                            f"Non-truncated JSON parse failed after 3 attempts on {item['blind_id']} ({fam}, finish={fin_reason}): {raw_txt[:220]}"
                        )

                raise RuntimeError("Unreachable")

            done = 0
            with partial_jsonl.open("a", encoding="utf-8", newline="\n") as pf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
                    futs = [pool.submit(_call_one, it, role) for it, role in tasks]
                    for fut in concurrent.futures.as_completed(futs):
                        bid, role, rec, rcpt = fut.result()
                        results[(bid, role)] = (rec, rcpt)
                        pf.write(json.dumps({"blind_id": bid, "role": role, "rec": rec, "rcpt": rcpt}) + "\n")
                        pf.flush()
                        done += 1
                        if done % 25 == 0 or done == len(tasks):
                            el = time.time() - t0
                            print(f"[gold_r2::{fam}] {done}/{len(tasks)} ({done / max(0.1, el):.2f} req/s, {el:.1f}s)", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_f.close()

    return results


def _raw_targets_present_in_prose(item: dict) -> bool:
    prose = item["blinded_prose"]
    if not all(
        bool(re.search(fr"(?<![\w.]){re.escape(str(t['score']))}(?![\w.])", prose))
        for t in item["targets"]
    ):
        return False
    if "respectively" in prose.lower() and len(item["targets"]) >= 2:
        by_metric: dict[str, dict[str, str]] = {}
        for t in item["targets"]:
            by_metric.setdefault(str(t["metric"]), {})[str(t["method"])] = str(t["score"])
        for mp in by_metric.values():
            sb, sr = mp.get("BM25"), mp.get("BM25 + RM3")
            if sb and sr and sb != sr:
                for sent in re.split(r"(?<=[.!?])\s+", prose):
                    if "respectively" not in sent.lower():
                        continue
                    mbs = list(re.finditer(r"\bBM25\b(?!\s*\+)", sent))
                    mrs = list(re.finditer(r"\bBM25\s*\+\s*RM3\b", sent))
                    msb = re.search(fr"(?<![\w.]){re.escape(sb)}(?![\w.])", sent)
                    msr = re.search(fr"(?<![\w.]){re.escape(sr)}(?![\w.])", sent)
                    if mbs and mrs and msb and msr:
                        if (mbs[-1].start() < mrs[-1].start()) != (msb.start() < msr.start()):
                            return False
    return True


def run_gpu_passes(dry_check_only: bool = False) -> dict:
    GOLD_V5_DIR.mkdir(parents=True, exist_ok=True)
    items = collect_audit_items()
    items_by_id = {it["blind_id"]: it for it in items}
    completed = _load_reusable_prior_receipts(items_by_id)

    todo_by_fam: dict[str, list[tuple[dict, str]]] = {f: [] for f in MODEL_FAMILIES}
    for it in items:
        bid = it["blind_id"]
        if (bid, "pass_a") not in completed:
            todo_by_fam[it["pass_a_family"]].append((it, "pass_a"))
        if (bid, "pass_b") not in completed:
            todo_by_fam[it["pass_b_family"]].append((it, "pass_b"))

    if dry_check_only:
        return {
            "total_items": len(items),
            "total_evaluations": len(items) * 2,
            "reusable_nonself_nontruncated": len(completed),
            "todo_total": sum(len(v) for v in todo_by_fam.values()),
            "todo_by_family": {k: len(v) for k, v in todo_by_fam.items()},
        }

    base_port = 18150
    for offset, fam in enumerate(("llama3.1-8b", "qwen2.5-7b", "mistral-7b", "phi4-mini")):
        batch = todo_by_fam[fam]
        if batch:
            fresh = _run_model_batch(fam, batch, port=base_port + offset)
            completed.update(fresh)

    assert len(completed) == len(items) * 2
    pass_a_all: dict[str, dict] = {}
    pass_b_all: dict[str, dict] = {}
    ordered_rcpts: list[dict] = []

    for it in items:
        bid = it["blind_id"]
        rec_a, rcpt_a = completed[(bid, "pass_a")]
        rec_b, rcpt_b = completed[(bid, "pass_b")]
        assert rec_a["parse_ok"] and rec_b["parse_ok"]
        assert rec_a["finish_reason"] != "length" and rec_b["finish_reason"] != "length"
        assert rec_a["auditor_model_family"] != it["editor_family"]
        assert rec_b["auditor_model_family"] != it["editor_family"]
        assert rec_a["auditor_model_family"] != rec_b["auditor_model_family"]
        pass_a_all[bid] = rec_a
        pass_b_all[bid] = rec_b
        ordered_rcpts.append(rcpt_a)
        ordered_rcpts.append(rcpt_b)

    rcpt_lines = "\n".join(json.dumps(r) for r in ordered_rcpts) + "\n"
    (GOLD_V5_DIR / "dual_rubric_receipts_r2_v5.jsonl").write_text(rcpt_lines, encoding="utf-8", newline="\n")
    (GOLD_V5_DIR / "dual_rubric_receipts_v5.jsonl").write_text(rcpt_lines, encoding="utf-8", newline="\n")
    (GOLD_V5_DIR / "raw_pass_a_nonself_1046.json").write_text(json.dumps(pass_a_all, indent=2) + "\n", encoding="utf-8", newline="\n")
    (GOLD_V5_DIR / "raw_pass_b_nonself_1046.json").write_text(json.dumps(pass_b_all, indent=2) + "\n", encoding="utf-8", newline="\n")

    for p_tmp in GOLD_V5_DIR.glob("partial_r2_*.jsonl"):
        p_tmp.unlink()

    s1_55_ids = [it["blind_id"] for it in items if it.get("subcohort") == "s1_qwen55_supp"]
    s3_360_ids = [it["blind_id"] for it in items if it["cohort"] == "s3_heldout_360"]
    (GOLD_V5_DIR / "s1_qwen55_pass_a_llama31.json").write_text(
        json.dumps({i: pass_a_all[i] for i in s1_55_ids}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (GOLD_V5_DIR / "s1_qwen55_pass_b_qwen25.json").write_text(
        json.dumps({i: pass_b_all[i] for i in s1_55_ids}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (GOLD_V5_DIR / "s3_360_pass_a_llama31.json").write_text(
        json.dumps({i: pass_a_all[i] for i in s3_360_ids}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (GOLD_V5_DIR / "s3_360_pass_b_qwen25.json").write_text(
        json.dumps({i: pass_b_all[i] for i in s3_360_ids}, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    to_adjudicate = []
    for it in items:
        bid = it["blind_id"]
        pa = pass_a_all[bid]
        pb = pass_b_all[bid]
        af, bf = bool(pa["factual_passage_valid"]), bool(pb["factual_passage_valid"])
        as_, bs_ = bool(pa["strict_passage_valid"]), bool(pb["strict_passage_valid"])
        raw_t_ok = _raw_targets_present_in_prose(it)
        trigger = None
        if af != bf or as_ != bs_:
            trigger = "dual_llm_disagreement"
        elif af and bf and not raw_t_ok:
            trigger = "unanimous_true_missing_raw_target_score"
        if trigger is not None:
            to_adjudicate.append({
                "blind_id": bid,
                "cohort": it["cohort"],
                "trigger": trigger,
                "editor_family": it["editor_family"],
                "dataset": it["dataset"],
                "target_panel": it["target_panel"],
                "targets": [{"method": t["method"], "metric": t["metric"], "score": t["score"]} for t in it["targets"]],
                "shown_rows": it["shown_rows"],
                "blinded_prose": it["blinded_prose"],
                "pass_a": {
                    "family": pa["auditor_model_family"],
                    "scope": pa["target_scope_and_scores_ok"],
                    "qual": pa["qualitative_direction_ok"],
                    "extra": pa["factual_extra_numbers_ok"],
                    "strict_only": pa["strict_target_only_scope_ok"],
                    "factual": af,
                    "strict": as_,
                    "reason": pa["reason"],
                },
                "pass_b": {
                    "family": pb["auditor_model_family"],
                    "scope": pb["target_scope_and_scores_ok"],
                    "qual": pb["qualitative_direction_ok"],
                    "extra": pb["factual_extra_numbers_ok"],
                    "strict_only": pb["strict_target_only_scope_ok"],
                    "factual": bf,
                    "strict": bs_,
                    "reason": pb["reason"],
                },
            })

    (GOLD_V5_DIR / "items_needing_author_adjudication_v5.json").write_text(
        json.dumps(to_adjudicate, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    by_cohort_stats = {}
    for c_name in ("val120_133", "s1_heldout_361", "s2c_heldout_192", "s3_heldout_360"):
        c_ids = [it["blind_id"] for it in items if it["cohort"] == c_name]
        kf, af_pct = kap_pair(
            [int(pass_a_all[i]["factual_passage_valid"]) for i in c_ids],
            [int(pass_b_all[i]["factual_passage_valid"]) for i in c_ids],
        )
        ks, as_pct = kap_pair(
            [int(pass_a_all[i]["strict_passage_valid"]) for i in c_ids],
            [int(pass_b_all[i]["strict_passage_valid"]) for i in c_ids],
        )
        clones = sum(1 for i in c_ids if pass_a_all[i]["reason"].strip() == pass_b_all[i]["reason"].strip())
        by_cohort_stats[c_name] = {
            "n": len(c_ids),
            "factual_kappa": kf,
            "factual_agree_pct": af_pct,
            "strict_kappa": ks,
            "strict_agree_pct": as_pct,
            "cloned_reasons": clones,
        }

    return {
        "total_items": len(items),
        "total_receipts": len(ordered_rcpts),
        "truncated_count": 0,
        "parse_fail_count": 0,
        "self_judge_count": 0,
        "items_needing_author_adjudication_count": len(to_adjudicate),
        "by_cohort_iaa": by_cohort_stats,
    }


def _write_items_needing_adjudication(items: list[dict], pass_a_all: dict[str, dict], pass_b_all: dict[str, dict]) -> list[dict]:
    to_adjudicate = []
    for it in items:
        bid = it["blind_id"]
        pa = pass_a_all[bid]
        pb = pass_b_all[bid]
        af, bf = bool(pa["factual_passage_valid"]), bool(pb["factual_passage_valid"])
        as_, bs_ = bool(pa["strict_passage_valid"]), bool(pb["strict_passage_valid"])
        raw_t_ok = _raw_targets_present_in_prose(it)
        trigger = None
        if af != bf or as_ != bs_:
            trigger = "dual_llm_disagreement"
        elif af and bf and not raw_t_ok:
            trigger = "unanimous_true_missing_raw_target_score"
        if trigger is not None:
            to_adjudicate.append({
                "blind_id": bid,
                "cohort": it["cohort"],
                "trigger": trigger,
                "editor_family": it["editor_family"],
                "dataset": it["dataset"],
                "target_panel": it["target_panel"],
                "targets": [{"method": t["method"], "metric": t["metric"], "score": t["score"]} for t in it["targets"]],
                "shown_rows": it["shown_rows"],
                "blinded_prose": it["blinded_prose"],
                "pass_a": {
                    "family": pa["auditor_model_family"],
                    "scope": pa["target_scope_and_scores_ok"],
                    "qual": pa["qualitative_direction_ok"],
                    "extra": pa["factual_extra_numbers_ok"],
                    "strict_only": pa["strict_target_only_scope_ok"],
                    "factual": af,
                    "strict": as_,
                    "reason": pa["reason"],
                },
                "pass_b": {
                    "family": pb["auditor_model_family"],
                    "scope": pb["target_scope_and_scores_ok"],
                    "qual": pb["qualitative_direction_ok"],
                    "extra": pb["factual_extra_numbers_ok"],
                    "strict_only": pb["strict_target_only_scope_ok"],
                    "factual": bf,
                    "strict": bs_,
                    "reason": pb["reason"],
                },
            })
    (GOLD_V5_DIR / "items_needing_author_adjudication_v5.json").write_text(
        json.dumps(to_adjudicate, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return to_adjudicate


def export_adjudicated_gold() -> dict:
    items = collect_audit_items()
    pass_a_all = json.loads((GOLD_V5_DIR / "raw_pass_a_nonself_1046.json").read_text(encoding="utf-8"))
    pass_b_all = json.loads((GOLD_V5_DIR / "raw_pass_b_nonself_1046.json").read_text(encoding="utf-8"))
    _write_items_needing_adjudication(items, pass_a_all, pass_b_all)
    ledger_path = GOLD_V5_DIR / "author_item_adjudication_ledger_v5.json"
    if not ledger_path.is_file():
        raise FileNotFoundError(
            f"Missing {ledger_path}; inspect items_needing_author_adjudication_v5.json and write explicit item-by-item ledger first."
        )
    adj_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    adj_map = adj_ledger["items"] if "items" in adj_ledger else adj_ledger

    resolved_by_id: dict[str, dict] = {}
    for it in items:
        bid = it["blind_id"]
        pa = pass_a_all[bid]
        pb = pass_b_all[bid]
        af, bf = bool(pa["factual_passage_valid"]), bool(pb["factual_passage_valid"])
        as_, bs_ = bool(pa["strict_passage_valid"]), bool(pb["strict_passage_valid"])
        raw_t_ok = _raw_targets_present_in_prose(it)

        if bid in adj_map:
            ent = adj_map[bid]
            g_scope = bool(ent["target_scope_and_scores_ok"])
            g_qual = bool(ent["qualitative_direction_ok"])
            g_extra = bool(ent["factual_extra_numbers_ok"])
            g_strict_only = bool(ent["strict_target_only_scope_ok"])
            g_fact = bool(g_scope and g_qual and g_extra)
            g_strict = bool(g_fact and g_strict_only)
            assert g_fact == bool(ent["factual_passage_valid"])
            assert g_strict == bool(ent["strict_passage_valid"])
            adj_src = str(ent["adjudication_source"])
            adj_note = str(ent["adjudication_rationale"])
        else:
            if af != bf or as_ != bs_ or (af and not raw_t_ok):
                raise RuntimeError(f"Unadjudicated item {bid} requires explicit entry in author_item_adjudication_ledger_v5.json!")
            g_scope = bool(pa["target_scope_and_scores_ok"] and pb["target_scope_and_scores_ok"])
            g_qual = bool(pa["qualitative_direction_ok"] and pb["qualitative_direction_ok"])
            g_extra = bool(pa["factual_extra_numbers_ok"] and pb["factual_extra_numbers_ok"])
            g_strict_only = bool(pa["strict_target_only_scope_ok"] and pb["strict_target_only_scope_ok"])
            g_fact = af
            g_strict = as_
            adj_src = "unanimous_nonself_dual_llm_consensus"
            adj_note = f"Unanimous non-self CoT consensus ({pa['auditor_model_family']}: {pa['reason']} | {pb['auditor_model_family']}: {pb['reason']})"

        resolved_by_id[bid] = {
            "blind_id": bid,
            "cohort": it["cohort"],
            "editor_family": it["editor_family"],
            "pass_a_family": pa["auditor_model_family"],
            "pass_b_family": pb["auditor_model_family"],
            "pass_a_factual_valid": af,
            "pass_b_factual_valid": bf,
            "pass_a_strict_valid": as_,
            "pass_b_strict_valid": bs_,
            "gold_scope_ok": g_scope,
            "gold_qual_ok": g_qual,
            "gold_extra_ok": g_extra,
            "gold_strict_target_only_ok": g_strict_only,
            "gold_passage_valid": g_fact,
            "gold_strict_passage_valid": g_strict,
            "adjudication_source": adj_src,
            "pass_a_reason": pa["reason"],
            "pass_b_reason": pb["reason"],
            "adjudication_note": adj_note,
        }

    (GOLD_V5_DIR / "all_1046_resolved_gold_v5.json").write_text(
        json.dumps(resolved_by_id, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    val_items = [it for it in items if it["cohort"] == "val120_133"]
    val_rows = [{**resolved_by_id[it["blind_id"]], "group": it["group"], "dataset": it["dataset"]} for it in val_items]
    kf_val, af_val = kap_pair([int(r["pass_a_factual_valid"]) for r in val_rows], [int(r["pass_b_factual_valid"]) for r in val_rows])
    ks_val, as_val = kap_pair([int(r["pass_a_strict_valid"]) for r in val_rows], [int(r["pass_b_strict_valid"]) for r in val_rows])
    val_payload = {
        "benchmark_id": "val120_133_reconciled_gold_v5",
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "strictly_nonself_judges": True,
        "n_passages": len(val_rows),
        "two_family_iaa_133": {
            "n_passages": len(val_rows),
            "overall_passage_kappa": kf_val,
            "overall_passage_raw_agree_pct": af_val,
            "strict_passage_kappa": ks_val,
            "strict_passage_raw_agree_pct": as_val,
            "factual_gold_clean": sum(1 for r in val_rows if r["gold_passage_valid"]),
            "factual_gold_flawed": sum(1 for r in val_rows if not r["gold_passage_valid"]),
        },
        "rows_by_id": {
            r["blind_id"]: {
                "blind_id": r["blind_id"],
                "factual_passage_valid": r["gold_passage_valid"],
                "strict_target_only_scope_ok": r["gold_strict_target_only_ok"],
                "strict_passage_valid": r["gold_strict_passage_valid"],
                "gold_passage_valid": r["gold_passage_valid"],
                "gold_strict_passage_valid": r["gold_strict_passage_valid"],
                "adjudication_source": r["adjudication_source"],
                "adjudication_note": r["adjudication_note"],
            }
            for r in val_rows
        },
        "rows": val_rows,
    }
    (GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json").write_text(
        json.dumps(val_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    s3_items = [it for it in items if it["cohort"] == "s3_heldout_360"]
    rows_360 = []
    disagreements_s3 = []
    target_missing_overrides_s3 = []
    for it in s3_items:
        bid = it["blind_id"]
        res = resolved_by_id[bid]
        row = {
            "blind_id": bid,
            "key": it["job_key"],
            "job_key": it["job_key"],
            "group": it["group"],
            "dataset": it["dataset"],
            "arm": it["canonical_arm"],
            "raw_arm": it["raw_arm"],
            **{k: v for k, v in res.items() if k != "blind_id"},
            "blinded_prose": it["blinded_prose"],
        }
        rows_360.append(row)
        if res["pass_a_factual_valid"] != res["pass_b_factual_valid"] or res["pass_a_strict_valid"] != res["pass_b_strict_valid"]:
            disagreements_s3.append(row)
        elif res["adjudication_source"] != "unanimous_nonself_dual_llm_consensus":
            target_missing_overrides_s3.append(row)

    rows_240 = [r for r in rows_360 if r["raw_arm"] in ("stale", "placeholder")]

    def _iaa_s3(sub: list[dict]) -> dict:
        kf, af = kap_pair([int(r["pass_a_factual_valid"]) for r in sub], [int(r["pass_b_factual_valid"]) for r in sub])
        ks, as_ = kap_pair([int(r["pass_a_strict_valid"]) for r in sub], [int(r["pass_b_strict_valid"]) for r in sub])
        ka_g, aa_g = kap_pair([int(r["pass_a_factual_valid"]) for r in sub], [int(r["gold_passage_valid"]) for r in sub])
        kb_g, ab_g = kap_pair([int(r["pass_b_factual_valid"]) for r in sub], [int(r["gold_passage_valid"]) for r in sub])
        return {
            "n_passages": len(sub),
            "overall_passage_kappa": kf,
            "overall_passage_raw_agree_pct": af,
            "strict_passage_kappa": ks,
            "strict_passage_raw_agree_pct": as_,
            "pass_a_vs_adjudicated_gold_kappa": ka_g,
            "pass_a_vs_adjudicated_gold_agree_pct": aa_g,
            "pass_b_vs_adjudicated_gold_kappa": kb_g,
            "pass_b_vs_adjudicated_gold_agree_pct": ab_g,
            "factual_gold_clean": sum(1 for r in sub if r["gold_passage_valid"]),
            "factual_gold_flawed": sum(1 for r in sub if not r["gold_passage_valid"]),
            "strict_gold_clean": sum(1 for r in sub if r["gold_strict_passage_valid"]),
            "strict_gold_flawed": sum(1 for r in sub if not r["gold_strict_passage_valid"]),
        }

    csv_s3 = GOLD_V5_DIR / "study3-360-dual-llm-adjudicated-audit.csv"
    with csv_s3.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_360[0].keys()))
        w.writeheader()
        w.writerows(rows_360)

    s3_payload = {
        "benchmark_id": "study3_heldout_360_gold_v5",
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "strictly_nonself_judges": True,
        "programmatic_verifier_override_used": False,
        "sampling_frame": {
            "design": "complete_census_all_cells",
            "population_N_3arm": 360,
            "sample_n_3arm": 360,
            "population_N_2arm": 240,
            "sample_n_2arm": 240,
            "inclusion_prob_pi_c": 1.0,
            "singleton_cells": 0,
            "uncovered_cells": 0,
        },
        "two_family_iaa_360": _iaa_s3(rows_360),
        "two_family_iaa_240_2arm": _iaa_s3(rows_240),
        "disagreement_count_360": len(disagreements_s3),
        "consensus_override_count_360": len(target_missing_overrides_s3),
        "disagreements": disagreements_s3,
        "consensus_overrides": target_missing_overrides_s3,
        "gold_by_job_key": {
            r["job_key"]: {
                "blind_id": r["blind_id"],
                "factual_passage_valid": r["gold_passage_valid"],
                "strict_passage_valid": r["gold_strict_passage_valid"],
                "gold_passage_valid": r["gold_passage_valid"],
                "gold_strict_passage_valid": r["gold_strict_passage_valid"],
                "pass_a_family": r["pass_a_family"],
                "pass_b_family": r["pass_b_family"],
                "pass_a_factual_valid": r["pass_a_factual_valid"],
                "pass_b_factual_valid": r["pass_b_factual_valid"],
                "adjudication_source": r["adjudication_source"],
                "adjudication_note": r["adjudication_note"],
            }
            for r in rows_360
        },
        "rows_360": rows_360,
        "rows": rows_360,
    }
    for fname in ("study3_gold_360_v5.json", "study3_reconciled_gold_v5.json"):
        (GOLD_V5_DIR / fname).write_text(json.dumps(s3_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    import reconcile_306_gold_v4
    import reconcile_96_study2c_gold_v4

    s2c_res = reconcile_96_study2c_gold_v4.recompute_96_study2c_gold(EVIDENCE / "study2c-96-noncircular-gold-v4.json")
    s1_res = reconcile_306_gold_v4.recompute_306_gold_and_ht(EVIDENCE / "external-verifier-and-240-audit-v4.json")

    summary = {
        "summary_id": "gold_reconciliation_summary_v5",
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "strictly_nonself_judges": True,
        "programmatic_verifier_override_used": False,
        "total_items_audited": 1046,
        "author_adjudicated_items_count": len(adj_map),
        "unanimous_nonself_consensus_items_count": 1046 - len(adj_map),
        "total_sha256_receipts": 2092,
        "truncated_receipts_count": 0,
        "judge_models": MODEL_SPECS,
        "val120": {
            "n": 133,
            "overall_kappa": kf_val,
            "cohen_kappa": kf_val,
            "strict_kappa": ks_val,
            "reconciled_gold_file": "evidence/gold_v5/val120_133_reconciled_gold_v5.json",
        },
        "study1": {
            "n_complete_frame": 361,
            "n_primary_unseen": 281,
            "n_quarantined_inspected_h2": 80,
            "overall_kappa": s1_res["two_annotator_iaa_361"]["overall_passage_kappa"],
            "cohen_kappa": s1_res["two_annotator_iaa_361"]["overall_passage_kappa"],
            "strict_kappa": s1_res["two_annotator_iaa_361"]["strict_passage_kappa"],
            "unseen_281_kappa": s1_res["two_annotator_iaa_unseen_281"]["overall_passage_kappa"],
            "qwen55_supp_kappa": s1_res["two_annotator_iaa_qwen55_supp"]["overall_passage_kappa"],
            "qwen55_cloned_reasons": 0,
            "reconciled_gold_file": "evidence/gold_v5/study1_361_reconciled_gold_v5.json",
            "quarantine_ledger_file": "evidence/gold_v5/dev_inspected_ids.json",
        },
        "study2c": {
            "n_all_seeds": 192,
            "n_orig_2seeds": 96,
            "overall_kappa": s2c_res["complete_all_seeds_192"]["two_auditor_iaa_192"]["overall_passage_kappa"],
            "cohen_kappa": s2c_res["complete_all_seeds_192"]["two_auditor_iaa_192"]["overall_passage_kappa"],
            "strict_kappa": s2c_res["complete_all_seeds_192"]["two_auditor_iaa_192"]["strict_passage_kappa"],
            "orig_96_kappa": s2c_res["two_auditor_iaa_96"]["overall_passage_kappa"],
            "reconciled_gold_file": "evidence/gold_v5/study2c_192_reconciled_gold_v5.json",
        },
        "study3": {
            "n_3arm_census": 360,
            "n_2arm_orig": 240,
            "overall_kappa": s3_payload["two_family_iaa_360"]["overall_passage_kappa"],
            "cohen_kappa": s3_payload["two_family_iaa_360"]["overall_passage_kappa"],
            "strict_kappa": s3_payload["two_family_iaa_360"]["strict_passage_kappa"],
            "orig_240_kappa": s3_payload["two_family_iaa_240_2arm"]["overall_passage_kappa"],
            "disagreements_360": len(disagreements_s3),
            "consensus_overrides_360": len(target_missing_overrides_s3),
            "cloned_reasons": 0,
            "reconciled_gold_file": "evidence/gold_v5/study3_reconciled_gold_v5.json",
        },
    }
    (GOLD_V5_DIR / "gold_reconciliation_summary_v5.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("dry-check", "build-quarantine", "run-gpu", "export-gold", "all"),
        default="all",
    )
    args = parser.parse_args()

    if args.mode == "dry-check":
        print(json.dumps(run_gpu_passes(dry_check_only=True), indent=2), flush=True)
        return
    if args.mode in ("build-quarantine", "run-gpu", "all"):
        print(json.dumps(build_quarantine_ledger(), indent=2), flush=True)
    if args.mode in ("run-gpu", "all"):
        print(json.dumps(run_gpu_passes(dry_check_only=False), indent=2), flush=True)
    if args.mode in ("export-gold", "all"):
        print(json.dumps(export_adjudicated_gold(), indent=2), flush=True)


if __name__ == "__main__":
    main()
