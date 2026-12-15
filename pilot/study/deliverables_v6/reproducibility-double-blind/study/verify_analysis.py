from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

AUDIT_SECTIONS = (
    "sampling",
    "scorer_invariance",
    "operating_points",
    "pareto_claims",
    "contrasts",
    "treatment_checks",
    "gold_audits",
    "scope_claims",
)
PAREN_ADVERB_RE = re.compile(
    r",\s*(?:however|in\s+fact|therefore|thus|moreover|indeed|for\s+instance|for\s+example|at\s+[0-9.a-zA-Z%=+\-\s]+)\s*,",
    re.I,
)
CLAUSE_SPLIT_RE = re.compile(
    r"[;!?:\n]+|(?<!\d)\.(?!\d)|\u2014|--|\b(?:but|yet|however|whereas|nevertheless|nonetheless|instead)\b|,\s*(?=(?:and|so)\s+(?:it|we|they|this|these|that|those|the|our|a|an)\b)",
    re.I,
)
CONCESSIVE_HEAD_RE = re.compile(r"^\s*(?:although|though|even\s+though|while)\b", re.I)
EQUIV_WORD_RE = re.compile(r"(?<![A-Za-z0-9])(?:equivalence|equivalent)\b", re.I)
NEVER_WORD_RE = re.compile(r"\bnever\b", re.I)
PRE_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:did|does|do|can|could|would|should|will|may|might|is|are|was|were|be|been|being|has|have|had)\s+not\b|"
    r"\b(?:cannot|didn't|doesn't|don't|can't|couldn't|wouldn't|shouldn't|won't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\b|"
    r"\bnot\b(?!\s+(?:only|merely|just|simply)\b)|"
    r"\b(?:neither|nor|without)\b|"
    r"\bno\s+(?:[a-z0-9_-]+\s+){0,2}(?:evidence|support|proof|indication|claim|claims|finding|sign|guarantee)?|"
    r"\bnever\b(?:\s+(?:even|ever))?(?:\s+(?:claim\w*|establish\w*|show\w*|prov\w*|demonstrat\w*|support\w*|confirm\w*|assert\w*|imply|implies|implied|reach\w*|achiev\w*|attain\w*|pass\w*|pareto[-\s]*dominat\w*|dominat\w*))?|"
    r"\b(?:fail(?:s|ed|ing)?\s+to|unable\s+to|insufficient\s+to|(?:fall(?:s|ing)?|fell|stop(?:s|ped|ping)?)\s+short\s+of|lack(?:s|ed|ing)?(?:\s+of)?|absence\s+of|free\s+of|rule(?:s|d)?\s+out|ruling\s+out|reject(?:s|ed|ing)?|refut(?:e|es|ed|ing)|disprov(?:e|es|ed|ing)|contradict(?:s|ed|ing)?|inconclusive)"
    r")"
    r"(?:\s+[A-Za-z0-9_()/%=+.\-$\\]+){0,6}\s*$"
    r"|"
    r"\bnon[-\s]+$",
    re.I,
)
POST_NEGATION_RE = re.compile(
    r"^\s*(?:[A-Za-z0-9_()/%=+.\-$\\]+\s+){0,5}"
    r"(?:"
    r"(?:was|were|is|are|remained|remains|proved|stay(?:s|ed)?)\s+(?:not\b|inconclusive\b|unestablished\b|unsupported\b|unproven\b|rejected\b|refuted\b|insufficient\b|ruled\s+out\b)|"
    r"(?:did|does|do)\s+not\s+(?:hold|apply|pass|succeed)\b|"
    r"(?:didn't|doesn't|don't)\s+(?:hold|apply|pass|succeed)\b|"
    r"(?:failed|fails)\b|"
    r"inconclusive\b"
    r")",
    re.I,
)
EPISTEMIC_AFTER_NEVER_RE = re.compile(
    r"^\s*(?:even\s+|ever\s+)?"
    r"(?:claim\w*|establish\w*|assert\w*|stat\w*|argu\w*|suggest\w*|imply|implies|implied|prov\w*|show\w*|"
    r"demonstrat\w*|support\w*|confirm\w*|conclud\w*|report\w*|reach\w*|attain\w*|achiev\w*|pass\w*|"
    r"pareto[-\s]*dominat\w*|dominat\w*|equivalen\w*)\b",
    re.I,
)
VALID_ESTIMAND_SCOPES = {"full_population", "covered_subpopulation_only"}
EXPLORATORY_ORACLE_TAGS = {"exploratory_post_hoc_oracle"}


def _sha256_file(path: Path) -> str:
    if hasattr(hashlib, "file_digest"):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_clauses(text: str) -> list[str]:
    norm = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-")
    norm = re.sub(r"\b(?:e\.g|i\.e|vs|cf|al)\.", lambda m: m.group(0).replace(".", ""), norm, flags=re.I)
    norm = PAREN_ADVERB_RE.sub(" ", norm)
    clauses: list[str] = []
    for raw_clause in CLAUSE_SPLIT_RE.split(norm):
        chunk = raw_clause.strip()
        if not chunk:
            continue
        if CONCESSIVE_HEAD_RE.match(chunk) and "," in chunk:
            head, _, tail = chunk.partition(",")
            if head.strip():
                clauses.append(head.strip())
            if tail.strip():
                clauses.append(tail.strip())
        else:
            clauses.append(chunk)
    return clauses


def has_affirmative_equivalence_prose(text: str) -> bool:
    for clause in _iter_clauses(text):
        for match in EQUIV_WORD_RE.finditer(clause):
            prefix = clause[: match.start()]
            suffix = clause[match.end() :]
            if PRE_NEGATION_RE.search(prefix) or POST_NEGATION_RE.search(suffix):
                continue
            return True
        for match in NEVER_WORD_RE.finditer(clause):
            prefix = clause[: match.start()]
            suffix = clause[match.end() :]
            if PRE_NEGATION_RE.search(prefix) or EPISTEMIC_AFTER_NEVER_RE.match(suffix):
                continue
            return True
    return False


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _req_str(record: dict[str, Any], key: str, ctx: str) -> str:
    val = record.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx} missing non-empty string {key!r}")
    return val.strip()


def _as_list(section: Any, ctx: str) -> list[dict[str, Any]]:
    items = [section] if isinstance(section, dict) else section
    if not isinstance(items, list) or not items or any(not isinstance(x, dict) for x in items):
        raise ValueError(f"{ctx} must be a non-empty object or list of objects")
    return items


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _design_ci_declared(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "none", "no", "unweighted", "naive"}
    if isinstance(value, dict):
        method = value.get("method")
        verified = value.get("verified", True)
        return isinstance(method, str) and bool(method.strip()) and verified is True
    return False


def check_sampling(section: Any, errors: list[str]) -> None:
    for idx, frame in enumerate(_as_list(section, "sampling")):
        label = str(frame.get("name") or f"sampling[{idx}]")
        pop_cells = frame.get("population_cells")
        if not isinstance(pop_cells, dict) or not pop_cells:
            errors.append(f"[sampling] {label}: population_cells must be a non-empty mapping")
            continue

        clean_pop: dict[str, float] = {}
        bad_pop = False
        for cid, n_val in pop_cells.items():
            if not isinstance(cid, str) or not cid.strip() or not _is_num(n_val) or float(n_val) < 0:
                errors.append(f"[sampling] {label}: invalid population cell entry {cid!r}: {n_val!r}")
                bad_pop = True
            else:
                clean_pop[cid] = float(n_val)
        if bad_pop or sum(clean_pop.values()) <= 0:
            if not bad_pop:
                errors.append(f"[sampling] {label}: total population across cells must be positive")
            continue

        rows = frame.get("sampled_rows")
        if not isinstance(rows, list) or not rows:
            errors.append(f"[sampling] {label}: sampled_rows must be a non-empty list")
            continue

        scope = str(frame.get("estimand_scope") or "full_population").strip()
        if scope not in VALID_ESTIMAND_SCOPES:
            errors.append(f"[sampling] {label}: invalid estimand_scope {scope!r}")
            continue

        sample_counts: Counter[str] = Counter()
        parsed_rows: list[tuple[str, float]] = []
        row_err = False
        for r_idx, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"[sampling] {label}: sampled_rows[{r_idx}] must be an object")
                row_err = True
                continue
            cid = row.get("cell_id")
            w_raw = row.get("weight", row.get("ht_weight"))
            if not isinstance(cid, str) or cid not in clean_pop:
                errors.append(f"[sampling] {label}: sampled_rows[{r_idx}] references unknown cell_id {cid!r}")
                row_err = True
                continue
            if not _is_num(w_raw) or float(w_raw) <= 0:
                errors.append(f"[sampling] {label}: sampled_rows[{r_idx}] has invalid weight {w_raw!r}")
                row_err = True
                continue
            sample_counts[cid] += 1
            parsed_rows.append((cid, float(w_raw)))
        if row_err:
            continue

        for cid, cnt in sample_counts.items():
            if cnt > clean_pop[cid] + 1e-9:
                errors.append(f"[sampling] {label}: sample count n_c={cnt} exceeds population N_c={clean_pop[cid]} in cell {cid!r}")

        uncovered = sorted(cid for cid, n_pop in clean_pop.items() if n_pop > 0 and sample_counts[cid] == 0)
        excluded_raw = frame.get("excluded_uncovered_cells")
        excluded_set = (
            {str(x) for x in excluded_raw if isinstance(x, str)}
            if isinstance(excluded_raw, list)
            else set()
        )
        if uncovered:
            uncovered_units = sum(clean_pop[c] for c in uncovered)
            if scope != "covered_subpopulation_only" or excluded_set != set(uncovered):
                errors.append(
                    f"[sampling] {label}: zero inclusion probability (n_c == 0) in {len(uncovered)} non-empty cell(s) "
                    f"({uncovered_units:g} population units, e.g. {uncovered[:4]}) without "
                    f"estimand_scope='covered_subpopulation_only' and matching excluded_uncovered_cells"
                )
        elif excluded_set:
            errors.append(f"[sampling] {label}: excluded_uncovered_cells declared for cells that were sampled or empty: {sorted(excluded_set)}")

        tol = float(frame["weight_tolerance"]) if _is_num(frame.get("weight_tolerance")) else 1e-6
        bad_weights: list[str] = []
        for cid, w_val in parsed_rows:
            expected_w = clean_pop[cid] / sample_counts[cid]
            if abs(w_val - expected_w) > tol:
                bad_weights.append(f"{cid} (got {w_val:.6f}, expected N_c/n_c={expected_w:.6f})")
        if bad_weights:
            errors.append(
                f"[sampling] {label}: {len(bad_weights)} sampled row weight(s) deviate from exact cell IPW N_c/n_c "
                f"beyond {tol:g} (e.g. {bad_weights[0]})"
            )

        covered_pop = sum(n_pop for cid, n_pop in clean_pop.items() if n_pop > 0 and sample_counts[cid] > 0)
        full_pop = sum(n_pop for n_pop in clean_pop.values() if n_pop > 0)
        default_target_pop = covered_pop if scope == "covered_subpopulation_only" else full_pop
        if "target_population_size" in frame and frame["target_population_size"] is not None:
            if not _is_num(frame["target_population_size"]):
                errors.append(f"[sampling] {label}: target_population_size must be numeric")
                continue
            target_pop = float(frame["target_population_size"])
            if scope == "covered_subpopulation_only" and abs(target_pop - covered_pop) > 1e-6:
                errors.append(
                    f"[sampling] {label}: covered_subpopulation_only target_population_size={target_pop:g} "
                    f"must equal covered population {covered_pop:g} (uncovered cells excluded)"
                )
        else:
            target_pop = default_target_pop

        weight_sum = sum(w_val for _, w_val in parsed_rows)
        sum_tol = max(1e-5, tol * len(parsed_rows))
        if abs(weight_sum - target_pop) > sum_tol:
            errors.append(
                f"[sampling] {label}: sum(weights)={weight_sum:.6f} does not equal target_population_size={target_pop:.6f}"
            )

        distinct_cell_weights = {round(clean_pop[cid] / cnt, 9) for cid, cnt in sample_counts.items() if cnt > 0}
        distinct_row_weights = {round(w_val, 9) for _, w_val in parsed_rows}
        if (len(distinct_cell_weights) > 1 or len(distinct_row_weights) > 1) and not _design_ci_declared(frame.get("design_consistent_ci")):
            errors.append(
                f"[sampling] {label}: design_consistent_ci must be declared and verified when IPW weights vary across cells"
            )


def check_scorer_invariance(section: Any, errors: list[str]) -> None:
    if isinstance(section, dict):
        blocks: list[dict[str, Any]] | None = [section]
    elif isinstance(section, list) and section:
        if all(isinstance(x, dict) and ("evaluations" in x or "records" in x) for x in section):
            blocks = section
        else:
            blocks = [{"evaluations": section}]
    else:
        blocks = None
    if blocks is None:
        errors.append("[scorer_invariance] section must be an object or non-empty list of evaluations")
        return

    for idx, block in enumerate(blocks):
        label = str(block.get("name") or f"scorer_invariance[{idx}]")
        evals = block.get("evaluations", block.get("records"))
        if not isinstance(evals, list) or not evals:
            errors.append(f"[scorer_invariance] {label}: evaluations must be a non-empty list")
            continue

        by_output: dict[str, dict[str, str]] = defaultdict(dict)
        inv_by_output: dict[str, dict[str, str]] = defaultdict(dict)
        has_inv_labels = True
        rec_err = False
        for r_idx, rec in enumerate(evals):
            if not isinstance(rec, dict):
                errors.append(f"[scorer_invariance] {label}: evaluations[{r_idx}] must be an object")
                rec_err = True
                continue
            oid = rec.get("output_id")
            f_lvl = rec.get("factor_level")
            if not isinstance(oid, str) or not oid.strip() or f_lvl is None or str(f_lvl).strip() == "":
                errors.append(f"[scorer_invariance] {label}: evaluations[{r_idx}] requires output_id and factor_level")
                rec_err = True
                continue
            if "label" not in rec:
                errors.append(f"[scorer_invariance] {label}: evaluations[{r_idx}] missing 'label'")
                rec_err = True
                continue
            claim_suffix = f"::{rec['claim_id']}" if rec.get("claim_id") is not None else ""
            unit_key = f"{oid.strip()}{claim_suffix}"
            lvl_key = str(f_lvl).strip()
            serialized = _canonical_json(rec["label"])
            if lvl_key in by_output[unit_key] and by_output[unit_key][lvl_key] != serialized:
                errors.append(f"[scorer_invariance] {label}: conflicting duplicate factor_level {lvl_key!r} for {unit_key!r}")
                rec_err = True
                continue
            by_output[unit_key][lvl_key] = serialized
            if "invariant_label" in rec:
                inv_by_output[unit_key][lvl_key] = _canonical_json(rec["invariant_label"])
            else:
                has_inv_labels = False
        if rec_err:
            continue

        if all(len(lvls) < 2 for lvls in by_output.values()):
            errors.append(f"[scorer_invariance] {label}: at least one output_id must be evaluated across >= 2 factor levels")
            continue

        drifted = {
            unit_key: lvls
            for unit_key, lvls in by_output.items()
            if len(set(lvls.values())) > 1
        }
        if not drifted:
            continue

        primary = block.get("primary_endpoint", block.get("headline_endpoint"))
        inv_endpoints = {
            str(x).strip()
            for x in (block.get("factor_invariant_endpoints") or [])
            if isinstance(x, str) and x.strip()
        }
        primary_list = (
            [primary.strip()]
            if isinstance(primary, str) and primary.strip()
            else ([str(x).strip() for x in primary if isinstance(x, str) and str(x).strip()] if isinstance(primary, list) else [])
        )
        restricted_flag = block.get("headline_restricted_to_invariant_metric") is True
        primary_is_invariant = bool(primary_list) and (
            restricted_flag or (bool(inv_endpoints) and set(primary_list) <= inv_endpoints)
        )
        if any(p.lower() == "misattributed" for p in primary_list):
            primary_is_invariant = False
        if has_inv_labels and any(len(set(lvls.values())) > 1 for lvls in inv_by_output.values()):
            primary_is_invariant = False

        if not primary_is_invariant:
            ex_key = sorted(drifted.keys())[0]
            ex_map = ", ".join(f"{k}:{v}" for k, v in drifted[ex_key].items())
            errors.append(
                f"[scorer_invariance] {label}: identical output_id changed target subtype label across factor levels "
                f"({len(drifted)} output(s), e.g. {ex_key} -> {{{ex_map}}}) without restricting primary headline endpoint "
                f"to a factor-invariant metric"
            )


def _compare_tau_metrics(raw_m: Any, rep_m: Any, tol: float) -> list[str]:
    diffs: list[str] = []
    if _is_num(raw_m) and _is_num(rep_m):
        if abs(float(raw_m) - float(rep_m)) > tol:
            diffs.append(f"{float(raw_m):.6g} -> {float(rep_m):.6g}")
        return diffs
    if isinstance(raw_m, dict) and isinstance(rep_m, dict):
        keys = sorted(set(raw_m.keys()) | set(rep_m.keys()))
        if not keys:
            return ["empty metric mapping"]
        for k in keys:
            if k not in raw_m or k not in rep_m or not _is_num(raw_m[k]) or not _is_num(rep_m[k]):
                diffs.append(f"invalid/missing metric key {k!r}")
            elif abs(float(raw_m[k]) - float(rep_m[k])) > tol:
                diffs.append(f"{k}: {float(raw_m[k]):.6g} -> {float(rep_m[k]):.6g}")
        return diffs
    return ["metric_at_raw_tau and metric_at_reported_tau must both be numbers or numeric dicts"]


def _extract_matched_rate(op: dict[str, Any], mode: str) -> float | None:
    for key in ("achieved_rate", "reported_rate", "realized_rate"):
        if _is_num(op.get(key)):
            return float(op[key])
    axis = "frr" if "frr" in mode else ("far" if "far" in mode else "")
    if axis:
        for key in (axis, f"{axis}_pct", f"reported_{axis}", f"ht_{axis}_pct"):
            if _is_num(op.get(key)):
                return float(op[key])
    rep_m = op.get("metric_at_reported_tau")
    if _is_num(rep_m):
        return float(rep_m)
    if isinstance(rep_m, dict) and axis:
        for key in (axis, f"{axis}_pct"):
            if _is_num(rep_m.get(key)):
                return float(rep_m[key])
    return None


def check_operating_points(section: Any, errors: list[str]) -> None:
    for idx, op in enumerate(_as_list(section, "operating_points")):
        name = str(op.get("name") or op.get("verifier") or f"operating_points[{idx}]")
        status_fields = {
            str(op.get(k) or "").strip().lower()
            for k in ("claim_status", "status", "claim_type", "mode", "role")
        }
        is_oracle = (
            op.get("exploratory_post_hoc_oracle") is True
            or bool(status_fields & EXPLORATORY_ORACLE_TAGS)
        )
        selected_on = str(op.get("selected_on") or "").strip()
        if not is_oracle and selected_on != "calibration_val":
            errors.append(
                f"[operating_points] {name}: threshold selected_on={selected_on!r} != 'calibration_val' "
                f"for non-oracle claim (mark exploratory_post_hoc_oracle if post-hoc)"
            )

        jump_tol = float(op["rounding_tolerance"]) if _is_num(op.get("rounding_tolerance")) else 1e-6
        if "metric_at_raw_tau" in op or "metric_at_reported_tau" in op:
            if "metric_at_raw_tau" not in op or "metric_at_reported_tau" not in op:
                errors.append(f"[operating_points] {name}: both metric_at_raw_tau and metric_at_reported_tau are required when checking tau rounding")
            else:
                jump_diffs = _compare_tau_metrics(op["metric_at_raw_tau"], op["metric_at_reported_tau"], jump_tol)
                if jump_diffs:
                    errors.append(
                        f"[operating_points] {name}: threshold rounding jump ({op.get('raw_tau')!r} -> {op.get('reported_tau', op.get('tau'))!r}) "
                        f"altered metric beyond {jump_tol:g}: {', '.join(jump_diffs)}"
                    )

        mode = str(op.get("mode") or op.get("claim_type") or op.get("match_kind") or "").strip().lower()
        is_matched_row = mode in {"matched_frr", "matched_far"} or "target_rate" in op
        if is_matched_row:
            if not _is_num(op.get("target_rate")):
                errors.append(f"[operating_points] {name}: matched operating point requires numeric target_rate")
            else:
                target_rate = float(op["target_rate"])
                match_tol = float(op["match_tolerance"]) if _is_num(op.get("match_tolerance")) else 0.5
                realized = _extract_matched_rate(op, mode)
                if realized is None:
                    errors.append(f"[operating_points] {name}: matched operating point missing realized/reported rate")
                elif abs(realized - target_rate) > match_tol + 1e-12:
                    errors.append(
                        f"[operating_points] {name}: matched operating point rate {realized:.4f} deviates from "
                        f"target_rate {target_rate:.4f} by {abs(realized - target_rate):.4f} (> match_tolerance {match_tol:g})"
                    )


def _axis_val(entry: dict[str, Any], axis: str, ctx: str) -> float:
    for candidate in (axis, f"{axis}_pct", f"ht_{axis}_pct"):
        if _is_num(entry.get(candidate)):
            return float(entry[candidate])
    raise ValueError(f"{ctx} missing numeric {axis!r}")


def check_pareto_claims(section: Any, errors: list[str]) -> None:
    for idx, claim in enumerate(_as_list(section, "pareto_claims")):
        cid = str(claim.get("claim_id") or claim.get("name") or f"pareto_claims[{idx}]")
        winners_raw = claim.get("winners") if "winners" in claim else ([claim["winner"]] if "winner" in claim else None)
        comps = claim.get("comparators")
        if not isinstance(winners_raw, list) or not winners_raw or any(not isinstance(w, dict) for w in winners_raw):
            errors.append(f"[pareto_claims] {cid}: winner(s) must be a non-empty object or list of objects")
            continue
        if not isinstance(comps, list) or not comps or any(not isinstance(c, dict) for c in comps):
            errors.append(f"[pareto_claims] {cid}: comparators must be a non-empty list of objects")
            continue

        axes = claim.get("axes") or ["far", "frr"]
        if not isinstance(axes, list) or not axes or any(not isinstance(a, str) or not a.strip() for a in axes):
            errors.append(f"[pareto_claims] {cid}: axes must be a non-empty list of metric names")
            continue

        winner_endpoints = {str(w.get("gold_endpoint") or "").strip() for w in winners_raw}
        if "" in winner_endpoints:
            errors.append(f"[pareto_claims] {cid}: every winner must declare a non-empty gold_endpoint")
            continue
        if len(winner_endpoints) > 1:
            errors.append(
                f"[pareto_claims] {cid}: joint Pareto claim mixes multiple winner gold_endpoints {sorted(winner_endpoints)}"
            )

        for w in winners_raw:
            w_name = str(w.get("name") or "winner")
            w_ep = str(w.get("gold_endpoint") or "").strip()
            try:
                w_vals = {ax: _axis_val(w, ax, f"{cid}.winner({w_name})") for ax in axes}
            except ValueError as exc:
                errors.append(f"[pareto_claims] {exc}")
                continue

            for c in comps:
                c_name = str(c.get("name") or "comparator")
                c_ep = str(c.get("gold_endpoint") or "").strip()
                if not c_ep:
                    errors.append(f"[pareto_claims] {cid}: comparator {c_name!r} missing gold_endpoint")
                    continue
                if c_ep != w_ep:
                    errors.append(
                        f"[pareto_claims] {cid}: cross-endpoint comparison between {w_name!r} ({w_ep}) and {c_name!r} ({c_ep})"
                    )
                    continue
                try:
                    c_vals = {ax: _axis_val(c, ax, f"{cid}.comparator({c_name})") for ax in axes}
                except ValueError as exc:
                    errors.append(f"[pareto_claims] {exc}")
                    continue

                worse_axes = [ax for ax in axes if c_vals[ax] < w_vals[ax] - 1e-12]
                strictly_better_axes = [ax for ax in axes if w_vals[ax] < c_vals[ax] - 1e-12]
                if worse_axes:
                    detail = ", ".join(f"{ax} {c_vals[ax]:.4g} < {w_vals[ax]:.4g}" for ax in worse_axes)
                    errors.append(
                        f"[pareto_claims] {cid}: {w_name!r} does not Pareto-dominate {c_name!r} on {w_ep} ({c_name!r} strictly better on {detail})"
                    )
                elif not strictly_better_axes:
                    errors.append(
                        f"[pareto_claims] {cid}: {w_name!r} lacks tie-free strict dominance over {c_name!r} on {w_ep} (tied on all axes {axes})"
                    )


def check_contrasts(section: Any, errors: list[str]) -> None:
    for idx, item in enumerate(_as_list(section, "contrasts")):
        name = str(item.get("name") or item.get("contrast") or f"contrasts[{idx}]")
        alpha = float(item["alpha"]) if _is_num(item.get("alpha")) else 0.05
        claim_type = str(item.get("claim_type") or "").strip().lower()
        prose = str(item.get("prose_claim") or item.get("claim_text") or "")

        tost_nested = item.get("tost") if isinstance(item.get("tost"), dict) else (
            item.get("tost_block_5pp") if isinstance(item.get("tost_block_5pp"), dict) else {}
        )
        tost_p = item.get("tost_p", tost_nested.get("tost_p"))
        non_harm_p = item.get(
            "non_harm_p",
            tost_nested.get("non_harm_upper_bound_lt_pos_margin_p", tost_nested.get("p_less_than_pos_margin")),
        )

        claims_equiv = claim_type == "equivalence" or has_affirmative_equivalence_prose(prose)
        if claims_equiv:
            if not _is_num(tost_p) or float(tost_p) >= alpha:
                errors.append(
                    f"[contrasts] {name}: equivalence/'never' claim blocked because two-sided tost_p={tost_p!r} >= alpha={alpha:g}"
                    + (f" (one-sided non_harm_p={non_harm_p!r})" if non_harm_p is not None else "")
                )

        if claim_type in {"non_harm", "non_inferiority"}:
            if not _is_num(non_harm_p) or float(non_harm_p) >= alpha:
                errors.append(
                    f"[contrasts] {name}: {claim_type} claim requires one-sided non_harm_p < alpha={alpha:g}, got {non_harm_p!r}"
                )

        if claim_type in {"superiority", "difference", "directional_effect"}:
            p_check = item.get("holm_p", item.get("adjusted_p", item.get("p_value", item.get("permutation_p"))))
            if not _is_num(p_check) or float(p_check) >= alpha:
                errors.append(
                    f"[contrasts] {name}: {claim_type} claim blocked because adjusted/test p={p_check!r} >= alpha={alpha:g}"
                )

        tested_scope = str(item.get("tested_scope") or "").strip()
        claimed_scope = str(item.get("claimed_scope") or "").strip()
        if item.get("unqualified_generalization") is True or (
            tested_scope and claimed_scope and claimed_scope != tested_scope and item.get("scope_qualified") is not True
        ):
            errors.append(
                f"[contrasts] {name}: unqualified scope overclaim ({claimed_scope or 'universal'!r} beyond tested {tested_scope or 'subset'!r}; "
                f"holm_p={item.get('holm_p')!r})"
            )


def _sign_num(val: Any) -> int | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return 1 if val > 0 else (-1 if val < 0 else 0)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"+", "+1", "1", "pos", "positive", "near_pos", "far_pos"} or s.endswith("_pos"):
            return 1
        if s in {"-", "-1", "neg", "negative", "near_neg", "far_neg"} or s.endswith("_neg"):
            return -1
    return None


def check_treatment_checks(section: Any, errors: list[str]) -> None:
    if not isinstance(section, dict):
        errors.append("[treatment_checks] section must be an object")
        return

    gaps_raw = section.get("realized_gaps")
    factors_raw = section.get("within_block_factors", section.get("factors"))
    if gaps_raw is None and factors_raw is None:
        errors.append("[treatment_checks] must include realized_gaps and/or within_block_factors")
        return

    if gaps_raw is not None:
        for idx, gap in enumerate(_as_list(gaps_raw, "treatment_checks.realized_gaps")):
            g_name = str(gap.get("metric") or gap.get("name") or f"realized_gaps[{idx}]")
            obs = gap.get("observations", gap.get("items"))
            computed_inv: int | None = None
            if obs is not None:
                if not isinstance(obs, list) or not obs:
                    errors.append(f"[treatment_checks] {g_name}: observations must be a non-empty list")
                    continue
                inv_cnt = 0
                obs_err = False
                for o_idx, row in enumerate(obs):
                    if not isinstance(row, dict):
                        errors.append(f"[treatment_checks] {g_name}: observations[{o_idx}] must be an object")
                        obs_err = True
                        continue
                    s_val = _sign_num(row.get("assigned_sign", row.get("assigned_label")))
                    r_gap = row.get("realized_gap", row.get("gap"))
                    if s_val not in (-1, 1) or not _is_num(r_gap):
                        errors.append(f"[treatment_checks] {g_name}: observations[{o_idx}] requires assigned_sign (+/-) and numeric realized_gap")
                        obs_err = True
                        continue
                    if float(r_gap) * s_val < 0:
                        inv_cnt += 1
                if obs_err:
                    continue
                computed_inv = inv_cnt

            declared_inv = gap.get("inversion_count")
            if declared_inv is not None:
                if not isinstance(declared_inv, int) or isinstance(declared_inv, bool) or declared_inv < 0:
                    errors.append(f"[treatment_checks] {g_name}: inversion_count must be a non-negative integer")
                    continue
                if computed_inv is not None and declared_inv != computed_inv:
                    errors.append(
                        f"[treatment_checks] {g_name}: declared inversion_count={declared_inv} mismatches observed inversions={computed_inv}"
                    )
                    continue
                inv_total = declared_inv
            elif computed_inv is not None:
                inv_total = computed_inv
            else:
                errors.append(f"[treatment_checks] {g_name}: must provide inversion_count or observations")
                continue

            stratified_ok = (
                gap.get("stratified_reporting") is True
                or gap.get("stratified_by_realized_sign") is True
            )
            if inv_total > 0 and not stratified_ok:
                tot = gap.get("total_units", len(obs) if isinstance(obs, list) else "?")
                errors.append(
                    f"[treatment_checks] {g_name}: {inv_total}/{tot} realized treatment gap sign inversion(s) "
                    f"against assigned label without stratified_reporting=true"
                )

    if factors_raw is not None:
        default_within = "within_block_factors" in section and "factors" not in section
        for idx, fac in enumerate(_as_list(factors_raw, "treatment_checks.factors")):
            f_name = str(fac.get("factor") or fac.get("name") or f"factors[{idx}]")
            claimed_scope = str(fac.get("claimed_scope") or ("within_block" if default_within else "")).strip().lower()
            if claimed_scope != "within_block":
                continue

            if "within_block_variance" in fac and fac.get("assignments") is None and fac.get("by_block") is None:
                wb_var = fac.get("within_block_variance")
                if not _is_num(wb_var) or float(wb_var) <= 0.0:
                    errors.append(
                        f"[treatment_checks] {f_name}: factor claimed as within_block has within_block_variance={wb_var!r} <= 0"
                    )
                continue

            by_block: dict[str, list[str]] = defaultdict(list)
            if isinstance(fac.get("by_block"), dict) and fac["by_block"]:
                for b_id, vals in fac["by_block"].items():
                    if not isinstance(vals, list) or not vals:
                        errors.append(f"[treatment_checks] {f_name}: by_block[{b_id!r}] must be a non-empty list")
                        continue
                    by_block[str(b_id)].extend(_canonical_json(v) for v in vals)
            elif isinstance(fac.get("assignments"), list) and fac["assignments"]:
                for a_idx, row in enumerate(fac["assignments"]):
                    if not isinstance(row, dict) or not row.get("block_id") or "value" not in row:
                        errors.append(f"[treatment_checks] {f_name}: assignments[{a_idx}] requires block_id and value")
                        continue
                    by_block[str(row["block_id"])].append(_canonical_json(row["value"]))
            else:
                errors.append(f"[treatment_checks] {f_name}: within_block factor requires assignments, by_block, or within_block_variance")
                continue

            if by_block:
                varying_blocks = sum(1 for vals in by_block.values() if len(set(vals)) > 1)
                if varying_blocks == 0:
                    errors.append(
                        f"[treatment_checks] {f_name}: factor claimed as within_block has zero within-block variance "
                        f"across all {len(by_block)} block(s) (aliased with block identity)"
                    )


def check_gold_audits(section: Any, errors: list[str]) -> None:
    for idx, audit in enumerate(_as_list(section, "gold_audits")):
        name = str(audit.get("name") or audit.get("audit_id") or f"gold_audits[{idx}]")

        bench_ids = audit.get("benchmark_ids")
        prior_ids = audit.get("prior_inspected_ids", audit.get("dev_inspected_ids"))
        overlap_count = 0
        if bench_ids is not None or prior_ids is not None:
            if not isinstance(bench_ids, list) or not bench_ids or not isinstance(prior_ids, list):
                errors.append(f"[gold_audits] {name}: benchmark_ids (non-empty list) and prior_inspected_ids (list) must be lists")
            else:
                overlap = {str(x) for x in bench_ids} & {str(x) for x in prior_ids}
                overlap_count = len(overlap)
        elif _is_num(audit.get("overlap_count")):
            overlap_count = int(audit["overlap_count"])

        if overlap_count > 0 and audit.get("disaggregated_fresh_reported") is not True:
            total_b = len(bench_ids) if isinstance(bench_ids, list) else "?"
            errors.append(
                f"[gold_audits] {name}: {overlap_count}/{total_b} benchmark_ids overlap prior_inspected_ids "
                f"without disaggregated_fresh_reported=true"
            )

        provenance = str(audit.get("provenance") or "").strip().lower()
        ai_assisted = audit.get("ai_assisted") is True
        verifier_tb = audit.get("verifier_in_tiebreak") is True or audit.get("verifier_involved") is True
        if provenance == "independent_human" and (ai_assisted or verifier_tb):
            errors.append(
                f"[gold_audits] {name}: provenance='independent_human' blocked when "
                f"ai_assisted={ai_assisted}, verifier_in_tiebreak={verifier_tb}"
            )
        elif verifier_tb and (
            audit.get("noncircular_claimed") is True
            or provenance in {"noncircular_human", "noncircular_two_auditor", "noncircular_gold"}
        ):
            errors.append(
                f"[gold_audits] {name}: non-circular gold provenance {provenance!r} blocked when verifier_in_tiebreak=true"
            )

        all_seeds = audit.get("all_declared_seeds", audit.get("declared_seeds"))
        aud_seeds = audit.get("audited_seeds")
        if all_seeds is not None or aud_seeds is not None:
            if not isinstance(all_seeds, list) or not all_seeds or not isinstance(aud_seeds, list):
                errors.append(f"[gold_audits] {name}: all_declared_seeds (non-empty list) and audited_seeds (list) required")
            else:
                aud_set = {str(s) for s in aud_seeds}
                missing = [s for s in all_seeds if str(s) not in aud_set]
                partial_ok = (
                    audit.get("partial_seed_scope_restricted") is True
                    or str(audit.get("seed_scope") or "").strip().lower() == "partial_seed_subset_only"
                )
                if missing and not partial_ok:
                    errors.append(
                        f"[gold_audits] {name}: audited_seeds {aud_seeds} omits declared seed(s) {missing} "
                        f"without partial_seed_scope_restricted=true"
                    )


def check_scope_claims(section: Any, errors: list[str]) -> None:
    for idx, item in enumerate(_as_list(section, "scope_claims")):
        name = str(item.get("name") or item.get("claim_id") or f"scope_claims[{idx}]")
        tested = _req_str(item, "tested_scope", f"scope_claims.{name}")
        claimed = _req_str(item, "claimed_scope", f"scope_claims.{name}")
        qualified = item.get("qualified_in_prose") is True or item.get("scope_qualified") is True
        if tested != claimed and not qualified:
            errors.append(
                f"[scope_claims] {name}: claimed_scope {claimed!r} exceeds tested_scope {tested!r} without qualified_in_prose=true"
            )


def _parse_required_sections(raw: Any, source_label: str, errors: list[str]) -> list[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        errors.append(f"[{source_label}] must be a non-empty list of section names")
        return []
    expanded: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            errors.append(f"[{source_label}] contains invalid section name {item!r}")
            continue
        sec = item.strip()
        if sec.lower() == "all":
            expanded.extend(AUDIT_SECTIONS)
        elif sec not in AUDIT_SECTIONS:
            errors.append(f"[{source_label}] unknown section {sec!r} (valid: {list(AUDIT_SECTIONS)})")
        else:
            expanded.append(sec)
    return list(dict.fromkeys(expanded))


def _check_evidence_files(manifest: dict[str, Any], manifest_dir: Path, errors: list[str]) -> dict[str, str]:
    raw_ev = manifest.get("evidence_files")
    if raw_ev is None:
        return {}

    raw_root = manifest.get("evidence_root")
    explicit_root = False
    if raw_root is not None:
        if not isinstance(raw_root, str) or not raw_root.strip():
            errors.append("[evidence_files] evidence_root must be a non-empty path string when specified")
            return {}
        base_dir = (manifest_dir / raw_root.strip()).resolve()
        if not base_dir.is_dir():
            errors.append(f"[evidence_files] evidence_root directory does not exist: {raw_root!r}")
            return {}
        explicit_root = True
    else:
        base_dir = manifest_dir

    entries: list[tuple[Any, Any]] = []
    if isinstance(raw_ev, list) and raw_ev:
        entries = [(item, None) for item in raw_ev]
    elif isinstance(raw_ev, dict) and raw_ev:
        entries = list(raw_ev.items())
    else:
        errors.append("[evidence_files] must be a non-empty list of paths or mapping of path -> sha256")
        return {}

    artifact_sha256s: dict[str, str] = {}
    for raw_rel, expected_sha in entries:
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            errors.append(f"[evidence_files] invalid evidence file path {raw_rel!r}")
            continue
        clean_rel = raw_rel.strip().replace("\\", "/").lstrip("./")
        if not clean_rel or Path(clean_rel).is_absolute():
            errors.append(f"[evidence_files] evidence file path must be relative: {raw_rel!r}")
            continue

        effective_base = base_dir
        target = (effective_base / clean_rel).resolve()
        if (
            not explicit_root
            and not target.is_file()
            and "/" in clean_rel
            and clean_rel.split("/", 1)[0] == manifest_dir.name
        ):
            alt_base = manifest_dir.parent.resolve()
            alt_target = (alt_base / clean_rel).resolve()
            if alt_target.is_relative_to(alt_base) and alt_target.is_file():
                effective_base = alt_base
                target = alt_target

        if not target.is_relative_to(effective_base):
            errors.append(f"[evidence_files] path escapes evidence root: {raw_rel!r}")
            continue
        if not target.is_file():
            errors.append(f"[evidence_files] missing evidence file: {raw_rel!r}")
            continue

        posix_rel = target.relative_to(effective_base).as_posix()
        actual_sha = _sha256_file(target)
        if expected_sha is not None:
            if not isinstance(expected_sha, str) or not expected_sha.strip():
                errors.append(f"[evidence_files] invalid expected sha256 for {posix_rel!r}: {expected_sha!r}")
                continue
            if actual_sha != expected_sha.strip().lower():
                errors.append(
                    f"[evidence_files] sha256 mismatch for {posix_rel}: expected {expected_sha.strip().lower()}, got {actual_sha}"
                )
                continue
        artifact_sha256s[posix_rel] = actual_sha
    return artifact_sha256s


def verify_analysis(
    manifest_path: Path | str,
    *,
    receipt_out: Path | str | None = None,
    require_sections: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    m_path = Path(manifest_path).resolve()
    raw_bytes = m_path.read_bytes()
    manifest = json.loads(raw_bytes)
    if not isinstance(manifest, dict):
        raise ValueError("analysis audit manifest must be a JSON object")

    present = [sec for sec in AUDIT_SECTIONS if manifest.get(sec) is not None]
    if not present:
        raise ValueError(f"analysis audit manifest must contain at least one section of {list(AUDIT_SECTIONS)}")

    errors: list[str] = []
    required_combined: list[str] = []
    if "required_sections" in manifest and manifest["required_sections"] is not None:
        required_combined.extend(_parse_required_sections(manifest["required_sections"], "required_sections", errors))
    if require_sections is not None:
        required_combined.extend(_parse_required_sections(list(require_sections), "require_sections", errors))
    if required_combined:
        dedup_req = list(dict.fromkeys(required_combined))
        missing_secs = [sec for sec in dedup_req if sec not in present]
        if missing_secs:
            errors.append(
                f"[required_sections] missing required analysis section(s): {missing_secs} (checked_sections={present})"
            )

    checkers = (
        ("sampling", check_sampling),
        ("scorer_invariance", check_scorer_invariance),
        ("operating_points", check_operating_points),
        ("pareto_claims", check_pareto_claims),
        ("contrasts", check_contrasts),
        ("treatment_checks", check_treatment_checks),
        ("gold_audits", check_gold_audits),
        ("scope_claims", check_scope_claims),
    )
    for key, fn in checkers:
        if manifest.get(key) is not None:
            try:
                fn(manifest[key], errors)
            except ValueError as exc:
                errors.append(f"[{key}] {exc}")

    artifact_sha256s = _check_evidence_files(manifest, m_path.parent, errors)

    if errors:
        raise ValueError("; ".join(errors))

    run_id = str(manifest.get("run_id") or m_path.stem).strip() or m_path.stem
    digest = hashlib.sha256(raw_bytes).hexdigest()
    receipt = {
        "verdict": "pass",
        "run_id": run_id,
        "manifest_sha256": digest,
        "checked_sections": present,
        "artifact_sha256s": artifact_sha256s,
    }
    if receipt_out is not None:
        out_p = Path(receipt_out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify HT/IPW sampling frames, scorer factor-invariance, operating points, Pareto/TOST claims, and gold audit integrity."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--receipt-out", type=Path, default=None)
    parser.add_argument("--require-sections", type=str, default=None)
    args = parser.parse_args()
    cli_req: list[str] | None = None
    if args.require_sections is not None:
        cli_req = [part.strip() for part in args.require_sections.split(",") if part.strip()]
        if not cli_req:
            cli_req = [""]
    try:
        res = verify_analysis(args.manifest, receipt_out=args.receipt_out, require_sections=cli_req)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.exit(1, f"BLOCKED: {error}\n")
    print(f"PASS analysis {res['run_id']} sha256:{res['manifest_sha256']}")


if __name__ == "__main__":
    main()
