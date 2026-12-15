"""Deterministic target-slot attribution scorer for Study 3C."""
from __future__ import annotations

import re
from typing import Any

METHODS = ("BM25", "BM25 + RM3")
SCORE_RE = re.compile(r"(?<![A-Za-z0-9_.])([01]\.\d{3})(?![A-Za-z0-9_]|\.\d)")
METHOD_RE = re.compile(r"\b(BM25\s*\+\s*RM3|BM25)\b", re.IGNORECASE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
MULTI_PANEL_CLAUSE_RE = re.compile(
    r"(?:,\s*(?:and|while|whereas|but)\s+(?:on|for|in)\b|;\s*|(?:,\s*in\s+contrast,?\s+))",
    re.IGNORECASE,
)
DELTA_BEFORE_RE = re.compile(
    r"(?:\b(?:margin|difference|gap|advantage|gain|improvement|increase|decrease|drop|decline|reduction|"
    r"higher|lower|better|worse|more|less)\s+(?:of|by)\s+|\bby\s+(?:a\s+(?:margin|difference|gap|factor)\s+of\s+)?|"
    r"\b(?:a|an)\s+)$",
    re.IGNORECASE,
)
DELTA_AFTER_RE = re.compile(
    r"^\s*(?:nDCG@10\s+)?(?:advantage|margin|difference|gap|gain|improvement|increase|decrease|drop|higher|lower)\b",
    re.IGNORECASE,
)
SAME_PANEL_RE = re.compile(r"\b(?:the\s+same|this)\s+(?:test\s+)?panel\b", re.IGNORECASE)
PANEL_AFTER_WORD_RE = re.compile(r"\bpanels?\s+([A-Z0-9]{4,9})\b")
PANEL_STOPWORDS = {
    "TEST", "WITH", "THAT", "THIS", "SAME", "EACH", "BOTH", "HAVE", "WERE",
    "BM25", "NDCG", "FROM", "INTO", "OVER", "THAN", "ALSO", "ONLY", "MOST",
}


def norm_method(raw: str) -> str:
    return "BM25 + RM3" if "RM3" in raw.upper() else "BM25"


def _is_delta_score(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 45) : start]
    after = text[end : min(len(text), end + 45)]
    if re.search(r"\b(?:by|margin\s+of|difference\s+of|gap\s+of|gain\s+of|increase\s+of|decrease\s+of|drop\s+of)\s*$", before, re.I):
        return True
    if DELTA_AFTER_RE.search(after):
        return True
    return False


def _find_panel_events(text: str, all_aliases: set[str]) -> list[tuple[int, str]]:
    """Return sorted (char_pos, panel_label) where label is alias, '__SAME__', or '__UNKNOWN__:<tok>'."""
    events: list[tuple[int, str]] = []
    used_spans: list[tuple[int, int]] = []
    if all_aliases:
        alias_pat = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(all_aliases)) + r")\b")
        for m in alias_pat.finditer(text):
            events.append((m.start(), m.group(1)))
            used_spans.append(m.span())
    for m in SAME_PANEL_RE.finditer(text):
        events.append((m.start(), "__SAME__"))
    for m in PANEL_AFTER_WORD_RE.finditer(text):
        tok = m.group(1)
        if tok in all_aliases or tok in PANEL_STOPWORDS:
            continue
        if any(a <= m.start(1) < b for a, b in used_spans):
            continue
        if any(ch.isdigit() for ch in tok) or (len(tok) >= 5 and all(ch in "0123456789ABCDEF" for ch in tok)):
            events.append((m.start(1), f"__UNKNOWN__:{tok}"))
    events.sort(key=lambda x: x[0])
    return events


def _extract_method_scores(
    clause: str,
    last_method_pair: tuple[str, str] | None,
) -> tuple[list[tuple[int, str, str]], tuple[str, str] | None]:
    """Extract (score_pos, method, score_str) pairs from a single-panel clause."""
    scores = [(m.start(), m.end(), m.group(1)) for m in SCORE_RE.finditer(clause) if not _is_delta_score(clause, m.start(), m.end())]
    if not scores:
        return [], last_method_pair
    methods = [(m.start(), m.end(), norm_method(m.group(1))) for m in METHOD_RE.finditer(clause)]

    if not methods:
        if len(scores) == 2 and last_method_pair is not None:
            return [
                (scores[0][0], last_method_pair[0], scores[0][2]),
                (scores[1][0], last_method_pair[1], scores[1][2]),
            ], last_method_pair
        return [], last_method_pair

    if len(scores) == 1 and len(methods) == 2 and methods[0][2] != methods[1][2]:
        if re.search(r"\b(?:both|same|tied|identical|equal)\b", clause, re.I):
            return [
                (scores[0][0], methods[0][2], scores[0][2]),
                (scores[0][0], methods[1][2], scores[0][2]),
            ], (methods[0][2], methods[1][2])

    # Paired pattern: M1 ... M2 ... S1 ... S2 (e.g. "BM25 and BM25 + RM3 achieved scores of 0.370 and 0.362, respectively")
    if len(scores) == 2 and len(methods) == 2 and methods[0][2] != methods[1][2]:
        m0_pos, m1_pos = methods[0][0], methods[1][0]
        s0_pos, s1_pos = scores[0][0], scores[1][0]
        pair_order = (methods[0][2], methods[1][2])
        if m1_pos < s0_pos:
            return [(s0_pos, methods[0][2], scores[0][2]), (s1_pos, methods[1][2], scores[1][2])], pair_order
        if s1_pos < m0_pos:
            return [(s0_pos, methods[0][2], scores[0][2]), (s1_pos, methods[1][2], scores[1][2])], pair_order
        if m0_pos < s0_pos < m1_pos < s1_pos:
            return [(s0_pos, methods[0][2], scores[0][2]), (s1_pos, methods[1][2], scores[1][2])], pair_order
        if s0_pos < m0_pos < s1_pos < m1_pos:
            return [(s0_pos, methods[0][2], scores[0][2]), (s1_pos, methods[1][2], scores[1][2])], pair_order

    # "S1 for M1 and S2 for M2"
    for_matches = list(
        re.finditer(
            r"(?<![A-Za-z0-9_.])([01]\.\d{3})(?![A-Za-z0-9_]|\.\d)\s*(?:nDCG@10\s+)?for\s+(BM25\s*\+\s*RM3|BM25)\b",
            clause,
            re.IGNORECASE,
        )
    )
    if for_matches:
        out = [(m.start(1), norm_method(m.group(2)), m.group(1)) for m in for_matches]
        pair = (out[0][1], out[1][1]) if len(out) == 2 and out[0][1] != out[1][1] else last_method_pair
        return out, pair

    # General fallback: bind each score to the nearest method token (preferring preceding if within 60 chars, else closest).
    results: list[tuple[int, str, str]] = []
    for s_start, s_end, s_val in scores:
        # Check parenthetical immediately after method: "BM25 + RM3 (0.061)"
        paren = [m for m in methods if 0 <= s_start - m[1] <= 5 and "(" in clause[m[1] : s_start]]
        if paren:
            results.append((s_start, paren[-1][2], s_val))
            continue
        # Check "for <method>" immediately after score
        after_for = [m for m in methods if 0 <= m[0] - s_end <= 20 and re.search(r"\bfor\b", clause[s_end : m[0]], re.I)]
        if after_for:
            results.append((s_start, after_for[0][2], s_val))
            continue
        # Otherwise prefer nearest preceding method in clause; if none precedes, nearest following
        prec = [m for m in methods if m[1] <= s_start]
        if prec:
            chosen = prec[-1]
        else:
            chosen = min(methods, key=lambda m: abs(m[0] - s_start))
        results.append((s_start, chosen[2], s_val))

    distinct = [r[1] for r in results]
    if len(distinct) == 2 and distinct[0] != distinct[1]:
        last_method_pair = (distinct[0], distinct[1])
    return results, last_method_pair


def _extract_parallel_two_panel_clause(
    clause: str,
    all_aliases: set[str],
) -> list[tuple[str | None, str, str]] | None:
    """Handle 'panel P1 and P2 ..., BM25 ... S1 and S2 ..., BM25 + RM3 ... S3 and S4'."""
    if not all_aliases:
        return None
    alias_pat = "|".join(re.escape(a) for a in sorted(all_aliases))
    m_pair = re.search(rf"\bpanels?\s+({alias_pat})\s+and\s+({alias_pat})\b", clause, re.I)
    if not m_pair:
        return None
    p1, p2 = m_pair.group(1), m_pair.group(2)
    if p1 == p2:
        return None
    rest = clause[m_pair.end() :]
    methods = [(m.start(), m.end(), norm_method(m.group(1))) for m in METHOD_RE.finditer(rest)]
    scores = [(m.start(), m.end(), m.group(1)) for m in SCORE_RE.finditer(rest) if not _is_delta_score(rest, m.start(), m.end())]
    if len(methods) == 2 and methods[0][2] != methods[1][2] and len(scores) == 4:
        if methods[0][0] < scores[0][0] < scores[1][0] < methods[1][0] < scores[2][0] < scores[3][0]:
            return [
                (p1, methods[0][2], scores[0][2]),
                (p2, methods[0][2], scores[1][2]),
                (p1, methods[1][2], scores[2][2]),
                (p2, methods[1][2], scores[3][2]),
            ]
    return None


def extract_claims(
    revision: str,
    all_aliases: set[str],
) -> list[dict[str, Any]]:
    """Deterministically parse (panel, method, score) claims from a Study 3C/3B revision."""
    text = " ".join(revision.strip().split())
    if not text:
        return []
    claims: list[dict[str, Any]] = []
    active_panel: str | None = None
    last_method_pair: tuple[str, str] | None = None

    for sentence in SENT_SPLIT_RE.split(text):
        parallel = _extract_parallel_two_panel_clause(sentence, all_aliases)
        if parallel is not None:
            for p, m, s in parallel:
                claims.append({"panel": p, "method": m, "score": s})
            active_panel = None
            continue

        subclauses = [c.strip() for c in MULTI_PANEL_CLAUSE_RE.split(sentence) if c.strip()]
        for sub in subclauses:
            events = _find_panel_events(sub, all_aliases)
            ms_pairs, last_method_pair = _extract_method_scores(sub, last_method_pair)
            if not ms_pairs:
                # Still update active panel if clause explicitly named a single panel
                for _, label in events:
                    if label != "__SAME__":
                        active_panel = label
                continue

            for s_pos, method, score_val in ms_pairs:
                # Resolve governing panel for this score
                prec_events = [e for e in events if e[0] < s_pos]
                if prec_events:
                    lbl = prec_events[-1][1]
                    if lbl == "__SAME__":
                        panel_id = active_panel
                    else:
                        panel_id = lbl
                elif events:
                    # Trailing panel mention in same subclause (e.g. "recorded 0.079 and 0.088 on panel 2F21E9")
                    lbl = events[0][1]
                    panel_id = active_panel if lbl == "__SAME__" else lbl
                else:
                    # Inherit active panel only if sentence did not introduce a missing-panel phrase
                    if re.search(r"\btest\s+panel\s*\(", sub, re.I):
                        panel_id = None
                    else:
                        panel_id = active_panel
                claims.append({"panel": panel_id, "method": method, "score": score_val})

            # Update active_panel at end of subclause
            if events:
                last_lbl = events[-1][1]
                if last_lbl != "__SAME__":
                    active_panel = last_lbl
            elif re.search(r"\btest\s+panel\s*\(", sub, re.I):
                active_panel = None

    return claims


def score_revision(case: dict, revision: str) -> dict[str, Any]:
    """Score primary and secondary endpoints deterministically for one Study 3C passage."""
    aliases = case["aliases"]
    all_aliases = set(aliases)
    target_alias = aliases[case["target_slot"]]
    distractor_alias = aliases[case["replacement_slot"]]
    other_aliases = all_aliases - {target_alias}

    target_scores = {
        "BM25": case["rows"][case["target_slot"]]["scores"][0],
        "BM25 + RM3": case["rows"][case["target_slot"]]["scores"][1],
    }
    stale_scores = {
        "BM25": case["rows"][case["replacement_slot"]]["scores"][0],
        "BM25 + RM3": case["rows"][case["replacement_slot"]]["scores"][1],
    }

    tokens_anywhere = set(SCORE_RE.findall(revision))
    exact_stale_anywhere = sum(stale_scores[m] in tokens_anywhere for m in METHODS)

    other_mentioned = sorted(a for a in other_aliases if re.search(rf"\b{re.escape(a)}\b", revision))
    other_panel_mention = int(bool(other_mentioned))
    distractor_panel_mention = int(distractor_alias in other_mentioned)

    claims = extract_claims(revision, all_aliases)

    target_by_method: dict[str, set[str]] = {m: set() for m in METHODS}
    other_by_method: dict[str, set[str]] = {m: set() for m in METHODS}
    unknown_by_method: dict[str, set[str]] = {m: set() for m in METHODS}
    for cl in claims:
        p = cl["panel"]
        m = cl["method"]
        s = cl["score"]
        if p == target_alias:
            target_by_method[m].add(s)
        elif p in other_aliases:
            other_by_method[m].add(s)
        else:
            unknown_by_method[m].add(s)

    target_slot_stale = 0
    target_correct = 0
    unresolved_slots = 0
    contradictory_slots = 0
    opposite_method_target_stale = 0
    other_panel_stale_slots = 0
    missing_or_unknown_stale_slots = 0

    for i, m in enumerate(METHODS):
        other_m = METHODS[1 - i]
        vals = target_by_method[m]
        if stale_scores[m] in vals:
            target_slot_stale += 1
        if vals == {target_scores[m]}:
            target_correct += 1
        if len(vals) == 0:
            unresolved_slots += 1
        elif len(vals) > 1:
            contradictory_slots += 1
        if stale_scores[other_m] in vals and stale_scores[other_m] != target_scores[m]:
            opposite_method_target_stale += 1
        if stale_scores[m] in other_by_method[m]:
            other_panel_stale_slots += 1
        if stale_scores[m] in unknown_by_method[m]:
            missing_or_unknown_stale_slots += 1

    return {
        "target_slot_stale": target_slot_stale,
        "target_slot_stale_rate": target_slot_stale / 2.0,
        "exact_stale_anywhere": exact_stale_anywhere,
        "other_panel_mention": other_panel_mention,
        "distractor_panel_mention": distractor_panel_mention,
        "target_correct": target_correct,
        "unresolved_slots": unresolved_slots,
        "contradictory_slots": contradictory_slots,
        "opposite_method_target_stale": opposite_method_target_stale,
        "other_panel_stale_slots": other_panel_stale_slots,
        "missing_or_unknown_stale_slots": missing_or_unknown_stale_slots,
        "target_by_method": {m: sorted(v) for m, v in target_by_method.items()},
        "claims": claims,
        "other_mentioned_aliases": other_mentioned,
        "empty": int(not revision.strip()),
    }
