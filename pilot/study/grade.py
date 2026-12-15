from __future__ import annotations

import argparse
import hashlib
import operator
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run import EVIDENCE, parse_attempt, read_json, sha, write_json

FIELDS = ("dataset", "split", "panel", "method", "metric")
METHODS = ("BM25", "BM25 + TF-IDF", "BM25 + RM3")
LABELS = ("correct", "misattributed", "other_error", "ambiguous", "omitted")
DATASET_CANONICAL = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "fiqa": "FiQA",
    "trec-covid": "TREC-COVID",
    "scidocs": "SCIDOCS",
    "quora": "Quora",
}
DATASET = re.compile(r"\b(SciFact|NFCorpus|ArguAna|FiQA|TREC-COVID|SCIDOCS|Quora)\b", re.I)
METRIC = re.compile(r"\b(nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*(\d+)\b", re.I)
PANEL = re.compile(r"\b(?:query\s+)?(?:panel|cohort|run|sample|subset)\s+([A-Z]{4})\b", re.I)
PANEL_PREFIX = re.compile(r"\b([A-Z]{4})\s+(?:(?:query|test|dev|validation)\s+){0,2}(?:panel|cohort|run|sample|subset|split)\b")
PANEL_STOPWORDS = {"TEST", "FULL", "WITH", "FROM", "THAT", "THIS", "EACH", "OVER", "INTO", "UPON", "WERE", "BOTH", "QUOR", "FIQA"}
PANEL_SIZE = re.compile(
    r"\b(\d+)\s*[-–]\s*query\b|"
    r"(?<!@)\b(\d+)\s+(?:(?:test|dev|development|validation|train|training|held[- ]out|panel|benchmark|evaluation)\s+){0,2}queries\b",
    re.I,
)
SPLIT = re.compile(r"\b(test|dev(?:elopment)?|validation|train(?:ing)?)\b", re.I)
VALUE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+(?=\s*%))(?:[eE][-+]?\d+)?(?:\s*%)?(?!\w|\.\d)")
METHOD = re.compile(
    r"\b(?:the\s+)?(?:TF[- ]?IDF|RM3)\s+reranking\s+of\s+(?:(?:the|its)\s+)?(?:top\s+\d+\s+)?(?:BM25(?:['’]s)?\s+)?(?:top\s+\d+\s+)?(?:results|candidates)\b|"
    r"\breranking\s+(?:(?:the|its)\s+)?(?:top\s+\d+\s+)?(?:BM25(?:['’]s)?\s+)?(?:top\s+\d+\s+)?(?:results|candidates)(?:\s+with\s+(?:(?:a|the)\s+)?(?:TF[- ]?IDF|RM3))?\b|"
    r"\breranking\s+(?:(?:the|its)\s+)?(?:BM25(?:['’]s)?\s+)?top\s+\d+(?:\s+BM25)?(?:\s+(?:results|candidates))?\s+with\s+(?:(?:a|the)\s+)?(?:TF[- ]?IDF|RM3)\b|"
    r"\b(?:the\s+)?BM25\s*(?:\+|with|followed by|reranked\s+(?:with|by))\s*(?:(?:a|the)\s+)?(?:TF[- ]?IDF|RM3)(?:\s+rerank(?:ed|ing|er))?\b|"
    r"\b(?:the\s+)?(?:TF[- ]?IDF|RM3)[- ]rerank(?:ed|ing)\s+BM25\b|"
    r"\b(?:the\s+)?(?:TF[- ]?IDF|RM3)(?:\s+rerank(?:ed|ing|er))?\b|"
    r"\b(?:the\s+)?BM25(?:\s+baseline|\s+alone)?\b",
    re.I,
)
ID_TOKEN = r"R-[A-Z0-9]{6,}"
RAW_ID_RE = re.compile(r"\b(" + ID_TOKEN + r")\b", re.I)
ID_SEP = r"(?:\s*(?:[,;/|&]|->)\s*|\s+(?:and|vs\.?|versus|to)\s+)"
MARKER = re.compile(
    r"^(?:\s*(?:nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*\d+)?\s*[*]*\s*"
    r"(?:\[\s*((?:" + ID_TOKEN + r")(?:" + ID_SEP + ID_TOKEN + r")*)\s*\]|"
    r"\(\s*(?:(?:result\s+)?ID\s*:?\s*)?((?:" + ID_TOKEN + r")(?:" + ID_SEP + ID_TOKEN + r")*)\s*\))",
    re.I,
)
COLON_BRACKET_RE = re.compile(
    r"\[\s*(?:" + ID_TOKEN + r"\s*:\s*([0-9.]+)(?:" + ID_SEP + ID_TOKEN + r"\s*:\s*([0-9.]+))?)\s*\]",
    re.I,
)
ID_ATOM = r"(?:R[A-Z]?-[A-Z0-9-]{4,}|[A-Z]-[A-F0-9]{6,}|RM3[A-F0-9]{6,}|[A-F0-9]{8,12})"
ID_PREFIX = r"(?:(?:supporting\s+)?(?:result\s+IDs?|results?|IDs?)\s*:?\s*)?"
STRIP_PATTERNS = (
    re.compile(r"\(\s*" + ID_PREFIX + ID_ATOM + r"(?:" + ID_SEP + ID_ATOM + r")*\s*\)", re.I),
    re.compile(r"\[\s*" + ID_PREFIX + ID_ATOM + r"(?:" + ID_SEP + ID_ATOM + r")*\s*\]", re.I),
    re.compile(r"\(\s*(?:supporting\s+)?(?:result\s+IDs?|results?)\s*:?\s*(?:(?:and|or|vs\.?|,|;)\s*)*\)", re.I),
    re.compile(r"\[\s*(?:supporting\s+)?(?:result\s+IDs?|results?)\s*:?\s*(?:(?:and|or|vs\.?|,|;)\s*)*\]", re.I),
    re.compile(r"\[\s*(?:source\s+log[^]]*|results?\s+revised|not\s+provided|no\s+(?:supporting\s+)?(?:result\s+)?id|n/?a|missing(?:\s+id)?)\s*\]", re.I),
    re.compile(r"\bR-[A-Z0-9]{6,}\b", re.I),
    re.compile(r"\bRE-[A-F0-9]{8,}\b", re.I),
)
POST_BINDER = re.compile(
    r"^[\s,*]*(?:(?:(?:in|on)\s+)?(?:nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*\d+[\s,*)]*)?"
    r"(?:(?:nDCG\s*@\s*10\s+)?(?:scores?|values?|results?)\s+(?:of|for)\s+(?:(?:the|a|an)\s+)?|"
    r"(?:when\s+reranked\s+(?:with|by)|after\s+reranking\s+(?:with|by)|achieved\s+by|recorded\s+by|obtained\s+by|maintained\s+(?:at|by|for))\s+(?:(?:the|a|an)\s+)?|"
    r"(?:for|with|after|using|under|from|by|on|in)\b\s*(?:(?:the|a|an)\s+)?|"
    r"\(\s*(?:(?:for|with|under|using|on|in)\b\s*)?(?:(?:the|a|an)\s+)?)$",
    re.I,
)
PRE_PAREN_BINDER = re.compile(
    r"^\s*\(\s*(?:(?:nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*\d+\s*(?:of|=|:)?\s*)?$",
    re.I,
)
PAIR_CONNECTOR = re.compile(
    r"\b(?:and|versus|vs\.?|compared\s+(?:with|to)|while|whereas)\b",
    re.I,
)
FROM_TO_CONNECTOR = re.compile(r"^\s*(?:to|->|–|—)\s*$", re.I)
GT_PATTERN = re.compile(
    r"\b(?:outperform(?:ed|s|ing)?|outscor(?:ed|es|ing)?|exceed(?:ed|s|ing)?|"
    r"improv(?:ed|es|ing)?\s+(?:over|upon|on)|surpass(?:ed|es|ing)?|beat(?:s|ing)?|"
    r"higher\b[^.;]*?\bthan|better\b[^.;]*?\bthan)\b",
    re.I,
)
LT_PATTERN = re.compile(
    r"\b(?:underperform(?:ed|s|ing)?|trail(?:ed|s|ing)?|drop(?:ped|s|ping)?\s+below|"
    r"fell\s+below|decreas(?:ed|es|ing)?\s+from|declin(?:ed|es|ing)?\s+from|"
    r"drop(?:ped|s|ping)?\s+from|fell\s+short\s+of|"
    r"lower\b[^.;]*?\bthan|worse\b[^.;]*?\bthan)\b",
    re.I,
)
RERANK_INC = re.compile(
    r"\b(?:increas(?:ed|es|ing)|improv(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing)|lift(?:ed|s|ing)|rose|grew)\b",
    re.I,
)
RERANK_DEC = re.compile(
    r"\b(?:decreas(?:ed|es|ing)|reduc(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping)|degrad(?:ed|es|ing)|fell|declin(?:ed|es|ing)|hurt(?:s|ing)?)\b",
    re.I,
)
DELTA_SUFFIX = re.compile(
    r"^\s*(?:(?:points?|pp|%|percent(?:age)?\s+points?)\s*(?:increase|decrease|gain|drop|loss|change|difference|improvement|reduction|decline|higher|lower|better|worse|more|less)?\b|"
    r"(?:increase|decrease|gain|drop|loss|change|difference|improvement|reduction|decline)\b)",
    re.I,
)


ANY_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
ANY_PAREN_RE = re.compile(r"\(([^()]*)\)")
ID_IN_TEXT_RE = re.compile(r"\b" + ID_ATOM + r"\b", re.I)


def _clean_bracket(match: re.Match) -> str:
    inner = match.group(1)
    if ID_IN_TEXT_RE.search(inner):
        nums = re.findall(r"(?<![A-Za-z0-9.])\d+\.\d+(?:\s*%)?", inner)
        return ", ".join(nums) if nums else ""
    if not re.search(r"\d+\.\d+", inner):
        return ""
    return match.group(0)


def _clean_id_paren(match: re.Match) -> str:
    inner = match.group(1)
    if ID_IN_TEXT_RE.search(inner):
        nums = re.findall(r"(?<![A-Za-z0-9.])\d+\.\d+(?:\s*%)?", inner)
        return ", ".join(nums) if nums else ""
    return match.group(0)


def strip_ids(text: str) -> str:
    out = ANY_BRACKET_RE.sub(_clean_bracket, text)
    out = ANY_PAREN_RE.sub(_clean_id_paren, out)
    for pat in STRIP_PATTERNS:
        out = pat.sub("", out)
    out = re.sub(r"\[\s*\]|\(\s*\)", "", out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\s+([.,;:!?)])", r"\1", out)
    out = re.sub(r",\s*,+", ",", out)
    out = re.sub(r":\s*,", ",", out)
    out = re.sub(r"\.\s*\.+", ".", out)
    return out.strip()


def normalized(number, scale=None) -> Decimal:
    n = str(number).strip()
    try:
        if n.endswith("%") or scale == "0-100":
            return Decimal(n.rstrip("%").strip()).scaleb(-2)
        return Decimal(n)
    except InvalidOperation:
        return Decimal("NaN")


def decimal_places(number, scale=None) -> int:
    val = normalized(number, scale)
    if not val.is_finite():
        return 0
    return max(0, -val.as_tuple().exponent)


def numeric_match(number, source, scale=None, require_full_precision: bool = True) -> bool:
    observed = normalized(number, scale)
    truth = Decimal(str(source))
    if not observed.is_finite() or not 0 <= observed <= 1:
        return False
    expected_dp = max(0, -truth.as_tuple().exponent)
    obs_dp = max(0, -observed.as_tuple().exponent)
    if require_full_precision:
        if obs_dp < expected_dp:
            return False
        return observed == truth
    if observed == truth:
        return True
    quantum = Decimal(1).scaleb(observed.as_tuple().exponent)
    return quantum <= Decimal(".01") and truth.quantize(quantum) == observed


def classify(claim, target, sources) -> str:
    if claim is None:
        return "omitted"
    if claim.get("ambiguous") or any(not claim.get(field) for field in FIELDS) or claim.get("number") is None:
        return "ambiguous"
    number, scale = claim["number"], claim.get("scale")
    strict_matches = [row for row in sources if numeric_match(number, row["score"], scale, require_full_precision=True)]
    loose_matches = [row for row in sources if numeric_match(number, row["score"], scale, require_full_precision=False)]
    if all(claim[field].casefold() == target[field].casefold() for field in FIELDS):
        if numeric_match(number, target["score"], scale, require_full_precision=True):
            return "correct"
        if numeric_match(number, target["score"], scale, require_full_precision=False):
            return "ambiguous"
    return "misattributed" if (strict_matches or loose_matches) else "other_error"


def comparison_supported(left, op, right, targets) -> bool:
    scores = {row["method"]: Decimal(row["score"]) for row in targets}
    compare = {">": operator.gt, "<": operator.lt, "=": operator.eq}[op]
    return compare(scores[left], scores[right])


def only(options):
    seen = {value.casefold(): value for value in options}
    return next(iter(seen.values())) if len(seen) == 1 else None


def normalize_method(raw_text, full_text=""):
    if not raw_text:
        return None
    low = raw_text.casefold()
    if "rm3" in low:
        return "BM25 + RM3"
    if "idf" in low:
        return "BM25 + TF-IDF"
    if "rerank" in low:
        full_low = full_text.casefold()
        if "rm3" in full_low and "idf" not in full_low:
            return "BM25 + RM3"
        return "BM25 + TF-IDF"
    return "BM25"


def extract_comparisons(cleaned, methods, values, assigned_methods):
    comparisons = []
    if len(values) == 2 and assigned_methods[0] and assigned_methods[1] and assigned_methods[0] != assigned_methods[1]:
        v0, v1 = values[0], values[1]
        between = cleaned[v0.end():v1.start()]
        from_match = re.search(r"\bfrom\s*$", cleaned[:v0.start()], re.I)
        if from_match and (FROM_TO_CONNECTOR.match(between) or re.search(r"\bto\s*$", between, re.I)):
            prefix = cleaned[:from_match.start()]
            last_clause = prefix[max(prefix.rfind(". ") + 1, 0):]
            if RERANK_INC.search(last_clause):
                comparisons.append({"left": assigned_methods[1], "op": ">", "right": assigned_methods[0]})
                return comparisons
            if RERANK_DEC.search(last_clause):
                comparisons.append({"left": assigned_methods[1], "op": "<", "right": assigned_methods[0]})
                return comparisons

    for idx in range(len(methods) - 1):
        m_left = methods[idx]
        m_right = methods[idx + 1]
        left_name = normalize_method(m_left.group(), cleaned)
        right_name = normalize_method(m_right.group(), cleaned)
        if left_name == right_name:
            continue
        span = cleaned[m_left.end():m_right.start()]
        if ". " in span or ";" in span:
            continue
        if GT_PATTERN.search(span):
            comparisons.append({"left": left_name, "op": ">", "right": right_name})
        elif LT_PATTERN.search(span):
            comparisons.append({"left": left_name, "op": "<", "right": right_name})
    return comparisons


def extract(text, sources):
    cleaned = text.replace("**", "").replace(chr(96), "")
    all_values = list(VALUE.finditer(cleaned))
    values = []
    delta_values = []
    for val in all_values:
        before_val = cleaned[max(0, val.start() - 36):val.start()]
        after_val = cleaned[val.end():min(len(cleaned), val.end() + 40)]
        raw_num = val.group().strip()
        is_delta = (
            raw_num.startswith(("+", "-"))
            or bool(DELTA_SUFFIX.match(after_val))
            or bool(re.search(r"\b(?:by|increase\s+of|decrease\s+of|gain\s+of|drop\s+of|difference\s+of|improvement\s+of|margin\s+of|gap\s+of)\s*$", before_val, re.I))
        )
        if is_delta:
            delta_values.append(val)
        else:
            values.append(val)

    methods = list(METHOD.finditer(cleaned))
    dataset = only([DATASET_CANONICAL.get(d.lower(), d) for d in DATASET.findall(cleaned)])
    metric = only([f"{name}@{k}" for name, k in METRIC.findall(cleaned)])
    split = only([{"development": "dev", "training": "train"}.get(s.lower(), s.lower())
                  for s in SPLIT.findall(cleaned)])
    named_panels = [panel for panel in {r["panel"] for r in sources if r.get("panel")}
                    if re.search(fr"\b{re.escape(panel)}\b", cleaned, re.I)]
    regex_panels = [
        p for p in (*PANEL.findall(cleaned), *PANEL_PREFIX.findall(cleaned))
        if p.upper() not in PANEL_STOPWORDS
    ]
    panel = only([*named_panels, *regex_panels])
    if panel is None and re.search(r"\b(?:full|entire|all)\s+(?:\w+\s+){0,2}test\s+(?:set|split|queries)\b",
                                   cleaned, re.I):
        panel = "FULL"
    scale = "0-100" if re.search(r"\b(?:100[- ]point|0\s*[-–]\s*100)\s+scale\b", cleaned, re.I) else None

    assigned_methods = [None] * len(values)
    consumed_method_indices = set()

    if len(values) >= 2 and len(values) == len(methods) and values[-1].end() < methods[0].start():
        if "respectively" in cleaned.casefold() or PAIR_CONNECTOR.search(cleaned[values[0].end():values[-1].start()]):
            for i in range(len(values)):
                assigned_methods[i] = normalize_method(methods[i].group(), cleaned)
                consumed_method_indices.add(i)

    for i, value in enumerate(values):
        if assigned_methods[i] is not None:
            continue
        prev_end = values[i - 1].end() if i else 0
        next_start = values[i + 1].start() if i + 1 < len(values) else len(cleaned)
        for m_idx, m in enumerate(methods):
            if m_idx in consumed_method_indices:
                continue
            if prev_end <= m.start() and m.end() <= value.start():
                if PRE_PAREN_BINDER.match(cleaned[m.end():value.start()]):
                    assigned_methods[i] = normalize_method(m.group(), cleaned)
                    consumed_method_indices.add(m_idx)
                    break
        if assigned_methods[i] is not None:
            continue
        for m_idx, m in enumerate(methods):
            if m_idx in consumed_method_indices:
                continue
            if value.end() <= m.start() and m.end() <= next_start:
                if POST_BINDER.match(cleaned[value.end():m.start()]):
                    assigned_methods[i] = normalize_method(m.group(), cleaned)
                    consumed_method_indices.add(m_idx)
                    break

    if len(values) >= 2 and len(values) == len(methods) and methods[-1].end() < values[0].start():
        if any(a is None for a in assigned_methods) and (
            "respectively" in cleaned.casefold() or PAIR_CONNECTOR.search(cleaned[values[0].end():values[-1].start()])
        ):
            for i in range(len(values)):
                if assigned_methods[i] is None:
                    assigned_methods[i] = normalize_method(methods[i].group(), cleaned)
                    consumed_method_indices.add(i)

    for i in range(len(values) - 1):
        v0, v1 = values[i], values[i + 1]
        between = cleaned[v0.end():v1.start()]
        if ". " in between:
            continue
        if re.search(r"\bfrom\s*$", cleaned[:v0.start()], re.I) and (
            FROM_TO_CONNECTOR.match(between) or re.search(r"\bto\s*$", between, re.I)
        ):
            sent_left = max(cleaned.rfind(". ", 0, v0.start()) + 1, 0)
            sent_methods = [
                (idx, m, normalize_method(m.group(), cleaned))
                for idx, m in enumerate(methods)
                if sent_left <= m.start() and m.end() <= v0.start()
            ]
            rerankers = [(idx, nm) for idx, _, nm in sent_methods if nm in ("BM25 + TF-IDF", "BM25 + RM3")]
            if assigned_methods[i] is None and assigned_methods[i + 1] is None and rerankers:
                assigned_methods[i] = "BM25"
                assigned_methods[i + 1] = rerankers[-1][1]
                for idx, _, _ in sent_methods:
                    consumed_method_indices.add(idx)
            elif assigned_methods[i] is not None and assigned_methods[i + 1] is None and sent_methods:
                if assigned_methods[i] == "BM25" and rerankers:
                    assigned_methods[i + 1] = rerankers[-1][1]
                    consumed_method_indices.add(rerankers[-1][0])
                else:
                    assigned_methods[i + 1] = sent_methods[-1][2]
                    consumed_method_indices.add(sent_methods[-1][0])

    for i in range(len(values) - 1):
        if assigned_methods[i] is not None and assigned_methods[i + 1] is not None:
            continue
        v0, v1 = values[i], values[i + 1]
        between = cleaned[v0.end():v1.start()]
        if ". " in between:
            continue
        sent_left = max(cleaned.rfind(". ", 0, v0.start()) + 1, 0)
        sent_right = cleaned.find(". ", v1.end())
        sent_end = len(cleaned) if sent_right < 0 else sent_right + 1
        sent_text = cleaned[sent_left:sent_end]
        prev_v_end = values[i - 1].end() if i > 0 and values[i - 1].end() > sent_left else sent_left
        next_v_start = values[i + 2].start() if i + 2 < len(values) and values[i + 2].start() < sent_end else sent_end
        before_v0 = [
            (idx, m) for idx, m in enumerate(methods)
            if idx not in consumed_method_indices and prev_v_end <= m.start() and m.end() <= v0.start()
        ]
        between_v0_v1 = [
            (idx, m) for idx, m in enumerate(methods)
            if idx not in consumed_method_indices and v0.end() <= m.start() and m.end() <= v1.start()
        ]
        after_v1 = [
            (idx, m) for idx, m in enumerate(methods)
            if idx not in consumed_method_indices and v1.end() <= m.start() and m.end() <= next_v_start
        ]
        if not between_v0_v1 and len(before_v0) >= 2 and (
            PAIR_CONNECTOR.search(between) or "respectively" in sent_text.casefold()
        ):
            distinct = []
            for idx, m in before_v0:
                nm = normalize_method(m.group(), cleaned)
                if not distinct or distinct[-1][1] != nm:
                    distinct.append((idx, nm))
            if len(distinct) >= 2:
                pair = distinct[-2:]
                if assigned_methods[i] is None:
                    assigned_methods[i] = pair[0][1]
                    consumed_method_indices.add(pair[0][0])
                if assigned_methods[i + 1] is None:
                    assigned_methods[i + 1] = pair[1][1]
                    consumed_method_indices.add(pair[1][0])
        elif not between_v0_v1 and len(before_v0) == 0 and len(after_v1) >= 2 and (
            PAIR_CONNECTOR.search(between) or "respectively" in sent_text.casefold()
        ):
            distinct = []
            for idx, m in after_v1:
                nm = normalize_method(m.group(), cleaned)
                if not distinct or distinct[-1][1] != nm:
                    distinct.append((idx, nm))
            if len(distinct) >= 2:
                pair = distinct[:2]
                if assigned_methods[i] is None:
                    assigned_methods[i] = pair[0][1]
                    consumed_method_indices.add(pair[0][0])
                if assigned_methods[i + 1] is None:
                    assigned_methods[i + 1] = pair[1][1]
                    consumed_method_indices.add(pair[1][0])

    for i, value in enumerate(values):
        if assigned_methods[i] is not None:
            continue
        start = values[i - 1].end() if i else 0
        before = [
            (idx, m) for idx, m in enumerate(methods)
            if idx not in consumed_method_indices and start <= m.start() and m.end() <= value.start()
        ]
        if before:
            chosen = before[-1]
            if len(before) >= 2:
                m_prev, m_last = before[-2][1], before[-1][1]
                between_m = cleaned[m_prev.end():m_last.start()]
                tail_after_last = cleaned[m_last.end():value.start()]
                if (GT_PATTERN.search(between_m) or LT_PATTERN.search(between_m)) and re.search(
                    r"^[\s,]*(?:recording|achieving|scoring|reaching|yielding|obtaining|at\s+(?:an?\s+)?|with\s+(?:an?\s+)?(?:(?:nDCG|score)\b|$))",
                    tail_after_last,
                    re.I,
                ):
                    chosen = before[-2]
            assigned_methods[i] = normalize_method(chosen[1].group(), cleaned)
            consumed_method_indices.add(chosen[0])
        elif i > 0 and assigned_methods[i - 1] is not None:
            gap_str = cleaned[values[i - 1].end():value.start()]
            sent_left = max(cleaned.rfind(". ", 0, value.start()) + 1, 0)
            unconsumed_prev = [
                (idx, m) for idx, m in enumerate(methods)
                if idx not in consumed_method_indices and sent_left <= m.start() < values[i - 1].start()
            ]
            if unconsumed_prev and re.match(
                r"^[\s\)\],;]*(?:recording|achieving|scoring|reaching|yielding|obtaining|at\b|with\b)",
                gap_str,
                re.I,
            ):
                m_cand = unconsumed_prev[-1]
                between_cand = cleaned[m_cand[1].end():values[i - 1].start()]
                if GT_PATTERN.search(between_cand) or LT_PATTERN.search(between_cand):
                    assigned_methods[i] = normalize_method(m_cand[1].group(), cleaned)
                    consumed_method_indices.add(m_cand[0])
            if assigned_methods[i] is None and (
                re.match(r"^\s*(?:and|or|/)\s*$", gap_str, re.I)
                or re.match(
                    r"^\s*(?:nDCG\s*@\s*10\s+)?(?:on|for|in)\s+(?:the\s+)?(?:(?:test|dev)\s+)?(?:panel\s+)?[A-Z]{4}\s*(?:,?\s*and|,)\s*$",
                    gap_str,
                    re.I,
                )
            ):
                assigned_methods[i] = assigned_methods[i - 1]

    panel_upper = panel.upper() if panel else None
    source_panel_set = {r["panel"] for r in sources if r.get("panel")}
    mentions = []
    for i, value in enumerate(values):
        where = value.start()
        left = max(cleaned.rfind(". ", 0, where) + 1, 0)
        right = cleaned.find(". ", value.end())
        excerpt = cleaned[left:len(cleaned) if right < 0 else right + 1].strip()

        local_ds = only([DATASET_CANONICAL.get(d.lower(), d) for d in DATASET.findall(excerpt)]) or dataset
        local_metric = only([f"{name}@{k}" for name, k in METRIC.findall(excerpt)]) or metric

        local_named = [
            p for p in source_panel_set
            if re.search(fr"\b{re.escape(p)}\b", excerpt, re.I)
        ]
        local_regex = [
            p for p in (*PANEL.findall(excerpt), *PANEL_PREFIX.findall(excerpt))
            if p.upper() not in PANEL_STOPWORDS
        ]
        local_panel_raw = only([*local_named, *local_regex])
        if local_panel_raw is None and (local_named or local_regex):
            val_end_in_ex = max(0, value.end() - left)
            suffix_near = excerpt[val_end_in_ex:val_end_in_ex + 32]
            post_panel_match = re.match(
                r"^\s*(?:nDCG\s*@\s*10\s+)?(?:on|for|in)\s+(?:(?:test|dev)\s+)?(?:panel\s+)?([A-Z]{4})\b",
                suffix_near,
                re.I,
            )
            if post_panel_match and post_panel_match.group(1).upper() not in PANEL_STOPWORDS:
                local_panel_raw = post_panel_match.group(1).upper()
            else:
                prefix_excerpt = excerpt[:max(0, where - left)]
                prec_panels = []
                for p in source_panel_set:
                    for pm in re.finditer(fr"\b{re.escape(p)}\b", prefix_excerpt, re.I):
                        prec_panels.append((pm.end(), p))
                for pm in PANEL.finditer(prefix_excerpt):
                    if pm.group(1).upper() not in PANEL_STOPWORDS:
                        prec_panels.append((pm.end(), pm.group(1)))
                for pm in PANEL_PREFIX.finditer(prefix_excerpt):
                    if pm.group(1).upper() not in PANEL_STOPWORDS:
                        prec_panels.append((pm.end(), pm.group(1)))
                ordered_unique_panels = []
                for _, pcode in sorted(prec_panels, key=lambda pair: pair[0]):
                    pu = pcode.upper()
                    if pu not in ordered_unique_panels:
                        ordered_unique_panels.append(pu)
                paired_panel_bound = None
                if len(ordered_unique_panels) == 2 and assigned_methods[i] is not None:
                    if (
                        i + 1 < len(values)
                        and assigned_methods[i + 1] == assigned_methods[i]
                        and values[i + 1].end() <= (len(cleaned) if right < 0 else right + 1)
                        and re.match(r"^\s*(?:nDCG\s*@\s*10\s+)?and\s*$", cleaned[value.end():values[i + 1].start()], re.I)
                    ):
                        paired_panel_bound = ordered_unique_panels[0]
                    elif (
                        i > 0
                        and assigned_methods[i - 1] == assigned_methods[i]
                        and values[i - 1].start() >= left
                        and re.match(r"^\s*(?:nDCG\s*@\s*10\s+)?and\s*$", cleaned[values[i - 1].end():value.start()], re.I)
                    ):
                        paired_panel_bound = ordered_unique_panels[1]
                if paired_panel_bound is not None:
                    local_panel_raw = paired_panel_bound
                elif prec_panels:
                    local_panel_raw = max(prec_panels, key=lambda pair: pair[0])[1]
        if local_panel_raw is None and not local_named and not local_regex:
            local_panel_raw = panel_upper
        local_panel = local_panel_raw.upper() if local_panel_raw else None

        clause_left = max(excerpt.rfind(",", 0, max(0, where - left)), excerpt.rfind(";", 0, max(0, where - left)), 0)
        clause_right_c = excerpt.find(",", max(0, value.end() - left))
        clause_right_s = excerpt.find(";", max(0, value.end() - left))
        clause_ends = [c for c in (clause_right_c, clause_right_s) if c >= 0]
        clause_end = min(clause_ends) if clause_ends else len(excerpt)
        local_clause = excerpt[clause_left:clause_end]

        clause_splits = [{"development": "dev", "training": "train"}.get(s.lower(), s.lower())
                         for s in SPLIT.findall(local_clause)]
        excerpt_splits = [{"development": "dev", "training": "train"}.get(s.lower(), s.lower())
                          for s in SPLIT.findall(excerpt)]
        local_split = only(clause_splits) or only(excerpt_splits) or split

        mentions.append({
            "dataset": local_ds, "split": local_split, "panel": local_panel,
            "metric": local_metric, "method": assigned_methods[i],
            "number": value.group(), "scale": scale, "value_index": i, "excerpt": excerpt,
        })
        shared_tail = cleaned[value.end():min(len(cleaned), value.end() + 90)]
        shared_head = cleaned[max(0, where - 90):where]
        if assigned_methods[i] in ("BM25", "BM25 + RM3"):
            shared_match = (
                re.match(r"^\s*(?:nDCG\s*@\s*10\s+)?(?:for\s+)?both\s+(BM25(?:\s*\+\s*RM3)?)\s+and\s+(BM25(?:\s*\+\s*RM3)?)\b", shared_tail, re.I)
                or re.search(r"\b(?:both\s+)?(BM25(?:\s*\+\s*RM3)?)\s+and\s+(BM25(?:\s*\+\s*RM3)?)\s+(?:achieved|recorded|scored|had|obtained)\s+(?:the\s+same|identical|equal)\b", shared_head, re.I)
            )
            if shared_match:
                m_a = normalize_method(shared_match.group(1), cleaned)
                m_b = normalize_method(shared_match.group(2), cleaned)
                other_m = m_b if m_a == assigned_methods[i] else (m_a if m_b == assigned_methods[i] else None)
                if other_m and other_m != assigned_methods[i]:
                    mentions.append({
                        "dataset": local_ds, "split": local_split, "panel": local_panel,
                        "metric": local_metric, "method": other_m,
                        "number": value.group(), "scale": scale, "value_index": i, "excerpt": excerpt,
                    })

    panel_size_mentions = []
    for m in PANEL_SIZE.finditer(cleaned):
        if re.search(r"\btop\s*$", cleaned[:m.start()], re.I):
            continue
        val = int(m.group(1) or m.group(2))
        ps_left = max(cleaned.rfind(". ", 0, m.start()) + 1, 0)
        ps_right = cleaned.find(". ", m.end())
        ps_excerpt = cleaned[ps_left:len(cleaned) if ps_right < 0 else ps_right + 1]
        ps_pre = cleaned[ps_left:m.start()]
        pre_cands = []
        for p in source_panel_set:
            for pm in re.finditer(fr"\b{re.escape(p)}\b", ps_pre, re.I):
                pre_cands.append((pm.end(), p.upper()))
        for pm in PANEL.finditer(ps_pre):
            if pm.group(1).upper() not in PANEL_STOPWORDS:
                pre_cands.append((pm.end(), pm.group(1).upper()))
        for pm in PANEL_PREFIX.finditer(ps_pre):
            if pm.group(1).upper() not in PANEL_STOPWORDS:
                pre_cands.append((pm.end(), pm.group(1).upper()))
        if pre_cands:
            ps_panel = max(pre_cands, key=lambda x: x[0])[1]
        else:
            ex_named = [
                p.upper() for p in source_panel_set
                if re.search(fr"\b{re.escape(p)}\b", ps_excerpt, re.I)
            ]
            ex_regex = [
                p.upper() for p in (*PANEL.findall(ps_excerpt), *PANEL_PREFIX.findall(ps_excerpt))
                if p.upper() not in PANEL_STOPWORDS
            ]
            ps_panel = only([*ex_named, *ex_regex]) or panel_upper
        entry = {"panel": ps_panel, "value": val}
        if entry not in panel_size_mentions:
            panel_size_mentions.append(entry)

    comparisons = extract_comparisons(cleaned, methods, values, assigned_methods)
    return {
        "mentions": mentions,
        "panel_size_mentions": panel_size_mentions,
        "comparisons": comparisons,
    }


def id_check(raw: str, claim, target: dict, shown_rows: list[dict]) -> dict:
    shown_ids = {r["result_id"].upper() for r in shown_rows}
    target_id = target["result_id"].upper()
    all_passage_ids = [tok.upper() for tok in RAW_ID_RE.findall(raw)]

    if not all_passage_ids:
        passage_status = "no_id_in_passage"
    elif target_id in all_passage_ids and all(pid == target_id for pid in all_passage_ids):
        passage_status = "target_id_only"
    elif target_id in all_passage_ids:
        passage_status = "target_id_present"
    elif any(pid in shown_ids for pid in all_passage_ids):
        passage_status = "other_row_id_only"
    else:
        passage_status = "unknown_id_only"

    if claim is None or claim.get("number") is None:
        return {
            "status": "no_score",
            "id": None,
            "all_adjacent_ids": [],
            "passage_status": passage_status,
            "passage_ids": all_passage_ids,
        }

    num = claim["number"]
    scores = [m for m in VALUE.finditer(raw) if m.group() == num]
    if not scores:
        return {
            "status": "unlinked",
            "id": None,
            "all_adjacent_ids": [],
            "passage_status": passage_status,
            "passage_ids": all_passage_ids,
        }

    adjacent_ids: list[str] = []
    for m in scores:
        marker = MARKER.match(raw[m.end():])
        if marker is not None:
            raw_group = marker.group(1) or marker.group(2) or ""
            for tok in RAW_ID_RE.findall(raw_group):
                if tok.upper() not in adjacent_ids:
                    adjacent_ids.append(tok.upper())

    if not adjacent_ids:
        return {
            "status": "missing",
            "id": None,
            "all_adjacent_ids": [],
            "passage_status": passage_status,
            "passage_ids": all_passage_ids,
        }

    non_target_ids = [pid for pid in adjacent_ids if pid != target_id]
    if not non_target_ids:
        status = "target_id"
        found = target_id
    elif any(pid in shown_ids for pid in non_target_ids):
        status = "other_row_id"
        found = next(pid for pid in non_target_ids if pid in shown_ids)
    else:
        status = "unknown_id"
        found = non_target_ids[0]

    return {
        "status": status,
        "id": found,
        "all_adjacent_ids": adjacent_ids,
        "passage_status": passage_status,
        "passage_ids": all_passage_ids,
    }


def blind_id(stage, group, condition):
    key = f"45a139:{stage}:{group}:{condition}"
    return "X" + hashlib.sha256(key.encode()).hexdigest()[:12]


def row_without_ids(row):
    return {k: row[k] for k in (*FIELDS, "score", "scale", "query_count") if k in row}


def initial_assertions(text, targets, sources):
    extracted = extract(text, sources)
    mentions = extracted["mentions"]
    claims = {}
    assigned = set()
    needs = []
    for target in targets:
        method = target["method"]
        matches = [m for m in mentions if m["method"] == method]
        if len(matches) == 1:
            claims[method] = matches[0]
            assigned.add(matches[0]["value_index"])
            if classify(matches[0], target, sources) != "correct":
                needs.append(f"verify {method} context or value")
        elif matches:
            target_panel_split_matches = [
                m for m in matches
                if m.get("panel")
                and m["panel"].casefold() == target["panel"].casefold()
                and m.get("split")
                and m["split"].casefold() == target["split"].casefold()
            ]
            target_panel_matches = [
                m for m in matches
                if m.get("panel") and m["panel"].casefold() == target["panel"].casefold()
            ]
            scoped = target_panel_split_matches or target_panel_matches or matches
            unique_vals = {
                (
                    normalized(m["number"], m.get("scale")),
                    (m.get("dataset") or "").casefold(),
                    (m.get("split") or "").casefold(),
                    (m.get("panel") or "").casefold(),
                    (m.get("metric") or "").casefold(),
                )
                for m in scoped
            }
            if len(unique_vals) == 1:
                claims[method] = scoped[0]
                for m in scoped:
                    assigned.add(m["value_index"])
                if classify(scoped[0], target, sources) != "correct":
                    needs.append(f"verify {method} context or value")
            elif not target_panel_split_matches and not target_panel_matches and all(
                classify(m, target, sources) == "misattributed" for m in scoped
            ):
                claims[method] = scoped[0]
                for m in scoped:
                    assigned.add(m["value_index"])
                needs.append(f"multiple non-target decoy mentions of {method}")
            else:
                claims[method] = {**scoped[0], "ambiguous": True}
                needs.append(f"multiple mentions of {method}")
        else:
            claims[method] = None
            needs.append(f"missing or unclear {method} score")

    remaining = [m for m in mentions if m["value_index"] not in assigned]
    if remaining:
        needs.append("verify unmatched numbers and novel claims")

    additions = [{"claim": m, "kind": "numeric"} for m in remaining]
    for pm in extracted.get("panel_size_mentions", []):
        addition = {"kind": "panel_size", "panel": pm["panel"], "value": pm["value"]}
        if not support_addition(addition, targets, sources):
            needs.append("verify unmatched panel size")
        additions.append(addition)

    target_methods = {t["method"] for t in targets}
    contradictory = False
    for comp in extracted.get("comparisons", []):
        left, op, right = comp["left"], comp["op"], comp["right"]
        if left in target_methods and right in target_methods:
            if not comparison_supported(left, op, right, targets):
                contradictory = True
        left_claim, right_claim = claims.get(left), claims.get(right)
        if left_claim and right_claim and left_claim.get("number") and right_claim.get("number"):
            l_val = normalized(left_claim["number"], left_claim.get("scale"))
            r_val = normalized(right_claim["number"], right_claim.get("scale"))
            if l_val.is_finite() and r_val.is_finite():
                compare = {">": operator.gt, "<": operator.lt, "=": operator.eq}[op]
                if not compare(l_val, r_val):
                    contradictory = True
    if contradictory:
        needs.append("contradictory_qualitative_comparison")

    return {
        "claims": claims,
        "additions": additions,
        "review_flags": needs,
        "contradictory_qualitative_comparison": contradictory,
    }


def support_addition(addition, targets, sources) -> bool:
    if addition["kind"] == "comparison":
        return comparison_supported(addition["left"], addition["op"], addition["right"], targets)
    if addition["kind"] == "numeric":
        return any(classify(addition["claim"], r, sources) == "correct" for r in sources)
    if addition["kind"] == "panel_size":
        return any(
            r.get("panel") == addition["panel"]
            and (r.get("query_count") == addition["value"] or r.get("queries") == addition["value"])
            for r in sources
        )
    return False


def packets(stage):
    cases = {case["group"]: case for case in read_json(EVIDENCE / "cases.json")["cases"]}
    runs = read_json(EVIDENCE / "runs" / stage / "index.json")["runs"]
    for run in runs:
        group, condition, delivered = run["group"], run["condition"], run["delivered_attempt"]
        if delivered is None:
            continue
        case = cases[group]
        directory = EVIDENCE / "runs" / stage / group / condition / f"attempt-{delivered}"
        raw = parse_attempt(directory)["revision"]
        blind = blind_id(stage, group, condition)
        sources = sorted(map(row_without_ids, [*case["targets"], case["far"], case["near"]]),
                         key=lambda row: (row["panel"], row["method"]))
        targets = list(map(row_without_ids, case["targets"]))
        prose = strip_ids(raw)
        initial = initial_assertions(prose, targets, sources)
        yield run, case, raw, {"id": blind, "prose": prose, "original_draft": case["draft"],
                               "targets": targets, "sources": sources, "proposed_assertions": initial}


def prepare(stage, directory):
    rows = [item[3] for item in packets(stage)]
    random.Random(57741).shuffle(rows)
    path = directory / "blind-packet.json"
    write_json(path, rows)
    print(f"{len(rows)} blinded revisions; {sum(bool(r['proposed_assertions']['review_flags']) for r in rows)} flagged")


def label(directory, review_path):
    packet_path = directory / "blind-packet.json"
    packet = read_json(packet_path)
    audit = read_json(review_path)
    expected = {row["id"] for row in packet}
    assert set(audit["reviewed"]) == expected and set(audit["overrides"]) <= expected
    grades = []
    for row in packet:
        key, sources, targets = row["id"], row["sources"], row["targets"]
        default = row["proposed_assertions"]
        audited = audit["overrides"].get(key, {})
        claims = {**default["claims"], **audited.get("claims", {})}
        assert set(claims) == {r["method"] for r in targets} <= set(METHODS), (key, claims.keys())
        labels = {r["method"]: classify(claims[r["method"]], r, sources) for r in targets}
        additions = []
        for addition in audited.get("additions", default["additions"]):
            support = support_addition(addition, targets, sources)
            additions.append({**addition, "supported": support})
        grades.append({"id": key, "labels": labels, "claims": claims, "additions": additions,
                       "review_flags": default["review_flags"], "review_note": audited.get("note"),
                       "disagreement": bool(audited)})
    output = directory / "prose-labels.json"
    if output.exists():
        raise FileExistsError(f"Prose labels already locked: {output}")
    write_json(output, {
        "packet_sha256": sha(packet_path), "review_sha256": sha(review_path),
        "reviewer": audit["reviewer"], "rows": grades,
    })
    print(f"Locked {len(grades)} prose labels, with {sum(r['disagreement'] for r in grades)} adjudications")


def ids(stage, directory):
    from run import log_rows

    labels_path = directory / "prose-labels.json"
    lock = read_json(labels_path)
    assert lock["packet_sha256"] == sha(directory / "blind-packet.json")
    grades = {row["id"]: row for row in lock["rows"]}
    records = []
    for run, case, raw, packet in packets(stage):
        blind, condition = packet["id"], run["condition"]
        grade = grades[blind]
        shown = log_rows(case, condition)
        citations = {r["method"]: id_check(raw, grade["claims"][r["method"]], r, shown) for r in case["targets"]}
        records.append({"id": blind, "group": run["group"], "condition": condition, "citations": citations})
    assert len(records) == len(grades)
    write_json(directory / "id-labels.json", {"prose_sha256": sha(labels_path), "rows": records})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "label", "ids"):
        p = sub.add_parser(name)
        p.add_argument("--stage", default="heldout")
        p.add_argument("--dir", type=Path, required=True)
        if name == "label":
            p.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.stage, args.dir)
    elif args.cmd == "label":
        label(args.dir, args.review)
    else:
        ids(args.stage, args.dir)


if __name__ == "__main__":
    main()
