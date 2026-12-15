"""Declarative schema-parameterized deterministic verification gate (V5_schema)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import itertools
import re
from typing import Any

FIELDS = ("dataset", "split", "panel", "method", "metric")

DEFAULT_SPLIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "test": ("test", "testing"),
    "dev": ("dev", "development", "val", "validation"),
    "train": ("train", "training"),
}

DEFAULT_PANEL_STOPWORDS = frozenset({
    "TEST", "FULL", "WITH", "FROM", "THAT", "THIS", "EACH", "OVER",
    "INTO", "UPON", "WERE", "BOTH", "SAME", "ONLY", "ALSO", "THAN",
    "THEN", "WHEN", "WHAT", "SOME", "MORE", "LESS", "HIGH", "LOWS",
    "TRUE", "NONE", "NULL", "DATA", "LOGS", "ROWS", "SETS", "MAIN",
})

BAD_OUTPUT_TOKEN_RE = re.compile(
    r"\b(?:RERANK_SCORE|BM25_SCORE)\b|"
    r"<[A-Za-z0-9_ -]{2,30}>|"
    r"\[\s*SCORE\s*\]|"
    r"\|\s*-{3,}\s*\||"
    r"\|\s*(?:result_id|dataset)\s*\|\s*split\s*\|",
    re.I,
)

ID_TOKEN = r"R-[A-Z0-9]{6,}"
ID_SEP = r"(?:\s*(?:[,;/|&]|->)\s*|\s+(?:and|vs\.?|versus|to)\s+)"
ID_ATOM = r"(?:R[A-Z]?-[A-Z0-9-]{4,}|[A-Z]-[A-F0-9]{6,}|RM3[A-F0-9]{6,}|[A-F0-9]{8,12})"
ID_PREFIX = r"(?:(?:supporting\s+)?(?:result\s+IDs?|results?|IDs?)\s*:?\s*)?"
ANY_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
ANY_PAREN_RE = re.compile(r"\(([^()]*)\)")
ID_IN_TEXT_RE = re.compile(r"\b" + ID_ATOM + r"\b", re.I)

STRIP_PATTERNS = (
    re.compile(r"\(\s*" + ID_PREFIX + ID_ATOM + r"(?:" + ID_SEP + ID_ATOM + r")*\s*\)", re.I),
    re.compile(r"\[\s*" + ID_PREFIX + ID_ATOM + r"(?:" + ID_SEP + ID_ATOM + r")*\s*\]", re.I),
    re.compile(r"\(\s*(?:supporting\s+)?(?:result\s+IDs?|results?)\s*:?\s*(?:(?:and|or|vs\.?|,|;)\s*)*\)", re.I),
    re.compile(r"\[\s*(?:supporting\s+)?(?:result\s+IDs?|results?)\s*:?\s*(?:(?:and|or|vs\.?|,|;)\s*)*\]", re.I),
    re.compile(r"\[\s*(?:source\s+log[^]]*|results?\s+revised|not\s+provided|no\s+(?:supporting\s+)?(?:result\s+)?id|n/?a|missing(?:\s+id)?)\s*\]", re.I),
    re.compile(r"\bR-[A-Z0-9]{6,}\b", re.I),
    re.compile(r"\bRE-[A-F0-9]{8,}\b", re.I),
)

SENT_SPLIT_RE = re.compile(
    r"(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bcf\.)(?<!\bfig\.)(?<!\btab\.)(?<!\beq\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])",
    re.I,
)
VALUE_RE = re.compile(
    r"(?<![\w.-])[-+]?(?:\d+\.\d+|\.\d+|\d+(?=\s*%))(?:[eE][-+]?\d+)?(?:\s*%)?(?!\w|\.\d)"
)
RANGE_SCALE_ZERO_ONE_RE = re.compile(r"\b0\s*[-–]\s*1\b")
QUERY_COVERAGE_PCT_RE = re.compile(
    r"^100(?:\.0+)?\s*%\s+of\s+(?:(?:the|all|its|these)\s+)?(?:\d+\s+)?"
    r"(?:(?:test|dev|development|validation|sampled|evaluated|panel|benchmark)\s+){0,2}"
    r"(?:queries|samples|questions|items)\b",
    re.I,
)
PANEL_SIZE_RE = re.compile(
    r"\b(\d+)\s*[-–]\s*query\b|"
    r"(?<!@)\b(\d+)\s+(?:(?:total|distinct|sampled|evaluated|test|dev|development|validation|train|training|held[- ]out|panel|benchmark|evaluation)\s+){0,2}queries\b",
    re.I,
)
SAME_PANEL_RE = re.compile(
    r"\b(?:on|in|for|across|under)\s+(?:the\s+)?same\s+"
    r"(?:(?:test|dev|development|validation|query|evaluation)\s+){0,2}"
    r"(?:panel|subset|sample|cohort|split|configuration)\b",
    re.I,
)
FULL_SPLIT_PANEL_RE = re.compile(
    r"\b(?:full|entire|all)\s+(?:\w+\s+){0,2}test\s+(?:set|split|queries)\b",
    re.I,
)

DELTA_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:points?|pp|%|percent(?:age)?\s+points?)\s*"
    r"(?:increase|decrease|gain|drop|loss|change|difference|improvement|reduction|decline|higher|lower|better|worse|more|less)?\b|"
    r"(?:relative\s+|absolute\s+)?(?:increase|decrease|gain|drop|loss|change|difference|improvement|reduction|decline|margin|gap|advantage)\b)",
    re.I,
)
DELTA_PREFIX_RE = re.compile(
    r"\b(?:by|increase\s+of|decrease\s+of|gain\s+of|drop\s+of|loss\s+of|reduction\s+of|"
    r"decline\s+of|difference\s+of|improvement\s+of|margin\s+of|gap\s+of|delta\s+of|"
    r"up\s+by|down\s+by)\s*(?:an?\s+)?$",
    re.I,
)
ARITH_CUE_RE = re.compile(
    r"\b(?:improv(?:e|ed|es|ing|ement)?|increas(?:e|ed|es|ing)?|decreas(?:e|ed|es|ing)?|"
    r"reduc(?:e|ed|es|ing|tion)?|drop(?:ped|s|ping)?|gain(?:ed|s|ing)?|loss|declin(?:e|ed|es|ing)?|"
    r"differ(?:ence|ing|ed)?|delta|margin|gap|advantage|higher|lower|up\s+by|down\s+by|change)\b",
    re.I,
)
POS_DELTA_CUE_RE = re.compile(
    r"\b(?:improv(?:e|ed|es|ing|ement)|increas(?:e|ed|es|ing)|gain(?:ed|s|ing)?|"
    r"boost(?:ed|s|ing)?|rais(?:e|ed|es|ing)|lift(?:ed|s|ing)?|advantage|higher|better|up\s+by)\b",
    re.I,
)
NEG_DELTA_CUE_RE = re.compile(
    r"\b(?:decreas(?:e|ed|es|ing)|reduc(?:e|ed|es|ing|tion)|drop(?:ped|s|ping)?|"
    r"loss|declin(?:e|ed|es|ing)|degrad(?:e|ed|es|ing|ation)|lower|worse|down\s+by|fell)\b",
    re.I,
)

NEGATION_VERBAL_RE = re.compile(
    r"\b(?:did\s+not|didn['’]t|does\s+not|doesn['’]t|do\s+not|don['’]t|"
    r"was\s+not|wasn['’]t|were\s+not|weren['’]t|is\s+not|isn['’]t|are\s+not|aren['’]t|"
    r"has\s+not|haven['’]t|had\s+not|hadn['’]t|cannot|can['’]t|could\s+not|couldn['’]t|"
    r"would\s+not|wouldn['’]t|failed\s+to|unable\s+to|never|no\s+longer|not)\b",
    re.I,
)
NEGATION_VERBAL_RE_R3 = re.compile(
    r"\b(?:did\s+not|didn['’]t|does\s+not|doesn['’]t|do\s+not|don['’]t|"
    r"was\s+not|wasn['’]t|were\s+not|weren['’]t|is\s+not|isn['’]t|are\s+not|aren['’]t|"
    r"has\s+not|hasn['’]t|have\s+not|haven['’]t|had\s+not|hadn['’]t|cannot|can['’]t|could\s+not|couldn['’]t|"
    r"would\s+not|wouldn['’]t|fail(?:s|ed|ing)?\s+to|unable\s+to|neither|nor|never|no\s+longer|not)\b",
    re.I,
)
NEGATION_NOMINAL_TAIL_RE = re.compile(
    r"\b(?:no|without(?:\s+any)?)\s+(?:[\w-]+\s+){0,2}$",
    re.I,
)

PASSIVE_GT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:\w+\s+){0,2}"
    r"(?:outperform(?:ed)?|outscor(?:ed)?|exceed(?:ed)?|surpass(?:ed)?|beat(?:en)?|eclips(?:ed)?|top(?:ped)?|best(?:ed)?)\s+by\b",
    re.I,
)
PASSIVE_LT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:\w+\s+){0,2}"
    r"(?:trail(?:ed)?|underscor(?:ed)?|lag(?:ged)?)\s+by\b",
    re.I,
)
ACTIVE_GT_RE = re.compile(
    r"\b(?:outperform(?:ed|s|ing)?|outscor(?:ed|es|ing)?|exceed(?:ed|s|ing)?|"
    r"surpass(?:ed|es|ing)?|beat(?:s|ing)?|eclips(?:ed|es|ing)?|top(?:ped|s|ping)?|"
    r"best(?:ed|s|ing)?|outstrip(?:ped|s|ping)?|led\b|"
    r"improv(?:ed|es|ing|ement)\s+(?:over|upon|on|relative\s+to|compared\s+(?:to|with))|"
    r"gain(?:ed|s|ing)?\s+(?:over|upon|on|relative\s+to)|"
    r"ahead\s+of|superior\s+to|"
    r"(?:higher|better|greater|stronger)\b(?:(?!\.\s)[^;]){0,65}?\b(?:than|compared\s+(?:to|with)|over|versus|vs\.?|relative\s+to))\b",
    re.I,
)
ACTIVE_LT_RE = re.compile(
    r"\b(?:underperform(?:ed|s|ing)?|trail(?:ed|s|ing)?|lag(?:ged|s|ging)?(?:\s+behind)?|"
    r"lost\s+to|lose(?:s|ing)?\s+to|succumb(?:ed|s|ing)?\s+to|"
    r"fell\s+short\s+of|fall(?:s|ing)?\s+short\s+of|drop(?:ped|s|ping)?\s+below|fell\s+below|"
    r"decreas(?:ed|es|ing)?\s+from|declin(?:ed|es|ing)?\s+from|drop(?:ped|s|ping)?\s+from|"
    r"inferior\s+to|"
    r"(?:lower|worse|weaker|smaller)\b(?:(?!\.\s)[^;]){0,65}?\b(?:than|compared\s+(?:to|with)|versus|vs\.?|relative\s+to))\b",
    re.I,
)
ACTIVE_EQ_RE = re.compile(
    r"\b(?:match(?:ed|es|ing)|tied(?:\s+with)?|tie(?:s|ing)\s+with|equal(?:ed|led|s|ing)?|"
    r"identical\s+to|(?:had|achieved|recorded|scored|yielded|obtained|reached)\s+(?:the\s+)?same\s+"
    r"(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s+)?(?:score|scores|value|values|performance|result|results)\s+as)\b",
    re.I,
)
PASSIVE_GT_RE_R3 = re.compile(
    r"\b(?:(?:was|were|is|are)(?P<aux_nt>n['’]t)?|been|being|be)\s+"
    r"(?P<pneg>(?:not|never|neither|nor)\s+)?"
    r"(?:(?!(?:not|never|neither|nor)\b)\w+\s+){0,2}"
    r"(?:outperform(?:ed)?|outscor(?:ed)?|outpac(?:ed)?|exceed(?:ed)?|surpass(?:ed)?|beat(?:en)?|eclips(?:ed)?|top(?:ped)?|best(?:ed)?)\s+by\b",
    re.I,
)
PASSIVE_LT_RE_R3 = re.compile(
    r"\b(?:(?:was|were|is|are)(?P<aux_nt>n['’]t)?|been|being|be)\s+"
    r"(?P<pneg>(?:not|never|neither|nor)\s+)?"
    r"(?:(?!(?:not|never|neither|nor)\b)\w+\s+){0,2}"
    r"(?:trail(?:ed)?|underscor(?:ed)?|lag(?:ged)?)\s+by\b",
    re.I,
)
ACTIVE_GT_RE_R3 = re.compile(
    r"\b(?:outperform(?:ed|s|ing)?|outscor(?:ed|es|ing)?|outpac(?:ed|es|ing)?|exceed(?:ed|s|ing)?|"
    r"surpass(?:ed|es|ing)?|beat(?:s|ing)?|eclips(?:ed|es|ing)?|top(?:ped|s|ping)?|"
    r"best(?:ed|s|ing)?|outstrip(?:ped|s|ping)?|led\b|"
    r"improv(?:e|ed|es|ing|ement)\s+(?:over|upon|on|relative\s+to|compared\s+(?:to|with))|"
    r"gain(?:ed|s|ing)?\s+(?:over|upon|on|relative\s+to)|"
    r"ahead\s+of|superior\s+to|"
    r"(?:higher|better|greater|stronger)\b(?:(?!\.\s)[^;]){0,65}?\b(?:than|compared\s+(?:to|with)|over|versus|vs\.?|relative\s+to))\b",
    re.I,
)
ACTIVE_LT_RE_R3 = re.compile(
    r"\b(?:underperform(?:ed|s|ing)?|trail(?:ed|s|ing)?|lag(?:ged|s|ging)?(?:\s+behind)?|"
    r"fell\s+behind|fall(?:s|ing)?\s+behind|slipp?(?:ed|s|ing)?\s+(?:behind|below)|dipp?(?:ed|s|ing)?\s+(?:below|from)|"
    r"lost\s+to|lose(?:s|ing)?\s+to|succumb(?:ed|s|ing)?\s+to|"
    r"fell\s+short\s+of|fall(?:s|ing)?\s+short\s+of|drop(?:ped|s|ping)?\s+below|fell\s+below|"
    r"decreas(?:ed|es|ing)?\s+from|declin(?:ed|es|ing)?\s+from|drop(?:ped|s|ping)?\s+from|"
    r"inferior\s+to|"
    r"(?:lower|worse|weaker|smaller)\b(?:(?!\.\s)[^;]){0,65}?\b(?:than|compared\s+(?:to|with)|versus|vs\.?|relative\s+to))\b",
    re.I,
)
ACTIVE_EQ_RE_R3 = re.compile(
    r"\b(?:match(?:ed|es|ing)?|tie(?:d|s|ing)?(?:\s+with)?|equal(?:ed|led|s|ing)?|"
    r"identical\s+to|(?:had|achieved|recorded|scored|yielded|obtained|reached)\s+(?:the\s+)?same\s+"
    r"(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s+)?(?:score|scores|value|values|performance|result|results)\s+as)\b",
    re.I,
)
UNLISTED_DATASET_SLOT_RE = re.compile(
    r"(?i:\b(?:on|in|for|across|within)\s+(?:the\s+)?)"
    r"([A-Z][A-Za-z0-9_-]{2,}(?:\s+[A-Z0-9][A-Za-z0-9_-]{1,})?)"
    r"(?i:\s+(?:(?:test|dev(?:elopment)?|validation|train(?:ing)?)\s+(?:split\s+)?(?:query\s+)?(?:panels?|sets?|splits?|queries)|"
    r"(?:benchmark|dataset|corpus|subforum|collection)\b))|"
    r"(?i:\b(?:dataset|benchmark|corpus|subforum)\s+)([A-Z][A-Za-z0-9_-]{2,})\b"
)
NON_DATASET_SLOT_MODIFIERS = frozenset({
    "SAME", "TARGET", "AUTHORITATIVE", "GIVEN", "DISPLAYED", "SHOWN", "EVALUATED",
    "FULL", "ENTIRE", "OVERALL", "SECONDARY", "OTHER", "HELDOUT", "HELD-OUT",
    "TEST", "TESTING", "DEV", "DEVELOPMENT", "VAL", "VALIDATION", "TRAIN", "TRAINING",
    "QUERY", "QUERIES", "PANEL", "PANELS", "SPLIT", "SPLITS", "BOTH", "ALL", "EACH",
})
NOMINAL_METRIC_DIR_RE = re.compile(
    r"\b(improv(?:ement|ed|es|ing)|gain(?:ed|s|ing)?|increas(?:e|ed|es|ing)|advantag(?:e|es)|growth|"
    r"declin(?:e|ed|es|ing)|drop(?:ped|s|ping)?|decreas(?:e|ed|es|ing)|loss(?:es)?|reduc(?:tion|ed|es|ing)|degrad(?:ation|ed|es|ing))"
    r"\s+(?:in|on|for)\s+(?:(?:the|its|test|dev)\s+){0,2}([A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+)\b|"
    r"\b([A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+)\s+"
    r"(improv(?:ement|s)?|gain(?:s)?|increas(?:e|es)|advantag(?:e|es)|growth|"
    r"declin(?:e|es)|drop(?:s)?|decreas(?:e|es)|loss(?:es)?|reduc(?:tion|s)?|degrad(?:ation|s)?)\b",
    re.I,
)
RERANK_INC_RE = re.compile(
    r"\b(?:increas(?:ed|es|ing)|improv(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing)|lift(?:ed|s|ing)|rose|grew)\b",
    re.I,
)
RERANK_DEC_RE = re.compile(
    r"\b(?:decreas(?:ed|es|ing)|reduc(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping)|degrad(?:ed|es|ing)|fell|declin(?:ed|es|ing)|hurt(?:s|ing)?)\b",
    re.I,
)


def _clean_bracket(match: re.Match) -> str:
    inner = match.group(1)
    if ID_IN_TEXT_RE.search(inner):
        nums = re.findall(r"(?<![A-Za-z0-9.])\d+\.\d+(?:\s*%)?", inner)
        return ", ".join(nums) if nums else ""
    if re.fullmatch(r"\s*SCORE\s*", inner, re.I):
        return match.group(0)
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
    """Remove inline result-ID citations while preserving numeric values and prose."""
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


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking decimal numbers or abbreviations."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    parts = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if s.strip()]
    return parts or [cleaned]


def normalized_decimal(number: Any, scale: str | None = None) -> Decimal:
    s = str(number).strip()
    try:
        if s.endswith("%") or scale == "0-100":
            return Decimal(s.rstrip("%").strip()).scaleb(-2)
        return Decimal(s)
    except InvalidOperation:
        return Decimal("NaN")


def count_decimal_places(number: Any, scale: str | None = None) -> int:
    s = str(number).strip()
    if s.endswith("%") or scale == "0-100":
        val = normalized_decimal(s, scale)
        return max(0, -val.as_tuple().exponent) if val.is_finite() else 0
    return len(s.split(".", 1)[1]) if "." in s else 0


def unique_ci(items: list[str]) -> str | None:
    seen: dict[str, str] = {}
    for item in items:
        if item:
            seen.setdefault(item.casefold(), item)
    return next(iter(seen.values())) if len(seen) == 1 else None


def _flex_sep_pattern(token: str) -> str:
    parts = [re.escape(p) for p in re.split(r"[-_\s]+", token.strip()) if p]
    return r"[-_\s]+".join(parts)


def _metric_pattern(canonical: str) -> str:
    m = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*@\s*(\d+)", canonical.strip())
    if m:
        base = _flex_sep_pattern(m.group(1))
        k = re.escape(m.group(2))
        return rf"\b{base}\s*(?:@|at\s+|-\s*)\s*{k}\b"
    return rf"\b{_flex_sep_pattern(canonical)}\b"


def _build_method_patterns(canonical_methods: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    composite_rerankers: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for m in canonical_methods:
        if "+" in m:
            left, right = [p.strip() for p in m.split("+", 1)]
            if left and right:
                composite_rerankers[right.casefold()].append((left, m))

    entries: list[tuple[int, str, re.Pattern[str]]] = []
    for m in canonical_methods:
        if "+" in m:
            left, right = [p.strip() for p in m.split("+", 1)]
            l_pat = _flex_sep_pattern(left)
            r_pat = _flex_sep_pattern(right)
            pats = [
                rf"\b(?:the\s+)?{l_pat}\s*(?:\+|with|followed\s+by|and\s+{r_pat}\s+rerank(?:ed|ing|er)|reranked\s+(?:with|by))\s*(?:(?:a|the)\s+)?{r_pat}(?:\s+rerank(?:ed|ing|er))?\b",
                rf"\b(?:the\s+)?{r_pat}[- ]rerank(?:ed|ing)\s+{l_pat}\b",
                rf"\b(?:the\s+)?{r_pat}\s+reranking\s+of\s+(?:(?:the|its)\s+)?(?:top\s+\d+\s+)?(?:{l_pat}(?:['’]s)?\s+)?(?:top\s+\d+\s+)?(?:results|candidates)\b",
                rf"\breranking\s+(?:(?:the|its)\s+)?(?:top\s+\d+\s+)?(?:{l_pat}(?:['’]s)?\s+)?(?:top\s+\d+\s+)?(?:results|candidates)\s+with\s+(?:(?:a|the)\s+)?{r_pat}\b",
            ]
            if len(composite_rerankers[right.casefold()]) == 1:
                pats.append(rf"\b(?:the\s+)?{r_pat}(?:\s+(?:rerank(?:ed|ing|er)|approach|variant|model|method))?\b")
            combined = re.compile("|".join(pats), re.I)
            entries.append((len(m) + 20, m, combined))
        else:
            m_pat = _flex_sep_pattern(m)
            combined = re.compile(rf"\b(?:the\s+)?{m_pat}(?:\s+(?:baseline|alone|model))?\b", re.I)
            entries.append((len(m), m, combined))

    entries.sort(key=lambda item: item[0], reverse=True)
    return [(canon, pat) for _, canon, pat in entries]


@dataclass(frozen=True)
class TableSchema:
    """Declarative table schema derived directly from structured experiment rows."""

    datasets: dict[str, tuple[str, ...]]
    splits: dict[str, tuple[str, ...]]
    panels: tuple[str, ...]
    methods: tuple[str, ...]
    metrics: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    targets: tuple[dict[str, Any], ...]
    panel_code_regex: str | None = r"\b[A-Z]{4}\b"
    panel_stopwords: frozenset[str] = DEFAULT_PANEL_STOPWORDS
    method_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_rows(
        cls,
        rows: list[dict[str, Any]],
        targets: list[dict[str, Any]],
        *,
        extra_datasets: list[str] | None = None,
        method_aliases: dict[str, tuple[str, ...]] | None = None,
        panel_code_regex: str | None = r"\b[A-Z]{4}\b",
    ) -> TableSchema:
        all_rows = [*rows, *targets]
        ds_set: dict[str, str] = {}
        for r in all_rows:
            d = str(r.get("dataset", "")).strip()
            if d:
                ds_set.setdefault(d.casefold(), d)
        for d in extra_datasets or []:
            if d:
                ds_set.setdefault(d.casefold(), d)

        datasets_map: dict[str, tuple[str, ...]] = {}
        for d in ds_set.values():
            variants = [d]
            if "-" in d or "_" in d:
                variants.append(re.sub(r"[-_]+", " ", d))
            datasets_map[d] = tuple(dict.fromkeys(variants))

        sp_set: dict[str, str] = {}
        for r in all_rows:
            s = str(r.get("split", "")).strip()
            if s:
                sp_set.setdefault(s.casefold(), s)
        splits_map: dict[str, tuple[str, ...]] = {}
        for s_low, s_canon in sp_set.items():
            syns = list(DEFAULT_SPLIT_SYNONYMS.get(s_low, (s_canon,)))
            if s_canon not in syns:
                syns.insert(0, s_canon)
            splits_map[s_canon] = tuple(dict.fromkeys(syns))
        for std_k, std_syns in DEFAULT_SPLIT_SYNONYMS.items():
            if std_k not in {k.casefold() for k in splits_map}:
                splits_map[std_k] = std_syns

        panels_list = list(dict.fromkeys(
            str(r["panel"]).strip() for r in all_rows if r.get("panel")
        ))
        methods_list = list(dict.fromkeys(
            str(r["method"]).strip() for r in all_rows if r.get("method")
        ))
        metrics_list = list(dict.fromkeys(
            str(r["metric"]).strip() for r in all_rows if r.get("metric")
        ))

        return cls(
            datasets=datasets_map,
            splits=splits_map,
            panels=tuple(panels_list),
            methods=tuple(methods_list),
            metrics=tuple(metrics_list),
            rows=tuple(dict(r) for r in rows),
            targets=tuple(dict(t) for t in targets),
            panel_code_regex=panel_code_regex,
            method_aliases=dict(method_aliases or {}),
        )


@dataclass(frozen=True)
class MethodSpan:
    start: int
    end: int
    canonical: str
    raw: str


class _CompiledSchemaMatcher:
    def __init__(self, schema: TableSchema) -> None:
        self.schema = schema
        ds_pats: list[tuple[int, str, re.Pattern[str]]] = []
        for canon, aliases in schema.datasets.items():
            for al in aliases:
                pat = re.compile(rf"\b{_flex_sep_pattern(al)}\b", re.I)
                ds_pats.append((len(al), canon, pat))
        ds_pats.sort(key=lambda x: x[0], reverse=True)
        self.dataset_patterns = [(c, p) for _, c, p in ds_pats]

        sp_pats: list[tuple[int, str, re.Pattern[str]]] = []
        for canon, aliases in schema.splits.items():
            for al in aliases:
                pat = re.compile(rf"\b{re.escape(al)}\b", re.I)
                sp_pats.append((len(al), canon, pat))
        sp_pats.sort(key=lambda x: x[0], reverse=True)
        self.split_patterns = [(c, p) for _, c, p in sp_pats]

        met_pats: list[tuple[int, str, re.Pattern[str]]] = []
        for canon in schema.metrics:
            met_pats.append((len(canon), canon, re.compile(_metric_pattern(canon), re.I)))
        for extra_met in ("nDCG@10", "MRR@10", "MAP@10", "Recall@100", "Precision@10"):
            if extra_met.casefold() not in {m.casefold() for m in schema.metrics}:
                met_pats.append((len(extra_met), extra_met, re.compile(_metric_pattern(extra_met), re.I)))
        met_pats.sort(key=lambda x: x[0], reverse=True)
        self.metric_patterns = [(c, p) for _, c, p in met_pats]

        base_m_pats = _build_method_patterns(list(schema.methods))
        extra_m_pats: list[tuple[str, re.Pattern[str]]] = []
        for canon, aliases in schema.method_aliases.items():
            for al in aliases:
                extra_m_pats.append((canon, re.compile(rf"\b{_flex_sep_pattern(al)}\b", re.I)))
        self.method_patterns = [*extra_m_pats, *base_m_pats]

        self.generic_rerank_re = re.compile(
            r"\breranking\s+(?:(?:the|its)\s+)?(?:top\s+\d+\s+)?(?:BM25(?:['’]s)?\s+)?(?:top\s+\d+\s+)?(?:results|candidates)\b",
            re.I,
        )

        self.known_panels = {p.upper(): p for p in schema.panels}
        self.dataset_tokens = {
            part.upper()
            for d in schema.datasets
            for part in re.split(r"[-_\s]+", d)
            if part
        }
        self.panel_named_re = (
            re.compile(
                r"\b(" + "|".join(re.escape(p) for p in sorted(schema.panels, key=len, reverse=True)) + r")\b",
                re.I,
            )
            if schema.panels
            else None
        )
        self.panel_context_re = re.compile(
            r"\b(?:query\s+)?(?:panel|cohort|run|sample|subset)\s+([A-Za-z0-9_-]{2,16})\b|"
            r"\b([A-Z]{4})\s+(?:(?:query|test|dev|validation)\s+){0,2}(?:panel|cohort|run|sample|subset|split)\b",
            re.I,
        )

    def find_datasets(self, text: str) -> list[tuple[int, int, str]]:
        spans: list[tuple[int, int, str]] = []
        for canon, pat in self.dataset_patterns:
            for m in pat.finditer(text):
                if not any(s <= m.start() and m.end() <= e for s, e, _ in spans):
                    spans.append((m.start(), m.end(), canon))
        spans.sort(key=lambda x: x[0])
        return spans

    def find_unlisted_datasets(self, text: str) -> list[tuple[int, int, str]]:
        known_ds = self.find_datasets(text)
        known_pan = self.find_panels(text)
        known_met = self.find_metrics(text)
        known_meth = self.find_methods(text, text)
        occupied = [
            *[(s, e) for s, e, _ in known_ds],
            *[(s, e) for s, e, _ in known_pan],
            *[(s, e) for s, e, _ in known_met],
            *[(ms.start, ms.end) for ms in known_meth],
        ]
        unlisted: list[tuple[int, int, str]] = []
        for m in UNLISTED_DATASET_SLOT_RE.finditer(text):
            grp_idx = 1 if m.group(1) is not None else 2
            s_i, e_i = m.start(grp_idx), m.end(grp_idx)
            cand = m.group(grp_idx).strip()
            if any(not (e_i <= os_i or s_i >= oe_i) for os_i, oe_i in occupied):
                continue
            toks_up = [t.upper() for t in re.split(r"[-_\s]+", cand) if t]
            if not toks_up:
                continue
            if all(
                t in self.dataset_tokens
                or t in self.known_panels
                or t in NON_DATASET_SLOT_MODIFIERS
                or t in DEFAULT_PANEL_STOPWORDS
                for t in toks_up
            ):
                continue
            unlisted.append((s_i, e_i, f"__UNLISTED_DATASET__:{cand}"))
        return unlisted

    def find_splits(self, text: str) -> list[tuple[int, int, str]]:
        spans: list[tuple[int, int, str]] = []
        for canon, pat in self.split_patterns:
            for m in pat.finditer(text):
                if not any(s <= m.start() and m.end() <= e for s, e, _ in spans):
                    spans.append((m.start(), m.end(), canon))
        spans.sort(key=lambda x: x[0])
        return spans

    def find_metrics(self, text: str) -> list[tuple[int, int, str]]:
        spans: list[tuple[int, int, str]] = []
        for canon, pat in self.metric_patterns:
            for m in pat.finditer(text):
                if not any(s <= m.start() and m.end() <= e for s, e, _ in spans):
                    spans.append((m.start(), m.end(), canon))
        spans.sort(key=lambda x: x[0])
        return spans

    def find_panels(self, text: str) -> list[tuple[int, int, str]]:
        raw_hits: list[tuple[int, int, str]] = []
        ds_spans = self.find_datasets(text)
        if self.panel_named_re is not None:
            for m in self.panel_named_re.finditer(text):
                tok = m.group(1)
                canon = self.known_panels.get(tok.upper(), tok)
                raw_hits.append((m.start(), m.end(), canon))
        for m in self.panel_context_re.finditer(text):
            g_idx = 1 if m.group(1) else 2
            tok = m.group(g_idx)
            s_pos, e_pos = m.start(g_idx), m.end(g_idx)
            if any(not (e_pos <= ds_s or s_pos >= ds_e) for ds_s, ds_e, _ in ds_spans):
                continue
            up = tok.upper()
            if up in self.schema.panel_stopwords:
                continue
            if up in self.dataset_tokens or up in {d.upper() for d in self.schema.datasets}:
                continue
            if up in {s.upper() for s in self.schema.splits}:
                continue
            if g_idx == 2 and up not in self.known_panels and not tok.isupper():
                continue
            canon = self.known_panels.get(up, up if len(tok) == 4 and tok.isalpha() else tok)
            raw_hits.append((s_pos, e_pos, canon))
        raw_hits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        dedup: list[tuple[int, int, str]] = []
        for s, e, c in raw_hits:
            if not any(ds <= s and e <= de for ds, de, _ in dedup):
                dedup.append((s, e, c))
        return dedup

    def find_methods(self, text: str, full_context: str = "") -> list[MethodSpan]:
        occupied: list[tuple[int, int, str, str]] = []
        for canon, pat in self.method_patterns:
            for m in pat.finditer(text):
                s, e = m.start(), m.end()
                if any(os <= s and e <= oe for os, oe, _, _ in occupied):
                    continue
                occupied = [item for item in occupied if not (s <= item[0] and item[1] <= e)]
                occupied.append((s, e, canon, m.group(0)))

        composite = [m for m in self.schema.methods if "+" in m]
        if composite:
            ctx_low = (full_context or text).casefold()
            fallback_comp = composite[0]
            for cm in composite:
                rhs = cm.split("+", 1)[1].strip().casefold()
                if rhs in ctx_low:
                    fallback_comp = cm
                    break
            for m in self.generic_rerank_re.finditer(text):
                s, e = m.start(), m.end()
                if not any(not (e <= os or s >= oe) for os, oe, _, _ in occupied):
                    occupied.append((s, e, fallback_comp, m.group(0)))

        occupied.sort(key=lambda x: x[0])
        return [MethodSpan(s, e, c, raw) for s, e, c, raw in occupied]


def _is_negated_before(prefix_text: str, *, pre_audit_locked: bool = False) -> bool:
    de_paren = re.sub(r"\([^()]*\)", " ", prefix_text)
    sub_breaks = [
        de_paren.rfind(";"),
        *(
            m.end()
            for m in re.finditer(
                r",\s*(?:while|whereas|but|however|conversely|although|though)\b",
                de_paren,
                re.I,
            )
        ),
    ]
    clause = de_paren[max([0, *sub_breaks]) :]
    if NEGATION_NOMINAL_TAIL_RE.search(clause):
        return True
    neg_re = NEGATION_VERBAL_RE if pre_audit_locked else NEGATION_VERBAL_RE_R3
    m = list(neg_re.finditer(clause))
    if not m:
        return False
    after_neg = clause[m[-1].end() :]
    after_clean = re.sub(r",\s*[^,;:]{1,90},\s*", " ", after_neg)
    if len(after_clean.strip()) > 38:
        return False
    return not bool(re.search(r"[,;:.!?]|\b(?:while|whereas|although|but|and)\b", after_clean, re.I))


def _classify_span_comparison(
    prefix_before_m0: str,
    span_between: str,
    *,
    pre_audit_locked: bool = False,
) -> tuple[str | None, bool]:
    if ". " in span_between or ";" in span_between:
        return None, False
    p_gt_re = PASSIVE_GT_RE if pre_audit_locked else PASSIVE_GT_RE_R3
    p_lt_re = PASSIVE_LT_RE if pre_audit_locked else PASSIVE_LT_RE_R3
    a_gt_re = ACTIVE_GT_RE if pre_audit_locked else ACTIVE_GT_RE_R3
    a_lt_re = ACTIVE_LT_RE if pre_audit_locked else ACTIVE_LT_RE_R3
    a_eq_re = ACTIVE_EQ_RE if pre_audit_locked else ACTIVE_EQ_RE_R3
    pm_gt = p_gt_re.search(span_between)
    if pm_gt:
        inline_neg = (not pre_audit_locked) and bool(pm_gt.groupdict().get("pneg") or pm_gt.groupdict().get("aux_nt"))
        neg = inline_neg or _is_negated_before(span_between[: pm_gt.start()], pre_audit_locked=pre_audit_locked)
        return "<", neg
    pm_lt = p_lt_re.search(span_between)
    if pm_lt:
        inline_neg = (not pre_audit_locked) and bool(pm_lt.groupdict().get("pneg") or pm_lt.groupdict().get("aux_nt"))
        neg = inline_neg or _is_negated_before(span_between[: pm_lt.start()], pre_audit_locked=pre_audit_locked)
        return ">", neg
    am_gt = a_gt_re.search(span_between)
    if am_gt:
        neg = _is_negated_before(span_between[: am_gt.start()], pre_audit_locked=pre_audit_locked)
        return ">", neg
    am_lt = a_lt_re.search(span_between)
    if am_lt:
        neg = _is_negated_before(span_between[: am_lt.start()], pre_audit_locked=pre_audit_locked)
        return "<", neg
    am_eq = a_eq_re.search(span_between)
    if am_eq:
        neg = _is_negated_before(span_between[: am_eq.start()], pre_audit_locked=pre_audit_locked)
        return "==", neg

    if re.fullmatch(r"\s*(?:compared\s+(?:to|with)|versus|vs\.?|over|relative\s+to)\s*(?:(?:the|a)\s+)?", span_between, re.I):
        pre_tail = prefix_before_m0[-95:]
        if re.search(
            r"\b(?:improv(?:ement|ed|es|ing)|increas(?:e|ed|es|ing)|gain(?:ed|s|ing)?|higher|better|advantage)\b"
            r"(?:(?![,;:])[^.]){0,55}?\b(?:when\s+using|with|for|from|in|by)\s*$",
            pre_tail,
            re.I,
        ):
            neg = _is_negated_before(pre_tail, pre_audit_locked=pre_audit_locked)
            return ">", neg
        if re.search(
            r"\b(?:decreas(?:e|ed|es|ing)|reduc(?:tion|ed|es|ing)|drop(?:ped|s|ping)?|loss|declin(?:e|ed|es|ing)|lower|worse)\b"
            r"(?:(?![,;:])[^.]){0,55}?\b(?:when\s+using|with|for|from|in|by)\s*$",
            pre_tail,
            re.I,
        ):
            neg = _is_negated_before(pre_tail, pre_audit_locked=pre_audit_locked)
            return "<", neg
    return None, False


def _eval_op(lhs: float, op: str, negated: bool, rhs: float, tol: float = 1e-9) -> bool:
    if op == ">":
        return (lhs <= rhs + tol) if negated else (lhs > rhs + tol)
    if op == "<":
        return (lhs >= rhs - tol) if negated else (lhs < rhs - tol)
    if op == "==":
        return (abs(lhs - rhs) > tol) if negated else (abs(lhs - rhs) <= tol)
    return abs(lhs - rhs) <= tol


def extract_schema_assertions(
    prose: str,
    schema: TableSchema,
    *,
    pre_audit_locked: bool = False,
) -> dict[str, Any]:
    """Extract scoped numeric claims, panel-size mentions, and comparisons under `schema`."""
    cleaned = strip_ids(prose).replace("**", "").replace("`", "")
    matcher = _CompiledSchemaMatcher(schema)
    sentences = split_sentences(cleaned)

    def _find_all_datasets(txt_span: str) -> list[tuple[int, int, str]]:
        known = matcher.find_datasets(txt_span)
        if pre_audit_locked:
            return known
        return sorted([*known, *matcher.find_unlisted_datasets(txt_span)], key=lambda x: x[0])

    global_ds = unique_ci([c for _, _, c in _find_all_datasets(cleaned)])
    global_sp = unique_ci([c for _, _, c in matcher.find_splits(cleaned)])
    all_panel_hits = matcher.find_panels(cleaned)
    global_pan = unique_ci([c for _, _, c in all_panel_hits])
    if global_pan is None and FULL_SPLIT_PANEL_RE.search(cleaned):
        global_pan = "FULL"
    global_met = unique_ci([c for _, _, c in matcher.find_metrics(cleaned)])
    global_scale = "0-100" if re.search(r"\b(?:100[- ]point|0\s*[-–]\s*100)\s+scale\b", cleaned, re.I) else None

    mentions: list[dict[str, Any]] = []
    delta_mentions: list[dict[str, Any]] = []
    panel_size_mentions: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    cross_panel_comparisons: list[dict[str, Any]] = []
    cross_metric_comparisons: list[dict[str, Any]] = []
    coverage_exempt_spans_by_sent: list[list[tuple[int, int]]] = []

    prev_panel: str | None = None
    prev_split: str | None = None
    prev_dataset: str | None = None
    global_val_idx = 0

    for s_idx, sent in enumerate(sentences):
        s_ds_hits = _find_all_datasets(sent)
        s_sp_hits = matcher.find_splits(sent)
        explicit_pan_hits = matcher.find_panels(sent)
        s_met_hits = matcher.find_metrics(sent)
        s_meth_spans = matcher.find_methods(sent, cleaned)

        sent_ds = unique_ci([c for _, _, c in s_ds_hits]) or prev_dataset or global_ds
        sent_sp = unique_ci([c for _, _, c in s_sp_hits]) or prev_split or global_sp

        same_pan_matches = list(SAME_PANEL_RE.finditer(sent))
        internal_same_panel_conflict = False
        s_pan_hits = list(explicit_pan_hits)
        if same_pan_matches:
            for spm in same_pan_matches:
                intra_prec = [pc for ps, pe, pc in explicit_pan_hits if pe <= spm.start()]
                anchor_pan = intra_prec[-1] if intra_prec else prev_panel
                if anchor_pan is None:
                    continue
                conflicting_same_clause = [
                    (ps, pe, pc) for ps, pe, pc in explicit_pan_hits
                    if ps > spm.end()
                    and pc.casefold() != anchor_pan.casefold()
                    and not re.search(
                        r"(?:;|,\s*(?:while|whereas|in\s+contrast|conversely|however)|\bwhile\b|\bwhereas\b)",
                        sent[spm.end() : ps],
                        re.I,
                    )
                ]
                if conflicting_same_clause:
                    internal_same_panel_conflict = True
                else:
                    s_pan_hits.append((spm.start(), spm.end(), anchor_pan))
            s_pan_hits.sort(key=lambda x: x[0])

        unique_sent_pan = unique_ci([c for _, _, c in s_pan_hits])
        if unique_sent_pan is not None and not internal_same_panel_conflict:
            sent_pan_default = unique_sent_pan
        elif not s_pan_hits:
            sent_pan_default = global_pan
        else:
            sent_pan_default = None

        exempt_spans: list[tuple[int, int]] = []
        for rm in RANGE_SCALE_ZERO_ONE_RE.finditer(sent):
            exempt_spans.append((rm.start(), rm.end()))
        for raw_m in VALUE_RE.finditer(sent):
            if QUERY_COVERAGE_PCT_RE.match(sent[raw_m.start() :]):
                exempt_spans.append((raw_m.start(), raw_m.end()))
        coverage_exempt_spans_by_sent.append(exempt_spans)

        val_matches: list[re.Match[str]] = []
        for vm in VALUE_RE.finditer(sent):
            if any(not (vm.end() <= es or vm.start() >= ee) for es, ee in exempt_spans):
                continue
            before_v = sent[max(0, vm.start() - 40) : vm.start()]
            after_v = sent[vm.end() : min(len(sent), vm.end() + 48)]
            raw_num = vm.group(0).strip()
            is_delta = (
                raw_num.startswith(("+", "-"))
                or bool(DELTA_SUFFIX_RE.match(after_v))
                or bool(DELTA_PREFIX_RE.search(before_v))
            )
            if is_delta:
                delta_mentions.append({
                    "sentence_index": s_idx,
                    "sentence": sent,
                    "start": vm.start(),
                    "end": vm.end(),
                    "number": raw_num,
                    "panel_hint": sent_pan_default or prev_panel,
                    "split_hint": sent_sp,
                })
            else:
                val_matches.append(vm)

        assigned_methods: list[str | None] = [None] * len(val_matches)
        consumed_m: set[int] = set()

        for vi, vm in enumerate(val_matches):
            prev_v_end = val_matches[vi - 1].end() if vi > 0 else 0
            next_v_start = val_matches[vi + 1].start() if vi + 1 < len(val_matches) else len(sent)
            for mi, ms in enumerate(s_meth_spans):
                if mi in consumed_m:
                    continue
                if prev_v_end <= ms.start and ms.end <= vm.start():
                    gap = sent[ms.end : vm.start()]
                    if re.fullmatch(
                        r"\s*\(\s*(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s*(?:of|=|:)?\s*)?",
                        gap,
                        re.I,
                    ):
                        assigned_methods[vi] = ms.canonical
                        consumed_m.add(mi)
                        break
            if assigned_methods[vi] is not None:
                continue
            for mi, ms in enumerate(s_meth_spans):
                if mi in consumed_m:
                    continue
                if vm.end() <= ms.start and ms.end <= next_v_start:
                    gap = sent[vm.end() : ms.start]
                    if re.fullmatch(
                        r"[\s,*)]*(?:(?:in|on)\s+)?(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+[\s,*)]*)?"
                        r"(?:(?:scores?|values?|results?)\s+(?:of|for)\s+(?:(?:the|a|an)\s+)?|"
                        r"(?:when\s+reranked\s+(?:with|by)|after\s+reranking\s+(?:with|by)|achieved\s+by|recorded\s+by|obtained\s+by|maintained\s+(?:at|by|for))\s+(?:(?:the|a|an)\s+)?|"
                        r"(?:for|with|after|using|under|from|by)\s+(?:(?:the|a|an)\s+)?|"
                        r"\(\s*(?:(?:for|with|under|using|by)\s+)?(?:(?:the|a|an)\s+)?)",
                        gap,
                        re.I,
                    ):
                        assigned_methods[vi] = ms.canonical
                        consumed_m.add(mi)
                        break

        for vi in range(len(val_matches) - 1):
            if assigned_methods[vi] is not None and assigned_methods[vi + 1] is not None:
                continue
            v0, v1 = val_matches[vi], val_matches[vi + 1]
            between = sent[v0.end() : v1.start()]
            before_v0_str = sent[: v0.start()]
            from_to_assign_re = (
                r"[\s,)]*(?:for\s+[^,;.]{1,28}?\s+)?(?:\([^()]*\)\s*)?(?:to|->|–|—)\s*"
                if pre_audit_locked
                else r"[\s,)]*(?:(?:for|with|by|using|under)\s+[^,;.]{1,32}?\s+)?(?:\([^()]*\)\s*)?"
                r"(?:,\s*(?:dropping|falling|declining|decreasing|dipping|slipping|rising|increasing|improving|climbing|growing)\s+)?"
                r"(?:to|->|–|—)\s*"
            )
            if re.search(r"\bfrom\s*$", before_v0_str, re.I) and re.fullmatch(
                from_to_assign_re,
                between,
                re.I,
            ):
                prior_ms = [ms for ms in s_meth_spans if ms.end <= v0.start()]
                comp_ms = [ms.canonical for ms in prior_ms if "+" in ms.canonical]
                base_ms = [ms.canonical for ms in prior_ms if "+" not in ms.canonical]
                base_name = base_ms[-1] if base_ms else (schema.methods[0] if schema.methods else None)
                comp_name = comp_ms[-1] if comp_ms else (prior_ms[-1].canonical if prior_ms else None)
                if assigned_methods[vi] is None:
                    assigned_methods[vi] = base_name
                if assigned_methods[vi + 1] is None:
                    assigned_methods[vi + 1] = comp_name
            elif re.search(r"\bto\s*$", before_v0_str, re.I) and re.fullmatch(
                r"[\s,)]*(?:for\s+[^,;.]{1,28}?\s+)?(?:\([^()]*\)\s*)?from\s*",
                between,
                re.I,
            ):
                prior_ms = [ms for ms in s_meth_spans if ms.end <= v0.start()]
                comp_ms = [ms.canonical for ms in prior_ms if "+" in ms.canonical]
                base_ms = [ms.canonical for ms in prior_ms if "+" not in ms.canonical]
                base_name = base_ms[-1] if base_ms else (schema.methods[0] if schema.methods else None)
                comp_name = comp_ms[-1] if comp_ms else (prior_ms[-1].canonical if prior_ms else None)
                if assigned_methods[vi] is None:
                    assigned_methods[vi] = comp_name
                if assigned_methods[vi + 1] is None:
                    assigned_methods[vi + 1] = base_name

        for vi in range(len(val_matches) - 1):
            if assigned_methods[vi] is not None or assigned_methods[vi + 1] is not None:
                continue
            v0, v1 = val_matches[vi], val_matches[vi + 1]
            between = sent[v0.end() : v1.start()]
            if any(v0.end() <= ms.start and ms.end <= v1.start() for ms in s_meth_spans):
                continue
            while_break_pat = r",\s*(?:while|whereas)\b" if pre_audit_locked else r"(?:,\s*)?\b(?:while|whereas)\b"
            if re.fullmatch(
                r"\s*(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s+)?"
                r"(?:vs\.?|versus|and|compared\s+(?:to|with))\s*(?:an?\s+)?",
                between,
                re.I,
            ) or "respectively" in sent[v1.end() : min(len(sent), v1.end() + 35)].casefold():
                clause_break_before = max(
                    sent.rfind(";", 0, v0.start()),
                    max((m.start() for m in re.finditer(while_break_pat, sent[: v0.start()], re.I)), default=-1),
                    0,
                )
                prior_distinct: list[str] = []
                for ms in s_meth_spans:
                    if clause_break_before <= ms.start and ms.end <= v0.start():
                        if not prior_distinct or prior_distinct[-1] != ms.canonical:
                            prior_distinct.append(ms.canonical)
                if not prior_distinct:
                    for ms in s_meth_spans:
                        if ms.end <= v0.start():
                            if not prior_distinct or prior_distinct[-1] != ms.canonical:
                                prior_distinct.append(ms.canonical)
                if len(prior_distinct) >= 2:
                    pair = prior_distinct[-2:]
                    assigned_methods[vi] = pair[0]
                    assigned_methods[vi + 1] = pair[1]
                elif len(prior_distinct) == 0:
                    clause_break_after = len(sent)
                    m_stop = re.search(r";" + "|" + while_break_pat, sent[v1.end() :], re.I)
                    if m_stop:
                        clause_break_after = v1.end() + m_stop.start()
                    after_distinct: list[str] = []
                    for ms in s_meth_spans:
                        if v1.end() <= ms.start < clause_break_after:
                            if not after_distinct or after_distinct[-1] != ms.canonical:
                                after_distinct.append(ms.canonical)
                    if len(after_distinct) >= 2:
                        assigned_methods[vi] = after_distinct[0]
                        assigned_methods[vi + 1] = after_distinct[1]

        for vi, vm in enumerate(val_matches):
            if assigned_methods[vi] is not None:
                continue
            seg_start = val_matches[vi - 1].end() if vi > 0 else 0
            before_local = [
                (mi, ms) for mi, ms in enumerate(s_meth_spans)
                if mi not in consumed_m and seg_start <= ms.start and ms.end <= vm.start()
            ]
            if before_local:
                chosen = before_local[-1]
                if len(before_local) >= 2:
                    m_prev, m_last = before_local[-2][1], before_local[-1][1]
                    op_b, _ = _classify_span_comparison(sent[: m_prev.start], sent[m_prev.end : m_last.start])
                    tail_after = sent[m_last.end : vm.start()]
                    if op_b is not None and re.match(
                        r"^[\s,]*(?:on\s+[^,;]{1,35}?\s+)?(?:recording|achieving|scoring|reaching|yielding|obtaining|at\s+(?:an?\s+)?|"
                        r"with\s+(?:an?\s+)?(?:score|value|[A-Za-z0-9_.-]+@\d+|$))",
                        tail_after,
                        re.I,
                    ):
                        chosen = before_local[-2]
                assigned_methods[vi] = chosen[1].canonical
                consumed_m.add(chosen[0])
            elif vi > 0 and assigned_methods[vi - 1] is not None:
                gap_str = sent[val_matches[vi - 1].end() : vm.start()]
                unconsumed_prev = [
                    (mi, ms) for mi, ms in enumerate(s_meth_spans)
                    if mi not in consumed_m and ms.start < val_matches[vi - 1].start()
                ]
                if unconsumed_prev and re.match(
                    r"^[\s\)\],;]*(?:recording|achieving|scoring|reaching|yielding|obtaining|at\b|with\b|compared\s+(?:to|with)\b)",
                    gap_str,
                    re.I,
                ):
                    cand_mi, cand_ms = unconsumed_prev[-1]
                    op_c, _ = _classify_span_comparison(sent[: cand_ms.start], sent[cand_ms.end : val_matches[vi - 1].start()])
                    if op_c is not None:
                        assigned_methods[vi] = cand_ms.canonical
                        consumed_m.add(cand_mi)
                if assigned_methods[vi] is None:
                    if re.search(r"\bit\s+(?:achieved|scored|recorded|reached|yielded|obtained|attained)\s*(?:an?\s+)?$", gap_str, re.I):
                        if len({ms.canonical for ms in s_meth_spans if ms.end <= val_matches[vi - 1].start()}) == 1:
                            assigned_methods[vi] = assigned_methods[vi - 1]
                    elif not any(val_matches[vi - 1].end() <= ms.start and ms.end <= vm.start() for ms in s_meth_spans):
                        if not re.search(r"\b(?:while|whereas)\b", gap_str, re.I) or re.search(r"\bit\b", gap_str, re.I):
                            assigned_methods[vi] = assigned_methods[vi - 1]

        assigned_metrics: list[str | None] = [None] * len(val_matches)
        for vi, vm in enumerate(val_matches):
            v_start, v_end = vm.start(), vm.end()
            loc_met: str | None = None
            for met_s, met_e, met_c in s_met_hits:
                if v_end <= met_s and met_s - v_end <= 24:
                    bridge = sent[v_end:met_s]
                    if re.fullmatch(r"[\s,)]*(?:(?:in|on|for)\s+)?", bridge, re.I):
                        loc_met = met_c
                        break
            if loc_met is None:
                pre_met_spans = [(met_s, met_e, met_c) for met_s, met_e, met_c in s_met_hits if met_e <= v_start]
                ordered_pre_mets: list[str] = []
                for _, _, mc in pre_met_spans:
                    if mc.casefold() not in {x.casefold() for x in ordered_pre_mets}:
                        ordered_pre_mets.append(mc)

                local_met_between_prev = (
                    vi > 0
                    and any(val_matches[vi - 1].end() <= met_s and met_e <= v_start for met_s, met_e, _ in pre_met_spans)
                )
                pair_met_sep_re = (
                    r"\s*(?:and|,)\s*(?:an?\s+)?"
                    if pre_audit_locked
                    else r"\s*(?:and|,|vs\.?|versus|compared\s+(?:to|with))\s*(?:an?\s+)?"
                )
                if len(ordered_pre_mets) == 2 and not local_met_between_prev and assigned_methods[vi] is not None:
                    if (
                        vi + 1 < len(val_matches)
                        and assigned_methods[vi + 1] == assigned_methods[vi]
                        and not any(v_end <= met_s <= val_matches[vi + 1].end() + 24 for met_s, _, _ in s_met_hits)
                        and re.fullmatch(pair_met_sep_re, sent[v_end : val_matches[vi + 1].start()], re.I)
                    ):
                        loc_met = ordered_pre_mets[0]
                    elif (
                        vi > 0
                        and assigned_methods[vi - 1] == assigned_methods[vi]
                        and assigned_metrics[vi - 1] == ordered_pre_mets[0]
                        and re.fullmatch(pair_met_sep_re, sent[val_matches[vi - 1].end() : v_start], re.I)
                    ):
                        loc_met = ordered_pre_mets[1]

                if loc_met is None:
                    if pre_met_spans:
                        loc_met = pre_met_spans[-1][2]
                    else:
                        loc_met = unique_ci([c for _, _, c in s_met_hits]) or global_met
            assigned_metrics[vi] = loc_met

            loc_pan: str | None = None
            if internal_same_panel_conflict:
                loc_pan = None
            elif len({c.casefold() for _, _, c in s_pan_hits}) == 1:
                loc_pan = s_pan_hits[0][2]
            elif not s_pan_hits:
                loc_pan = sent_pan_default
            else:
                effective_end = v_end
                if (
                    vi + 1 < len(val_matches)
                    and not any(v_end <= ps < val_matches[vi + 1].end() for ps, _, _ in s_pan_hits)
                    and not re.search(r";|,\s*(?:while|whereas)\b", sent[v_end : val_matches[vi + 1].start()], re.I)
                ):
                    between_next = sent[v_end : val_matches[vi + 1].start()]
                    if re.fullmatch(
                        r"\s*(?:[A-Za-z0-9_.-]+@\d+\s*)?(?:and|vs\.?|versus)\s*",
                        between_next,
                        re.I,
                    ) or (
                        not any(pe <= v_start for _, pe, _ in s_pan_hits)
                        and re.search(r"\band\b", between_next, re.I)
                    ):
                        effective_end = val_matches[vi + 1].end()

                post_window_end = len(sent)
                for stop_pat in (r";", r",\s*(?:while|whereas|and\s+(?:on|in|for|\d|[A-Z]))"):
                    sm = re.search(stop_pat, sent[effective_end:], re.I)
                    if sm:
                        post_window_end = min(post_window_end, effective_end + sm.start())
                post_pans = [
                    (ps, pe, pc) for ps, pe, pc in s_pan_hits
                    if effective_end <= ps < post_window_end
                    and not any(effective_end < other_v.start() < ps for other_v in val_matches[vi + 1 :])
                ]
                pre_pans = [(ps, pe, pc) for ps, pe, pc in s_pan_hits if pe <= v_start]
                ordered_unique_pre: list[str] = []
                for _, _, pc in pre_pans:
                    if pc.upper() not in {x.upper() for x in ordered_unique_pre}:
                        ordered_unique_pre.append(pc)

                if post_pans and re.search(r"\b(?:on|in|for|across)\b", sent[effective_end : post_pans[0][0]], re.I):
                    loc_pan = post_pans[0][2]
                elif len(ordered_unique_pre) == 2 and assigned_methods[vi] is not None:
                    if (
                        vi + 1 < len(val_matches)
                        and assigned_methods[vi + 1] == assigned_methods[vi]
                        and re.fullmatch(r"\s*(?:[A-Za-z0-9_.-]+@\d+\s+)?and\s*", sent[v_end : val_matches[vi + 1].start()], re.I)
                    ):
                        loc_pan = ordered_unique_pre[0]
                    elif (
                        vi > 0
                        and assigned_methods[vi - 1] == assigned_methods[vi]
                        and re.fullmatch(r"\s*(?:[A-Za-z0-9_.-]+@\d+\s+)?and\s*", sent[val_matches[vi - 1].end() : v_start], re.I)
                    ):
                        loc_pan = ordered_unique_pre[1]
                    else:
                        loc_pan = pre_pans[-1][2]
                elif pre_pans:
                    loc_pan = pre_pans[-1][2]
                elif post_pans:
                    loc_pan = post_pans[0][2]

            c_left = max(sent.rfind(",", 0, v_start), sent.rfind(";", 0, v_start), 0)
            c_rc = sent.find(",", v_end)
            c_rs = sent.find(";", v_end)
            c_ends = [x for x in (c_rc, c_rs) if x >= 0]
            clause = sent[c_left : (min(c_ends) if c_ends else len(sent))]
            clause_sps = [c for _, _, c in matcher.find_splits(clause)]
            loc_sp = unique_ci(clause_sps) or sent_sp
            loc_ds = unique_ci([c for _, _, c in _find_all_datasets(clause)]) or sent_ds

            raw_num = vm.group(0).strip()
            num_scale = "0-100" if raw_num.endswith("%") else global_scale
            base_mention = {
                "dataset": loc_ds,
                "split": loc_sp,
                "panel": loc_pan,
                "method": assigned_methods[vi],
                "metric": loc_met,
                "number": raw_num,
                "scale": num_scale,
                "value_index": global_val_idx,
                "sentence_index": s_idx,
                "excerpt": sent,
                "internal_conflict": internal_same_panel_conflict,
            }
            mentions.append(base_mention)

            if assigned_methods[vi] is not None:
                clause_head_start = max(sent.rfind(":", 0, v_start), sent.rfind(";", 0, v_start), 0)
                clause_tail_semi = sent.find(";", v_end)
                clause_end_shared = clause_tail_semi if clause_tail_semi >= 0 else len(sent)
                head_ctx = sent[clause_head_start:v_start]
                tail_ctx = sent[v_end : min(len(sent), v_end + 110)]
                shared_methods: list[str] = []
                head_meths = [
                    ms for ms in s_meth_spans
                    if clause_head_start <= ms.start and ms.end <= v_start
                ]
                clause_vals = [
                    vm_k for vm_k in val_matches
                    if clause_head_start <= vm_k.start() and vm_k.end() <= clause_end_shared
                ]
                coord_shared_r3 = False
                if (
                    not pre_audit_locked
                    and len(clause_vals) == 1
                    and len({m.canonical for m in head_meths}) >= 2
                    and "respectively" not in sent.casefold()
                ):
                    m_prev_s, m_last_s = head_meths[-2], head_meths[-1]
                    if (
                        m_prev_s.canonical != m_last_s.canonical
                        and re.fullmatch(r"[\s,]*(?:and|&)\s*", sent[m_prev_s.end : m_last_s.start], re.I)
                        and re.match(
                            r"^\s*(?:both\s+|each\s+)?(?:achieved|recorded|scored|had|obtained|attained|yielded|posted|reached)\b",
                            sent[m_last_s.end : v_start],
                            re.I,
                        )
                    ):
                        coord_shared_r3 = True
                if coord_shared_r3 or re.search(
                    r"\bboth\s+[^,;:]{1,35}\band\s+[^,;:]{1,35}\b(?:achieved|recorded|scored|had|obtained|attained|yielded)\b|"
                    r"\band\s+[^,;:]{1,35}\bboth\s+(?:achieved|recorded|scored|had|obtained|attained|yielded)\b|"
                    r"\bboth\s+(?:of\s+the\s+)?methods\s+(?:scoring|achieving|recording|obtaining|yielding|reaching|at|had|scored|achieved|recorded)\b|"
                    r"\b(?:achieved|recorded|scored|had|obtained|attained)\s+(?:the\s+same|identical|equal)\b|"
                    r"\b(?:match(?:ed|ing)|tied(?:\s+with)?|equal(?:ed|led|ing)?)\b[^,;:]{0,40}\b(?:at|with|also\s+(?:recording|achieving|scoring|recorded|achieved|scored))\b",
                    head_ctx,
                    re.I,
                ):
                    for ms in head_meths:
                        if ms.canonical != assigned_methods[vi]:
                            shared_methods.append(ms.canonical)
                elif re.match(r"^\s*(?:[A-Za-z0-9_.-]+@\d+\s+)?(?:for\s+)?both\b", tail_ctx, re.I) or re.search(
                    r"^\s*(?:[A-Za-z0-9_.-]+@\d+\s+)?(?:and\s+[^,;:]{1,35})?,\s*(?:with|and|while)\s+[^,;:]{1,35}\b(?:replicating|recording|achieving|scoring)\s+(?:the\s+same|identical|equal)\s+(?:scores?|values?)",
                    tail_ctx,
                    re.I,
                ):
                    for ms in matcher.find_methods(tail_ctx, sent):
                        if ms.canonical != assigned_methods[vi]:
                            shared_methods.append(ms.canonical)
                for other_m in dict.fromkeys(shared_methods):
                    mentions.append({**base_mention, "method": other_m})

            global_val_idx += 1

        for psm in PANEL_SIZE_RE.finditer(sent):
            if re.search(r"\btop\s*$", sent[: psm.start()], re.I):
                continue
            q_val = int(psm.group(1) or psm.group(2))
            pre_p_spans = [(ps, pe, pc) for ps, pe, pc in explicit_pan_hits if pe <= psm.start()]
            post_p_spans = [(ps, pe, pc) for ps, pe, pc in explicit_pan_hits if psm.end() <= ps]
            single_panel_bound = False
            ps_pan: str | None = None
            if pre_p_spans and re.fullmatch(
                r"[\s,(\[-]*(?:with|containing|comprising|spanning|covering|of|across)?\s*",
                sent[pre_p_spans[-1][1] : psm.start()],
                re.I,
            ):
                single_panel_bound = True
                ps_pan = pre_p_spans[-1][2]
            elif post_p_spans and re.fullmatch(
                r"[\s,)\]-]*(?:in|on|for|of|within)\s+(?:(?:the|query|test|dev|development|validation)\s+){0,2}(?:panel\s+)?",
                sent[psm.end() : post_p_spans[0][0]],
                re.I,
            ):
                single_panel_bound = True
                ps_pan = post_p_spans[0][2]
            else:
                pre_p = [pc for ps, pe, pc in s_pan_hits if pe <= psm.start()]
                ps_pan = pre_p[-1] if pre_p else (unique_sent_pan or sent_pan_default)
            agg_window = sent[max(0, psm.start() - 28) : min(len(sent), psm.end() + 28)]
            agg_cue = bool(re.search(r"\b(?:total|combined|overall|all|both|two|three|four|sum(?:med)?)\b", agg_window, re.I))
            if not pre_audit_locked and single_panel_bound:
                imm_psm = sent[max(0, psm.start() - 16) : min(len(sent), psm.end() + 18)]
                has_imm_agg = bool(re.search(r"\b(?:total|combined|overall|all|both|sum(?:med)?)\b", imm_psm, re.I))
                coord_pre_panels = (
                    len(pre_p_spans) >= 2
                    and pre_p_spans[-2][2].casefold() != pre_p_spans[-1][2].casefold()
                    and bool(
                        re.fullmatch(
                            r"[\s,]*(?:and|&)\s*(?:(?:the|test|dev|query)\s+){0,2}(?:panels?\s+)?",
                            sent[pre_p_spans[-2][1] : pre_p_spans[-1][0]],
                            re.I,
                        )
                    )
                )
                if has_imm_agg or coord_pre_panels:
                    single_panel_bound = False
            entry = {
                "panel": ps_pan,
                "value": q_val,
                "panels_in_sentence": [pc for _, _, pc in s_pan_hits],
                "single_panel_bound": single_panel_bound,
                "agg_cue": agg_cue,
            }
            if entry not in panel_size_mentions:
                panel_size_mentions.append(entry)

        subclause_split_re = re.compile(
            r";|,\s*(?:while|whereas|but|however|conversely|in\s+contrast|yet|although|though)\b|,\s*and\s+(?:in|on|for)\b",
            re.I,
        )
        subclause_bounds: list[tuple[int, int]] = []
        last_sc = 0
        for scm in subclause_split_re.finditer(sent):
            subclause_bounds.append((last_sc, scm.start()))
            last_sc = scm.start()
        subclause_bounds.append((last_sc, len(sent)))

        def _subclause_for(pos: int) -> tuple[int, int]:
            for sc_s, sc_e in subclause_bounds:
                if sc_s <= pos < sc_e:
                    return sc_s, sc_e
            return 0, len(sent)

        for mi in range(len(s_meth_spans) - 1):
            m_left = s_meth_spans[mi]
            m_right = s_meth_spans[mi + 1]
            if m_left.canonical == m_right.canonical:
                continue
            span = sent[m_left.end : m_right.start]
            op, neg = _classify_span_comparison(sent[: m_left.start], span, pre_audit_locked=pre_audit_locked)
            if op is not None:
                sc_s, sc_e = _subclause_for(m_left.start)
                if m_right.start >= sc_e:
                    continue
                pre_p = [pc for ps, pe, pc in s_pan_hits if sc_s <= pe <= m_left.start]
                post_p = [pc for ps, pe, pc in s_pan_hits if m_right.end <= ps <= sc_e]
                comp_pan = (
                    unique_sent_pan
                    or (pre_p[-1] if len(set(pre_p)) == 1 and pre_p else None)
                    or (post_p[0] if len(set(post_p)) == 1 and post_p else None)
                    or sent_pan_default
                )
                direct_mets: list[str] = []
                for ms_i, me_i, mc in s_met_hits:
                    if not (sc_s <= ms_i and me_i <= sc_e):
                        continue
                    if me_i <= m_left.start and not any(me_i <= vm.start() < m_left.start for vm in val_matches):
                        direct_mets.append(mc)
                    elif m_left.end <= ms_i and me_i <= m_right.start and not any(m_left.end <= vm.start() < ms_i for vm in val_matches):
                        direct_mets.append(mc)
                    elif m_right.end <= ms_i <= min(sc_e, m_right.end + 42) and not any(m_right.end <= vm.start() < ms_i for vm in val_matches):
                        if re.search(r"\b(?:on|in|for|with\s+respect\s+to)\s+(?:both\s+)?$", sent[m_right.end : ms_i], re.I):
                            direct_mets.append(mc)
                    elif direct_mets and m_right.end < ms_i <= sc_e:
                        prev_me = next(
                            (me_j for _, me_j, mc_j in s_met_hits if mc_j == direct_mets[-1] and m_right.end <= me_j < ms_i),
                            None,
                        )
                        if prev_me is not None:
                            between_mets = re.sub(r"\([^()]*\)", " ", sent[prev_me:ms_i])
                            if re.fullmatch(r"[\s,]*(?:and|&)\s*(?:(?:on|in|for)\s+)?", between_mets, re.I):
                                direct_mets.append(mc)
                sc_mets = [mc for ms_i, me_i, mc in s_met_hits if sc_s <= ms_i and me_i <= sc_e]
                comp_mets = (
                    list(dict.fromkeys(direct_mets))
                    or list(dict.fromkeys(sc_mets))
                    or list(dict.fromkeys(c for _, _, c in s_met_hits))
                    or ([global_met] if global_met else [])
                )
                comparisons.append({
                    "sentence_index": s_idx,
                    "panel": comp_pan,
                    "split": sent_sp or "test",
                    "metrics": comp_mets,
                    "left": m_left.canonical,
                    "op": op,
                    "negated": neg,
                    "right": m_right.canonical,
                })

        if len(s_meth_spans) == 1 and len({c.casefold() for _, _, c in s_pan_hits}) == 2:
            ordered_pans: list[str] = []
            for _, _, pc in s_pan_hits:
                if pc.casefold() not in {x.casefold() for x in ordered_pans}:
                    ordered_pans.append(pc)
            sole_m = s_meth_spans[0].canonical
            if re.search(r"\b(?:performed\s+better|higher|outperformed|stronger|improved)\b", sent, re.I) and re.search(
                r"\b(?:compared\s+(?:to|with)|than|versus|vs\.?)\b", sent, re.I
            ):
                neg_cp = _is_negated_before(sent[: s_pan_hits[0][0]], pre_audit_locked=pre_audit_locked)
                comp_mets = list(dict.fromkeys(c for _, _, c in s_met_hits)) or ([global_met] if global_met else [])
                cross_panel_comparisons.append({
                    "method": sole_m,
                    "panel_left": ordered_pans[0],
                    "panel_right": ordered_pans[1],
                    "split": sent_sp or "test",
                    "metrics": comp_mets,
                    "op": ">",
                    "negated": neg_cp,
                })
            elif re.search(r"\b(?:performed\s+worse|lower|underperformed|weaker)\b", sent, re.I) and re.search(
                r"\b(?:compared\s+(?:to|with)|than|versus|vs\.?)\b", sent, re.I
            ):
                neg_cp = _is_negated_before(sent[: s_pan_hits[0][0]], pre_audit_locked=pre_audit_locked)
                comp_mets = list(dict.fromkeys(c for _, _, c in s_met_hits)) or ([global_met] if global_met else [])
                cross_panel_comparisons.append({
                    "method": sole_m,
                    "panel_left": ordered_pans[0],
                    "panel_right": ordered_pans[1],
                    "split": sent_sp or "test",
                    "metrics": comp_mets,
                    "op": "<",
                    "negated": neg_cp,
                })

        def _extract_tail_comparisons(
            subj_canon: str,
            ref_canon: str,
            subj_start: int,
            subj_end: int,
            allow_latter_former: bool = False,
        ) -> None:
            sc_s_t, sc_e_t = _subclause_for(subj_start)
            tail = sent[subj_end:sc_e_t]
            sc_pans = [pc for ps, pe, pc in s_pan_hits if sc_s_t <= ps and pe <= sc_e_t]
            target_pans = sc_pans or [pc for _, _, pc in s_pan_hits] or ([sent_pan_default or prev_panel] if (sent_pan_default or prev_panel) else [])
            sc_mets_t = [mc for ms_i, me_i, mc in s_met_hits if sc_s_t <= ms_i and me_i <= sc_e_t]

            def _scoped_tail_mets(sub_str: str, stop_re: re.Pattern[str] | None) -> list[str]:
                clipped = sub_str
                if stop_re is not None:
                    sm_opp = re.search(r"\band\s+(?:slightly\s+|further\s+|substantially\s+)?" + stop_re.pattern, clipped, re.I)
                    if sm_opp:
                        clipped = clipped[: sm_opp.start()]
                t_hits = [c for _, _, c in matcher.find_metrics(clipped)]
                return (
                    list(dict.fromkeys(t_hits))
                    or list(dict.fromkeys(sc_mets_t))
                    or list(dict.fromkeys(c for _, _, c in s_met_hits))
                    or ([global_met] if global_met else [])
                )

            if pre_audit_locked:
                inc_m = re.search(
                    r"^\s*(?:,\s*)?(?:while\s+|whereas\s+)?(?:also\s+|further\s+|slightly\s+|substantially\s+|marginally\s+|modestly\s+)?"
                    r"(?:improv(?:ed|es|ing)|increas(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing)|lift(?:ed|s|ing)|rose|grew)"
                    r"(?:\s+(?:(?:this|it|these|its|the|an?)(?:\s+[\w@-]+){0,4}|[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+))?\s+to\b",
                    tail,
                    re.I,
                )
                dec_m = re.search(
                    r"^\s*(?:,\s*)?(?:while\s+|whereas\s+)?(?:also\s+|further\s+|slightly\s+|substantially\s+|marginally\s+|modestly\s+)?"
                    r"(?:reduc(?:ed|es|ing)|decreas(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping)|fell|declin(?:ed|es|ing)|degrad(?:ed|es|ing))"
                    r"(?:\s+(?:(?:this|it|these|its|the|an?)(?:\s+[\w@-]+){0,4}|[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+))?\s+to\b",
                    tail,
                    re.I,
                )
            else:
                inc_m = re.search(
                    r"^\s*(?:,\s*)?(?:while\s+|whereas\s+)?"
                    r"(?:(?:(?:did|does|do|could|would)\s+not|didn't|doesn't|couldn't|failed\s+to|never)\s+)?"
                    r"(?:also\s+|further\s+|slightly\s+|substantially\s+|marginally\s+|modestly\s+)?"
                    r"(improv(?:e|ed|es|ing)|increas(?:e|ed|es|ing)|rais(?:e|ed|es|ing)|boost(?:ed|s|ing)?|lift(?:ed|s|ing)?|rose|grow|grew)"
                    r"(?:(?:\s+(?:[\w@-]+\s+){0,3}[\w@-]+)?\s+to\b|"
                    r"\s+(?:(?:the|its|test|dev)\s+){0,2}(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+|scores?|values?|results?|performance)\b)",
                    tail,
                    re.I,
                )
                dec_m = re.search(
                    r"^\s*(?:,\s*)?(?:while\s+|whereas\s+)?"
                    r"(?:(?:(?:did|does|do|could|would)\s+not|didn't|doesn't|couldn't|failed\s+to|never)\s+)?"
                    r"(?:also\s+|further\s+|slightly\s+|substantially\s+|marginally\s+|modestly\s+)?"
                    r"(reduc(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|lower(?:ed|s|ing)?|drop(?:ped|s|ping)?|fell|fall(?:s|ing)?|declin(?:e|ed|es|ing)|degrad(?:e|ed|es|ing)|dipp?(?:ed|s|ing)?|slipp?(?:ed|s|ing)?)"
                    r"(?:(?:\s+(?:[\w@-]+\s+){0,3}[\w@-]+)?\s+to\b|"
                    r"\s+(?:(?:the|its|test|dev)\s+){0,2}(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+|scores?|values?|results?|performance)\b)",
                    tail,
                    re.I,
                )
            if inc_m or dec_m:
                m_obj = inc_m or dec_m
                verb_offset = m_obj.start(1) if (not pre_audit_locked and m_obj.lastindex) else m_obj.start()
                neg_t = _is_negated_before(sent[sc_s_t : subj_end + verb_offset], pre_audit_locked=pre_audit_locked)
                c_mets = _scoped_tail_mets(tail[m_obj.start() :], RERANK_DEC_RE if inc_m else RERANK_INC_RE)
                for cp in dict.fromkeys(p for p in target_pans if p):
                    comparisons.append({
                        "sentence_index": s_idx,
                        "panel": cp,
                        "split": sent_sp or "test",
                        "metrics": c_mets,
                        "left": subj_canon,
                        "op": ">" if inc_m else "<",
                        "negated": neg_t,
                        "right": ref_canon,
                    })

            rel_score_m = re.search(
                r"^\s*(?:,\s*)?(?:recorded|achieved|obtained|scored|had|yielded|reached|showed|posted|delivered)\s+"
                r"(?:a\s+|an\s+)?(?:slightly\s+|substantially\s+|markedly\s+|marginally\s+|modestly\s+)?"
                r"(higher|better|greater|stronger|superior|lower|worse|smaller|weaker|inferior)\s+"
                r"(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s+)?(?:score|scores|value|values|result|results|performance)\b",
                tail,
                re.I,
            )
            if rel_score_m and not re.match(r"^\s*(?:than|over|compared\s+(?:to|with)|versus|vs\.?)\b", tail[rel_score_m.end() :], re.I):
                adj = rel_score_m.group(1).lower()
                is_hi = adj in ("higher", "better", "greater", "stronger", "superior")
                neg_rs = _is_negated_before(sent[sc_s_t : subj_end + rel_score_m.start()], pre_audit_locked=pre_audit_locked)
                c_mets = _scoped_tail_mets(tail[rel_score_m.start() :], RERANK_DEC_RE if is_hi else RERANK_INC_RE)
                for cp in dict.fromkeys(p for p in target_pans if p):
                    comparisons.append({
                        "sentence_index": s_idx,
                        "panel": cp,
                        "split": sent_sp or "test",
                        "metrics": c_mets,
                        "left": subj_canon,
                        "op": ">" if is_hi else "<",
                        "negated": neg_rs,
                        "right": ref_canon,
                    })

            eq_tail_m = re.search(
                (
                    r"^\s*(?:,\s*)?(?:also\s+)?(?:match(?:ed|es|ing)|equal(?:ed|led|s|ing)|replicat(?:ed|es|ing)|tied)\s+"
                    if pre_audit_locked
                    else r"^\s*(?:,\s*)?(?:(?:(?:did|does|do)\s+not|didn't|doesn't|fail(?:s|ed|ing)?\s+to|neither|nor|never)\s+)?(?:also\s+)?(match(?:ed|es|ing)?|equal(?:ed|led|s|ing)?|replicat(?:ed|es|ing)?|tie(?:d|s|ing)?(?:\s+with)?)\s+"
                )
                + r"(?:(?:the|this|that|its)\s+)?(?:same\s+|baseline\s+|prior\s+)?"
                r"(?:(?:[A-Za-z0-9_.-]+\s*(?:@|at\s+|-\s*)\s*\d+\s+)?(?:score|scores|value|values|result|results|performance)\b|this\b|it\b)",
                tail,
                re.I,
            )
            if eq_tail_m:
                eq_off = eq_tail_m.start(1) if (not pre_audit_locked and eq_tail_m.lastindex) else eq_tail_m.start()
                neg_eq = _is_negated_before(sent[sc_s_t : subj_end + eq_off], pre_audit_locked=pre_audit_locked)
                stop_any_dir = re.compile(r"(?:" + RERANK_INC_RE.pattern + r"|" + RERANK_DEC_RE.pattern + r")", re.I)
                c_mets = _scoped_tail_mets(tail[eq_tail_m.start() :], stop_any_dir)
                for cp in dict.fromkeys(p for p in target_pans if p):
                    comparisons.append({
                        "sentence_index": s_idx,
                        "panel": cp,
                        "split": sent_sp or "test",
                        "metrics": c_mets,
                        "left": subj_canon,
                        "op": "==",
                        "negated": neg_eq,
                        "right": ref_canon,
                    })

            if allow_latter_former:
                lf_m = re.search(
                    r"\b(improv(?:ement|ed|ing)|gain|increase|advantage|superiority|drop|decrease|reduction|decline|loss|degradation)"
                    r"\s+(?:in|for|with|by|of)\s+the\s+(latter|former)\b",
                    tail,
                    re.I,
                )
                if lf_m:
                    cue_w = lf_m.group(1).lower()
                    which_w = lf_m.group(2).lower()
                    is_pos = cue_w.startswith(("improv", "gain", "increas", "advantag", "superior"))
                    neg_lf = _is_negated_before(tail[: lf_m.start()], pre_audit_locked=pre_audit_locked)
                    s_can = subj_canon if which_w == "latter" else ref_canon
                    r_can = ref_canon if which_w == "latter" else subj_canon
                    c_mets = (
                        list(dict.fromkeys(sc_mets_t))
                        or list(dict.fromkeys(c for _, _, c in s_met_hits))
                        or ([global_met] if global_met else [])
                    )
                    for cp in dict.fromkeys(p for p in target_pans if p):
                        comparisons.append({
                            "sentence_index": s_idx,
                            "panel": cp,
                            "split": sent_sp or "test",
                            "metrics": c_mets,
                            "left": s_can,
                            "op": ">" if is_pos else "<",
                            "negated": neg_lf,
                            "right": r_can,
                        })

        if len(s_meth_spans) >= 2:
            for m_pair_idx in range(len(s_meth_spans) - 1):
                m0 = s_meth_spans[m_pair_idx]
                m1 = s_meth_spans[m_pair_idx + 1]
                if m0.canonical == m1.canonical:
                    continue
                if not pre_audit_locked:
                    between_m0_m1 = re.sub(r"\([^()]*\)", " ", sent[m0.end : m1.start])
                    op_m0_m1, _ = _classify_span_comparison(sent[: m0.start], between_m0_m1, pre_audit_locked=False)
                    if op_m0_m1 is not None and not re.search(r"[,;]|\b(?:while|whereas|but|and)\b", between_m0_m1, re.I):
                        continue
                _extract_tail_comparisons(
                    m1.canonical,
                    m0.canonical,
                    m1.start,
                    m1.end,
                    allow_latter_former=(m_pair_idx == len(s_meth_spans) - 2),
                )
        elif len(s_meth_spans) == 1 and len({c.casefold() for _, _, c in s_pan_hits}) <= 1:
            sole_ms = s_meth_spans[0]
            base_cands = list(dict.fromkeys(str(t["method"]) for t in schema.targets if "+" not in str(t["method"])))
            if not base_cands:
                base_cands = [m for m in schema.methods if "+" not in m]
            if "+" in sole_ms.canonical and len(base_cands) == 1 and base_cands[0] != sole_ms.canonical:
                _extract_tail_comparisons(
                    sole_ms.canonical,
                    base_cands[0],
                    sole_ms.start,
                    sole_ms.end,
                    allow_latter_former=False,
                )

        if not pre_audit_locked and len({c.casefold() for _, _, c in s_pan_hits}) <= 1:
            base_cands_nm = list(dict.fromkeys(str(t["method"]) for t in schema.targets if "+" not in str(t["method"])))
            if not base_cands_nm:
                base_cands_nm = [m for m in schema.methods if "+" not in m]
            distinct_nm_spans: list[Any] = []
            for ms_nm in s_meth_spans:
                if ms_nm.canonical not in {x.canonical for x in distinct_nm_spans}:
                    distinct_nm_spans.append(ms_nm)
            default_subj_nm: str | None = None
            default_ref_nm: str | None = None
            if len(distinct_nm_spans) == 1 and "+" in distinct_nm_spans[0].canonical and len(base_cands_nm) == 1:
                default_subj_nm = distinct_nm_spans[0].canonical
                default_ref_nm = base_cands_nm[0]
            elif len(distinct_nm_spans) == 2:
                m0_nm, m1_nm = distinct_nm_spans[0], distinct_nm_spans[1]
                comp_plus = [x.canonical for x in distinct_nm_spans if "+" in x.canonical]
                base_no_plus = [x.canonical for x in distinct_nm_spans if "+" not in x.canonical]
                pre_m1 = sent[max(0, m1_nm.start - 30) : m1_nm.start]
                between_nm = re.sub(r"\([^()]*\)", " ", sent[m0_nm.end : m1_nm.start])
                op_nm_pair, _ = _classify_span_comparison(sent[: m0_nm.start], between_nm, pre_audit_locked=False)
                if len(comp_plus) == 1 and len(base_no_plus) == 1:
                    default_subj_nm, default_ref_nm = comp_plus[0], base_no_plus[0]
                elif op_nm_pair is not None or re.search(
                    r"\b(?:compared\s+(?:to|with)|relative\s+to|over|versus|vs\.?|than)\s+(?:the\s+)?$",
                    pre_m1,
                    re.I,
                ):
                    default_subj_nm, default_ref_nm = m0_nm.canonical, m1_nm.canonical
                else:
                    default_subj_nm, default_ref_nm = m1_nm.canonical, m0_nm.canonical
            pan_nm = unique_sent_pan or sent_pan_default or prev_panel
            for nm_m in NOMINAL_METRIC_DIR_RE.finditer(sent):
                cue_nm = (nm_m.group(1) or nm_m.group(4) or "").lower()
                raw_met_nm = nm_m.group(2) or nm_m.group(3) or ""
                met_hits_nm = matcher.find_metrics(raw_met_nm)
                if not met_hits_nm:
                    continue
                mc_nm = met_hits_nm[0][2]
                subj_nm, ref_nm = default_subj_nm, default_ref_nm
                post_nm_meths = [
                    ms_x for ms_x in s_meth_spans
                    if nm_m.end() <= ms_x.start <= nm_m.end() + 28
                    and re.fullmatch(r"\s*(?:with|for|under|using|by)\s+(?:the\s+)?", sent[nm_m.end() : ms_x.start], re.I)
                ]
                if post_nm_meths and len(distinct_nm_spans) == 2:
                    subj_nm = post_nm_meths[0].canonical
                    ref_nm = next((x.canonical for x in distinct_nm_spans if x.canonical != subj_nm), None)
                if not subj_nm or not ref_nm or subj_nm == ref_nm:
                    continue
                seg_before = sent[: nm_m.start()]
                split_pts = [
                    m_sp.end()
                    for m_sp in re.finditer(r"[,;:]|\b(?:but|while|whereas|however|and|yet)\b", seg_before, re.I)
                ]
                local_left_nm = split_pts[-1] if split_pts else 0
                neg_nm = _is_negated_before(sent[local_left_nm : nm_m.start()])
                is_pos_nm = cue_nm.startswith(("improv", "gain", "increas", "advantag", "grow"))
                comparisons.append({
                    "sentence_index": s_idx,
                    "panel": pan_nm,
                    "split": sent_sp or "test",
                    "metrics": [mc_nm],
                    "left": subj_nm,
                    "op": ">" if is_pos_nm else "<",
                    "negated": neg_nm,
                    "right": ref_nm,
                })

            for sc_s_cm, sc_e_cm in subclause_bounds:
                sc_mets_cm = [(ms_i, me_i, mc) for ms_i, me_i, mc in s_met_hits if sc_s_cm <= ms_i and me_i <= sc_e_cm]
                sc_meths_cm = [ms for ms in s_meth_spans if sc_s_cm <= ms.start and ms.end <= sc_e_cm]
                if len(sc_mets_cm) >= 2 and len({ms.canonical for ms in sc_meths_cm}) == 1:
                    sole_m_cm = sc_meths_cm[0].canonical
                    for idx_cm in range(len(sc_mets_cm) - 1):
                        ms0, me0, mc0 = sc_mets_cm[idx_cm]
                        ms1, me1, mc1 = sc_mets_cm[idx_cm + 1]
                        if mc0.casefold() == mc1.casefold():
                            continue
                        if any(me0 <= ms_x.start and ms_x.end <= ms1 for ms_x in sc_meths_cm):
                            continue
                        span_cm = re.sub(r"\([^()]*\)", " ", sent[me0:ms1])
                        pre_cm = sent[sc_s_cm:ms0]
                        op_cm, neg_cm = _classify_span_comparison(pre_cm, span_cm, pre_audit_locked=False)
                        if op_cm is None and re.fullmatch(
                            r"\s*(?:than|over|versus|vs\.?|compared\s+(?:to|with)|relative\s+to)\s*(?:(?:its|the)\s+)?",
                            span_cm,
                            re.I,
                        ):
                            pre_adj_m = re.search(
                                r"\b(higher|better|greater|stronger|superior|lower|worse|smaller|weaker|inferior)\s+(?:test\s+|dev\s+)?$",
                                pre_cm,
                                re.I,
                            )
                            if pre_adj_m:
                                adj_w = pre_adj_m.group(1).lower()
                                op_cm = ">" if adj_w in ("higher", "better", "greater", "stronger", "superior") else "<"
                                neg_cm = _is_negated_before(pre_cm[: pre_adj_m.start()])
                        if op_cm is not None:
                            cross_metric_comparisons.append({
                                "method": sole_m_cm,
                                "panel": unique_sent_pan or sent_pan_default or prev_panel,
                                "split": sent_sp or "test",
                                "metric_left": mc0,
                                "metric_right": mc1,
                                "op": op_cm,
                                "negated": neg_cm,
                            })

        from_to_mid = (
            r"[\s,)]*(?:for\s+[^,;.]{1,28}?\s+)?(?:\([^()]*\)\s*)?(?:to|->|–|—)\s*"
            if pre_audit_locked
            else r"[\s,)]*(?:(?:for|with|by|using|under)\s+[^,;.]{1,32}?\s+)?(?:\([^()]*\)\s*)?"
            r"(?:,\s*(?:dropping|falling|declining|decreasing|dipping|slipping|rising|increasing|improving|climbing|growing)\s+)?"
            r"(?:to|->|–|—)\s*"
        )
        to_from_mid = (
            r"[\s,)]*(?:for\s+[^,;.]{1,28}?\s+)?(?:\([^()]*\)\s*)?from\s*"
            if pre_audit_locked
            else r"[\s,)]*(?:(?:for|with|by|using|under)\s+[^,;.]{1,32}?\s+)?(?:\([^()]*\)\s*)?from\s*"
        )
        for vi in range(len(val_matches) - 1):
            v0, v1 = val_matches[vi], val_matches[vi + 1]
            m0_ass, m1_ass = assigned_methods[vi], assigned_methods[vi + 1]
            if not m0_ass or not m1_ass or m0_ass == m1_ass:
                continue
            between = sent[v0.end() : v1.start()]
            before_v0 = sent[: v0.start()]
            clause_start = max(before_v0.rfind(","), before_v0.rfind(";"), 0)
            clause_prefix = before_v0[clause_start:]
            is_from_to = bool(
                re.search(r"\bfrom\s*$", before_v0, re.I)
                and re.fullmatch(from_to_mid, between, re.I)
            )
            is_to_from = bool(
                re.search(r"\bto\s*$", before_v0, re.I)
                and re.fullmatch(to_from_mid, between, re.I)
            )
            if is_from_to or is_to_from:
                neg = _is_negated_before(clause_prefix, pre_audit_locked=pre_audit_locked)
                subj = m1_ass if is_from_to else m0_ass
                ref = m0_ass if is_from_to else m1_ass
                comp_pan = unique_sent_pan or sent_pan_default
                pair_mets = [m for m in (assigned_metrics[vi], assigned_metrics[vi + 1]) if m]
                comp_mets = (
                    list(dict.fromkeys(pair_mets))
                    or list(dict.fromkeys(c for _, _, c in s_met_hits))
                    or ([global_met] if global_met else [])
                )
                verb_ctx = clause_prefix if (RERANK_INC_RE.search(clause_prefix) or RERANK_DEC_RE.search(clause_prefix)) else before_v0[_subclause_for(v0.start())[0] :]
                if RERANK_INC_RE.search(verb_ctx):
                    comparisons.append({
                        "sentence_index": s_idx,
                        "panel": comp_pan,
                        "split": sent_sp or "test",
                        "metrics": comp_mets,
                        "left": subj,
                        "op": ">",
                        "negated": neg,
                        "right": ref,
                    })
                elif RERANK_DEC_RE.search(verb_ctx):
                    comparisons.append({
                        "sentence_index": s_idx,
                        "panel": comp_pan,
                        "split": sent_sp or "test",
                        "metrics": comp_mets,
                        "left": subj,
                        "op": "<",
                        "negated": neg,
                        "right": ref,
                    })

        if unique_sent_pan is not None and not internal_same_panel_conflict:
            prev_panel = unique_sent_pan
        elif explicit_pan_hits:
            prev_panel = explicit_pan_hits[-1][2]
        if s_sp_hits:
            prev_split = s_sp_hits[-1][2]
        elif sent_sp:
            prev_split = sent_sp
        if s_ds_hits:
            prev_dataset = s_ds_hits[-1][2]
        elif sent_ds:
            prev_dataset = sent_ds

    return {
        "cleaned": cleaned,
        "global_scale": global_scale,
        "sentences": sentences,
        "mentions": mentions,
        "delta_mentions": delta_mentions,
        "panel_size_mentions": panel_size_mentions,
        "comparisons": comparisons,
        "cross_panel_comparisons": cross_panel_comparisons,
        "cross_metric_comparisons": cross_metric_comparisons,
        "coverage_exempt_spans_by_sent": coverage_exempt_spans_by_sent,
    }


def _match_mention_to_row(mention: dict[str, Any], row: dict[str, Any], *, check_precision: bool = True) -> bool:
    if mention.get("internal_conflict"):
        return False
    for fk in FIELDS:
        mv = mention.get(fk)
        rv = row.get(fk)
        if not mv or not rv or str(mv).casefold() != str(rv).casefold():
            return False
    m_dec = normalized_decimal(mention["number"], mention.get("scale"))
    r_dec = normalized_decimal(row["score"], row.get("scale"))
    if not m_dec.is_finite() or not r_dec.is_finite() or m_dec != r_dec:
        return False
    if check_precision:
        req_dp = int(row.get("precision", max(0, -Decimal(str(row["score"])).as_tuple().exponent)))
        if count_decimal_places(mention["number"], mention.get("scale")) < req_dp:
            return False
    return True


def classify_target_claim_v5(
    mentions: list[dict[str, Any]],
    target: dict[str, Any],
    rows: tuple[dict[str, Any], ...],
) -> tuple[str, dict[str, Any] | None]:
    t_meth = str(target["method"])
    t_met = str(target["metric"])
    t_pan = str(target["panel"])
    t_sp = str(target["split"])
    t_ds = str(target["dataset"])
    t_dec = normalized_decimal(target["score"], target.get("scale"))
    req_dp = int(target.get("precision", max(0, -Decimal(str(target["score"])).as_tuple().exponent)))

    cands = [
        m for m in mentions
        if m.get("method") and m["method"].casefold() == t_meth.casefold()
        and (m.get("metric") is None or m["metric"].casefold() == t_met.casefold())
    ]
    if not cands:
        return "omitted", None

    exact_scope = [
        m for m in cands
        if not m.get("internal_conflict")
        and (m.get("panel") or "").casefold() == t_pan.casefold()
        and (m.get("split") or "").casefold() == t_sp.casefold()
        and (m.get("metric") or "").casefold() == t_met.casefold()
    ]
    pan_scope = [
        m for m in cands
        if not m.get("internal_conflict")
        and (m.get("panel") or "").casefold() == t_pan.casefold()
    ]
    pool = exact_scope or pan_scope or cands

    sigs = {
        (
            normalized_decimal(m["number"], m.get("scale")),
            (m.get("dataset") or "").casefold(),
            (m.get("split") or "").casefold(),
            (m.get("panel") or "").casefold(),
            (m.get("metric") or "").casefold(),
            bool(m.get("internal_conflict")),
        )
        for m in pool
    }
    chosen = pool[0]
    if len(sigs) > 1:
        return "ambiguous", {**chosen, "ambiguous": True}
    if chosen.get("internal_conflict"):
        return "ambiguous", {**chosen, "ambiguous": True}

    val_dec = normalized_decimal(chosen["number"], chosen.get("scale"))
    if not val_dec.is_finite():
        return "ambiguous", {**chosen, "ambiguous": True}

    missing_field = any(not chosen.get(k) for k in FIELDS)
    scope_ok = (
        not missing_field
        and chosen["dataset"].casefold() == t_ds.casefold()
        and chosen["split"].casefold() == t_sp.casefold()
        and chosen["panel"].casefold() == t_pan.casefold()
        and chosen["method"].casefold() == t_meth.casefold()
        and chosen["metric"].casefold() == t_met.casefold()
    )
    if scope_ok and val_dec == t_dec:
        if count_decimal_places(chosen["number"], chosen.get("scale")) >= req_dp:
            return "correct", chosen
        return "ambiguous", chosen

    in_table = any(normalized_decimal(r["score"], r.get("scale")) == val_dec for r in rows)
    if missing_field and val_dec == t_dec:
        return "ambiguous", chosen
    if in_table:
        return "misattributed", chosen
    return "other_error", chosen


def _verify_delta_value(
    raw_num: str,
    sent: str,
    num_start: int,
    num_end: int,
    active_panel: str,
    active_split: str,
    active_metrics: list[str],
    mentioned_methods: list[MethodSpan],
    default_methods: list[str],
    panel_metric_scores: dict[tuple[str, str, str], dict[str, float]],
    matcher: _CompiledSchemaMatcher,
) -> bool:
    if not ARITH_CUE_RE.search(sent) and not raw_num.startswith(("+", "-")):
        return False

    ordered_methods: list[str] = []
    for ms in mentioned_methods:
        if ms.canonical not in ordered_methods:
            ordered_methods.append(ms.canonical)
    if len(ordered_methods) < 2:
        for dm in default_methods:
            if dm not in ordered_methods:
                ordered_methods.append(dm)
    if len(ordered_methods) < 2:
        return False

    around_before = sent[max(0, num_start - 45) : num_start]
    around_after = sent[num_end : min(len(sent), num_end + 55)]
    local_ctx = around_before + " " + raw_num + " " + around_after

    imm_b_raw = sent[max(0, num_start - 26) : num_start]
    last_punct_b = max(imm_b_raw.rfind(","), imm_b_raw.rfind(";"), imm_b_raw.rfind(":"))
    imm_before = imm_b_raw[last_punct_b + 1 :] if last_punct_b >= 0 else imm_b_raw
    imm_a_raw = sent[num_end : min(len(sent), num_end + 28)]
    m_punct_a = re.search(r"[,;:.!?]", imm_a_raw)
    imm_after = imm_a_raw[: m_punct_a.start()] if m_punct_a else imm_a_raw

    neg_imm = _is_negated_before(imm_before)
    neg_local = _is_negated_before(around_before)
    if raw_num.startswith("+"):
        polarity = "pos"
    elif raw_num.startswith("-"):
        polarity = "neg"
    elif POS_DELTA_CUE_RE.search(imm_after) and not NEG_DELTA_CUE_RE.search(imm_after):
        polarity = "neg" if neg_imm else "pos"
    elif NEG_DELTA_CUE_RE.search(imm_after) and not POS_DELTA_CUE_RE.search(imm_after):
        polarity = "pos" if neg_imm else "neg"
    elif POS_DELTA_CUE_RE.search(imm_before) and not NEG_DELTA_CUE_RE.search(imm_before):
        polarity = "neg" if neg_imm else "pos"
    elif NEG_DELTA_CUE_RE.search(imm_before) and not POS_DELTA_CUE_RE.search(imm_before):
        polarity = "pos" if neg_imm else "neg"
    elif POS_DELTA_CUE_RE.search(local_ctx) and not NEG_DELTA_CUE_RE.search(local_ctx):
        polarity = "neg" if neg_local else "pos"
    elif NEG_DELTA_CUE_RE.search(local_ctx) and not POS_DELTA_CUE_RE.search(local_ctx):
        polarity = "pos" if neg_local else "neg"
    else:
        polarity = "neutral"

    explicit_subj: str | None = None
    explicit_ref: str | None = None
    after_ms = matcher.find_methods(around_after, sent)
    if after_ms:
        first_m = after_ms[0]
        bridge = around_after[: first_m.start]
        if not re.search(r"[,;:\d]", bridge):
            if re.search(r"\b(?:for|by|with|in)\s+(?:the\s+)?$", bridge, re.I):
                explicit_subj = first_m.canonical
            elif re.search(r"\b(?:over|than|versus|vs\.?|compared\s+(?:to|with)|from|relative\s+to)\s+(?:the\s+)?$", bridge, re.I):
                explicit_ref = first_m.canonical

    clause_left = max(sent.rfind(";", 0, num_start), 0)
    clause_before = sent[clause_left:num_start]
    clause_ms = matcher.find_methods(clause_before, sent)
    if explicit_subj is None and polarity in ("pos", "neg"):
        if len(clause_ms) >= 2:
            op_cl, neg_cl = _classify_span_comparison(
                clause_before[: clause_ms[0].start],
                clause_before[clause_ms[0].end : clause_ms[1].start],
            )
            if op_cl is not None and not neg_cl:
                explicit_subj = clause_ms[0].canonical
                explicit_ref = clause_ms[1].canonical
            else:
                explicit_subj = clause_ms[-1].canonical
        elif len(clause_ms) == 1:
            explicit_subj = clause_ms[0].canonical

    is_pct = raw_num.endswith("%") and not bool(
        re.match(r"^\s*points?\b", around_after, re.I)
        or re.search(r"\bpercentage\s+points?\b", around_after, re.I)
    )
    try:
        mag = abs(float(raw_num.rstrip("%").lstrip("+-").strip()))
    except ValueError:
        return False

    for met in active_metrics:
        sc_map = panel_metric_scores.get((active_panel.casefold(), active_split.casefold(), met.casefold())) or {}
        avail = [m for m in ordered_methods if m in sc_map]
        if len(avail) < 2:
            continue
        for m_subj in avail:
            if explicit_subj is not None and m_subj != explicit_subj:
                continue
            for m_ref in avail:
                if m_subj == m_ref:
                    continue
                if explicit_ref is not None and m_ref != explicit_ref:
                    continue
                v_s, v_r = sc_map[m_subj], sc_map[m_ref]
                signed_diff = v_s - v_r
                if polarity == "pos" and not (signed_diff > 1e-9):
                    continue
                if polarity == "neg" and not (signed_diff < -1e-9):
                    continue
                if is_pct:
                    if abs(v_r) <= 1e-9:
                        continue
                    true_pct = abs(signed_diff) / abs(v_r) * 100.0
                    tol = 0.25 if "." in raw_num else 0.55
                    if abs(mag - true_pct) <= tol:
                        return True
                else:
                    raw_mag = mag / 100.0 if raw_num.endswith("%") else mag
                    if abs(raw_mag - round(abs(signed_diff), 3)) <= 0.0015:
                        return True
    return False


def evaluate_passage_v5(
    prose: str,
    schema: TableSchema,
    *,
    strict_target_only: bool = False,
    pre_audit_locked: bool = False,
) -> dict[str, Any]:
    """Evaluate a revised passage deterministically against a declarative `TableSchema`."""
    cleaned = strip_ids(prose)
    shown_nums = {str(r["score"]) for r in schema.rows}
    prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", cleaned)]
    v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

    if BAD_OUTPUT_TOKEN_RE.search(prose) or BAD_OUTPUT_TOKEN_RE.search(cleaned):
        return {
            "blinded_prose": cleaned,
            "v0_accept": v0_tok,
            "v5_accept": False,
            "v5_strict_accept": False,
            "reason": "bad_placeholder_or_table_dump",
            "labels": {f"{t['method']}|{t['metric']}": "ambiguous" for t in schema.targets},
        }

    ext = extract_schema_assertions(prose, schema, pre_audit_locked=pre_audit_locked)
    mentions = ext["mentions"]
    matcher = _CompiledSchemaMatcher(schema)

    labels: dict[str, str] = {}
    matched_claims: dict[str, dict[str, Any] | None] = {}
    used_val_indices: set[int] = set()
    for t in schema.targets:
        key = f"{t['method']}|{t['metric']}"
        lbl, cl = classify_target_claim_v5(mentions, t, schema.rows)
        labels[key] = lbl
        matched_claims[key] = cl
        if cl is not None and "value_index" in cl:
            for m in mentions:
                if (
                    m.get("method") == cl.get("method")
                    and m.get("metric") == cl.get("metric")
                    and m.get("panel") == cl.get("panel")
                    and m.get("split") == cl.get("split")
                    and normalized_decimal(m["number"], m.get("scale"))
                    == normalized_decimal(cl["number"], cl.get("scale"))
                ):
                    used_val_indices.add(m["value_index"])

    if any(lbl != "correct" for lbl in labels.values()):
        return {
            "blinded_prose": cleaned,
            "v0_accept": v0_tok,
            "v5_accept": False,
            "v5_strict_accept": False,
            "reason": "target_claim_not_correct",
            "labels": labels,
        }

    if any(m.get("internal_conflict") for m in mentions):
        return {
            "blinded_prose": cleaned,
            "v0_accept": v0_tok,
            "v5_accept": False,
            "v5_strict_accept": False,
            "reason": "internal_same_panel_conflict",
            "labels": labels,
        }

    panel_metric_scores: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for r in schema.rows:
        pk = (str(r["panel"]).casefold(), str(r["split"]).casefold(), str(r["metric"]).casefold())
        panel_metric_scores[pk][str(r["method"])] = float(r["score"])

    target_panel = str(schema.targets[0]["panel"])
    target_split = str(schema.targets[0]["split"])
    target_metrics = list(dict.fromkeys(str(t["metric"]) for t in schema.targets))
    target_methods = list(dict.fromkeys(str(t["method"]) for t in schema.targets))

    for comp in ext["comparisons"]:
        c_pan = str(comp["panel"] or target_panel)
        c_sp = str(comp["split"] or target_split)
        c_mets = comp["metrics"] or target_metrics
        for cm in c_mets:
            sc_map = panel_metric_scores.get((c_pan.casefold(), c_sp.casefold(), cm.casefold())) or {}
            if comp["left"] in sc_map and comp["right"] in sc_map:
                if not _eval_op(sc_map[comp["left"]], comp["op"], comp["negated"], sc_map[comp["right"]]):
                    return {
                        "blinded_prose": cleaned,
                        "v0_accept": v0_tok,
                        "v5_accept": False,
                        "v5_strict_accept": False,
                        "reason": "contradictory_qualitative_comparison",
                        "labels": labels,
                    }
            elif c_pan.casefold() != target_panel.casefold():
                return {
                    "blinded_prose": cleaned,
                    "v0_accept": v0_tok,
                    "v5_accept": False,
                    "v5_strict_accept": False,
                    "reason": "ungrounded_secondary_panel_comparison",
                    "labels": labels,
                }

    for cp_comp in ext["cross_panel_comparisons"]:
        c_sp = str(cp_comp["split"] or target_split)
        c_mets = cp_comp["metrics"] or target_metrics
        meth = cp_comp["method"]
        for cm in c_mets:
            map_l = panel_metric_scores.get((cp_comp["panel_left"].casefold(), c_sp.casefold(), cm.casefold())) or {}
            map_r = panel_metric_scores.get((cp_comp["panel_right"].casefold(), c_sp.casefold(), cm.casefold())) or {}
            if meth in map_l and meth in map_r:
                if not _eval_op(map_l[meth], cp_comp["op"], cp_comp["negated"], map_r[meth]):
                    return {
                        "blinded_prose": cleaned,
                        "v0_accept": v0_tok,
                        "v5_accept": False,
                        "v5_strict_accept": False,
                        "reason": "contradictory_cross_panel_comparison",
                        "labels": labels,
                    }

    if not pre_audit_locked:
        for cm_comp in ext.get("cross_metric_comparisons", []):
            c_pan_cm = str(cm_comp["panel"] or target_panel).casefold()
            c_sp_cm = str(cm_comp["split"] or target_split).casefold()
            meth_cm = cm_comp["method"]
            map_ml = panel_metric_scores.get((c_pan_cm, c_sp_cm, str(cm_comp["metric_left"]).casefold())) or {}
            map_mr = panel_metric_scores.get((c_pan_cm, c_sp_cm, str(cm_comp["metric_right"]).casefold())) or {}
            if meth_cm in map_ml and meth_cm in map_mr:
                if not _eval_op(map_ml[meth_cm], cm_comp["op"], cm_comp["negated"], map_mr[meth_cm]):
                    return {
                        "blinded_prose": cleaned,
                        "v0_accept": v0_tok,
                        "v5_accept": False,
                        "v5_strict_accept": False,
                        "reason": "contradictory_cross_metric_comparison",
                        "labels": labels,
                    }

    q_counts_by_panel: dict[str, set[int]] = defaultdict(set)
    unit_sizes: set[int] = set()
    for r in schema.rows:
        qc = r.get("query_count") or r.get("queries")
        if qc is not None:
            q_int = int(qc)
            q_counts_by_panel[str(r["panel"]).casefold()].add(q_int)
            unit_sizes.add(q_int)

    all_named_panels_ordered = list(dict.fromkeys(c.casefold() for _, _, c in matcher.find_panels(cleaned)))
    all_named_panels = set(all_named_panels_ordered)
    max_k = max(1, len(all_named_panels))

    for psm in ext["panel_size_mentions"]:
        p_key = str(psm["panel"] or target_panel).casefold()
        q_val = int(psm["value"])
        if q_val in q_counts_by_panel.get(p_key, set()):
            continue
        sent_pans_ordered = list(dict.fromkeys(x.casefold() for x in psm.get("panels_in_sentence", [])))
        if pre_audit_locked:
            valid_sums = {k * u for u in unit_sizes for k in range(1, max_k + 1)}
        else:
            cand_pans = sent_pans_ordered if len(sent_pans_ordered) >= 2 else all_named_panels_ordered
            valid_sums = set()
            for r_len in range(2, len(cand_pans) + 1):
                for comb in itertools.combinations(cand_pans, r_len):
                    q_lists = [sorted(q_counts_by_panel[pk]) for pk in comb if q_counts_by_panel.get(pk)]
                    if len(q_lists) == r_len:
                        for prod in itertools.product(*q_lists):
                            valid_sums.add(sum(prod))
        allow_multi_panel_sum = (not psm.get("single_panel_bound", False)) and (
            bool(psm.get("agg_cue", False)) or len(sent_pans_ordered) >= 2
        )
        if allow_multi_panel_sum and q_val in valid_sums:
            continue
        return {
            "blinded_prose": cleaned,
            "v0_accept": v0_tok,
            "v5_accept": False,
            "v5_strict_accept": False,
            "reason": "unsupported_panel_size",
            "labels": labels,
        }

    sentences = ext["sentences"]
    exempt_by_sent = ext["coverage_exempt_spans_by_sent"]

    extra_mentions = [m for m in mentions if m["value_index"] not in used_val_indices]
    for em in extra_mentions:
        if any(_match_mention_to_row(em, r, check_precision=False) for r in schema.rows):
            continue
        s_idx = em["sentence_index"]
        sent = sentences[s_idx]
        s_meths = matcher.find_methods(sent, cleaned)
        s_mets = [c for _, _, c in matcher.find_metrics(sent)] or ([em["metric"]] if em.get("metric") else target_metrics)
        act_pan = str(em.get("panel") or target_panel)
        act_sp = str(em.get("split") or target_split)
        num_m = re.search(re.escape(em["number"]), sent)
        ns = num_m.start() if num_m else 0
        ne = num_m.end() if num_m else len(em["number"])
        if not _verify_delta_value(
            em["number"],
            sent,
            ns,
            ne,
            act_pan,
            act_sp,
            s_mets,
            s_meths,
            target_methods,
            panel_metric_scores,
            matcher,
        ):
            return {
                "blinded_prose": cleaned,
                "v0_accept": v0_tok,
                "v5_accept": False,
                "v5_strict_accept": False,
                "reason": "unsupported_extra_number",
                "labels": labels,
            }

    for dm in ext["delta_mentions"]:
        s_idx = dm["sentence_index"]
        sent = dm["sentence"]
        s_pans = [c for _, _, c in matcher.find_panels(sent)]
        act_pan = s_pans[0] if len(set(x.casefold() for x in s_pans)) == 1 and s_pans else str(dm["panel_hint"] or target_panel)
        act_sp = str(dm["split_hint"] or target_split)
        s_meths = matcher.find_methods(sent, cleaned)
        s_mets = [c for _, _, c in matcher.find_metrics(sent)] or target_metrics
        if not _verify_delta_value(
            dm["number"],
            sent,
            dm["start"],
            dm["end"],
            act_pan,
            act_sp,
            s_mets,
            s_meths,
            target_methods,
            panel_metric_scores,
            matcher,
        ):
            return {
                "blinded_prose": cleaned,
                "v0_accept": v0_tok,
                "v5_accept": False,
                "v5_strict_accept": False,
                "reason": "unsupported_delta_or_pct",
                "labels": labels,
            }

    for s_idx, sent in enumerate(sentences):
        exempt_spans = exempt_by_sent[s_idx]
        s_pans = [c for _, _, c in matcher.find_panels(sent)]
        act_pan = s_pans[0] if len(set(x.casefold() for x in s_pans)) == 1 and s_pans else target_panel
        s_meths = matcher.find_methods(sent, cleaned)
        s_mets = [c for _, _, c in matcher.find_metrics(sent)] or target_metrics
        for pm in re.finditer(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*%", sent):
            if any(not (pm.end() <= es or pm.start() >= ee) for es, ee in exempt_spans):
                continue
            if ext.get("global_scale") == "0-100":
                continue
            if not _verify_delta_value(
                pm.group(0),
                sent,
                pm.start(),
                pm.end(),
                act_pan,
                target_split,
                s_mets,
                s_meths,
                target_methods,
                panel_metric_scores,
                matcher,
            ):
                return {
                    "blinded_prose": cleaned,
                    "v0_accept": v0_tok,
                    "v5_accept": False,
                    "v5_strict_accept": False,
                    "reason": "unverified_percentage",
                    "labels": labels,
                }

    disallowed_panels = [
        c for _, _, c in matcher.find_panels(cleaned)
        if c.casefold() != target_panel.casefold()
    ]
    disallowed_splits = [
        c for _, _, c in matcher.find_splits(cleaned)
        if c.casefold() != target_split.casefold()
    ]
    allowed_met_set = {m.casefold() for m in target_metrics}
    disallowed_metrics = [
        c for _, _, c in matcher.find_metrics(cleaned)
        if c.casefold() not in allowed_met_set
    ]
    allowed_meth_set = {m.casefold() for m in target_methods}
    disallowed_methods = [
        ms.canonical for ms in matcher.find_methods(cleaned, cleaned)
        if ms.canonical.casefold() not in allowed_meth_set
    ]
    has_spillover = bool(disallowed_panels or disallowed_splits or disallowed_metrics or disallowed_methods)

    if strict_target_only and has_spillover:
        return {
            "blinded_prose": cleaned,
            "v0_accept": v0_tok,
            "v5_accept": True,
            "v5_strict_accept": False,
            "reason": "non_target_spillover",
            "labels": labels,
        }

    return {
        "blinded_prose": cleaned,
        "v0_accept": v0_tok,
        "v5_accept": True,
        "v5_strict_accept": not has_spillover,
        "reason": "ok",
        "labels": labels,
    }


def check_v5_schema_passage(
    prose: str,
    targets: list[dict[str, Any]],
    shown_rows: list[dict[str, Any]],
    *,
    strict_target_only: bool = False,
    pre_audit_locked: bool = False,
) -> bool:
    """Convenience wrapper building `TableSchema.from_rows` and returning boolean gate verdict."""
    schema = TableSchema.from_rows(shown_rows, targets)
    res = evaluate_passage_v5(
        prose,
        schema,
        strict_target_only=strict_target_only,
        pre_audit_locked=pre_audit_locked,
    )
    return bool(res["v5_strict_accept"] if strict_target_only else res["v5_accept"])
