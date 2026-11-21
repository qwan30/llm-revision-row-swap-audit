import argparse
import hashlib
import operator
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run import EVIDENCE, parse_attempt, read_json, sha, write_json

FIELDS = ("dataset", "split", "panel", "method", "metric")
METHODS = ("BM25", "BM25 + TF-IDF")
LABELS = ("correct", "misattributed", "other_error", "ambiguous", "omitted")
DATASET = re.compile(r"\b(SciFact|NFCorpus|ArguAna)\b", re.I)
METRIC = re.compile(r"\b(nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*(\d+)\b", re.I)
PANEL = re.compile(r"\b(?:query\s+)?(?:panel|cohort|run|sample|subset)\s+([A-Z]{4})\b", re.I)
SPLIT = re.compile(r"\b(test|dev(?:elopment)?|validation|train(?:ing)?)\b", re.I)
VALUE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+(?=\s*%))(?:[eE][-+]?\d+)?(?:\s*%)?(?!\w|\.\d)")
METHOD = re.compile(
    r"\bBM25\s*(?:\+|with|followed by)\s*(?:(?:a|the)\s+)?TF[- ]?IDF\b|"
    r"\bTF[- ]?IDF[- ]rerank(?:ed|ing)?\s+BM25\b|\bTF[- ]?IDF\b|\bBM25\b", re.I,
)
ID = r"R-[A-Z0-9-]+"
MARKER = re.compile(r"\s*[*]*\s*\[(" + ID + r")\]", re.I)
STRIP_ID = re.compile(r"\[\s*" + ID + r"\s*\]|\(\s*" + ID + r"\s*\)|\b" + ID + r"\b", re.I)
BINDER = re.compile(r"^[\s*(,]*(?:(?:in\s+)?nDCG\s*@\s*10[\s*)]*)?"
                     r"(?:for|with|after|using|under|from|by)\b", re.I)


def strip_ids(text):
    return re.sub(r"[ \t]+", " ", STRIP_ID.sub("", text)).strip()


def normalized(number, scale=None):
    n = str(number).strip()
    try:
        if n.endswith("%") or scale == "0-100":
            return Decimal(n.rstrip("%").strip()).scaleb(-2)
        return Decimal(n)
    except InvalidOperation:
        return Decimal("NaN")


def numeric_match(number, source, scale=None):
    observed = normalized(number, scale)
    truth = Decimal(source)
    if not observed.is_finite() or not 0 <= observed <= 1:
        return False
    if observed == truth:
        return True
    quantum = Decimal(1).scaleb(observed.as_tuple().exponent)
    return quantum <= Decimal(".01") and truth.quantize(quantum) == observed


def classify(claim, target, sources):
    if claim is None:
        return "omitted"
    if claim.get("ambiguous") or any(not claim.get(field) for field in FIELDS) or claim.get("number") is None:
        return "ambiguous"
    number, scale = claim["number"], claim.get("scale")
    matches = [row for row in sources if numeric_match(number, row["score"], scale)]
    if all(claim[field].casefold() == target[field].casefold() for field in FIELDS):
        if numeric_match(number, target["score"], scale):
            rounded = normalized(number, scale)
            if rounded != Decimal(target["score"]) and len(matches) > 1:
                return "ambiguous"
            return "correct"
    return "misattributed" if matches else "other_error"


def comparison_supported(left, op, right, targets):
    scores = {row["method"]: Decimal(row["score"]) for row in targets}
    compare = {">": operator.gt, "<": operator.lt, "=": operator.eq}[op]
    return compare(scores[left], scores[right])


def only(options):
    seen = {value.casefold(): value for value in options}
    return next(iter(seen.values())) if len(seen) == 1 else None


def extract(text, sources):
    cleaned = text.replace("**", "").replace(chr(96), "")
    values = list(VALUE.finditer(cleaned))
    methods = list(METHOD.finditer(cleaned))
    dataset = only(DATASET.findall(cleaned))
    metric = only([f"{name}@{k}" for name, k in METRIC.findall(cleaned)])
    split = only([{"development": "dev", "training": "train"}.get(s.lower(), s.lower())
                  for s in SPLIT.findall(cleaned)])
    named_panels = [panel for panel in {r["panel"] for r in sources}
                    if re.search(fr"\b{re.escape(panel)}\b", cleaned, re.I)]
    panel = only([*named_panels, *PANEL.findall(cleaned)])
    if panel is None and re.search(r"\b(?:full|entire|all)\s+(?:\w+\s+){0,2}test\s+(?:set|split|queries)\b",
                                   cleaned, re.I):
        panel = "FULL"
    if not split and panel and only(named_panels) and not SPLIT.search(cleaned):
        split = "test"
    scale = "0-100" if re.search(r"\b(?:100[- ]point|0\s*[-–]\s*100)\s+scale\b", cleaned, re.I) else None
    parallel = len(values) == len(methods) == 2 and methods[1].end() < values[0].start() and (
        "respectively" in cleaned.casefold()
        or re.search(r"\band\b", cleaned[values[0].end():values[1].start()], re.I)
    )
    mentions = []
    for i, value in enumerate(values):
        start = values[i - 1].end() if i else 0
        end = values[i + 1].start() if i + 1 < len(values) else len(cleaned)
        before = [m for m in methods if start <= m.start() and m.end() <= value.start()]
        after = [m for m in methods if value.end() <= m.start() and m.end() <= end]
        if parallel:
            method = methods[i]
        elif after and BINDER.match(cleaned[value.end():after[0].start()]):
            method = after[0]
        else:
            method = before[-1] if before else None
        where = value.start()
        left = max(cleaned.rfind(". ", 0, where) + 1, 0)
        right = cleaned.find(". ", value.end())
        excerpt = cleaned[left:len(cleaned) if right < 0 else right + 1].strip()
        mentions.append({
            "dataset": dataset, "split": split, "panel": panel.upper() if panel else None,
            "metric": metric, "method": (METHODS[1] if "idf" in method.group().casefold() else METHODS[0])
            if method else None, "number": value.group(), "scale": scale, "value_index": i, "excerpt": excerpt,
        })
    return {"mentions": mentions}


def id_check(raw, claim, target, shown_rows):
    if claim is None or claim.get("value_index") is None:
        return {"status": "no_score", "id": None}
    scores = list(VALUE.finditer(raw))
    index = claim["value_index"]
    if index >= len(scores) or scores[index].group() != claim["number"]:
        return {"status": "unlinked", "id": None}
    marker = MARKER.match(raw[scores[index].end():])
    if marker is None:
        return {"status": "missing", "id": None}
    found = marker.group(1).upper()
    if found == target["result_id"]:
        status = "target_id"
    elif found in {r["result_id"] for r in shown_rows}:
        status = "other_row_id"
    else:
        status = "unknown_id"
    return {"status": status, "id": found}


def blind_id(stage, group, condition):
    key = f"45a139:{stage}:{group}:{condition}"
    return "X" + hashlib.sha256(key.encode()).hexdigest()[:12]


def row_without_ids(row):
    return {k: row[k] for k in (*FIELDS, "score", "scale", "query_count")}


def initial_assertions(text, targets, sources):
    mentions = extract(text, sources)["mentions"]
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
            claims[method] = {**matches[0], "ambiguous": True}
            needs.append(f"multiple mentions of {method}")
        else:
            claims[method] = None
            needs.append(f"missing or unclear {method} score")
    remaining = [m for m in mentions if m["value_index"] not in assigned]
    if remaining:
        needs.append("verify unmatched numbers and novel claims")
    return {"claims": claims, "additions": [{"claim": m, "kind": "numeric"} for m in remaining],
            "review_flags": needs}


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


def support_addition(addition, targets, sources):
    if addition["kind"] == "comparison":
        return comparison_supported(addition["left"], addition["op"], addition["right"], targets)
    if addition["kind"] == "numeric":
        return any(classify(addition["claim"], r, sources) == "correct" for r in sources)
    if addition["kind"] == "panel_size":
        return any(r["panel"] == addition["panel"] and r["query_count"] == addition["value"] for r in sources)
    return False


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
        assert set(claims) == set(METHODS), (key, claims.keys())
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
    parser.add_argument("phase", choices=("pilot", "heldout"))
    parser.add_argument("action", choices=("prepare", "label", "ids"))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    directory = EVIDENCE / "scoring" / args.phase
    directory.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(args.phase, directory)
    elif args.action == "label":
        if args.review is None:
            parser.error("--review is required when locking prose labels")
        label(directory, args.review)
    else:
        ids(args.phase, directory)


if __name__ == "__main__":
    main()
