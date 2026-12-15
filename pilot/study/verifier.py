import argparse
import math
import re
from pathlib import Path

from grade import FIELDS, normalized, numeric_match
from run import EVIDENCE, log_rows, read_json, sha, write_json

SEED = 330176
TOKENS = re.compile(r"[a-z][a-z0-9]+", re.I)
FEATURES = [*(f"{k}_agreement" for k in FIELDS), "context_jaccard", "scaled_absolute_distance",
            "number_agreement"]


def features(claim, row):
    left = {x.casefold() for x in TOKENS.findall(claim["excerpt"])}
    right = {x.casefold() for x in TOKENS.findall(" ".join(row[k] for k in FIELDS if k != "panel"))}
    left.discard(claim["panel"].casefold())
    value = normalized(claim["number"], claim.get("scale"))
    distance = min(1.0, 10 * abs(float(value) - float(row["score"]))) if value.is_finite() else 1.0
    return [*(int(claim[k].casefold() == row[k].casefold()) for k in FIELDS),
            len(left & right) / len(left | right), distance,
            int(numeric_match(claim["number"], row["score"], claim.get("scale")))]


def probability(inputs, params):
    logit = params["intercept"] + sum(x * b for x, b in zip(inputs, params["coefficients"], strict=True))
    return 1 / (1 + math.exp(-logit))


def dev_examples(case):
    for distance in ("far", "near"):
        decoy = case[distance]
        rows = [*case["targets"], decoy]
        for i, target in enumerate(case["targets"]):
            claim = {k: target[k] for k in FIELDS}
            claim.update({"number": target["score"], "excerpt": case["draft"]})
            yield claim, rows, True
            alternative = decoy["score"] if i == 0 else case["targets"][0]["score"]
            yield {**claim, "number": alternative}, rows, False
            yield {**claim, "panel": decoy["panel"]}, rows, False


def summarize(acceptance, truth):
    return {
        "accepted": sum(acceptance), "evaluated": len(truth),
        "wrong_accepted": sum(a and not y for a, y in zip(acceptance, truth, strict=True)),
        "wrong_available": sum(not y for y in truth),
    }


def decisions(claim, rows, params):
    candidates = [features(claim, row) for row in rows]
    return (
        max(row[-1] for row in candidates) == 1,
        any(all(row[:len(FIELDS)]) and row[-1] for row in candidates),
        max(probability(row, params) for row in candidates),
    )


def fit(path):
    import sklearn
    from sklearn.linear_model import LogisticRegression

    cases = read_json(EVIDENCE / "cases.json")["cases"]
    development = [c for c in cases if c["role"] == "development" and "excluded" not in c]
    train = [c for c in development if not c["group"].endswith("-04")]
    validation = [c for c in development if c["group"].endswith("-04")]
    heldout = [c["group"] for c in cases if c["role"] == "heldout" and "excluded" not in c]
    assert len(train) >= 6 and len(validation) >= 3 and len(heldout) >= 12
    assert len({c["group"] for c in train + validation} | set(heldout)) == len(train + validation) + len(heldout)
    train_examples = [example for case in train for example in dev_examples(case)]
    train_pairs = [
        (features(claim, row), bool(supported and
                                   all(claim[k] == row[k] for k in FIELDS) and
                                   claim["number"] == row["score"]))
        for claim, rows, supported in train_examples for row in rows
    ]
    x, y = zip(*train_pairs, strict=True)
    assert any(y) and not all(y)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, random_state=SEED).fit(x, y)
    params = {"intercept": float(model.intercept_[0]), "coefficients": model.coef_[0].tolist()}
    assert max(abs(probability(row, params) - p) for row, p in zip(x, model.predict_proba(x)[:, 1])) < 1e-12
    val_examples = [example for case in validation for example in dev_examples(case)]
    baseline_numbers, baseline_fields, probabilities = zip(
        *(decisions(claim, rows, params) for claim, rows, _ in val_examples), strict=True)
    truth = [supported for _, _, supported in val_examples]
    points = [(t, summarize([p >= t for p in probabilities], truth)) for t in sorted({1.0, *probabilities})]
    threshold, main = min(points, key=lambda p: (p[1]["wrong_accepted"], -p[1]["accepted"], -p[0]))
    field = summarize(baseline_fields, truth)
    matched_threshold, matched = min(
        points, key=lambda p: (abs(p[1]["accepted"] - field["accepted"]), p[1]["wrong_accepted"], -p[0]))
    result = {
        "method": "scikit-learn LogisticRegression", "sklearn_version": sklearn.__version__,
        "input_manifest_sha256": sha(EVIDENCE / "cases.json"), "seed": SEED, "features": FEATURES,
        "parameters": model.get_params(), **params,
        "train_groups": [c["group"] for c in train], "validation_groups": [c["group"] for c in validation],
        "test_groups_reserved": heldout, "train_pairs": len(y), "train_positive_pairs": sum(y),
        "threshold": threshold, "field_coverage_threshold": matched_threshold,
        "validation": {"numeric": summarize(baseline_numbers, truth), "fields": field, "logistic": main,
                       "logistic_matched": matched},
    }
    if path.exists():
        assert read_json(path) == result, "Verifier refit differs from frozen artifact"
    else:
        write_json(path, result)
    print(f"Verifier trained with {len(y)} pairs from {len(train)} blocks; "
          f"threshold selected on {len(validation)} blocks.")


def evaluate(path, output):
    params = read_json(path)
    assert params["input_manifest_sha256"] == sha(EVIDENCE / "cases.json")
    cases = {c["group"]: c for c in read_json(EVIDENCE / "cases.json")["cases"]}
    directory = EVIDENCE / "scoring/heldout"
    prose = read_json(directory / "prose-labels.json")
    labels = {r["id"]: r for r in prose["rows"]}
    unblind = read_json(directory / "id-labels.json")
    assert sha(directory / "prose-labels.json") == unblind["prose_sha256"]
    assert {r["group"] for r in unblind["rows"]} <= set(params["test_groups_reserved"])
    summary, examples, excluded = {}, [], 0
    for entry in unblind["rows"]:
        scored = labels[entry["id"]]
        rows = log_rows(cases[entry["group"]], entry["condition"])
        for method, label in scored["labels"].items():
            claim = scored["claims"][method]
            if label in {"omitted", "ambiguous"} or not claim or any(not claim.get(k) for k in FIELDS):
                excluded += 1
                continue
            numeric, fields, p = decisions(claim, rows, params)
            examples.append({
                "blind_id": entry["id"], "group": entry["group"], "condition": entry["condition"],
                "method": method, "gold": label, "numeric": numeric, "fields": fields,
                "logistic": p >= params["threshold"],
                "logistic_matched": p >= params["field_coverage_threshold"],
                "probability": p,
            })
    truth = [x["gold"] == "correct" for x in examples]
    wrong_groups = {x["group"] for x in examples if x["gold"] != "correct"}
    for name in ("numeric", "fields", "logistic", "logistic_matched"):
        summary[name] = summarize([x[name] for x in examples], truth)
    result = {
        "prose_sha256": sha(directory / "prose-labels.json"), "fit_sha256": sha(path),
        "excluded_unresolved_or_omitted": excluded, "wrong_groups": len(wrong_groups),
        "informative": sum(truth) >= 20 and sum(not t for t in truth) >= 5 and len(wrong_groups) >= 3,
        "summary": summary, "examples": examples,
    }
    write_json(output, result)
    print(result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", "evaluate"))
    parser.add_argument("--fit", type=Path, default=EVIDENCE / "verifier-fit.json")
    parser.add_argument("--out", type=Path, default=EVIDENCE / "verifier-evaluation.json")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.fit)
    else:
        evaluate(args.fit, args.out)
