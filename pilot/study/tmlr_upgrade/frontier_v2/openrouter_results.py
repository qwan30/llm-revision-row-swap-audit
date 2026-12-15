"""Replay the seven-model OpenRouter study from receipt-bound responses."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

import aggregate_v6 as aggregate
import frontier_v2 as study
import openrouter_collection as collection


def index_batch_rows(rows, jobs):
    allowed = {f"job-{i:03d}": job["id"] for i, job in enumerate(jobs)}
    out = {}
    for row in rows:
        key = allowed.get(row["custom_id"])
        if key is None or key in out:
            raise ValueError("Duplicate or unknown result ID")
        out[key] = row
    return out


def availability_bounds(a, b):
    """Full-design difference if each unknown arm outcome has 0 to 2 hits."""
    if not a or len(a) != len(b):
        raise ValueError("Expected aligned blocks")
    def total(values, missing):
        return sum(missing if v is None else v for v in values)
    return ((total(a, 0) - total(b, 2)) * 50 / len(a),
            (total(a, 2) - total(b, 0)) * 50 / len(b))


def collect_model(model, route, jobs, paths):
    root = collection.RUN / "ledger" / model.replace("/", "__")
    outputs = {}
    cost = Decimal("0")
    statuses = []
    rows = {j["id"]: j for j in jobs}
    def read(path):
        paths.add(path)
        return json.loads(path.read_bytes())
    def accept(key, raw, provider=None):
        if key in outputs or raw["model"] not in (model, route["observed_smoke_model_revision"]):
            raise ValueError(f"Duplicate output or unexpected model at {key}")
        if provider and raw.get("provider") != provider:
            raise ValueError(f"Unexpected provider at {key}")
        choice, = raw["choices"]
        message = choice["message"]["content"]
        usage = raw["usage"]
        if (message is not None and not isinstance(message, str)) or not choice.get("finish_reason"):
            raise ValueError(f"Invalid completion at {key}")
        if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
            raise ValueError(f"Inconsistent usage at {key}")
        outputs[key] = {"text": message or "", "finish": choice["finish_reason"], "usage": usage,
                        "returned_model": raw["model"], "generation_id": raw["id"]}
    for path in sorted(root.glob("job-*.json" if route["mode"] == "sync" else "batch*.json")):
        record = read(path)
        ident = record["identity"]
        if ident["model"] != model or ident["protocol_sha256"] != collection.PROTOCOL_SHA256:
            raise ValueError("Receipt protocol or model mismatch")
        if record["state"] != "accepted":
            statuses.append({"state": record["state"], "http": record.get("http_status")})
            continue
        raw = record["response"]
        active = route
        if "amendment_sha256" in ident:
            apath = collection.RUN / "flash_route_amendment.json"
            amendment = read(apath)
            if amendment["model"] != model or study.sha_file(apath) != ident["amendment_sha256"] or amendment["protocol_sha256"] != collection.PROTOCOL_SHA256:
                raise ValueError("Batch provider amendment mismatch")
            active = amendment["route"]
        routing = {"only": [active["provider_tag"]], "allow_fallbacks": False}
        if route["mode"] == "sync":
            job = rows[ident["id"]]
            expected_name = f"job-{jobs.index(job):03d}"
            if path.name.split(".")[0] != expected_name or ident["prompt_sha256"] != job["prompt_sha256"]:
                raise ValueError("Request name or prompt hash mismatch")
            rates = active["max_usd_per_million"]
            routing["max_price"] = {"prompt": rates["input_per_million"], "completion": rates["output_per_million"]}
            body = {"model": model, **collection.payload(job, active), "provider": routing}
            accept(job["id"], raw, "DeepInfra")
            cost += Decimal(str(raw["usage"]["cost"]))
        else:
            requests = [{"custom_id": f"job-{n:03d}", "body": collection.payload(j, active)} for n,j in enumerate(jobs)]
            body = {"endpoint": "/v1/chat/completions", "model": model, "provider": routing, "requests": requests}
            state_path = root / ("status-" + raw["id"] + ".json")
            state = read(state_path) if state_path.exists() else raw
            if state["id"] != raw["id"] or state["model"] not in (model, route["observed_smoke_model_revision"]) or state["provider"] != raw["provider"]:
                raise ValueError("Batch status mismatch")
            statuses.append({"id": state["id"], "state": state["status"], "provider": state["provider"],
                             "counts": state["request_counts"], "error": state.get("error")})
            if state["status"] == "completed":
                indexed = index_batch_rows(state["results"], jobs)
                valid = 0
                for key, result in indexed.items():
                    if result.get("error"):
                        continue
                    if result["response"]["status_code"] != 200:
                        raise ValueError("Unexpected result HTTP status")
                    accept(key, result["response"]["body"], state["provider"])
                    valid += 1
                if len(indexed) != len(jobs) or valid != state["request_counts"]["completed"]:
                    raise ValueError("Final batch counts disagree with its rows")
                cost += Decimal(str(state["usage"]["cost"]))
        if ident["request_sha256"] != collection.sha(json.dumps(body).encode()):
            raise ValueError(f"Request payload digest mismatch: {path.name}")
    if len({v["generation_id"] for v in outputs.values()}) != len(outputs):
        raise ValueError("Generation IDs must be distinct")
    return outputs, cost, statuses


def build():
    protocol, jobs = collection.load_design()
    cases = study.load_all_cases()
    paths = {Path(__file__), Path(collection.__file__), Path(aggregate.__file__), collection.RUN / "protocol.json",
             study.INPUT, study.LOCK, Path(study.__file__), *(study.STUDY / p for p in study.verify_lock()["analysis_inputs"])}
    models = {}
    tested = []
    spent = Decimal(str(protocol["smoke_already_charged_usd"]))
    for model, route in protocol["routes"].items():
        outputs, cost, states = collect_model(model, route, jobs, paths)
        spent += cost
        reasons = [v["usage"].get("completion_tokens_details", {}).get("reasoning_tokens") for v in outputs.values()]
        quality = {"finish_reasons": dict(Counter(v["finish"] for v in outputs.values())),
                   "empty_output_ids": [k for k,v in outputs.items() if not v["text"].strip()],
                   "missing_ids": [j["id"] for j in jobs if j["id"] not in outputs],
                   "reasoning_tokens_reported": sum(n for n in reasons if n is not None),
                   "responses_without_reasoning_token_field": reasons.count(None)}
        stats = {"returned": len(outputs), "quality": quality, "settled_usd": str(cost), "requests": states,
                 "returned_models": dict(Counter(v["returned_model"] for v in outputs.values())), "contrasts": {}}
        models[model] = stats
        if len(outputs) != len(jobs):
            continue
        scores = {j["id"]: study.score_job(j, outputs[j["id"]]["text"], *cases) for j in jobs}
        for name, (metric, arm_a, arm_b) in aggregate.ENDPOINTS.items():
            ids = {a: sorted(j["id"] for j in jobs if j["study"]==name and j["arm"]==a) for a in (arm_a,arm_b)}
            if [k.split("/")[1] for k in ids[arm_a]] != [k.split("/")[1] for k in ids[arm_b]]:
                raise ValueError("Unmatched blocks")
            a,b = [[scores[k][metric] for k in ids[arm]] for arm in (arm_a,arm_b)]
            contrast = aggregate.summarize_pairs(name,a,b)
            censored = [[scores[k][metric] if outputs[k]["text"].strip() and outputs[k]["finish"]=="stop" else None
                         for k in ids[arm]] for arm in (arm_a,arm_b)]
            contrast["bounds_pp_if_blank_or_interrupted_outcomes_unknown"] = list(availability_bounds(*censored))
            contrast["blank_or_interrupted_counts"] = [arm.count(None) for arm in censored]
            stats["contrasts"][name] = contrast
            tested.append(contrast)
    adjusted = aggregate.holm([c["exact_signflip_p"] for c in tested] + [1.]*(21-len(tested)))
    for contrast,pval in zip(tested,adjusted):
        contrast["holm_p_21_planned"] = pval
    if spent > Decimal(str(protocol["usd_cap"])):
        raise ValueError("Settled spend exceeds approval")
    return {"status": "complete" if len(tested)==21 else "partial", "planned_responses": len(jobs)*len(models),
            "returned_responses": sum(m["returned"] for m in models.values()), "settled_usd_including_smoke": str(spent),
            "estimand": "Observable emitted text under the frozen scorer on every returned output. Blank or interrupted text can suppress stale-token detection. Sensitivity bounds allow zero to two hits for each such arm. Only full 180-response configurations receive contrasts. Holm covers all 21 planned contrasts.",
            "models": models, "input_sha256": {p.relative_to(study.STUDY).as_posix():study.sha_file(p) for p in sorted(paths)}}


def table_text(report):
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
             r"Configuration & Returned & Wave 1 & Study 3C & SciGen & Capped & Blank \\ \midrule"]
    for name, model in report["models"].items():
        returned = model["returned"]
        quality = model["quality"]
        planned = returned + len(quality["missing_ids"])
        label = name.split("/")[1].replace("deepseek-", "DeepSeek ").replace("-", " ")
        effects = [
            f"{model['contrasts'][key]['difference_pp']:+.2f}" if returned == planned else "--"
            for key in aggregate.ENDPOINTS
        ]
        row = [label, f"{returned}/{planned}", *effects,
               str(quality["finish_reasons"].get("length", 0)) if returned else "--",
               str(len(quality["empty_output_ids"])) if returned else "--"]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    return "\n".join(lines) + "\n"


def check_products(report, expected_tex, result_path, table_path):
    if json.loads(result_path.read_bytes()) != report:
        raise ValueError(f"{result_path.name} differs from the replayed collection")
    if table_path.read_bytes() != expected_tex.encode("utf8"):
        raise ValueError(f"{table_path.name} differs from the replayed collection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Reject a stale or modified result or manuscript table")
    args = parser.parse_args()
    report = build()
    result_path = collection.RUN / "results.json"
    table_path = study.STUDY / "paper_v6/generated_v6/hosted-table.tex"
    tex = table_text(report)
    if args.check:
        check_products(report, tex, result_path, table_path)
    else:
        collection.save(result_path, report)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(tex, encoding="utf8", newline="\n")
    print(report["status"], report["returned_responses"], "of", report["planned_responses"],
          "settled USD incl. smoke", report["settled_usd_including_smoke"])
