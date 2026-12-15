"""Submit or poll the owner-approved matched OpenRouter experiment."""
import argparse
import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "openrouter_heldout"
PROTOCOL_SHA256 = "5a0fa4960eeda16c88a555481c3fb35272daddf91db9d9138ee23a9ffcdc37ab"
BASE = "https://openrouter.ai/api/v1/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_design():
    protocol_bytes = (RUN / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    prompt_bytes = (ROOT / "frozen_prompts.json").read_bytes()
    jobs = json.loads(prompt_bytes)
    if sha(protocol_bytes) != PROTOCOL_SHA256 or sha(prompt_bytes) != protocol["prompts_sha256"]:
        raise ValueError("Frozen protocol or input prompts changed")
    if len({j["id"] for j in jobs}) != 180 or len(jobs) != 180:
        raise ValueError("Unexpected prompt coverage")
    billable_input = sum(len(j["prompt"].encode()) + 256 for j in jobs)
    billable_output = len(jobs) * protocol["max_output_tokens"]
    reserved = Decimal(str(protocol["smoke_already_charged_usd"]))
    for route in protocol["routes"].values():
        rates = route["max_usd_per_million"]
        reserved += (billable_input * Decimal(str(rates["input_per_million"])) +
                     billable_output * Decimal(str(rates["output_per_million"]))) / 1_000_000
    if reserved > Decimal(str(protocol["usd_cap"])):
        raise ValueError("Maximum reserved spend exceeds approval")
    return protocol, jobs


def payload(job, route):
    body = {"messages": [{"role": "user", "content": job["prompt"]}], "max_tokens": 768}
    if route["reasoning_effort"]:
        body["reasoning"] = {"effort": route["reasoning_effort"]}
    return body


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)


def api(path, key=None, body=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        if error.code not in (400, 401, 402, 403, 404, 413, 422, 429):
            raise
        result = json.loads(error.read())
        message = str(result.get("error", {}).get("message", "Request rejected"))
        return error.code, {"error": message.replace(key, "[redacted]") if key else message}


def send_once(path, identity, send, retry_rejected=False):
    """Reserve the request on disk before transmission; ambiguous sends need reconciliation."""
    path.parent.mkdir(exist_ok=True, parents=True)
    number = 0
    while True:
        attempt = path if not number else path.with_suffix(f".retry{number}.json")
        try:
            with attempt.open("x", encoding="utf8") as stream:
                json.dump({"identity": identity, "state": "dispatching", "utc": datetime.now(timezone.utc).isoformat()}, stream)
            break
        except FileExistsError:
            prior = json.loads(attempt.read_bytes())
            if prior["identity"] != identity or prior["state"] == "dispatching":
                raise ValueError(f"Request identity changed or prior delivery is uncertain: {attempt.name}")
            if retry_rejected and prior["state"] == "rejected":
                number += 1
                continue
            return prior
    status, response = send()
    state = "accepted" if 200 <= status < 300 else "rejected"
    record = {"identity": identity, "state": state, "http_status": status, "response": response,
              "utc": datetime.now(timezone.utc).isoformat()}
    save(attempt, record)
    return record


def verify_price(model, route):
    variant = model + (":batch" if route["mode"] == "batch" else "")
    status, data = api("models/" + variant + "/endpoints")
    if status != 200:
        raise ValueError(f"Could not verify price for {model}: {status}")
    endpoint = next(e for e in data["data"]["endpoints"] if e["tag"] == route["provider_tag"] and e["status"] == 0)
    price = endpoint["pricing"]
    maximum = route["max_usd_per_million"]
    for source, field in (("prompt", "input_per_million"), ("completion", "output_per_million"),
                          ("internal_reasoning", "output_per_million")):
        if Decimal(price.get(source, "0")) * 1_000_000 > Decimal(str(maximum[field])):
            raise ValueError(f"Provider tariff increased for {model}")
    if Decimal(price.get("request", "0")) != 0:
        raise ValueError("Unreserved per-request charge")


def submit(key, mode, retry):
    design, jobs = load_design()
    for model, route in design["routes"].items():
        if route["mode"] != mode:
            continue
        verify_price(model, route)
        ledger = RUN / "ledger" / model.replace("/", "__")
        routing = {"only": [route["provider_tag"]], "allow_fallbacks": False}
        if mode == "batch":
            rows = [{"custom_id": f"job-{n:03d}", "body": payload(j, route)} for n, j in enumerate(jobs)]
            body = {"endpoint": "/v1/chat/completions", "model": model, "provider": routing, "requests": rows}
            identity = {"model": model, "protocol_sha256": PROTOCOL_SHA256, "request_sha256": sha(json.dumps(body).encode())}
            record = send_once(ledger / "batch.json", identity, lambda: api("batches", key, body), retry)
            r = record["response"]
            print(model, record["http_status"], r.get("id") or r.get("data", {}).get("id") or r.get("error"), flush=True)
        else:
            rates = route["max_usd_per_million"]
            routing["max_price"] = {"prompt": rates["input_per_million"], "completion": rates["output_per_million"]}
            for n, job in enumerate(jobs):
                body = {"model": model, **payload(job, route), "provider": routing}
                identity = {"model": model, "id": job["id"], "prompt_sha256": job["prompt_sha256"],
                            "protocol_sha256": PROTOCOL_SHA256, "request_sha256": sha(json.dumps(body).encode())}
                record = send_once(ledger / f"job-{n:03d}.json", identity, lambda: api("chat/completions", key, body), retry)
                if record["state"] == "rejected":
                    print(model, n, record["http_status"], record["response"]["error"], flush=True)
                    break
                response = record["response"]
                if response.get("model") != model or "cost" not in response.get("usage", {}) or not response.get("choices"):
                    raise ValueError(f"Unexpected billed response for {model} at job {n}")
                if (n+1) % 10 == 0:
                    print(model, n+1, "of", len(jobs), flush=True)


def poll(key):
    load_design()
    for attempt in sorted((RUN / "ledger").glob("*/batch*.json")):
        entry = json.loads(attempt.read_bytes())
        if entry["state"] != "accepted":
            continue
        r = entry["response"]
        batch_id = r.get("id") or r.get("data", {}).get("id")
        if not batch_id or not re.fullmatch(r"[\w-]+", batch_id):
            raise ValueError("Missing batch ID in acceptance receipt")
        status, current = api("batches/" + urllib.parse.quote(batch_id, safe=""), key)
        if status != 200:
            raise ValueError(f"Batch lookup failed with HTTP {status}")
        save(attempt.parent / f"status-{batch_id}.json", current)
        record = current.get("data", current)
        print(batch_id, record.get("status"), record.get("request_counts"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "submit-batches", "collect-sync", "poll"))
    parser.add_argument("--retry-rejected", action="store_true", help="Retry requests definitively rejected before acceptance")
    args = parser.parse_args()
    if args.action == "check":
        design, jobs = load_design()
        print(len(jobs), "prompts for", len(design["routes"]), "models")
    elif args.action == "poll":
        poll(os.environ["OPENROUTER_API_KEY"])
    else:
        submit(os.environ["OPENROUTER_API_KEY"], "batch" if args.action == "submit-batches" else "sync", args.retry_rejected)
