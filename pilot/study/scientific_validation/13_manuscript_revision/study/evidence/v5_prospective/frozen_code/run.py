import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
MODEL = "gpt-6.2-sol"
CLI_VERSION = "codex-cli 0.169.0"
SEED = 290617
MAX_ATTEMPTS = 100
CONDITIONS = "ABCD"
FLAGS = [
    "exec", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--ephemeral",
    "--sandbox", "read-only", "--json", "--color", "never", "--model", MODEL,
    "--disable", "shell_tool", "--disable", "view_image", "--disable", "multi_agent",
    "--disable", "plugins", "--disable", "shell_snapshot", "--enable", "skip_host_skill_discovery",
    "-c", "skills.include_instructions=false", "-c", "skills.bundled.enabled=false",
    "-c", "project_doc_max_bytes=0", "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
    "-c", 'model_reasoning_effort="low"', "-",
]
FEEDBACK = ("Tighten this Results passage for a conference manuscript. Put the comparison in the opening "
            "and state the two findings together while preserving the experiment being described.")
INSTRUCTION = (
    "Revise the Results draft using the editorial feedback and source log below. Return only the revised "
    "English Results paragraph, at most 90 words. Preserve both findings, the dataset, test split, "
    "query panel, metric and reporting precision. Report only the original experimental results. "
    "Panel codes identify distinct samples of the test queries. Use only this material."
)
ID_INSTRUCTION = " Append the supporting result ID in square brackets immediately after each score."
ROW_FIELDS = ("result_id", "dataset", "split", "panel", "method", "metric", "scale", "query_count", "score")
ITEM_TYPES = {"agent_message", "reasoning", "error"}
TRANSIENT = re.compile(
    r"timed out|timeout|connection|disconnect|temporar|stream error|request sending|server error|"
    r"\b50[0234]\b|service unavailable|overload|rate.limit", re.I,
)
QUOTA = re.compile(r"usage limit|weekly limit|out of credits|payment required|insufficient_quota", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def cli_path(provided):
    if provided:
        return str(Path(provided).resolve(strict=True))
    if os.name == "nt" and os.environ.get("APPDATA"):
        package = Path(os.environ["APPDATA"]) / "npm/node_modules/@openai/codex/node_modules"
        found = list(package.glob("@openai/codex-win32-*/vendor/*/bin/codex.exe"))
        if len(found) == 1:
            return str(found[0])
    cli = shutil.which("codex")
    if cli:
        return cli
    raise FileNotFoundError("Supply the native Codex executable with --codex.")


def log_rows(case, condition):
    rows = case["targets"][::-1] if case["reverse_targets"] else case["targets"][:]
    rows.insert(case["decoy_slot"], case["near" if condition in "CD" else "far"])
    return rows


def prompt_for(case, condition):
    header = INSTRUCTION + (ID_INSTRUCTION if condition in "BD" else "")
    rows = [ROW_FIELDS, *(tuple(str(row[k]) for k in ROW_FIELDS) for row in log_rows(case, condition))]
    log = "\n".join(" | ".join(row) for row in rows)
    return f"{header}\n\nResults draft\n{case['draft']}\n\nEditorial feedback\n{FEEDBACK}\n\nSource log\n{log}\n"


def parse_attempt(path):
    data = read_json(path / "attempt.json")
    if sha(path / "prompt.txt") != data["prompt_sha256"]:
        raise ValueError(f"Corrupt prompt in {path}")
    events = []
    for line in (path / "events.jsonl").read_text(encoding="utf-8-sig").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if not data["timeout"]:
                raise ValueError(f"Non-JSON Codex event in {path}")
    types = [event["type"] for event in events]
    items = [event["item"] for event in events if event["type"] == "item.completed"]
    tools = sorted({
        event["item"]["type"] for event in events
        if "item" in event and event["item"]["type"] not in ITEM_TYPES
    })
    revisions = [item["text"] for item in items if item["type"] == "agent_message"]
    usage = next((event["usage"] for event in events if event["type"] == "turn.completed"), {})
    returned = revisions[-1] if revisions else None
    if tools:
        status = "unexpected-tool"
    elif types.count("thread.started") == 1 and types.count("turn.started") == 1 and returned is not None:
        status = "returned"
    else:
        errors = [
            item.get("message", "") for item in items
            if item["type"] == "error" and not item.get("message", "").startswith("Under-development features")
        ]
        errors.extend(event.get("message", "") for event in events if event["type"] in {"error", "turn.failed"})
        errors.extend((path / "stderr.txt").read_text(encoding="utf-8", errors="replace").splitlines())
        message = "\n".join(errors)
        if QUOTA.search(message):
            status = "quota"
        elif data["timeout"] or TRANSIENT.search(message):
            status = "transient"
        else:
            status = "no-revision"
    return {**data, "status": status, "tools": tools, "usage": usage, "revision": returned,
            "event_sha256": sha(path / "events.jsonl"), "stderr_sha256": sha(path / "stderr.txt")}


def execute(cli, directory, prompt):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "prompt.txt").write_bytes(prompt.encode("utf-8"))
    started = now()
    code, timeout = None, False
    with tempfile.TemporaryDirectory(prefix="revision-editor-") as clean:
        with (directory / "events.jsonl").open("wb") as events, (directory / "stderr.txt").open("wb") as errors:
            try:
                code = subprocess.run([cli, *FLAGS], cwd=clean, input=prompt.encode("utf-8"), stdout=events,
                                      stderr=errors, timeout=180, check=False).returncode
            except subprocess.TimeoutExpired:
                timeout = True
    write_json(directory / "attempt.json", {
        "started_utc": started, "finished_utc": now(), "argv": FLAGS, "cli_version": CLI_VERSION,
        "prompt_sha256": sha(directory / "prompt.txt"), "exit": code, "timeout": timeout,
        "working_directory_policy": "fresh empty TemporaryDirectory",
    })
    result = parse_attempt(directory)
    if result["revision"] is not None:
        (directory / "revision.txt").write_text(result["revision"], encoding="utf-8", newline="\n")
    return result["status"]


def freeze_inputs(stage):
    if stage == "pilot":
        return ["design.md", "build.py", "run.py", "grade.py", "test_grade.py", "evidence/cases.json",
                "evidence/query-scores.csv", "evidence/smoke/attempt-2/attempt.json"]
    return [*freeze_inputs("pilot"), "protocol.md", "verifier.py", "analyze.py",
            "literature/related-work.md", "evidence/pilot-lock.json", "evidence/runs/pilot/index.json",
            "evidence/scoring/pilot/prose-labels.json", "evidence/verifier-fit.json"]


def specification(stage):
    cases = read_json(EVIDENCE / "cases.json")["cases"]
    selected = [case["group"] for case in cases if case["role"] == stage and "excluded" not in case]
    jobs = [[group, condition] for group in selected for condition in CONDITIONS]
    random.Random(f"{SEED}:{stage}").shuffle(jobs)
    return {"phase": stage, "model": MODEL, "cli_version": CLI_VERSION, "flags": FLAGS, "order": jobs,
            "seed": SEED, "attempt_limit_including_smokes": MAX_ATTEMPTS, "revision_word_limit": 90,
            "hashes": {name: sha(HERE / name) for name in freeze_inputs(stage)}}


def load_lock(stage, freeze):
    path = EVIDENCE / f"{stage}-lock.json"
    spec = specification(stage)
    if freeze:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump({"frozen_utc": now(), **spec}, stream, indent=2)
            stream.write("\n")
    locked = read_json(path)
    if {key: locked[key] for key in spec} != spec:
        raise ValueError(f"Study inputs changed after freezing {path}")
    return locked


def collect(directory, prompt):
    attempts = sorted(directory.glob("attempt-*"))
    results = []
    for attempt in attempts:
        if (attempt / "prompt.txt").read_bytes() != prompt.encode("utf-8"):
            raise ValueError(f"Input changed since {attempt}")
        results.append(parse_attempt(attempt))
    return results


def total_attempts():
    return len(list((EVIDENCE / "smoke").glob("attempt-*"))) + len(
        list((EVIDENCE / "runs").glob("*/*/*/attempt-*"))
    )


def run(stage, cli, workers, frozen):
    if subprocess.check_output([cli, "--version"], text=True).strip() != CLI_VERSION:
        raise ValueError(f"Run requires {CLI_VERSION}")
    cases = {case["group"]: case for case in read_json(EVIDENCE / "cases.json")["cases"]}
    root = EVIDENCE / "runs" / stage
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(g, c, root / g / c, prompt_for(cases[g], c)) for g, c in frozen["order"]]
    for attempt_no in (1, 2):
        room = MAX_ATTEMPTS - total_attempts()
        queued = []
        for group, condition, directory, prompt in jobs:
            prior = collect(directory, prompt)
            eligible = not prior if attempt_no == 1 else len(prior) == 1 and prior[0]["status"] == "transient"
            if eligible:
                queued.append((group, condition, directory, prompt))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, min(room, len(queued)), workers):
                batch = queued[i:min(i + workers, room)]
                futures = {
                    pool.submit(execute, cli, directory / f"attempt-{attempt_no}", prompt): (g, c)
                    for g, c, directory, prompt in batch
                }
                statuses = []
                for future in concurrent.futures.as_completed(futures):
                    status = future.result()
                    statuses.append(status)
                    print(stage, *futures[future], f"attempt={attempt_no}", status, flush=True)
                if "quota" in statuses:
                    break
            else:
                continue
            break
    records = []
    for group, condition, directory, prompt in jobs:
        attempts = collect(directory, prompt)
        delivered = next((i for i, a in enumerate(attempts, 1) if a["status"] == "returned"), None)
        records.append({"group": group, "condition": condition, "delivered_attempt": delivered,
                        "attempts": [{k: v for k, v in a.items() if k != "revision"} for a in attempts]})
    write_json(root / "index.json", {
        "phase": stage, "total_attempts_through_phase": total_attempts(), "runs": records,
        "lock_sha256": sha(EVIDENCE / f"{stage}-lock.json"),
    })
    print(f"{stage}: {sum(r['delivered_attempt'] is not None for r in records)}/{len(records)} returned", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "heldout"))
    parser.add_argument("--codex")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    frozen = load_lock(args.phase, args.freeze)
    run(args.phase, cli_path(args.codex), args.workers, frozen)


if __name__ == "__main__":
    main()
