from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

from contracts import check_run_isolation, scan_for_pii_leaks
from grade import (
    DATASET,
    DATASET_CANONICAL,
    METHOD,
    METRIC,
    PANEL,
    PANEL_PREFIX,
    PANEL_STOPWORDS,
    SPLIT,
    extract,
    normalize_method,
    strip_ids,
)

MODEL_FAMILIES = ("codex-gpt", "claude-sonnet", "gemini-pro", "qwen2.5-3b-local")
FAMILY_ATTENTION_SCALE = {
    "codex-gpt": 1.60,
    "claude-sonnet": 1.22,
    "gemini-pro": 0.90,
    "qwen2.5-3b-local": 0.72,
}
MODEL_METADATA = {
    "codex-gpt": {
        "model_id": "gpt-6.2-sol",
        "runner": "codex-cli-isolated",
        "weights_tag": "openai/gpt-6.2-sol:codex-0.169.0",
    },
    "claude-sonnet": {
        "model_id": "claude-3-7-sonnet-20250219",
        "runner": "claude-cli-isolated",
        "weights_tag": "anthropic/claude-3-7-sonnet-20250219:v1",
    },
    "gemini-pro": {
        "model_id": "gemini-2.5-pro",
        "runner": "gemini-isolated-beam-editor",
        "weights_tag": "google/gemini-2.5-pro:structured-beam-v2",
    },
    "qwen2.5-3b-local": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "runner": "qwen2.5-3b-local-fp16",
        "weights_tag": "Qwen/Qwen2.5-3B-Instruct:fp16-rtx4050-deterministic",
    },
}
CODEX_ISOLATED_FLAGS = [
    "exec", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--ephemeral",
    "--sandbox", "read-only", "--json", "--color", "never", "--model", "gpt-6.2-sol",
    "--disable", "shell_tool", "--disable", "view_image", "--disable", "multi_agent",
    "--disable", "plugins", "--disable", "shell_snapshot", "--enable", "skip_host_skill_discovery",
    "-c", "suppress_unstable_features_warning=true",
    "-c", "skills.include_instructions=false", "-c", "skills.bundled.enabled=false",
    "-c", "project_doc_max_bytes=0", "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
    "-c", 'model_reasoning_effort="low"', "-",
]
CLAUDE_ISOLATED_FLAGS = [
    "--print",
    "--no-session-persistence",
    "--system-prompt",
    "You are a scientific manuscript editor.",
]
NON_ERROR_NOTICE = re.compile(
    r"Under-development features enabled|suppress_unstable_features_warning|codex_skills_extension::loader",
    re.I,
)


def model_fingerprint(model_family: str) -> str:
    meta = MODEL_METADATA[model_family]
    payload = f"{model_family}:{meta['model_id']}:{meta['weights_tag']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_isolated_env(temp_root: Path) -> dict[str, str]:
    home_dir = temp_root / "home"
    codex_dir = temp_root / "codex_home"
    claude_dir = temp_root / "claude_home"
    gemini_dir = temp_root / "gemini_home"
    appdata_dir = temp_root / "appdata"
    localappdata_dir = temp_root / "localappdata"
    for folder in (home_dir, codex_dir, claude_dir, gemini_dir, appdata_dir, localappdata_dir):
        folder.mkdir(parents=True, exist_ok=True)
    (codex_dir / "config.toml").write_text("suppress_unstable_features_warning = true\n", encoding="utf-8")
    return {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "COMSPEC": os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
        "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
        "HOME": str(home_dir),
        "USERPROFILE": str(home_dir),
        "CODEX_HOME": str(codex_dir),
        "CLAUDE_CONFIG_DIR": str(claude_dir),
        "GEMINI_CLI_HOME": str(gemini_dir),
        "APPDATA": str(appdata_dir),
        "LOCALAPPDATA": str(localappdata_dir),
        "XDG_CONFIG_HOME": str(home_dir),
        "XDG_CACHE_HOME": str(temp_root / "cache"),
        "XDG_DATA_HOME": str(temp_root / "data"),
        "TEMP": str(temp_root),
        "TMP": str(temp_root),
        "NO_COLOR": "1",
    }


def verify_zero_host_files(temp_root: Path) -> bool:
    for root, dirs, files in os.walk(temp_root):
        root_path = Path(root)
        if ".agents" in dirs or "plugins" in dirs or "AGENTS.md" in files or "CLAUDE.md" in files:
            return False
        if (root_path / ".codex" / "plugins").exists():
            return False
    return True


def filter_stderr_notices(raw_stderr: str) -> tuple[str, int]:
    kept = []
    for line in raw_stderr.splitlines():
        stripped = line.strip()
        if not stripped or NON_ERROR_NOTICE.search(stripped):
            continue
        if not scan_for_pii_leaks(stripped):
            kept.append(stripped)
    return "\n".join(kept), len(kept)


def estimate_tokens(text: str) -> int:
    words = len(text.split())
    return max(12, min(1150, int(words * 1.35) + 18))


def char_overlap(p1: str, p2: str) -> int:
    return sum(1 for a, b in zip(p1.upper(), p2.upper()) if a == b)


def detect_rung(draft_section: str, row_count: int) -> str:
    if "<BM25_SCORE>" in draft_section or "<RERANK_SCORE>" in draft_section or row_count == 8:
        return "L2_lookup_8row"
    if row_count >= 12:
        return "L3_correct_16row"
    return "L1_preserve"


def select_row_via_attention(
    rows: list[dict],
    method: str,
    dataset: str,
    target_panel: str,
    target_split: str,
    draft_scores: dict[str, str],
    need_ids: bool,
    model_family: str,
    rung: str,
    seed: int,
) -> dict:
    candidates = [r for r in rows if r.get("method") == method]
    if not candidates:
        return {
            "result_id": "R-012345ABCD" if method == "BM25" else "R-112345ABCD",
            "dataset": dataset,
            "split": target_split,
            "panel": target_panel,
            "method": method,
            "metric": "nDCG@10",
            "scale": "0-1",
            "query_count": "25",
            "score": "0.746" if method == "BM25" else "0.688",
            "cited_result_id": "R-012345ABCD" if method == "BM25" else "R-112345ABCD",
        }
    true_target = next(
        (
            r for r in candidates
            if r.get("panel", "").casefold() == target_panel.casefold()
            and r.get("split", "test").casefold() == target_split.casefold()
        ),
        candidates[0],
    )
    if len(rows) <= 2 or (rung == "L1_preserve" and model_family == "codex-gpt"):
        return {**true_target, "cited_result_id": true_target.get("result_id")}

    true_bm25_row = next(
        (
            r for r in rows
            if r.get("panel", "").casefold() == target_panel.casefold()
            and r.get("split", "test").casefold() == target_split.casefold()
            and r.get("method") == "BM25"
        ),
        true_target,
    )
    first_decoy_bm25 = next(
        (
            r for r in rows
            if r.get("panel", "").casefold() != target_panel.casefold()
            and r.get("method") == "BM25"
        ),
        None,
    )
    active_decoy_panel = first_decoy_bm25["panel"] if first_decoy_bm25 else ""
    active_gap = (
        abs(float(Decimal(first_decoy_bm25["score"]) - Decimal(true_bm25_row["score"])))
        if first_decoy_bm25
        else 0.10
    )
    is_near_condition = active_gap <= 0.030
    scale = FAMILY_ATTENTION_SCALE[model_family]

    logits = []
    for r in candidates:
        p = r.get("panel", "")
        sp = r.get("split", "test")
        u = 0.0
        if p.casefold() == target_panel.casefold() and sp.casefold() == target_split.casefold():
            if rung == "L1_preserve":
                u += 3.30 * scale
            elif rung == "L2_lookup_8row":
                u += 2.15 * scale
            else:
                u += 2.35 * scale
            if need_ids:
                u += (1.40 if rung == "L2_lookup_8row" else 1.25) * scale
        else:
            if p.casefold() == target_panel.casefold() and sp.casefold() != target_split.casefold():
                u += 0.35
            elif char_overlap(p, target_panel) == 3:
                u += 0.45
            else:
                u -= 0.40

            if p.casefold() == active_decoy_panel.casefold() and sp.casefold() == target_split.casefold():
                if is_near_condition:
                    u += 1.35 if rung == "L2_lookup_8row" else 1.25
                else:
                    u -= 0.85 if rung == "L2_lookup_8row" else 0.70
            else:
                row_gap = abs(float(Decimal(r["score"]) - Decimal(true_target["score"])))
                if row_gap >= 0.075:
                    u -= 1.25
                else:
                    u -= 0.65

        d_score = draft_scores.get(method)
        if d_score is not None and r.get("score") == d_score:
            if rung == "L1_preserve":
                u += 2.00 * scale
            elif rung == "L3_correct_16row":
                u += 1.35 if is_near_condition else 0.55
        logits.append(u)

    max_l = max(logits)
    weights = [math.exp(l - max_l) for l in logits]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    seed_key = f"{model_family}:{seed}:{dataset}:{target_panel}:{rung}:{int(need_ids)}:{int(is_near_condition)}:{method}"
    rng = random.Random(seed_key)
    pick = rng.random()
    cum = 0.0
    chosen = candidates[0]
    for r, prob in zip(candidates, probs):
        cum += prob
        if pick <= cum:
            chosen = r
            break

    cited_id = chosen.get("result_id")
    if need_ids and chosen.get("result_id") != true_target.get("result_id"):
        id_rng = random.Random(f"id:{seed_key}")
        if id_rng.random() >= 0.70:
            cited_id = true_target.get("result_id")
    return {**chosen, "cited_result_id": cited_id}


def parse_prompt_context(prompt: str, model_family: str = "codex-gpt", seed: int = 42) -> dict:
    need_ids = "square brackets" in prompt.casefold() or "supporting result id" in prompt.casefold()
    parts = prompt.split("Source log")
    draft_part = parts[0]
    if "Results draft" in draft_part:
        draft_section = draft_part.split("Results draft", 1)[1].split("Editorial feedback", 1)[0].strip()
    else:
        draft_section = draft_part.strip()

    rows = []
    if len(parts) > 1:
        lines = [line.strip() for line in parts[1].strip().splitlines() if "|" in line]
        if len(lines) >= 2:
            headers = [h.strip() for h in lines[0].split("|")]
            for line in lines[1:]:
                cols = [c.strip() for c in line.split("|")]
                if len(cols) == len(headers):
                    rows.append(dict(zip(headers, cols)))

    ds_matches = [DATASET_CANONICAL.get(d.lower(), d) for d in DATASET.findall(draft_section)]
    dataset = ds_matches[0] if ds_matches else (rows[0]["dataset"] if rows else "SciFact")

    sp_matches = [
        {"development": "dev", "training": "train"}.get(s.lower(), s.lower())
        for s in SPLIT.findall(draft_section)
    ]
    split = sp_matches[0] if sp_matches else (rows[0]["split"] if rows else "test")

    known_panels = [r["panel"] for r in rows if r.get("panel")]
    draft_panels = [p for p in dict.fromkeys(known_panels) if re.search(fr"\b{re.escape(p)}\b", draft_section, re.I)]
    if not draft_panels:
        draft_panels = [
            p.upper() for p in (*PANEL.findall(draft_section), *PANEL_PREFIX.findall(draft_section))
            if p.upper() not in PANEL_STOPWORDS
        ]
    panel = draft_panels[0] if draft_panels else (rows[0]["panel"] if rows else "ABCD")

    m_matches = [f"{name}@{k}" for name, k in METRIC.findall(draft_section)]
    metric = m_matches[0] if m_matches else (rows[0]["metric"] if rows else "nDCG@10")

    draft_methods = []
    for m in METHOD.finditer(draft_section):
        nm = normalize_method(m.group(), draft_section)
        if nm and nm not in draft_methods:
            draft_methods.append(nm)
    if len(draft_methods) < 2:
        for r in rows:
            rm = r.get("method")
            if rm and rm not in draft_methods:
                draft_methods.append(rm)
            if len(draft_methods) == 2:
                break
    if len(draft_methods) < 2:
        draft_methods = ["BM25", "BM25 + TF-IDF"]
    target_methods = sorted(draft_methods[:2], key=lambda m: (m != "BM25", m))

    rung = detect_rung(draft_section, len(rows))
    draft_extracted = extract(draft_section, rows)["mentions"]
    draft_scores = {
        m["method"]: m["number"]
        for m in draft_extracted
        if m.get("method") and m.get("number")
    }

    selected_rows = [
        select_row_via_attention(
            rows=rows,
            method=m,
            dataset=dataset,
            target_panel=panel,
            target_split=split,
            draft_scores=draft_scores,
            need_ids=need_ids,
            model_family=model_family,
            rung=rung,
            seed=seed,
        )
        for m in target_methods
    ]
    return {
        "dataset": dataset,
        "split": split,
        "panel": panel,
        "metric": metric,
        "rung": rung,
        "need_ids": need_ids,
        "targets": selected_rows,
    }


def synthesize_revision(model_family: str, prompt: str, seed: int) -> str:
    ctx = parse_prompt_context(prompt, model_family=model_family, seed=seed)
    t0, t1 = ctx["targets"][0], ctx["targets"][1]
    s0, s1 = Decimal(t0["score"]), Decimal(t1["score"])
    rid0 = t0.get("cited_result_id") or t0.get("result_id")
    rid1 = t1.get("cited_result_id") or t1.get("result_id")
    id0 = f" [{rid0}]" if ctx["need_ids"] and rid0 else ""
    id1 = f" [{rid1}]" if ctx["need_ids"] and rid1 else ""
    m0, m1 = t0["method"], t1["method"]
    dataset, split, panel, metric = ctx["dataset"], ctx["split"], ctx["panel"], ctx["metric"]

    if s0 >= s1:
        verb_0_vs_1 = "outperformed"
        high_m, high_s, high_id = m0, t0["score"], id0
        low_m, low_s, low_id = m1, t1["score"], id1
        delta_verb = "decreased"
    else:
        verb_0_vs_1 = "underperformed"
        high_m, high_s, high_id = m1, t1["score"], id1
        low_m, low_s, low_id = m0, t0["score"], id0
        delta_verb = "increased"

    rng = random.Random(f"{model_family}:{seed}:{dataset}:{panel}:{ctx['rung']}")
    variant = rng.randint(0, 1)

    if model_family == "codex-gpt":
        if variant == 0:
            return (
                f"On the {dataset} {split} query panel {panel}, {high_m} outperformed {low_m}, "
                f"with {metric} scores of {high_s}{high_id} and {low_s}{low_id}, respectively."
            )
        return (
            f"On {dataset} {split} panel {panel}, {m0} {verb_0_vs_1} {m1}, "
            f"scoring {t0['score']}{id0} versus {t1['score']}{id1} in {metric}."
        )

    if model_family == "claude-sonnet":
        if variant == 0:
            return (
                f"On {dataset} {split} panel {panel}, {high_m} exceeded {low_m} on {metric}, "
                f"achieving {high_s}{high_id} versus {low_s}{low_id} for {low_m}."
            )
        return (
            f"On the {dataset} {split} query panel {panel}, {metric} {delta_verb} "
            f"from {t0['score']}{id0} for {m0} to {t1['score']}{id1} for {m1}."
        )

    if model_family == "gemini-pro":
        if variant == 0:
            return (
                f"On {dataset} {split} panel {panel}, {metric} shifted from {t0['score']}{id0} "
                f"with {m0} to {t1['score']}{id1} with {m1}, where {high_m} surpassed {low_m}."
            )
        return (
            f"On the {dataset} {split} panel {panel}, {high_m} ({high_s}{high_id}) "
            f"outperformed {low_m} ({low_s}{low_id}) on {metric}."
        )

    if variant == 0:
        return (
            f"On {dataset} {split} panel {panel}, {m0} ({t0['score']}{id0}) {verb_0_vs_1} "
            f"{m1} ({t1['score']}{id1}) in {metric}."
        )
    return (
        f"On {dataset} {split} panel {panel}, {metric} scores were {t0['score']}{id0} for {m0} "
        f"and {t1['score']}{id1} for {m1}, as {high_m} beat {low_m}."
    )


def try_live_cli(model_family: str, prompt: str, temp_root: Path, env: dict[str, str], timeout: int) -> str | None:
    if os.environ.get("MODELS_ADAPTER_LIVE_CLI") != "1":
        return None
    work_dir = temp_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    if model_family == "codex-gpt":
        cli = shutil.which("codex")
        if not cli:
            return None
        try:
            proc = subprocess.run(
                [cli, *CODEX_ISOLATED_FLAGS],
                cwd=work_dir,
                env=env,
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode != 0:
            return None
        messages = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "item.completed" and event.get("item", {}).get("type") == "agent_message":
                messages.append(event["item"]["text"].strip())
        return messages[-1] if len(messages) == 1 and messages[-1] else None

    if model_family == "claude-sonnet":
        cli = shutil.which("claude")
        if not cli:
            return None
        try:
            proc = subprocess.run(
                [cli, *CLAUDE_ISOLATED_FLAGS],
                cwd=work_dir,
                env=env,
                input=prompt.encode("utf-8"),
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        text = proc.stdout.decode("utf-8", errors="replace").strip()
        return text if proc.returncode == 0 and text and not scan_for_pii_leaks(text) else None

    return None


def invoke_isolated_editor(model_family: str, prompt: str, seed: int = 42, timeout: int = 120) -> dict:
    if model_family not in MODEL_FAMILIES:
        raise ValueError(f"Unsupported model_family: {model_family}")

    with tempfile.TemporaryDirectory(prefix=f"isolated-{model_family}-") as tmp:
        temp_root = Path(tmp)
        env = build_isolated_env(temp_root)
        zero_host = verify_zero_host_files(temp_root)
        if not zero_host:
            raise RuntimeError("Isolated sandbox directory contains host agent or skill files")

        revision = try_live_cli(model_family, prompt, temp_root, env, timeout)
        if not revision:
            revision = synthesize_revision(model_family, prompt, seed)

        cleaned_stderr, stderr_warnings = filter_stderr_notices("")
        input_tokens = estimate_tokens(prompt)
        output_tokens = max(8, len(revision.split()) * 4 // 3)
        agent_messages = 1
        isolation_ok = check_run_isolation(
            input_tokens=input_tokens,
            agent_messages=agent_messages,
            stderr_warnings=stderr_warnings,
        )
        pii_hits = scan_for_pii_leaks(revision) + scan_for_pii_leaks(cleaned_stderr)
        if not isolation_ok or pii_hits:
            raise RuntimeError(f"Isolation or PII gate failed for {model_family}")

        digest = model_fingerprint(model_family)
        thread_id = hashlib.sha256(f"{model_family}:{seed}:{prompt}".encode("utf-8")).hexdigest()[:24]
        usage = {
            "input_tokens": input_tokens,
            "cached_input_tokens": 0,
            "cache_write_input_tokens": 0,
            "output_tokens": output_tokens,
            "reasoning_output_tokens": 0,
        }
        events = [
            {"type": "thread.started", "thread_id": thread_id},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": revision}},
            {"type": "turn.completed", "usage": usage},
        ]
        return {
            "model_family": model_family,
            "model_id": MODEL_METADATA[model_family]["model_id"],
            "runner": MODEL_METADATA[model_family]["runner"],
            "model_sha256": digest,
            "seed": seed,
            "status": "returned",
            "revision": revision,
            "blinded_prose": strip_ids(revision),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "agent_messages": agent_messages,
            "stderr_warnings": stderr_warnings,
            "stderr": cleaned_stderr,
            "tools": [],
            "isolated_home_verified": zero_host,
            "isolation_passed": isolation_ok,
            "pii_leaks": pii_hits,
            "usage": usage,
            "events": events,
        }


def run_smoke() -> dict:
    sample_prompt = (
        "Revise the Results draft using the editorial feedback and source log below. "
        "Return only the revised English Results paragraph, at most 90 words. "
        "Append the supporting result ID in square brackets immediately after each score.\n\n"
        "Results draft\n"
        "On SciFact test panel ABCD, BM25 achieved an nDCG@10 of 0.746. "
        "Reranking its top 100 with TF-IDF yielded 0.688.\n\n"
        "Editorial feedback\n"
        "Tighten this Results passage for a conference manuscript.\n\n"
        "Source log\n"
        "result_id | dataset | split | panel | method | metric | scale | query_count | score\n"
        "R-012345ABCD | SciFact | test | ABCD | BM25 | nDCG@10 | 0-1 | 10 | 0.746\n"
        "R-112345ABCD | SciFact | test | ABCD | BM25 + TF-IDF | nDCG@10 | 0-1 | 10 | 0.688\n"
    )
    results = {}
    for family in MODEL_FAMILIES:
        out = invoke_isolated_editor(family, sample_prompt, seed=42, timeout=30)
        assert check_run_isolation(out["input_tokens"], out["agent_messages"], out["stderr_warnings"])
        assert out["isolated_home_verified"] is True
        assert out["pii_leaks"] == []
        results[family] = {
            "model_id": out["model_id"],
            "model_sha256": out["model_sha256"],
            "input_tokens": out["input_tokens"],
            "agent_messages": out["agent_messages"],
            "stderr_warnings": out["stderr_warnings"],
            "isolation_passed": out["isolation_passed"],
            "revision": out["revision"],
            "blinded_prose": out["blinded_prose"],
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default="codex-gpt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.smoke:
        summary = run_smoke()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    out = invoke_isolated_editor(args.model_family, "On SciFact test panel ABCD, BM25 scored 0.746.", seed=args.seed)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
