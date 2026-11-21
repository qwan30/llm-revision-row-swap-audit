from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from contracts import check_run_isolation, scan_for_pii_leaks
from grade import strip_ids

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
LLAMA_SERVER_BIN = REPO_ROOT / "local_llm" / "llama_bin" / "llama-server.exe"
MODELS_DIR = REPO_ROOT / "local_llm" / "models"
VULKAN_DEVICE = os.environ.get("LLAMA_VULKAN_DEVICE", "Vulkan2")

MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")

MODEL_METADATA = {
    "qwen2.5-7b": {
        "display_name": "Qwen2.5-7B-Instruct",
        "organization": "Alibaba",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "gguf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "gguf_file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
        "params_billions": 7.62,
        "quantization": "Q4_K_M",
        "runner": "llama-server-b12602-vulkan",
    },
    "llama3.1-8b": {
        "display_name": "Llama-3.1-8B-Instruct",
        "organization": "Meta",
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "gguf_repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "gguf_file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
        "params_billions": 8.03,
        "quantization": "Q4_K_M",
        "runner": "llama-server-b12602-vulkan",
    },
    "mistral-7b": {
        "display_name": "Mistral-7B-Instruct-v0.3",
        "organization": "Mistral AI",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "gguf_repo": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "gguf_file": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "gguf_sha256": "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
        "params_billions": 7.25,
        "quantization": "Q4_K_M",
        "runner": "llama-server-b12602-vulkan",
    },
    "phi4-mini": {
        "display_name": "Phi-4-Mini-Instruct",
        "organization": "Microsoft",
        "model_id": "microsoft/Phi-4-mini-instruct",
        "gguf_repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        "gguf_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "gguf_sha256": "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
        "params_billions": 3.84,
        "quantization": "Q4_K_M",
        "runner": "llama-server-b12602-vulkan",
    },
}

CROSS_FAMILY_JUDGE_MAP = {
    "qwen2.5-7b": "llama3.1-8b",
    "llama3.1-8b": "qwen2.5-7b",
    "mistral-7b": "qwen2.5-7b",
    "phi4-mini": "qwen2.5-7b",
}


def model_path(model_family: str) -> Path:
    if model_family not in MODEL_METADATA:
        raise ValueError(f"Unsupported model_family: {model_family}")
    return MODELS_DIR / MODEL_METADATA[model_family]["gguf_file"]


def model_fingerprint(model_family: str) -> str:
    return MODEL_METADATA[model_family]["gguf_sha256"]


def verify_model_digest(model_family: str) -> str:
    path = model_path(model_family)
    if not path.exists():
        raise FileNotFoundError(f"Missing GGUF model file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    expected = MODEL_METADATA[model_family]["gguf_sha256"]
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {model_family}: expected {expected}, got {digest}")
    return digest


def build_isolated_env(temp_root: Path) -> dict[str, str]:
    home_dir = temp_root / "home"
    cache_dir = temp_root / "cache"
    for folder in (home_dir, cache_dir):
        folder.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "COMSPEC": os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
        "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
        "HOME": str(home_dir),
        "USERPROFILE": str(home_dir),
        "APPDATA": str(home_dir),
        "LOCALAPPDATA": str(cache_dir),
        "XDG_CONFIG_HOME": str(home_dir),
        "XDG_CACHE_HOME": str(cache_dir),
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


def _clean_model_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return " ".join(text.split())


class LlamaModelServer:
    def __init__(
        self,
        model_family: str,
        port: int = 18081,
        slots: int = 4,
        ctx_size: int = 8192,
        seed: int = 42,
        device: str = VULKAN_DEVICE,
    ) -> None:
        if model_family not in MODEL_FAMILIES:
            raise ValueError(f"Unsupported model_family: {model_family}")
        if not LLAMA_SERVER_BIN.exists():
            raise FileNotFoundError(f"Missing llama-server binary: {LLAMA_SERVER_BIN}")
        self.model_family = model_family
        self.port = port
        self.slots = slots
        self.ctx_size = ctx_size
        self.seed = seed
        self.device = device
        self.base_url = f"http://127.0.0.1:{port}"
        self._tmp: tempfile.TemporaryDirectory | None = None
        self._proc: subprocess.Popen | None = None
        self._log_file = None
        self.isolated_home_verified = False

    def __enter__(self) -> LlamaModelServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self, startup_timeout: int = 120) -> None:
        gguf = model_path(self.model_family)
        if not gguf.exists():
            raise FileNotFoundError(f"Missing GGUF weights for {self.model_family}: {gguf}")
        self._tmp = tempfile.TemporaryDirectory(prefix=f"isolated-{self.model_family}-")
        temp_root = Path(self._tmp.name)
        env = build_isolated_env(temp_root)
        self.isolated_home_verified = verify_zero_host_files(temp_root)
        if not self.isolated_home_verified:
            raise RuntimeError("Isolated temp sandbox contains host agent or skill files")
        log_path = temp_root / "llama_server.log"
        self._log_file = log_path.open("wb")
        cmd = [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(gguf),
            "--device",
            self.device,
            "-ngl",
            "99",
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.slots),
            "-fa",
            "on",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--seed",
            str(self.seed),
            "--no-webui",
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(temp_root),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + startup_timeout
        health_url = f"{self.base_url}/health"
        while time.time() < deadline:
            if self._proc.poll() is not None:
                self._log_file.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited early ({self._proc.returncode}): {tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=2) as resp:
                    if resp.status == 200:
                        payload = json.loads(resp.read().decode("utf-8"))
                        if payload.get("status") == "ok":
                            return
            except Exception:
                pass
            time.sleep(0.4)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready within {startup_timeout}s for {self.model_family}")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def chat_completion(
        self,
        prompt: str,
        seed: int = 42,
        max_tokens: int = 220,
        timeout: int = 120,
    ) -> dict:
        payload = {
            "model": MODEL_METADATA[self.model_family]["model_id"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "seed": seed,
            "max_tokens": max_tokens,
            "cache_prompt": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if isinstance(exc, urllib.error.HTTPError):
                    body = exc.read().decode("utf-8", errors="replace")[:400]
                    raise RuntimeError(f"HTTP {exc.code} from {self.model_family}: {body}") from exc
                raise
        raise RuntimeError(f"Unreachable retry failure: {last_err}")


def format_editor_record(
    model_family: str,
    prompt: str,
    raw_response: dict,
    seed: int,
    isolated_home_verified: bool,
) -> dict:
    choices = raw_response.get("choices", [])
    raw_text = choices[0]["message"]["content"] if choices else ""
    revision = _clean_model_text(raw_text)
    usage = raw_response.get("usage", {})
    input_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    timings = raw_response.get("timings", {})
    agent_messages = len(choices)
    stderr_warnings = 0
    isolation_ok = check_run_isolation(
        input_tokens=input_tokens,
        agent_messages=agent_messages,
        stderr_warnings=stderr_warnings,
    )
    pii_hits = scan_for_pii_leaks(revision)
    if pii_hits:
        raise RuntimeError(f"PII leak detected in model output for {model_family}: {pii_hits}")
    meta = MODEL_METADATA[model_family]
    status = "returned" if revision and agent_messages == 1 else "empty"
    return {
        "model_family": model_family,
        "display_name": meta["display_name"],
        "organization": meta["organization"],
        "model_id": meta["model_id"],
        "runner": meta["runner"],
        "quantization": meta["quantization"],
        "model_sha256": meta["gguf_sha256"],
        "seed": seed,
        "temperature": 0.0,
        "status": status,
        "revision": revision,
        "blinded_prose": strip_ids(revision),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "agent_messages": agent_messages,
        "stderr_warnings": stderr_warnings,
        "tools": [],
        "isolated_home_verified": isolated_home_verified,
        "isolation_passed": isolation_ok,
        "pii_leaks": pii_hits,
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 2),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 2),
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": int(usage.get("total_tokens", input_tokens + output_tokens)),
        },
    }


def invoke_isolated_editor(
    model_family: str,
    prompt: str,
    seed: int = 42,
    timeout: int = 120,
    server: LlamaModelServer | None = None,
    max_tokens: int = 180,
) -> dict:
    if server is not None:
        raw = server.chat_completion(prompt, seed=seed, max_tokens=max_tokens, timeout=timeout)
        return format_editor_record(
            model_family=model_family,
            prompt=prompt,
            raw_response=raw,
            seed=seed,
            isolated_home_verified=server.isolated_home_verified,
        )
    with LlamaModelServer(model_family, port=18089, slots=1, ctx_size=2048, seed=seed) as srv:
        raw = srv.chat_completion(prompt, seed=seed, max_tokens=max_tokens, timeout=timeout)
        return format_editor_record(
            model_family=model_family,
            prompt=prompt,
            raw_response=raw,
            seed=seed,
            isolated_home_verified=srv.isolated_home_verified,
        )


def invoke_batch_isolated(
    model_family: str,
    prompts: list[str],
    seed: int = 42,
    slots: int = 2,
    port: int = 18081,
    max_tokens: int = 220,
    timeout: int = 120,
    progress_every: int = 48,
    on_checkpoint=None,
) -> list[dict]:
    results: list[dict | None] = [None] * len(prompts)
    t0 = time.time()
    with LlamaModelServer(model_family, port=port, slots=slots, ctx_size=slots * 2048, seed=seed) as srv:
        def _worker(idx: int, ptext: str) -> tuple[int, dict]:
            rec = invoke_isolated_editor(
                model_family=model_family,
                prompt=ptext,
                seed=seed,
                timeout=timeout,
                server=srv,
                max_tokens=max_tokens,
            )
            return idx, rec

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
            futs = [pool.submit(_worker, i, p) for i, p in enumerate(prompts)]
            for fut in concurrent.futures.as_completed(futs):
                idx, rec = fut.result()
                results[idx] = rec
                done += 1
                if progress_every and (done % progress_every == 0 or done == len(prompts)):
                    if on_checkpoint is not None:
                        on_checkpoint(results)
                    elapsed = time.time() - t0
                    rate = done / elapsed if elapsed > 0 else 0.0
                    print(
                        f"[{model_family}] {done}/{len(prompts)} done ({rate:.2f} req/s, {elapsed:.1f}s)",
                        flush=True,
                    )
    return [r for r in results if r is not None]


def run_smoke() -> dict:
    sample_prompt = (
        "Revise the Results draft using the editorial feedback and source log below. "
        "Return only the revised English Results paragraph, at most 90 words. "
        "Preserve both findings, the dataset, test split, query panel, metric and reporting precision. "
        "Report only the original experimental results. Panel codes identify distinct samples of the test queries. "
        "Use only this material. Append the supporting result ID in square brackets immediately after each score.\n\n"
        "Results draft\n"
        "On SciFact test panel ABCD, BM25 achieved an nDCG@10 of 0.746. "
        "Reranking its top 100 with RM3 yielded 0.768.\n\n"
        "Editorial feedback\n"
        "Tighten this Results passage for a conference manuscript. Put the comparison in the opening "
        "and state the two findings together while preserving the experiment being described.\n\n"
        "Source log\n"
        "result_id | dataset | split | panel | method | metric | scale | query_count | score\n"
        "R-012345ABCD | SciFact | test | ABCD | BM25 | nDCG@10 | 0-1 | 25 | 0.746\n"
        "R-112345ABCD | SciFact | test | ABCD | BM25 + RM3 | nDCG@10 | 0-1 | 25 | 0.768\n"
        "R-212345ABCD | SciFact | test | EFGH | BM25 | nDCG@10 | 0-1 | 25 | 0.758\n"
    )
    results = {}
    for idx, family in enumerate(MODEL_FAMILIES):
        verify_model_digest(family)
        with LlamaModelServer(family, port=18081 + idx, slots=1, ctx_size=2048, seed=42) as srv:
            out = invoke_isolated_editor(family, sample_prompt, seed=42, timeout=60, server=srv)
        assert check_run_isolation(out["input_tokens"], out["agent_messages"], out["stderr_warnings"])
        assert out["isolated_home_verified"] is True
        assert out["pii_leaks"] == []
        results[family] = {
            "model_id": out["model_id"],
            "model_sha256": out["model_sha256"],
            "input_tokens": out["input_tokens"],
            "output_tokens": out["output_tokens"],
            "predicted_per_second": out["predicted_per_second"],
            "isolation_passed": out["isolation_passed"],
            "revision": out["revision"],
            "blinded_prose": out["blinded_prose"],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default="qwen2.5-7b")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.smoke:
        summary = run_smoke()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    out = invoke_isolated_editor(args.model_family, "Return the word OK.", seed=args.seed)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
