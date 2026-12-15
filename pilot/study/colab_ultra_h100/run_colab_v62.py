"""End-to-end Colab CLI v0.8.0 orchestrator for v6.2 Pillar 2 (Wave A) and Pillar 1 (Wave B)."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STUDY_DIR = HERE.parent
DELIVERABLES_DIR = STUDY_DIR / "deliverables_v6"
INPUT_ZIP_PATH = DELIVERABLES_DIR / "study_ultra_h100_input.zip"
RAW_DIR = DELIVERABLES_DIR / "ultra_v62_raw"
OUT_DIR = STUDY_DIR / "tmlr_upgrade" / "ultra_v62"

SESSION_NAME = "p1-v62"
INSTALL_PACKAGES = ("peft", "bitsandbytes", "accelerate", "mlflow", "scipy")
ADOPTABLE_ACCELERATORS = ("H100", "A100", "G4", "L4")
GPU_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("--gpu", "H100"),
    ("--gpu", "A100", "--high-mem"),
    ("--gpu", "A100"),
    ("--gpu", "G4"),
    ("--gpu", "L4"),
)
PINNED_ZIP_FILES = (
    "colab_ultra_h100/ultra_p1_h100_scaling.py",
    "colab_ultra_h100/ultra_p2_multiseed_bf16_lora.py",
    "colab_ultra_h100/ultra_drive_vault.py",
)
EXPLICIT_INPUT_FILES = (
    "study3b/local_inference.py",
    "evidence/v5_prospective/cases_v5.json",
    "paper/generated_v4/v5-minimal-pair-probes.tex",
    "tmlr_upgrade/external_verifier/tabfact200_items.json",
    "tmlr_upgrade/frontier_v2/frontier_v2.py",
    "tmlr_upgrade/frontier_v2/frozen_prompts.json",
    "tmlr_upgrade/frontier_v2/frontier_freeze.json",
    "tmlr_upgrade/frontier_v2/protocol.md",
    "tmlr_upgrade/colab_gpu_v6/scigen_sft_cases.json",
    "tmlr_upgrade/colab_gpu_v6/scigen_sft_lineage.tsv",
    "colab_ultra_h100/ultra_drive_vault.py",
    "colab_ultra_h100/ultra_p1_h100_scaling.py",
    "colab_ultra_h100/ultra_p2_multiseed_bf16_lora.py",
    "colab_ultra_h100/ultra_p3_tabfact_lora_critic.py",
)
DIR_COLLECT_SUFFIXES = frozenset({".py", ".json", ".tsv", ".md"})
DIR_COLLECT_SUBDIRS = (
    "tmlr_upgrade/study3c",
    "tmlr_upgrade/external_prose",
)
AUTH_ERROR_RE = re.compile(
    r"(?:status\s*[:=]?\s*401\b|\bhttp\s+401\b|\b401\s+unauthorized\b|\binvalid_grant\b|"
    r"\bunauthorized\b|token has been expired or revoked)",
    re.I,
)
TRANSIENT_503_MARKERS = (
    "503",
    "service unavailable",
    "temporarily unavailable",
    "try again later",
)
TRANSIENT_WS_MARKERS = (
    "websocketconnectionclosedexception",
    "connection is already closed",
    "connection reset",
    "remotedisconnected",
    "read timed out",
    "timeout waiting for",
)
KERNEL_READY_SENTINEL = "V62_KERNEL_READY"
TELEMETRY_SENTINEL = "V62_TELEMETRY_JSON:"
BUNDLE_SENTINEL = "V62_BUNDLE_JSON:"
LAUNCH_SENTINEL = "V62_LAUNCH_JSON:"
POLL_SENTINEL = "V62_POLL_JSON:"
ADOPT_SENTINEL = "V62_ADOPT_JSON:"
SECRET_RE = re.compile(
    rb"(?:sk-or-v1-[0-9a-f]{64}|sk-proj-[\w-]{40,}|AIza[0-9A-Za-z_-]{35}|"
    rb"hf_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)"
)
WIN_DRIVE_PATH_RE = re.compile(r"(?:^|[\s\"'(=`])[A-Za-z]:[\\/][A-Za-z0-9_.-]")


class AuthBlockedError(RuntimeError):
    """Raised when Colab CLI reports 401 or invalid_grant."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def resolve_colab_bin() -> str:
    env_bin = os.environ.get("COLAB_CLI_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / ("colab.exe" if os.name == "nt" else "colab")
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("Could not locate colab CLI binary on PATH or under ~/.local/bin.")


def collect_input_zip_files(study_dir: Path = STUDY_DIR) -> list[tuple[str, Path]]:
    entries: dict[str, Path] = {}
    for py_file in sorted(study_dir.glob("*.py")):
        if py_file.is_file() and not py_file.name.startswith("test_"):
            entries[f"study/{py_file.name}"] = py_file
    for rel in EXPLICIT_INPUT_FILES:
        src = study_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required input zip file: {rel}")
        entries[f"study/{rel}"] = src
    for subdir in DIR_COLLECT_SUBDIRS:
        base = study_dir / subdir
        if not base.is_dir():
            raise FileNotFoundError(f"Missing required input directory: {subdir}")
        for child in sorted(base.iterdir()):
            if (
                child.is_file()
                and child.suffix.lower() in DIR_COLLECT_SUFFIXES
                and not child.name.startswith("outputs_")
            ):
                entries[f"study/{subdir}/{child.name}"] = child
    return sorted(entries.items())


def build_input_zip(study_dir: Path = STUDY_DIR, output_zip: Path = INPUT_ZIP_PATH) -> dict[str, Any]:
    items = collect_input_zip_files(study_dir)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, src in items:
            info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 7, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, src.read_bytes())
    tmp_zip.replace(output_zip)

    pinned_digests: dict[str, str] = {}
    with zipfile.ZipFile(output_zip, "r") as zf:
        for rel in PINNED_ZIP_FILES:
            arcname = f"study/{rel}"
            disk_sha = sha256_file(study_dir / rel)
            zip_sha = sha256_bytes(zf.read(arcname))
            if zip_sha != disk_sha:
                raise RuntimeError(f"Zip SHA-256 mismatch for {rel}: zip={zip_sha} disk={disk_sha}")
            pinned_digests[rel] = zip_sha

    return {
        "zip_path": output_zip.name,
        "zip_sha256": sha256_file(output_zip),
        "zip_bytes": output_zip.stat().st_size,
        "n_files": len(items),
        "pinned_sha256": pinned_digests,
    }


def _check_auth_error(output: str) -> None:
    if AUTH_ERROR_RE.search(output):
        raise AuthBlockedError(output.strip()[:600])


def _is_transient_ws_error(output: str) -> bool:
    low = output.lower()
    return any(marker in low for marker in TRANSIENT_WS_MARKERS)


def run_colab_cmd(
    colab_bin: str,
    config_path: Path,
    args: list[str],
    *,
    stream: bool = False,
    check: bool = True,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str]:
    cmd = [colab_bin, "--config", str(config_path), *args]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    if extra_env:
        env.update(extra_env)

    if not stream:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            _check_auth_error(combined)
            if check:
                raise RuntimeError(f"colab {' '.join(args)} failed (rc={proc.returncode}):\n{combined}")
        return proc.returncode, combined

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    combined = "".join(lines)
    if rc != 0:
        _check_auth_error(combined)
        if check:
            raise RuntimeError(f"colab {' '.join(args)} failed (rc={rc})")
    return rc, combined


def _run_colab_exec_script(
    colab_bin: str,
    config_path: Path,
    session: str,
    code: str,
    *,
    env_vars: list[str] | None = None,
    timeout: int = 0,
    retries: int = 4,
    check: bool = True,
) -> tuple[int, str]:
    fd, tmp_name = tempfile.mkstemp(prefix="colab_v62_", suffix=".py")
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        tmp_path.write_text(code, encoding="utf-8", newline="\n")
        exec_args = ["exec", "-s", session, "--timeout", str(timeout), "-f", str(tmp_path)]
        for kv in env_vars or []:
            exec_args.extend(["--env", kv])
        rc = 1
        out = ""
        for attempt in range(1, retries + 1):
            rc, out = run_colab_cmd(
                colab_bin,
                config_path,
                exec_args,
                stream=True,
                check=False,
            )
            if rc == 0:
                return rc, out
            if attempt < retries and _is_transient_ws_error(out):
                wait_sec = 5 * attempt
                print(f"[ws-retry {attempt}/{retries}] transient kernel error; retrying in {wait_sec}s", flush=True)
                time.sleep(wait_sec)
                continue
            break
        if check and rc != 0:
            raise RuntimeError(f"colab exec failed (rc={rc})")
        return rc, out
    finally:
        tmp_path.unlink(missing_ok=True)


def resolve_colab_tool_python() -> str | None:
    candidates: list[Path] = []
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        candidates.append(Path(appdata) / "uv/tools/google-colab-cli/Scripts/python.exe")
    candidates.extend(
        [
            Path.home() / "AppData/Roaming/uv/tools/google-colab-cli/Scripts/python.exe",
            Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def try_adopt_browser_gpu_session(
    config_path: Path,
    session: str,
    *,
    wait_sec: int = 90,
    poll_interval_sec: int = 10,
) -> tuple[str, ...] | None:
    tool_py = resolve_colab_tool_python()
    if tool_py is None or wait_sec < 0:
        return None

    probe_code = f"""
import json, sys
from pathlib import Path
from colab_cli.common import state
from colab_cli.state import SessionState, StateStore

cfg_path = sys.argv[1]
sess_name = sys.argv[2]
allowed = {list(ADOPTABLE_ACCELERATORS)!r}
rank = {{name: idx for idx, name in enumerate(allowed)}}

default_cfg = Path.home() / ".config/colab-cli/sessions.json"
protected_endpoints = set()
if default_cfg.is_file():
    for existing in StateStore(str(default_cfg)).list().values():
        if existing.name != sess_name and existing.endpoint:
            protected_endpoints.add(existing.endpoint)

assignments = state.client.list_assignments()
matches = [
    a for a in assignments
    if a.accelerator.value in rank and a.endpoint not in protected_endpoints
]
if not matches:
    print("{ADOPT_SENTINEL}" + json.dumps({{"adopted": False, "total_assignments": len(assignments)}}), flush=True)
    sys.exit(0)

matches.sort(key=lambda a: (rank[a.accelerator.value], 0 if a.machine_shape.name == "HIGH_RAM" else 1))
chosen = matches[0]
store = StateStore(cfg_path)
store.add(
    SessionState(
        name=sess_name,
        token=chosen.runtime_proxy_info.token,
        url=chosen.runtime_proxy_info.url,
        endpoint=chosen.endpoint,
        token_expires_at=chosen.runtime_proxy_info.expires_at(),
        variant="GPU",
        accelerator=chosen.accelerator.value,
        machine_shape=chosen.machine_shape.name,
    )
)
print(
    "{ADOPT_SENTINEL}"
    + json.dumps(
        {{
            "adopted": True,
            "endpoint": chosen.endpoint,
            "accelerator": chosen.accelerator.value,
            "machine_shape": chosen.machine_shape.name,
        }}
    ),
    flush=True,
)
"""
    deadline = time.monotonic() + max(0, wait_sec)
    attempt = 0
    while True:
        attempt += 1
        proc = subprocess.run(
            [tool_py, "-c", probe_code, str(config_path), session],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            _check_auth_error(combined)
            print(f"[adopt poll {attempt}] probe returned rc={proc.returncode}: {combined.strip()[:240]}", flush=True)
        else:
            info = _extract_sentinel_json(combined, ADOPT_SENTINEL)
            if info.get("adopted"):
                acc = str(info["accelerator"])
                shape = str(info["machine_shape"])
                print(f"[adopt] adopted active server GPU assignment: {acc} ({shape}) -> session {session}", flush=True)
                return ("--adopted", acc, shape)
            print(
                f"[adopt poll {attempt}] no untracked GPU assignment yet (server_assignments={info.get('total_assignments', 0)})",
                flush=True,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(float(poll_interval_sec), remaining))


def allocate_gpu_session(
    colab_bin: str,
    config_path: Path,
    session: str,
    candidates: tuple[tuple[str, ...], ...] = GPU_CANDIDATES,
    *,
    rounds: int = 3,
    retry_sleep_sec: int = 45,
    adopt_wait_sec: int = 90,
) -> tuple[str, ...]:
    adopted = try_adopt_browser_gpu_session(config_path, session, wait_sec=adopt_wait_sec)
    if adopted is not None:
        return adopted

    assign_env = {
        "COLAB_CLI_ASSIGN_RETRIES": "3",
        "COLAB_CLI_RETRY_BACKOFF": "10",
    }
    last_errors: list[str] = []
    for round_idx in range(1, rounds + 1):
        saw_503 = False
        for flags in candidates:
            label = " ".join(flags)
            print(f"[alloc round {round_idx}/{rounds}] trying colab new -s {session} {label}", flush=True)
            rc, out = run_colab_cmd(
                colab_bin,
                config_path,
                ["new", "-s", session, *flags],
                stream=True,
                check=False,
                extra_env=assign_env,
            )
            if rc == 0:
                print(f"[alloc] acquired session {session} with {label}", flush=True)
                return flags
            low = out.lower()
            if any(m in low for m in TRANSIENT_503_MARKERS):
                saw_503 = True
            last_errors.append(f"{label}: {out.strip().splitlines()[-1] if out.strip() else rc}")
        if round_idx < rounds and saw_503:
            print(f"[alloc] all attempts hit 503/unavailable; sleeping {retry_sleep_sec}s before retry", flush=True)
            time.sleep(retry_sleep_sec)
        elif round_idx < rounds:
            break
    raise RuntimeError("Failed to allocate any Colab GPU session:\n" + "\n".join(last_errors[-8:]))


def wait_for_kernel_ready(colab_bin: str, config_path: Path, session: str) -> None:
    time.sleep(5)
    for attempt in range(1, 9):
        rc, out = _run_colab_exec_script(
            colab_bin,
            config_path,
            session,
            f'print("{KERNEL_READY_SENTINEL}", flush=True)\n',
            timeout=60,
            retries=1,
            check=False,
        )
        if rc == 0 and KERNEL_READY_SENTINEL in out:
            return
        print(f"[kernel-wait {attempt}/8] kernel not ready yet (rc={rc}); waiting 5s", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Colab kernel for session {session} did not become ready.")


def stop_session(colab_bin: str, config_path: Path, session: str) -> None:
    rc, out = run_colab_cmd(colab_bin, config_path, ["stop", "-s", session], stream=True, check=False)
    if rc != 0:
        print(f"[warn] colab stop -s {session} returned {rc}: {out.strip()}", flush=True)


def _extract_sentinel_json(output: str, sentinel: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if stripped.startswith(sentinel):
            return json.loads(stripped[len(sentinel) :].strip())
    raise RuntimeError(f"Expected {sentinel} in remote output, not found.")


def install_vm_packages(colab_bin: str, config_path: Path, session: str) -> None:
    print(f"[setup] installing packages: {', '.join(INSTALL_PACKAGES)}", flush=True)
    for attempt in range(1, 4):
        rc, out = run_colab_cmd(
            colab_bin,
            config_path,
            ["install", "-s", session, *INSTALL_PACKAGES],
            stream=True,
            check=False,
        )
        if rc == 0:
            return
        if attempt < 3 and _is_transient_ws_error(out):
            wait_sec = 6 * attempt
            print(f"[install-retry {attempt}/3] websocket dropped; retrying in {wait_sec}s", flush=True)
            time.sleep(wait_sec)
            continue
        break

    fallback_code = f"""
import subprocess, sys
pkgs = {list(INSTALL_PACKAGES)!r}
try:
    subprocess.check_call(["uv", "pip", "install", "--system", *pkgs])
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
print("V62_PIP_OK", flush=True)
"""
    rc, out = _run_colab_exec_script(colab_bin, config_path, session, fallback_code, timeout=0, retries=3, check=True)
    if "V62_PIP_OK" not in out:
        raise RuntimeError(f"Package installation fallback failed (rc={rc})")


def setup_vm(colab_bin: str, config_path: Path, session: str, input_zip: Path) -> dict[str, Any]:
    print(f"[setup] uploading {input_zip.name} to /content/study_colab_input.zip", flush=True)
    run_colab_cmd(
        colab_bin,
        config_path,
        ["upload", "-s", session, str(input_zip), "/content/study_colab_input.zip"],
        stream=True,
        check=True,
    )
    wait_for_kernel_ready(colab_bin, config_path, session)
    install_vm_packages(colab_bin, config_path, session)

    setup_code = f"""
import json, shutil, subprocess, sys, zipfile
from pathlib import Path
import torch, transformers, peft, bitsandbytes

work_root = Path("/content/work")
if work_root.exists():
    shutil.rmtree(work_root)
work_root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/study_colab_input.zip", "r") as zf:
    zf.extractall(work_root)

study_dir = work_root / "study"
lineage = study_dir / "tmlr_upgrade/colab_gpu_v6/scigen_sft_lineage.tsv"
chk = subprocess.run(
    [sys.executable, str(study_dir / "verify_freeze.py"), "--lineage-only", str(lineage)],
    cwd=study_dir,
    capture_output=True,
    text=True,
    check=True,
)
print(chk.stdout.strip(), flush=True)

props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
telemetry = {{
    "cuda_available": bool(torch.cuda.is_available()),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "gpu_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    "vram_gb": round(props.total_memory / (1024**3), 2) if props is not None else 0.0,
    "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    "disk_free_gb": round(shutil.disk_usage("/content").free / (1024**3), 2),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "peft_version": peft.__version__,
    "bitsandbytes_version": bitsandbytes.__version__,
    "cuda_version": getattr(torch.version, "cuda", None),
}}
print("{TELEMETRY_SENTINEL}" + json.dumps(telemetry, sort_keys=True), flush=True)
"""
    _, out = _run_colab_exec_script(colab_bin, config_path, session, setup_code, timeout=0, retries=4, check=True)
    telemetry = _extract_sentinel_json(out, TELEMETRY_SENTINEL)
    if not telemetry.get("cuda_available"):
        raise RuntimeError(f"Allocated Colab VM lacks CUDA GPU: {telemetry}")
    return telemetry


def exec_remote_script(
    colab_bin: str,
    config_path: Path,
    session: str,
    job_tag: str,
    argv: list[str],
    *,
    env_vars: list[str] | None = None,
) -> tuple[int, str]:
    launch_code = f"""
import json, os, subprocess, sys
from pathlib import Path

log_dir = Path("/content/ultra_vault/logs")
log_dir.mkdir(parents=True, exist_ok=True)
log_path = log_dir / "{job_tag}.log"
rc_path = log_dir / "{job_tag}.rc"
pid_path = log_dir / "{job_tag}.pid"
wrapper_path = log_dir / "{job_tag}_wrapper.py"

for p in (log_path, rc_path, pid_path):
    p.unlink(missing_ok=True)

wrapper_src = '''import os, subprocess, sys
from pathlib import Path
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
log_path = Path(sys.argv[1])
rc_path = Path(sys.argv[2])
cmd = [sys.executable, *sys.argv[3:]]
with log_path.open("wb") as fh:
    proc = subprocess.Popen(cmd, cwd="/content/work/study", env=env, stdout=fh, stderr=subprocess.STDOUT)
    rc = proc.wait()
rc_path.write_text(str(rc), encoding="utf-8")
'''
wrapper_path.write_text(wrapper_src, encoding="utf-8")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(
    [sys.executable, str(wrapper_path), str(log_path), str(rc_path), *{argv!r}],
    cwd="/content/work/study",
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pid_path.write_text(str(proc.pid), encoding="utf-8")
print("{LAUNCH_SENTINEL}" + json.dumps({{"pid": proc.pid, "log_path": str(log_path), "rc_path": str(rc_path)}}), flush=True)
"""
    _, launch_out = _run_colab_exec_script(
        colab_bin,
        config_path,
        session,
        launch_code,
        env_vars=env_vars,
        timeout=0,
        retries=4,
        check=True,
    )
    launch_info = _extract_sentinel_json(launch_out, LAUNCH_SENTINEL)
    pid = int(launch_info["pid"])
    offset = 0
    collected: list[str] = []

    while True:
        poll_code = f"""
import json, os, time
from pathlib import Path

log_path = Path("/content/ultra_vault/logs/{job_tag}.log")
rc_path = Path("/content/ultra_vault/logs/{job_tag}.rc")
pid = {pid}
offset = {offset}
deadline = time.monotonic() + 30.0
done_rc = None

def is_alive(p: int) -> bool:
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False

while True:
    if log_path.is_file():
        size = log_path.stat().st_size
        if size > offset:
            with log_path.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read(size - offset)
            offset = size
            print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
    if rc_path.is_file():
        done_rc = int(rc_path.read_text(encoding="utf-8").strip())
        if log_path.is_file() and log_path.stat().st_size > offset:
            with log_path.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read()
            offset += len(chunk)
            print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
        break
    if not is_alive(pid):
        time.sleep(0.5)
        if rc_path.is_file():
            done_rc = int(rc_path.read_text(encoding="utf-8").strip())
        else:
            done_rc = -1
        break
    if time.monotonic() >= deadline:
        break
    time.sleep(2.0)

print("\\n{POLL_SENTINEL}" + json.dumps({{"offset": offset, "done_rc": done_rc}}), flush=True)
"""
        rc, poll_out = _run_colab_exec_script(
            colab_bin,
            config_path,
            session,
            poll_code,
            timeout=120,
            retries=5,
            check=True,
        )
        _ = rc
        collected.append(poll_out)
        status = _extract_sentinel_json(poll_out, POLL_SENTINEL)
        offset = int(status["offset"])
        if status["done_rc"] is not None:
            return int(status["done_rc"]), "".join(collected)


def package_and_download_vault(
    colab_bin: str,
    config_path: Path,
    session: str,
    local_zip: Path,
) -> dict[str, Any]:
    pkg_code = f"""
import json, sys
sys.path.insert(0, "/content/work/study/colab_ultra_h100")
import ultra_drive_vault
info = ultra_drive_vault.package_vault_outputs("/content/ultra_vault")
print("{BUNDLE_SENTINEL}" + json.dumps(info, sort_keys=True), flush=True)
"""
    _, out = _run_colab_exec_script(colab_bin, config_path, session, pkg_code, timeout=0, retries=4, check=True)
    info = _extract_sentinel_json(out, BUNDLE_SENTINEL)
    local_zip.parent.mkdir(parents=True, exist_ok=True)
    run_colab_cmd(
        colab_bin,
        config_path,
        ["download", "-s", session, "/content/ultra_vault/bundles/paper1_ultra_h100_outputs.zip", str(local_zip)],
        stream=True,
        check=True,
    )
    actual_sha = sha256_file(local_zip)
    if actual_sha != info["bundle_sha256"]:
        raise RuntimeError(f"Downloaded zip SHA-256 mismatch: local={actual_sha} remote={info['bundle_sha256']}")
    return info


def export_session_log(colab_bin: str, config_path: Path, session: str, dest_jsonl: Path) -> None:
    dest_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rc, out = run_colab_cmd(
        colab_bin,
        config_path,
        ["log", "-s", session, "-o", str(dest_jsonl)],
        stream=True,
        check=False,
    )
    if rc != 0:
        print(f"[warn] colab log export failed (rc={rc}): {out.strip()}", flush=True)


def select_p1_model_args(vram_gb: float) -> list[str]:
    if vram_gb >= 65.0:
        return [
            "--models",
            "qwen2.5-7b",
            "phi4-mini",
            "mistral-7b",
            "qwen2.5-14b",
            "qwen2.5-32b",
            "qwen2.5-72b-nf4",
        ]
    if vram_gb >= 32.0:
        return [
            "--models",
            "qwen2.5-7b",
            "phi4-mini",
            "mistral-7b",
            "qwen2.5-14b",
            "qwen2.5-32b",
            "--nf4-32b-fallback",
        ]
    return [
        "--models",
        "qwen2.5-7b",
        "phi4-mini",
        "mistral-7b",
        "qwen2.5-32b",
        "--nf4-32b-fallback",
    ]


def extract_clean_json_outputs(
    source_zips: list[Path],
    out_dir: Path = OUT_DIR,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_manifest: dict[str, str] = {}
    for zip_path in source_zips:
        if not zip_path.is_file():
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            manifest = json.loads(zf.read("outputs_sha256_manifest.json").decode("utf-8"))
            expected_files: dict[str, str] = manifest.get("files", {})
            for name in sorted(zf.namelist()):
                if name == "outputs_sha256_manifest.json":
                    continue
                if not name.endswith(".json"):
                    continue
                if name.startswith("outputs/p1_scaling/"):
                    rel_out = name[len("outputs/") :]
                elif name.startswith("outputs/p2_lora/"):
                    rel_out = name[len("outputs/") :]
                else:
                    continue
                rel_path = Path(rel_out)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    raise ValueError(f"Unsafe zip member path: {name}")
                raw = zf.read(name)
                digest = sha256_bytes(raw)
                if name in expected_files and expected_files[name] != digest:
                    raise RuntimeError(f"Manifest SHA-256 mismatch for {name}: {digest} != {expected_files[name]}")
                dest = out_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
                merged_manifest[name] = digest

    manifest_obj = {
        "vault_root_name": "ultra_v62",
        "files": dict(sorted(merged_manifest.items())),
    }
    manifest_bytes = (json.dumps(manifest_obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path = out_dir / "outputs_sha256_manifest.json"
    manifest_path.write_bytes(manifest_bytes)

    extracted: dict[str, str] = {}
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() != ".json":
            raise RuntimeError(f"Non-JSON file found in clean output directory: {path.relative_to(out_dir)}")
        extracted[path.relative_to(out_dir).as_posix()] = sha256_file(path)
    return extracted


def scan_files_for_pii(paths: list[Path], study_dir: Path = STUDY_DIR) -> dict[str, int]:
    if str(study_dir) not in sys.path:
        sys.path.insert(0, str(study_dir))
    import package_release
    import verify_release

    forbidden_hashes = set(package_release.DEFAULT_FORBIDDEN_IDENTITY_SHA256)
    username = getpass.getuser()
    usernames = [username] if len(username) >= 3 else []
    findings: list[str] = []
    for path in paths:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        for pat in verify_release.HOST_PII_PATTERNS:
            match = pat.search(text)
            if match is not None:
                findings.append(f"{path.name}: HOST_PII_PATTERNS matched {match.group(0)!r}")
        host_hits = verify_release.scan_text_for_host_pii(text, usernames)
        if host_hits:
            findings.append(f"{path.name}: scan_text_for_host_pii matched {host_hits[:3]}")
        win_match = WIN_DRIVE_PATH_RE.search(text)
        if win_match is not None:
            findings.append(f"{path.name}: WIN_DRIVE_PATH_RE matched {win_match.group(0)!r}")
        id_hits = forbidden_hashes & verify_release.extract_identity_candidate_hashes(text)
        if id_hits:
            findings.append(f"{path.name}: forbidden double-blind identity hash matched ({len(id_hits)})")
        if SECRET_RE.search(raw) is not None:
            findings.append(f"{path.name}: secret token pattern matched")
    if findings:
        raise RuntimeError("PII/identity/secret scan failed:\n" + "\n".join(findings))
    return {"scanned_files": len(paths), "hits": 0}


def verify_zero_active_sessions(colab_bin: str) -> dict[str, str]:
    sess = subprocess.run([colab_bin, "sessions"], capture_output=True, text=True, check=False)
    usage = subprocess.run([colab_bin, "usage"], capture_output=True, text=True, check=False)
    sess_out = (sess.stdout or "") + ("\n" + sess.stderr if sess.stderr else "")
    usage_out = (usage.stdout or "") + ("\n" + usage.stderr if usage.stderr else "")
    return {
        "sessions_rc": str(sess.returncode),
        "sessions_output": sess_out.strip(),
        "usage_rc": str(usage.returncode),
        "usage_output": usage_out.strip(),
    }


def run_full_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    zip_info = build_input_zip(STUDY_DIR, INPUT_ZIP_PATH)
    print(json.dumps({"step": "build_input_zip", **zip_info}, indent=2), flush=True)
    if args.build_zip_only:
        scan_res = scan_files_for_pii([Path(__file__).resolve()], STUDY_DIR)
        return {"zip": zip_info, "pii_scan": scan_res}

    colab_bin = resolve_colab_bin()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wave_a_zip = RAW_DIR / "after_waveA.zip"
    wave_b_zip = RAW_DIR / "after_waveB.zip"
    log_jsonl = RAW_DIR / "colab_p1_v62.jsonl"
    wave_a_log_jsonl = RAW_DIR / "colab_p1_v62_waveA.jsonl"

    config_path = Path(tempfile.gettempdir()) / f"colab_v62_{os.getpid()}.json"
    active_session: str | None = None
    wave_a_telemetry: dict[str, Any] = {}
    wave_b_telemetry: dict[str, Any] = {}
    wave_a_alloc: tuple[str, ...] = ()
    wave_b_alloc: tuple[str, ...] = ()
    wave_b_fallback_note: str | None = None

    try:
        wave_a_alloc = allocate_gpu_session(
            colab_bin,
            config_path,
            SESSION_NAME,
            GPU_CANDIDATES,
            rounds=args.alloc_rounds,
            retry_sleep_sec=args.retry_sleep_sec,
            adopt_wait_sec=args.adopt_wait_sec,
        )
        active_session = SESSION_NAME
        wave_a_telemetry = setup_vm(colab_bin, config_path, active_session, INPUT_ZIP_PATH)
        print(json.dumps({"step": "waveA_telemetry", **wave_a_telemetry}, indent=2), flush=True)

        p2_argv = [
            "/content/work/study/colab_ultra_h100/ultra_p2_multiseed_bf16_lora.py",
            "--study-dir",
            "/content/work/study",
            "--vault-root",
            "/content/ultra_vault",
            "--models",
            "qwen2.5-7b",
            "--seeds",
            "101",
            "202",
            "303",
            "--epochs",
            "3",
            "--mlflow",
        ]
        if float(wave_a_telemetry["vram_gb"]) < 32.0:
            p2_argv.extend(["--eval-batch-size", "4"])

        p2_rc, _ = exec_remote_script(
            colab_bin,
            config_path,
            active_session,
            "waveA_p2_lora",
            p2_argv,
            env_vars=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
        )
        wave_a_bundle = package_and_download_vault(colab_bin, config_path, active_session, wave_a_zip)
        print(json.dumps({"step": "waveA_bundle", "rc": p2_rc, **wave_a_bundle}, indent=2), flush=True)
        if p2_rc != 0:
            raise RuntimeError(f"Wave A (Pillar 2) exited with code {p2_rc}")

        reused_vm = float(wave_a_telemetry["vram_gb"]) >= 65.0 or args.no_waveb_upgrade
        if not reused_vm:
            export_session_log(colab_bin, config_path, active_session, wave_a_log_jsonl)
            stop_session(colab_bin, config_path, active_session)
            active_session = None
            wave_b_alloc = allocate_gpu_session(
                colab_bin,
                config_path,
                SESSION_NAME,
                GPU_CANDIDATES,
                rounds=args.alloc_rounds,
                retry_sleep_sec=args.retry_sleep_sec,
                adopt_wait_sec=0,
            )
            active_session = SESSION_NAME
            wave_b_telemetry = setup_vm(colab_bin, config_path, active_session, INPUT_ZIP_PATH)
            print(json.dumps({"step": "waveB_telemetry", **wave_b_telemetry}, indent=2), flush=True)
        else:
            wave_b_alloc = wave_a_alloc
            wave_b_telemetry = wave_a_telemetry

        p1_model_args = select_p1_model_args(float(wave_b_telemetry["vram_gb"]))
        p1_base_argv = [
            "/content/work/study/colab_ultra_h100/ultra_p1_h100_scaling.py",
            "--study-dir",
            "/content/work/study",
            "--vault-root",
            "/content/ultra_vault",
            "--prune-hf-cache",
            "--mlflow",
        ]
        p1_rc, p1_out = exec_remote_script(
            colab_bin,
            config_path,
            active_session,
            "waveB_p1_scaling",
            [*p1_base_argv, *p1_model_args],
            env_vars=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
        )
        if p1_rc != 0 and "qwen2.5-72b-nf4" in p1_model_args:
            tail = "\n".join(p1_out.strip().splitlines()[-15:])
            wave_b_fallback_note = f"qwen2.5-72b-nf4 failed (rc={p1_rc}); finalizing 5-model BF16 ladder: {tail}"
            print(f"[warn] {wave_b_fallback_note}", flush=True)
            five_models = [m for m in p1_model_args if m != "qwen2.5-72b-nf4"]
            p1_rc, _ = exec_remote_script(
                colab_bin,
                config_path,
                active_session,
                "waveB_p1_scaling_5model",
                [*p1_base_argv, *five_models],
                env_vars=["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
            )

        wave_b_bundle = package_and_download_vault(colab_bin, config_path, active_session, wave_b_zip)
        export_session_log(colab_bin, config_path, active_session, log_jsonl)
        print(json.dumps({"step": "waveB_bundle", "rc": p1_rc, **wave_b_bundle}, indent=2), flush=True)
        if p1_rc != 0:
            raise RuntimeError(f"Wave B (Pillar 1) exited with code {p1_rc}")
    finally:
        if active_session is not None:
            stop_session(colab_bin, config_path, active_session)
            active_session = None
        if config_path.exists():
            config_path.unlink(missing_ok=True)
        lock_file = Path(f"{config_path}.lock")
        if lock_file.exists():
            lock_file.unlink(missing_ok=True)

    extracted = extract_clean_json_outputs([wave_a_zip, wave_b_zip], OUT_DIR)
    scan_targets = [Path(__file__).resolve(), *sorted(OUT_DIR.rglob("*.json"))]
    pii_scan = scan_files_for_pii(scan_targets, STUDY_DIR)
    cleanup_status = verify_zero_active_sessions(colab_bin)
    report = {
        "zip": zip_info,
        "waveA_alloc": list(wave_a_alloc),
        "waveA_telemetry": wave_a_telemetry,
        "waveB_alloc": list(wave_b_alloc),
        "waveB_telemetry": wave_b_telemetry,
        "waveB_fallback_note": wave_b_fallback_note,
        "extracted_files": extracted,
        "pii_scan": pii_scan,
        "cleanup_status": cleanup_status,
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-zip-only", action="store_true", help="Rebuild and verify input zip offline.")
    parser.add_argument("--extract-only", action="store_true", help="Extract clean JSONs from raw zips and run PII scan.")
    parser.add_argument("--alloc-rounds", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=int, default=45)
    parser.add_argument("--adopt-wait-sec", type=int, default=0)
    parser.add_argument("--no-waveb-upgrade", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.extract_only:
            extracted = extract_clean_json_outputs([RAW_DIR / "after_waveA.zip", RAW_DIR / "after_waveB.zip"], OUT_DIR)
            scan_targets = [Path(__file__).resolve(), *sorted(OUT_DIR.rglob("*.json"))]
            pii_scan = scan_files_for_pii(scan_targets, STUDY_DIR)
            print(json.dumps({"extracted_files": extracted, "pii_scan": pii_scan}, indent=2))
            return
        run_full_pipeline(args)
    except AuthBlockedError as exc:
        print(f"[AUTH_BLOCKED] {exc}", file=sys.stderr, flush=True)
        sys.exit(41)


if __name__ == "__main__":
    main()
