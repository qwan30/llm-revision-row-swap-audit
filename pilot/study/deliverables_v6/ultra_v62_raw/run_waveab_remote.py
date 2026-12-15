"""Remote Colab Wave A (Pillar 2 3-seed BF16 LoRA) + Wave B (Pillar 1 scaling ladder) runner."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


STATUS_PATH = Path("/content/v62_stage_status.json")
VAULT_ROOT = Path("/content/ultra_vault")
WORK_ROOT = Path("/content/work")
STUDY_DIR = WORK_ROOT / "study"


def write_status(payload: dict) -> None:
    STATUS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_stream(cmd: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        return proc.wait()


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU attached. Select H100, A100, G4, or L4 in Runtime -> Change runtime type.")

    props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    disk_free_gb = round(shutil.disk_usage("/content").free / (1024**3), 2)
    telemetry = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_ok,
        "disk_free_gb": disk_free_gb,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
    }
    print(f"[v62] GPU={gpu_name} | VRAM={vram_gb} GB | BF16={bf16_ok} | DISK_FREE={disk_free_gb} GB", flush=True)
    write_status({"stage": "starting", "telemetry": telemetry})

    candidates = (Path("/content/study_ultra_h100_input.zip"), Path("/content/study_colab_input.zip"))
    input_zip = next((p for p in candidates if p.is_file()), None)
    if input_zip is None:
        raise FileNotFoundError(f"Missing input zip; checked {candidates}")

    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(input_zip, "r") as zf:
        zf.extractall(WORK_ROOT)

    (VAULT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    chk = subprocess.run(
        [
            sys.executable,
            str(STUDY_DIR / "verify_freeze.py"),
            "--lineage-only",
            str(STUDY_DIR / "tmlr_upgrade/colab_gpu_v6/scigen_sft_lineage.tsv"),
        ],
        cwd=STUDY_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    print(chk.stdout.strip(), flush=True)
    write_status({"stage": "installing_deps", "telemetry": telemetry})

    pkgs = ["peft>=0.14.0", "bitsandbytes>=0.45.0", "accelerate>=1.2.0", "mlflow>=2.20.0", "scipy>=1.13.0"]
    try:
        subprocess.check_call(["uv", "pip", "install", "--system", "-q", *pkgs])
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

    import accelerate
    import bitsandbytes
    import peft
    import transformers

    telemetry.update(
        {
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "bitsandbytes_version": bitsandbytes.__version__,
            "accelerate_version": accelerate.__version__,
        }
    )
    print(
        f"[v62] DEPS_OK transformers={transformers.__version__} peft={peft.__version__} "
        f"bnb={bitsandbytes.__version__} accel={accelerate.__version__}",
        flush=True,
    )

    sys.path.insert(0, str(STUDY_DIR / "colab_ultra_h100"))
    import ultra_drive_vault

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    write_status({"stage": "waveA_running", "telemetry": telemetry})
    wave_a_cmd = [
        sys.executable,
        "-u",
        str(STUDY_DIR / "colab_ultra_h100/ultra_p2_multiseed_bf16_lora.py"),
        "--study-dir",
        str(STUDY_DIR),
        "--vault-root",
        str(VAULT_ROOT),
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
    if vram_gb < 32.0:
        wave_a_cmd.extend(["--eval-batch-size", "4"])

    print("[v62] Wave A cmd:", " ".join(wave_a_cmd), flush=True)
    rc_a = run_stream(wave_a_cmd, cwd=STUDY_DIR, env=env, log_path=VAULT_ROOT / "logs/waveA_p2.log")
    if rc_a != 0:
        write_status({"stage": "waveA_failed", "rc": rc_a, "telemetry": telemetry})
        raise RuntimeError(f"Wave A exited with code {rc_a}")

    bundle_a = ultra_drive_vault.package_vault_outputs(str(VAULT_ROOT), bundle_name="after_waveA.zip")
    shutil.copy2(bundle_a["bundle_path"], "/content/after_waveA.zip")
    write_status({"stage": "waveA_done", "telemetry": telemetry, "bundle_a": bundle_a})
    print("WAVE_A_COMPLETE:", json.dumps(bundle_a), flush=True)

    if vram_gb >= 65.0:
        p1_models = ["qwen2.5-7b", "phi4-mini", "mistral-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen2.5-72b-nf4"]
        p1_extra: list[str] = []
    elif vram_gb >= 32.0:
        p1_models = ["qwen2.5-7b", "phi4-mini", "mistral-7b", "qwen2.5-14b", "qwen2.5-32b"]
        p1_extra = ["--nf4-32b-fallback"]
    else:
        p1_models = ["qwen2.5-7b", "phi4-mini", "mistral-7b", "qwen2.5-32b"]
        p1_extra = ["--nf4-32b-fallback"]

    write_status({"stage": "waveB_running", "telemetry": telemetry, "bundle_a": bundle_a, "p1_models": p1_models})
    wave_b_cmd = [
        sys.executable,
        "-u",
        str(STUDY_DIR / "colab_ultra_h100/ultra_p1_h100_scaling.py"),
        "--study-dir",
        str(STUDY_DIR),
        "--vault-root",
        str(VAULT_ROOT),
        "--models",
        *p1_models,
        *p1_extra,
        "--prune-hf-cache",
        "--mlflow",
    ]
    print("[v62] Wave B cmd:", " ".join(wave_b_cmd), flush=True)
    rc_b = run_stream(wave_b_cmd, cwd=STUDY_DIR, env=env, log_path=VAULT_ROOT / "logs/waveB_p1.log")
    if rc_b != 0:
        write_status({"stage": "waveB_failed", "rc": rc_b, "telemetry": telemetry, "bundle_a": bundle_a})
        raise RuntimeError(f"Wave B exited with code {rc_b}")

    bundle_b = ultra_drive_vault.package_vault_outputs(str(VAULT_ROOT), bundle_name="paper1_ultra_h100_outputs.zip")
    shutil.copy2(bundle_b["bundle_path"], "/content/after_waveB.zip")
    shutil.copy2(bundle_b["bundle_path"], "/content/paper1_ultra_h100_outputs.zip")
    write_status({"stage": "all_done", "telemetry": telemetry, "bundle_a": bundle_a, "bundle_b": bundle_b})
    print("ALL_WAVES_COMPLETE:", json.dumps(bundle_b), flush=True)


if __name__ == "__main__":
    main()
