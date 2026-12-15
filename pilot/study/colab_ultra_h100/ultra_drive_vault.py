"""Persistent 30 TB Google Drive vault manager with headless Colab fallback for H100 runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_DRIVE_MOUNT = Path("/content/drive/MyDrive")
DEFAULT_DRIVE_VAULT = DEFAULT_DRIVE_MOUNT / "research_paper_ultra_30tb"
DEFAULT_LOCAL_FALLBACK = Path("/content/ultra_vault")
LOCAL_DEV_FALLBACK = HERE / ".ultra_vault_local"

VAULT_SUBDIRS: dict[str, str] = {
    "hf_cache": "hf_cache",
    "checkpoints": "checkpoints",
    "mlflow_db": "mlflow_db",
    "p1_scaling": "outputs/p1_scaling",
    "p2_lora": "outputs/p2_lora",
    "p3_critic": "outputs/p3_critic",
    "bundles": "bundles",
}

EXCLUDED_BUNDLE_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".pyc"})


def try_mount_colab_drive(mount_point: str = "/content/drive", force_remount: bool = False) -> bool:
    """Attempt to mount Google Drive on Colab; return False cleanly when running headlessly."""
    if Path(mount_point, "MyDrive").is_dir():
        return True
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount(mount_point, force_remount=force_remount)
    except Exception:
        return False
    return Path(mount_point, "MyDrive").is_dir()


def resolve_vault_root(
    vault_root: Path | str | None = None,
    *,
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
    drive_vault_name: str = "research_paper_ultra_30tb",
    colab_fallback: Path = DEFAULT_LOCAL_FALLBACK,
    create_local_dev_fallback: bool = True,
) -> tuple[Path, str]:
    """Select the persistent vault path and storage tier."""
    if vault_root is not None:
        return Path(vault_root), "custom"

    env_root = os.environ.get("ULTRA_VAULT_ROOT", "").strip()
    if env_root:
        return Path(env_root), "custom_env"

    if drive_mount.is_dir():
        return drive_mount / drive_vault_name, "drive_30tb"

    if colab_fallback.parent.is_dir():
        return colab_fallback, "colab_local_fallback"

    if create_local_dev_fallback:
        return LOCAL_DEV_FALLBACK, "local_dev_fallback"

    return colab_fallback, "colab_local_fallback"


def build_mlflow_sqlite_uri(mlflow_db_dir: Path) -> str:
    """Return a canonical SQLite MLflow tracking URI inside the vault."""
    db_path = (mlflow_db_dir / "mlflow.db").as_posix()
    return f"sqlite:///{db_path}"


def configure_vault(
    vault_root: Path | str | None = None,
    *,
    try_mount: bool = False,
    create_dirs: bool = True,
    apply_env: bool = True,
    drive_mount: Path = DEFAULT_DRIVE_MOUNT,
    colab_fallback: Path = DEFAULT_LOCAL_FALLBACK,
) -> dict[str, Any]:
    """Create structured vault directories and configure HuggingFace + MLflow env variables."""
    mounted = False
    if try_mount and vault_root is None:
        mounted = try_mount_colab_drive()
    elif drive_mount.is_dir():
        mounted = True

    root, tier = resolve_vault_root(
        vault_root,
        drive_mount=drive_mount,
        colab_fallback=colab_fallback,
        create_local_dev_fallback=create_dirs,
    )

    dirs: dict[str, Path] = {key: root / rel for key, rel in VAULT_SUBDIRS.items()}
    if create_dirs:
        root.mkdir(parents=True, exist_ok=True)
        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)

    hf_cache = dirs["hf_cache"]
    mlflow_uri = build_mlflow_sqlite_uri(dirs["mlflow_db"])
    env_vars = {
        "ULTRA_VAULT_ROOT": str(root),
        "HF_HOME": str(hf_cache),
        "TRANSFORMERS_CACHE": str(hf_cache),
        "HF_HUB_CACHE": str(hf_cache / "hub"),
        "HF_DATASETS_CACHE": str(hf_cache / "datasets"),
        "MLFLOW_TRACKING_URI": mlflow_uri,
    }
    if apply_env:
        os.environ.update(env_vars)

    disk_free_gb: float | None = None
    probe = root if root.exists() else root.parent
    if probe.exists():
        usage = shutil.disk_usage(probe)
        disk_free_gb = round(usage.free / (1024**3), 2)

    return {
        "vault_root": str(root),
        "storage_tier": tier,
        "drive_mounted": mounted,
        "disk_free_gb": disk_free_gb,
        "dirs": {k: str(v) for k, v in dirs.items()},
        "env": env_vars,
    }


def package_vault_outputs(
    vault_root: Path | str,
    bundle_name: str = "paper1_ultra_h100_outputs.zip",
    *,
    extra_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Bundle all receipted JSON/TSV/log outputs in the vault with a SHA-256 manifest."""
    root = Path(vault_root)
    bundles_dir = root / VAULT_SUBDIRS["bundles"]
    bundles_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = bundles_dir / bundle_name

    scan_roots = [
        root / VAULT_SUBDIRS["p1_scaling"],
        root / VAULT_SUBDIRS["p2_lora"],
        root / VAULT_SUBDIRS["p3_critic"],
    ]
    if extra_dirs:
        scan_roots.extend(extra_dirs)

    manifest: dict[str, Any] = {"vault_root_name": root.name, "files": {}}
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for directory in scan_roots:
            if not directory.is_dir():
                continue
            for fpath in sorted(directory.rglob("*")):
                if not fpath.is_file() or fpath.suffix.lower() in EXCLUDED_BUNDLE_SUFFIXES:
                    continue
                rel = fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else f"{directory.name}/{fpath.relative_to(directory).as_posix()}"
                raw = fpath.read_bytes()
                manifest["files"][rel] = hashlib.sha256(raw).hexdigest()
                zf.writestr(rel, raw)
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf8")
        zf.writestr("outputs_sha256_manifest.json", manifest_bytes)

    bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    return {
        "bundle_path": str(bundle_path),
        "bundle_sha256": bundle_sha,
        "n_files": len(manifest["files"]),
        "manifest": manifest,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault-root", type=Path, default=None, help="Explicit vault root override.")
    parser.add_argument("--try-mount", action="store_true", help="Attempt google.colab.drive.mount() first.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect resolved vault layout without creating dirs.")
    parser.add_argument("--package-outputs", action="store_true", help="Zip vault outputs with SHA-256 manifest.")
    parser.add_argument("--bundle-name", type=str, default="paper1_ultra_h100_outputs.zip")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    info = configure_vault(
        vault_root=args.vault_root,
        try_mount=args.try_mount,
        create_dirs=not args.dry_run,
        apply_env=not args.dry_run,
    )
    if args.package_outputs and not args.dry_run:
        info["bundle"] = package_vault_outputs(info["vault_root"], bundle_name=args.bundle_name)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
