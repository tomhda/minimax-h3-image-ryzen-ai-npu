"""Prepare weight-independent attention for either frame on demand."""
import shutil
import subprocess
import tempfile
from pathlib import Path

from common import ROOT, SHARED_ATTENTION, SHARED_ATTENTION_1K, process_env, save_json
from parts_check import attention_files, verified_manifest
from windows_runtime import KillOnClose, ascii_directory


def prepare_attention(config, config_file, *, large=True):
    """Called under the generation lease. Publish only a complete, tested directory."""
    target = SHARED_ATTENTION if large else SHARED_ATTENTION_1K
    size = "2k" if large else "1k"
    if target.is_dir():
        verified_manifest(target)
        attention_files(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    floor = int(config.get("min_disk_free_gb", 0) * 1e9)
    if shutil.disk_usage(target.parent).free < floor + 500_000_000:
        raise RuntimeError(f"Insufficient disk space to prepare {size} attention")
    print(f"Preparing {size} NPU attention (first use)", flush=True)
    python = config["npu_python"]
    tools = ROOT / "tools" / "convert"
    log = target.with_suffix(".log")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="attention-") as folder:
        with ascii_directory(Path(folder)) as scratch:
            command = [str(python), "-B", "-u", str(tools / "build_npu.py"),
                       "--config", str(config_file), "--unit", f"attention-{size}",
                       "--scratch", str(scratch), "--destination", str(scratch / "part"),
                       "--strategy", str(tools / "strategies" / "attention.yaml")]
            with log.open("wb") as handle, KillOnClose() as job:
                child = subprocess.Popen(command, env=process_env(python, scratch, config), cwd=scratch,
                                         stdout=handle, stderr=subprocess.STDOUT)
                job.assign(child)
                code = child.wait()
            if code or not (scratch / "attention.ok").is_file():
                raise RuntimeError(f"Failed to compile the {size} attention graph. See {log}")
        built = Path(folder) / "part" / "attention"
        attention_files(built)
        files = {p.relative_to(built).as_posix(): p.stat().st_size for p in built.rglob("*") if p.is_file()}
        save_json(built / "manifest.json", {"files": files})
        built.rename(target)
