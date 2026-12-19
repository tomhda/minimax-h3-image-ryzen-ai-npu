"""Generate images from a JSON item list."""
import argparse
import math
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from common import (DEFAULT_CONFIG, IMAGE_ROWS, LARGE_IMAGE_ROWS, MIN_IMAGE_ROWS, ROOT, STEPS, Parts,
                    load_config, process_env, read_json, save_json)
from large_attention import prepare_attention
from windows_runtime import KeepAwake, KillOnClose, NpuBusy, NpuLease, process_times, set_affinity

VALID_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")


def canvas_size(width, height, quality_2k):
    if not quality_2k:
        return width, height
    scale = math.sqrt(LARGE_IMAGE_ROWS / ((width // 32) * (height // 32)))
    # Stay within the frame even when the upstream nearest rounding would overflow.
    w, h = round(width * scale / 32), round(height * scale / 32)
    if w * h > LARGE_IMAGE_ROWS:
        if w >= h:
            w = LARGE_IMAGE_ROWS // h
        else:
            h = LARGE_IMAGE_ROWS // w
    return w * 32, h * 32


def read_items(path, quality_2k=False):
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise ValueError("Items must be a nonempty JSON array")
    names = set()
    for item in items:
        if not isinstance(item, dict) or not {"id", "prompt", "seed"} <= item.keys():
            raise ValueError("Each item requires id, prompt and seed")
        name, prompt, seed = (item[key] for key in ("id", "prompt", "seed"))
        if not isinstance(name, str) or not VALID_ID.fullmatch(name) or name.endswith("."):
            raise ValueError(f"Invalid item id: {name!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Empty prompt for {name}")
        if type(seed) is not int or not -(2**63) <= seed < 2**64:
            raise ValueError(f"Invalid seed for {name}")
        if ("width" in item) != ("height" in item):
            raise ValueError(f"Specify both width and height for {name}")
        width, height = item.get("width", 1024), item.get("height", 1024)
        for key, value in (("width", width), ("height", height)):
            if type(value) is not int:
                raise ValueError(f"{key} must be an integer for {name}")
            if value < 256:
                raise ValueError(f"{key} must be at least 256 for {name}")
            if value % 32:
                raise ValueError(f"{key} must be a multiple of 32 for {name}")
        image_rows = (height // 32) * (width // 32)
        if image_rows < MIN_IMAGE_ROWS:
            raise ValueError(f"(width / 32) * (height / 32) must be at least {MIN_IMAGE_ROWS} for {name}")
        if image_rows > LARGE_IMAGE_ROWS:
            raise ValueError(f"(width / 32) * (height / 32) must be at most {LARGE_IMAGE_ROWS} for {name}")
        canvas_w, canvas_h = canvas_size(width, height, quality_2k)
        item.update(width=width, height=height, canvas_width=canvas_w, canvas_height=canvas_h,
                    latent_height=canvas_h // 16, latent_width=canvas_w // 16,
                    image_rows=(canvas_h // 32) * (canvas_w // 32))
        filename = f"{name}_s{seed}".lower()
        if filename in names:
            raise ValueError(f"Duplicate image filename for {name} seed {seed}")
        names.add(filename)
    return items


def configure_image(items, config, image, strength):
    for item in items:
        item.update(img2img=False, first_step=0)
        item.pop("strength", None)
        item.pop("start_sigma", None)
    if image is None:
        if strength is not None:
            raise ValueError("-Strength requires -InitImage")
        return
    if not image.is_file():
        raise ValueError(f"Input image not found: {image}")
    if strength is None:
        strength = 0.75
    if not 0 < strength <= 1:
        raise ValueError("Strength must be greater than 0 and at most 1")
    import numpy as np
    from PIL import Image
    try:
        with Image.open(image) as source:
            source.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read source image {image}: {exc}") from exc
    sigmas = np.load(Parts(config).outer / "sigmas.npy", allow_pickle=False)
    if (sigmas.shape != (STEPS + 1,) or sigmas[0] != 1 or sigmas[-1] != 0
            or not np.all(np.diff(sigmas) < 0)):
        raise ValueError("Invalid H3 denoising schedule")
    # Every head and modulation tensor is tied to one specific timestep.
    first = int(np.argmin(np.abs(sigmas[:-1].astype(np.float64) - strength)))
    sigma = float(sigmas[first])
    for item in items:
        item.update(img2img=True, first_step=first, strength=strength, start_sigma=sigma)
    print(f"Image-to-image at sigma {sigma:.6f}, denoising steps: {STEPS - first}", flush=True)


def generate_item(item, work, config, args):
    temp = work / "tmp"
    temp.mkdir()
    item_file = work / "item.json"
    save_json(item_file, item)
    children = {}
    records = {}
    minimum = psutil.virtual_memory().available
    floor = int(config.get("min_available_gb", 5) * 10**9)
    disk_floor = int(config.get("min_disk_free_gb", 0) * 10**9)
    start, cpu = time.perf_counter(), time.process_time()
    start_unix = time.time()

    def spawn(stage, python, script, *options):
        cmd = [str(python), "-B", "-u", str(ROOT / "src" / script), "--config", str(args.config), *map(str, options)]
        with (work / f"{stage}.log").open("wb") as log:
            child = subprocess.Popen(cmd, cwd=work, env=process_env(python, temp, config), stdout=log,
                                     stderr=subprocess.STDOUT)
        job.assign(child)
        children[stage] = child
        try:
            affinity = psutil.Process(child.pid).cpu_affinity()
        except psutil.Error:
            affinity = None
        records[stage] = {"affinity": affinity}

    text_python = config["text_python"]
    status = "complete"
    with KillOnClose() as job:
        spawn("text", text_python, "stage_text.py", "--item", item_file, "--out", work,
              "--threads", args.text_threads, "--read-workers", args.read_workers,
              *(["--text-cache", args.text_cache] if args.text_cache else []))
        finished = set()
        done = 0
        count = STEPS - item["first_step"]
        while True:
            available = psutil.virtual_memory().available
            minimum = min(minimum, available)
            if available < floor:
                raise RuntimeError(f"Available physical memory is {available / 10**9:.2f} GB. "
                                   f"The configured minimum is {floor / 10**9:g} GB.")
            if disk_floor and shutil.disk_usage(work).free < disk_floor:
                raise RuntimeError(f"Free output disk space is below {disk_floor / 10**9:g} GB")
            while done < count and (work / f"step{item['first_step'] + done}.ready").is_file():
                done += 1
                print(f"Denoising step {done}/{count}", flush=True)
            for stage, child in children.items():
                if stage in finished or child.poll() is None:
                    continue
                records[stage].update(process_times(child), exit_code=child.returncode)
                if stage == "text" and child.returncode == 3:
                    status = "skipped"
                    break
                if child.returncode:
                    raise RuntimeError(f"{stage} exited with code {child.returncode}. See {work / (stage + '.log')}")
                finished.add(stage)
                (work / f"{stage}.ready").touch()
                print(f"Completed {stage}", flush=True)
            if status == "skipped" or "vae" in finished:
                break
            if args.init_image and "text" in finished and "encode" not in children:
                spawn("encode", text_python, "stage_encode.py", "--out", work, "--image", args.init_image,
                      "--threads", args.text_threads, *(["--fast"] if args.fast else []))
            ready = "encode" if args.init_image else "text"
            if ready in finished and "dit" not in children:
                # Release the CPU weights before importing the NPU workers.
                spawn("dit", text_python, "stage_dit.py", "--item", item_file, "--restart", args.dit_restart,
                      "--threads", args.dit_threads, "--resident-layers", args.resident_layers,
                      *(["--fast"] if args.fast else []),
                      *(["--parallel-load"] if args.parallel_load else []),
                      *(["--shared-attention"] if args.shared_attention else []))
            if "vae" not in children and ((work / "vae.preload").exists() or "dit" in finished):
                spawn("vae", config["npu_python"] if args.vae == "npu" else text_python,
                      "stage_vae.py", "--out", work, "--kind", args.vae, "--threads", args.vae_threads,
                      *(["--fast"] if args.fast else []))
            time.sleep(0.2)

    record = {"id": item["id"], "seed": item["seed"], "width": item["width"], "height": item["height"],
              "canvas_width": item["canvas_width"], "canvas_height": item["canvas_height"],
              "status": status,
              "start_unix_s": start_unix, "end_unix_s": time.time(),
              "wall_s": time.perf_counter() - start, "supervisor_cpu_s": time.process_time() - cpu,
              "min_available_bytes": minimum, "stages": records}
    if item["img2img"]:
        record.update(strength=item["strength"], start_sigma=item["start_sigma"],
                      first_step=item["first_step"], steps=STEPS - item["first_step"])
    if status == "complete":
        dit = read_json(work / "dit_log.json")
        record["child_cpu_s"] = sum(row["cpu_s"] for row in records.values()) + dit["worker_cpu_s"]
        record["cpu_wall_ratio"] = record["child_cpu_s"] / record["wall_s"]
        name = f"{item['id']}_s{item['seed']}"
        os.replace(work / "image.png", args.out / f"{name}.png")
        shutil.copyfile(work / "vae_input.npy", args.out / "latents" / f"{name}.npy")
        shutil.copyfile(work / "text_embeds.npy", args.out / "text" / f"{name}.npy")
        print(f"Saved {name}.png", flush=True)
    else:
        tokens = read_json(work / "text_log.json")["tokens"]
        print(f"SKIP id={item['id']} tokens={tokens}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--vae", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--affinity", choices=("auto", "off"), default="auto")
    parser.add_argument("--dit-restart", choices=("3", "1", "off"), default="3")
    parser.add_argument("--text-threads", type=int, default=4)
    parser.add_argument("--read-workers", type=int, default=8)
    parser.add_argument("--dit-threads", type=int, default=2)
    parser.add_argument("--vae-threads", type=int, default=2)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--parallel-load", action="store_true")
    parser.add_argument("--shared-attention", action="store_true")
    parser.add_argument("--resident-layers", type=int, choices=range(5), default=0)
    parser.add_argument("--quality-2k", action="store_true")
    parser.add_argument("--text-cache", type=Path)
    parser.add_argument("--init-image", type=Path)
    parser.add_argument("--strength", type=float)
    args = parser.parse_args()
    if args.parallel_load and not args.fast:
        parser.error("-ParallelLoad requires -Fast")
    if args.text_cache:
        args.text_cache = args.text_cache.resolve()
    args.config = args.config.resolve()
    args.out = args.out.resolve()
    try:
        if min(args.text_threads, args.read_workers, args.dit_threads, args.vae_threads) < 1:
            raise ValueError("Thread counts must be positive")
        items = read_items(args.items, args.quality_2k)
        config = load_config(args.config)
        if args.init_image is not None:
            args.init_image = args.init_image.resolve()
            for item in items:
                target = args.out / f"{item['id']}_s{item['seed']}.png"
                if target.resolve() == args.init_image:
                    raise ValueError("Output would overwrite the source image. Change the id, seed or -Out.")
        configure_image(items, config, args.init_image, args.strength)
        args.out.mkdir(parents=True, exist_ok=True)
        lock = args.out / ".generation.lock"
        lock_handle = lock.open("a+b")
        try:
            lock_handle.seek(0)
            msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lock_handle.close()
            raise ValueError(f"Output folder is in use: {args.out}") from None
    except (OSError, ValueError, KeyError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2

    records = []
    stages = ("text", "encode", "dit", "vae") if args.init_image else ("text", "dit", "vae")
    stage_logs = {stage: [] for stage in stages}
    summary = {"affinity": set_affinity(args.affinity), "vae": args.vae, "dit_restart": args.dit_restart,
               "shared_attention_1k": args.shared_attention, "resident_layers": args.resident_layers,
               "parallel_load": args.parallel_load,
               "fast": args.fast, "quality_2k": args.quality_2k, "items": records}
    try:
        for folder in ("latents", "text"):
            (args.out / folder).mkdir(exist_ok=True)
        with NpuLease(), KeepAwake() as awake:
            summary["keep_awake"] = awake
            if any(item["image_rows"] > IMAGE_ROWS for item in items):
                prepare_attention(config, args.config)
            if args.shared_attention and any(item["image_rows"] <= IMAGE_ROWS for item in items):
                prepare_attention(config, args.config, large=False)
            for item in items:
                work = Path(tempfile.mkdtemp(prefix="run-", dir=args.out))
                record = generate_item(item, work, config, args)
                records.append(record)
                for stage, rows in stage_logs.items():
                    path = work / f"{stage}_log.json"
                    if path.is_file():
                        rows.append({"id": item["id"], "seed": item["seed"], **read_json(path)})
                work = work.resolve()
                if work.parent != args.out:
                    raise RuntimeError("Unexpected temporary output directory")
                shutil.rmtree(work)
        return 3 if any(row["status"] == "skipped" for row in records) else 0
    except NpuBusy as exc:
        summary["error"] = str(exc)
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        summary["error"] = str(exc)
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            save_json(args.out / "gen_summary.json", summary)
            for stage, rows in stage_logs.items():
                save_json(args.out / f"{stage}_log.json", rows)
        finally:
            lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())

