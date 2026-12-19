"""Run a consecutive range of denoising steps in one process."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

START = time.perf_counter()

import numpy as np
import psutil
import torch

from common import (DIT_LAYERS, IMAGE_ROWS, PROJECTIONS, SHARED_ATTENTION, SHARED_ATTENTION_1K,
                    Parts, add_times, clock, duration, load_config, read_json, save_json)
from dit_layer import Casts, Layer, LayerBuffers
from model import Outer
from npu_config import Npu
from windows_runtime import finish_npu

IMPORT_S = time.perf_counter() - START


def wait_for(path):
    while not path.exists():
        time.sleep(0.1)


def read_ahead(parts, index, shared):
    """Warm the OS file cache only. All EP calls stay on the main thread."""
    start = time.perf_counter()
    paths = [parts.dit_matrix(index, name) / "replaced.onnx.data" for name in PROJECTIONS]
    if not shared:
        paths.extend(parts.attention(index).glob("*.fconst"))
    buffer = bytearray(2 * 1024**2)
    for path in paths:
        if path.is_file():
            with path.open("rb", buffering=0) as stream:
                while stream.readinto(buffer):
                    pass
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--item", required=True, type=Path)
    parser.add_argument("--first-step", required=True, type=int)
    parser.add_argument("--end-step", required=True, type=int)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--parallel-load", action="store_true")
    parser.add_argument("--shared-attention", action="store_true")
    parser.add_argument("--resident-layers", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    if args.parallel_load and not args.fast:
        parser.error("--parallel-load requires --fast")
    config = load_config(args.config)
    parts = Parts(config)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    wait_for(args.out / "npu.start")
    gate_time = time.perf_counter()
    wait_for(args.item.parent / "text.ready")
    item = read_json(args.item)
    start = clock()
    outer = Outer(parts, args.item.parent, item,
                  args.previous / "checkpoint.npy" if args.previous else None)
    outer_load = duration(start)
    start = clock()
    if args.parallel_load:
        from parallel_dit import ParallelNpu
        npu = ParallelNpu(config, args.threads)
    else:
        npu = Npu(config, args.threads)
    # Keep a diffusion DynamicDispatch session alive for the duration of this process.
    large = item["image_rows"] > IMAGE_ROWS
    shared = large or args.shared_attention
    directory = SHARED_ATTENTION if large else SHARED_ATTENTION_1K
    if not shared:
        directory = parts.attention(0)
    anchor = npu.session(directory / "replaced.onnx", "attention")
    if args.parallel_load:
        npu.prepare(parts)
    anchor_time = duration(start)
    casts = None
    cast_time = {"wall_s": 0.0, "cpu_s": 0.0}
    rows = []
    steps = []
    loader = ThreadPoolExecutor(max_workers=1) if args.fast else nullcontext()
    pending = None
    sessions = ThreadPoolExecutor(max_workers=len(PROJECTIONS)) if args.parallel_load else nullcontext()
    with torch.no_grad(), loader as pool, sessions as load_pool:
        buffers = LayerBuffers(outer.geometry, large=large, shared_attention=shared, fast=args.fast)
        resident = {}
        floor = int(config.get("min_available_gb", 5) * 1e9)
        zero = {"wall_s": 0.0, "cpu_s": 0.0}
        for step in range(args.first_step, args.end_step):
            if step == 5:
                (args.item.parent / "vae.preload").touch()
            begin = clock()
            stamp = clock()
            hidden, mods = outer.begin(step)
            entry = duration(stamp)
            for index in range(DIT_LAYERS):
                if casts is None and not args.fast:
                    stamp = clock()
                    casts = Casts(npu, parts)
                    cast_time = duration(stamp)
                prefetch = {}
                if pending is not None:
                    start = time.perf_counter()
                    elapsed = pending.result()
                    prefetch = {"read_ahead_s": elapsed, "read_wait_s": time.perf_counter() - start}
                    pending = None
                layer = resident.pop(index, None)
                reused = layer is not None
                if not reused:
                    layer = Layer(npu, casts, parts, index, anchor if shared else None, load_pool=load_pool)
                next_index = (index + 1) % DIT_LAYERS
                if (pool is not None and next_index not in resident
                        and (next_index or step + 1 < args.end_step)):
                    pending = pool.submit(read_ahead, parts, next_index, shared)
                stamp = clock()
                hidden, calls = layer.run(hidden, mods[index], buffers)
                inference = duration(stamp)
                stamp = clock()
                # Keep a fixed prefix only within this worker. Leave room for
                # another streaming layer (~1.26 GB) plus temporary buffers.
                keep = (index < args.resident_layers and step + 1 < args.end_step
                        and psutil.virtual_memory().available >= floor + 2_000_000_000)
                if keep:
                    resident[index] = layer
                else:
                    layer.close()
                release = duration(stamp)
                rows.append({"step": step, "layer": index, "reused": reused, "retained": keep,
                             "small_weights": zero if reused else layer.weight_load,
                             "session_create": zero if reused else layer.session_create, "inference": inference,
                             "session_release": zero if keep else release, "calls": calls, **prefetch})
                del layer
            stamp = clock()
            outer.end(step, hidden)
            steps.append({"step": step, "entry": entry, "exit": duration(stamp), **duration(begin)})
            (args.item.parent / f"step{step}.ready").touch()
            print(f"Completed denoising step {step + 1}", flush=True)

    if args.end_step == 6:
        latent = outer.vae_input().numpy()
        if not np.isfinite(latent).all():
            raise RuntimeError("Non-finite VAE input")
        np.save(args.item.parent / "vae_input.npy", latent)
    else:
        np.save(args.out / "checkpoint.npy", outer.latents.numpy())
    totals = {key: add_times([row[key] for row in rows])
              for key in ("small_weights", "session_create", "inference", "session_release")}
    totals["session_create"] = add_times([totals["session_create"], anchor_time, cast_time])
    totals["inference"] = add_times([totals["inference"]] + [row[key] for row in steps for key in ("entry", "exit")])
    save_json(args.out / "result.json", totals | {
        "status": "complete", "import_s": IMPORT_S, "gate_time": gate_time, "outer_load": outer_load,
        "shared_attention": shared, "parallel_load": args.parallel_load,
        "projection_start_gap_s": npu.projection_start_gap_s if args.parallel_load else 0.0,
        "steps": steps, "layers": rows,
    })
    # The process owns the anchor until it exits.
    finish_npu()


if __name__ == "__main__":
    main()

