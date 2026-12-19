"""Check shared NPU attention against sampled fp32 queries. Run with the NPU Python."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (DEFAULT_CONFIG, IMAGE_ROWS, LARGE_IMAGE_ROWS, MIN_IMAGE_ROWS,
                    SHARED_ATTENTION, SHARED_ATTENTION_1K, load_config)
from dit_layer import LayerBuffers
from large_attention import prepare_attention
from model import HEAD_DIM, HEADS, ROPE_ORDER, TEXT_LIMIT
from npu_config import Npu
from windows_runtime import NpuLease, finish_npu


def reference(qkv, geometry, weights, queries, heads):
    # Work in the original H3 channel order, on real rows only. Pick heads
    # on both sides of the two group boundaries and include the final head.
    q, k, v = qkv[:, heads].unbind(2)
    cos, sin = (geometry[name][:, None, :48] for name in ("cos", "sin"))

    def rotate(value, weight):
        norm = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * weight
        a, b = norm[..., :48], norm[..., 48:96]
        return torch.cat((a * cos - b * sin, b * cos + a * sin, norm[..., 96:]), dim=-1)

    q = rotate(q, weights["attn.q_norm.weight"])
    k = rotate(k, weights["attn.k_norm.weight"])
    score = torch.einsum("qhd,khd->hqk", q[queries], k) / HEAD_DIM**0.5
    return torch.einsum("hqk,khd->qhd", score.softmax(dim=-1), v), (q, k, v)


def direct_attention(session, rotated, queries):
    # Feed six selected heads in one call, with normalization and RoPE already
    # computed by the independent reference. The backend still performs MHA.
    rows, count, _ = rotated[0].shape
    feed = {inp.name: np.zeros(inp.shape, np.float32) for inp in session.get_inputs()}
    for name, value in zip(("q", "k", "v"), rotated):
        if name != "v":
            value = value[:, :, ROPE_ORDER]
        feed[name][0, :rows, :count * HEAD_DIM] = value.reshape(rows, -1).numpy()
    feed["mark"][0, :rows] = 1
    for key in ("cos_image", "cos_text"):
        feed[key].fill(1)
    result = session.run(None, feed)[0]
    return torch.from_numpy(result[0, queries, :count * HEAD_DIM]).reshape(len(queries), count, HEAD_DIM)


def check(session, image_rows, text_rows, fp32_limit):
    rows = image_rows + text_rows
    angles = torch.rand((rows, 48)) * 6.28
    tags = torch.cat((torch.ones(text_rows, dtype=torch.long), torch.zeros(image_rows, dtype=torch.long)))
    geometry = {"tags": tags, "cos": angles.cos(), "sin": angles.sin()}
    weights = {f"attn.{name}_norm.weight": torch.rand(HEAD_DIM) * 0.5 + 0.75 for name in ("q", "k")}
    qkv = torch.randn((rows, HEADS, 3, HEAD_DIM))
    queries = sorted({0, text_rows - 1, text_rows, 255, 256, rows // 2, rows - 1} |
                     {i for i in (1023, 1024, 4095, 4096) if i < rows})
    heads = [0, 23, 24, 47, 48, 55]
    expected, rotated = reference(qkv, geometry, weights, queries, heads)
    direct = direct_attention(session, rotated, queries)
    buffers = LayerBuffers(geometry, large=image_rows > IMAGE_ROWS, shared_attention=True)
    result = buffers.attention(session, qkv.view(rows, -1), {}, weights)
    actual = result.view(rows, HEADS, HEAD_DIM)[queries][:, heads]
    error = (expected - actual).norm() / expected.norm()
    baseline = (expected - direct).norm() / expected.norm()
    difference = (actual - direct).norm() / direct.norm()
    print(f"image={image_rows} text={text_rows} sampled relative L2={error:.6f} "
          f"direct vs fp32={baseline:.6f} grouped vs direct={difference:.6f}", flush=True)
    # The comparison with the same NPU kernel isolates packing, Q/K scaling,
    # RoPE and the transition between head groups from the kernel's fp32 drift.
    return bool(torch.isfinite(result).all() and difference < 0.05 and error <= baseline + 0.01
                and (fp32_limit is None or error <= fp32_limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--frame", choices=("1k", "2k"), default="2k")
    parser.add_argument("--max-fp32-l2", type=float, help="Also bound absolute relative L2 against fp32")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(2)
    torch.manual_seed(7)
    with NpuLease(), torch.inference_mode():
        large = args.frame == "2k"
        prepare_attention(config, args.config.resolve(), large=large)
        npu = Npu(config)
        target = SHARED_ATTENTION if large else SHARED_ATTENTION_1K
        session = npu.session(target / "replaced.onnx", "attention")
        cases = ([(1056, 31), (LARGE_IMAGE_ROWS, 31), (LARGE_IMAGE_ROWS, TEXT_LIMIT)] if large else
                 [(MIN_IMAGE_ROWS, 31), (IMAGE_ROWS, 31), (IMAGE_ROWS, TEXT_LIMIT)])
        checks = [check(session, patches, tokens, args.max_fp32_l2) for patches, tokens in cases]
        finish_npu(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
