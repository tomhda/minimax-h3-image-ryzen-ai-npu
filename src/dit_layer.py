"""One diffusion transformer layer and its reusable host buffers."""
import numpy as np
import torch
import torch.nn.functional as F

from common import LARGE_IMAGE_ROWS, PROJECTIONS, PROJECTION_SHAPES, clock, duration
from model import FFN_WIDTH, HEAD_DIM, HEADS, IMAGE_ROWS, TEXT_LIMIT, WIDTH

TILE_ROWS = 256
MATRIX_WIDTHS = dict(zip(PROJECTIONS, (21504, WIDTH, 2 * FFN_WIDTH, WIDTH)))
HEAD_GROUPS = ((0, 24), (24, 24), (48, 8))


def all_finite(tensor):
    # aminmax propagates NaN and preserves infinities. Only the two
    # extrema need a mask, even for a full 4,352-row frame.
    return bool(torch.isfinite(torch.stack(torch.aminmax(tensor))).all())


def aligned(shape, dtype, zero=False):
    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    owner = np.empty(size + 4095, np.uint8)
    start = -owner.ctypes.data % 4096
    result = owner[start:start + size].view(dtype).reshape(shape)
    if zero:
        result.fill(0)
    return result


class Casts:
    def __init__(self, npu, parts):
        self.to_bf = npu.session(parts.cast("to_bf"), "cast")
        self.to_fp = npu.session(parts.cast("to_fp"), "cast")

    def convert(self, source, target, bf16):
        session = self.to_bf if bf16 else self.to_fp
        binding = session.io_binding()
        binding.bind_input("A", "cpu", 0, np.float32 if bf16 else 16, source.shape, source.ctypes.data)
        binding.bind_output("Y", "cpu", 0, 16 if bf16 else np.float32, target.shape, target.ctypes.data)
        binding.synchronize_inputs()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()


class Matrix:
    def __init__(self, npu, casts, directory, name):
        self.input_width, self.output_width, pieces = PROJECTION_SHAPES[name]
        self.casts = casts
        self.session = npu.session(directory / "replaced.onnx", "dit")
        cap = max(k0 + width for k0, _, width, _ in pieces)
        shape = (1, TILE_ROWS, cap)
        self.bf = aligned(shape, np.uint16, zero=casts is None)
        if casts is None:
            self.input_bf = torch.from_numpy(self.bf).view(torch.bfloat16)
        else:
            self.fp = aligned(shape, np.float32, zero=True)
        self.outputs = []
        for _, offset, _, width in pieces:
            shape = (1, TILE_ROWS, width)
            raw = aligned(shape, np.uint16)
            fp = aligned(shape, np.float32) if casts is not None else None
            self.outputs.append((offset, raw, fp))
        self.binding = None
        if hasattr(self.session, "run_into"):
            self.native_outputs = {f"b{i}_Y": raw for i, (_, raw, _) in enumerate(self.outputs)}
        else:
            self.binding = self.session.io_binding()
            self.binding.bind_input("A", "cpu", 0, 16, self.bf.shape, self.bf.ctypes.data)
            for i, (_, raw, _) in enumerate(self.outputs):
                self.binding.bind_output(f"b{i}_Y", "cpu", 0, 16, raw.shape, raw.ctypes.data)

    def into_tensor(self, source, target):
        # IOBinding still owns a full 256-row transfer. Channel and row padding
        # must remain zero even after a preceding full tile.
        count = len(source)
        self.input_bf[0, :count, :self.input_width].copy_(source)
        if count < TILE_ROWS:
            self.input_bf[0, count:].zero_()
        if self.binding is None:
            self.session.run_into({"A": self.bf}, self.native_outputs)
        else:
            self.binding.synchronize_inputs()
            self.session.run_with_iobinding(self.binding)
            self.binding.synchronize_outputs()
        pieces = []
        for offset, raw, _ in self.outputs:
            width = min(raw.shape[2], self.output_width - offset)
            part = torch.from_numpy(raw).view(torch.bfloat16)[0, :count, :width]
            pieces.append((offset, part))
        if len(pieces) == 2 and pieces[1][0] == 0:
            # Keep the first partial in cache while accumulating the second.
            # Adding the two bf16 tensors before conversion would lose precision.
            for start in range(0, count, 32):
                block = slice(start, start + 32)
                target[block].copy_(pieces[0][1][block])
                target[block].add_(pieces[1][1][block])
        else:
            for offset, part in pieces:
                target[:, offset:offset + part.shape[1]].copy_(part)

    def into(self, array, target):
        np.copyto(self.fp[:, :, :self.input_width], array)
        self.casts.convert(self.fp, self.bf, bf16=True)
        self.binding.synchronize_inputs()
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        used = set()
        for offset, raw, fp in self.outputs:
            self.casts.convert(raw, fp, bf16=False)
            width = min(fp.shape[2], self.output_width - offset)
            destination = target[:, :, offset:offset + width]
            source = fp[:, :, :width]
            if offset in used:
                np.add(destination, source, out=destination)
            else:
                np.copyto(destination, source)
                used.add(offset)

    def close(self):
        self.binding = None
        self.session = None


class LayerBuffers:
    def __init__(self, geometry, large=False, *, shared_attention=False, fast=False):
        self.geometry = geometry
        self.host_qk_norm = large or shared_attention
        self.fast = fast
        image_capacity = LARGE_IMAGE_ROWS if large else IMAGE_ROWS
        frame = image_capacity + TEXT_LIMIT
        tags = geometry["tags"]
        self.rows = len(tags)
        if not 0 < self.rows <= frame:
            raise ValueError("Sequence exceeds the attention frame")
        nt = int((tags == tags[0]).sum())
        self.slices = ((slice(0, nt), int(tags[0])), (slice(nt, self.rows), int(tags[-1])))
        self.input = {}
        self.output = {}
        self.frame = frame
        cos = np.ones((frame, 64), np.float32)
        sin = np.zeros((frame, 64), np.float32)
        cos[:self.rows, :48] = geometry["cos"][:, :48].numpy()
        sin[:self.rows, :48] = geometry["sin"][:, :48].numpy()
        self.feeds = []
        mark = np.zeros((1, frame, 3072), np.float32)
        mark[:, :self.rows] = 1
        for _ in HEAD_GROUPS:
            feed = {name: np.zeros_like(mark) for name in ("q", "k", "v")}
            feed["mark"] = mark
            for name, array in (("cos", cos), ("sin", sin)):
                feed[f"{name}_image"] = array[:image_capacity]
                feed[f"{name}_text"] = array[image_capacity:]
            self.feeds.append(feed)

    def matrix(self, name, matrix, value, times):
        if matrix.casts is None:
            if name not in self.output:
                self.output[name] = torch.empty((self.rows, MATRIX_WIDTHS[name]), dtype=torch.float32)
            output = self.output[name]
            calls = []
            for start in range(0, self.rows, TILE_ROWS):
                tile = slice(start, start + TILE_ROWS)
                stamp = clock()
                matrix.into_tensor(value[tile], output[tile])
                calls.append(duration(stamp))
            times[name] = calls
            return output
        array = value.numpy()
        if name not in self.input:
            self.input[name] = np.zeros((self.frame, array.shape[1]), np.float32)
            self.output[name] = np.empty((self.frame, MATRIX_WIDTHS[name]), np.float32)
        padded = self.input[name]
        output = self.output[name]
        np.copyto(padded[:self.rows], array)
        calls = []
        for start in range(0, self.frame, TILE_ROWS):
            stop = start + TILE_ROWS
            stamp = clock()
            matrix.into(padded[None, start:stop], output[None, start:stop])
            calls.append(duration(stamp))
        times[name] = calls
        return torch.from_numpy(output[:self.rows])

    def pack_attention(self, qkv, weights):
        # Bound the normalization temporaries and finish a block of rows
        # before reading the next one. Do not touch padded heads or rows.
        for start in range(0, self.rows, 64):
            block = slice(start, min(start + 64, self.rows))
            q, k, v = qkv[block].view(-1, HEADS, 3, HEAD_DIM).unbind(2)
            if self.host_qk_norm:
                q = F.rms_norm(q, (HEAD_DIM,), weights["attn.q_norm.weight"], 1e-5)
                k = F.rms_norm(k, (HEAD_DIM,), weights["attn.k_norm.weight"], 1e-5)
            for feed, (head, count) in zip(self.feeds, HEAD_GROUPS):
                for name, value in (("q", q), ("k", k), ("v", v)):
                    target = torch.from_numpy(feed[name]).view(self.frame, 24, HEAD_DIM)[block, :count]
                    source = value[:, head:head + count]
                    if name == "v":
                        target.copy_(source)
                    else:
                        target[..., :96:2].copy_(source[..., :48])
                        target[..., 1:96:2].copy_(source[..., 48:96])
                        target[..., 96:].copy_(source[..., 96:])

    def pack_reference(self, qkv, weights):
        q, k, v = qkv.reshape(-1, HEADS, 3, HEAD_DIM).unbind(2)
        if self.host_qk_norm:
            q = F.rms_norm(q, (HEAD_DIM,), weights["attn.q_norm.weight"], 1e-5)
            k = F.rms_norm(k, (HEAD_DIM,), weights["attn.k_norm.weight"], 1e-5)
        for feed, (head, count) in zip(self.feeds, HEAD_GROUPS):
            for name, value in (("q", q), ("k", k)):
                target = feed[name].reshape(1, self.frame, 24, HEAD_DIM)[0, :self.rows, :count]
                source = value.numpy()[:, head:head + count]
                np.copyto(target[..., :96:2], source[..., :48])
                np.copyto(target[..., 1:96:2], source[..., 48:96])
                np.copyto(target[..., 96:], source[..., 96:])
            target = feed["v"].reshape(1, self.frame, 24, HEAD_DIM)[0, :self.rows, :count]
            np.copyto(target, v.numpy()[:, head:head + count])

    def attention(self, session, qkv, times, weights):
        if self.fast:
            self.pack_attention(qkv, weights)
        else:
            self.pack_reference(qkv, weights)
        outputs = []
        attention_times = []
        for feed in self.feeds:
            stamp = clock()
            outputs.append(session.run(None, feed)[0])
            attention_times.append(duration(stamp))
        times["attention"] = attention_times
        chunks = [array[0, :self.rows].reshape(self.rows, 24, HEAD_DIM)[:, :count]
                  for array, (_, count) in zip(outputs, HEAD_GROUPS)]
        if self.fast:
            if "attention" not in self.output:
                self.output["attention"] = torch.empty((self.rows, HEADS, HEAD_DIM), dtype=torch.float32)
            merged = self.output["attention"]
            torch.cat([torch.from_numpy(chunk) for chunk in chunks], dim=1, out=merged)
            return merged.view(self.rows, -1)
        return torch.from_numpy(np.concatenate(chunks, axis=1).reshape(self.rows, HEADS * HEAD_DIM))


class Layer:
    def __init__(self, npu, casts, parts, index, shared_attention=None, *, load_pool=None):
        stamp = clock()
        names = ["norm1.weight", "norm2.weight"]
        if shared_attention is not None:
            names.extend(("attn.q_norm.weight", "attn.k_norm.weight"))
        with np.load(parts.small(index)) as weights:
            self.weights = {name: torch.from_numpy(weights[name].copy()) for name in names}
        self.weight_load = duration(stamp)
        stamp = clock()
        self.attention = shared_attention if shared_attention is not None else npu.session(
            parts.attention(index) / "replaced.onnx", "attention")
        self.load_pool = load_pool

        def create(name):
            return name, Matrix(npu, casts, parts.dit_matrix(index, name), name)

        # Drain the whole group before Run. The EP cannot create and run concurrently.
        self.matrices = dict((load_pool.map if load_pool else map)(create, PROJECTIONS))
        self.session_create = duration(stamp)

    def run(self, hidden, mods, buffers):
        def affine(value, scale, shift):
            for rows, tag in buffers.slices:
                value[rows].mul_(1 + mods[scale, tag]).add_(mods[shift, tag])
            return value

        def residual(value, gate, base):
            for rows, tag in buffers.slices:
                value[rows].mul_(mods[gate, tag]).add_(base[rows])
            return value

        times = {}

        def project(name, value):
            return buffers.matrix(name, self.matrices[name], value, times)

        def norm(value, weight):
            return F.rms_norm(value, (value.shape[-1],), self.weights[weight], 1e-5)

        qkv = project("qkv", affine(norm(hidden, "norm1.weight"), 1, 0))
        attention = project("out", buffers.attention(self.attention, qkv, times, self.weights))
        hidden = residual(attention, 2, hidden)
        combined = project("fc1", affine(norm(hidden, "norm2.weight"), 4, 3))
        # The next fc1 overwrites this buffer. Reuse its first half as the
        # activation for the direct bf16 path, including the 4,096-image-row case.
        active = F.silu(combined[:, :FFN_WIDTH], inplace=self.matrices["fc1"].casts is None)
        active.mul_(combined[:, FFN_WIDTH:])
        result = residual(project("fc2", active), 5, hidden)
        if not all_finite(result):
            raise RuntimeError("Non-finite transformer layer output")
        return result, times

    def close(self):
        if self.load_pool:
            list(self.load_pool.map(Matrix.close, self.matrices.values()))
        else:
            for matrix in self.matrices.values():
                matrix.close()
        self.attention = None

