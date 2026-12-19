"""Host-side regression tests. No model downloads or NPU sessions required."""
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECTIONS, save_json
from dit_layer import Layer, LayerBuffers, Matrix, all_finite
from generate import canvas_size, configure_image, read_items
from model import Outer
from stage_encode import specialize_encoder
from stage_vae_npu import tile_layout


class TestGeneration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.item = {"id": "one", "seed": 42, "prompt": "coffee"}
        self.config = {"parts_path": self.root}

    def items(self, quality=False, **extra):
        path = self.root / "input.json"
        save_json(path, [self.item | extra])
        return read_items(path, quality)

    def test_dimensions(self):
        self.assertEqual(self.items()[0]["image_rows"], 1024)
        self.assertEqual(self.items(True)[0]["image_rows"], 4096)
        for w, h in ((256, 2304), (768, 1344), (1024, 1056), (1536, 2688), (2048, 2048)):
            item, = self.items(width=w, height=h)
            self.assertEqual((item["canvas_width"], item["canvas_height"]), (w, h))
            self.assertEqual(item["image_rows"], w * h // 1024)
        for w, h in ((256, 256), (1024, 1023), (2048, 2080), (224, 4096), (True, 768)):
            with self.assertRaises(ValueError):
                self.items(width=w, height=h)
        with self.assertRaises(ValueError):
            self.items(height=1024)

    def test_quality_bounds(self):
        self.assertEqual(canvas_size(1024, 1024, True), (2048, 2048))
        for x in range(8, 513):
            for y in range(8, 4096 // x + 1):
                if x * y < 576:
                    continue
                w, h = canvas_size(32 * x, 32 * y, True)
                self.assertLessEqual(w * h, 2048**2)
                self.assertGreaterEqual(w, 32 * x)
                self.assertGreaterEqual(h, 32 * y)
                self.assertEqual(w % 32 + h % 32, 0)
        for length in range(16, 1025, 2):
            starts, overlaps = tile_layout(length)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + 16, length)
            self.assertEqual(overlaps, [(a + 16 - b) * 16 for a, b in zip(starts, starts[1:])])

    def test_static_frame_specialization(self):
        for stride in ((1, 1, 1), (1, 2, 2), (2, 2, 2)):
            x = torch.randn(1, 3, 1, 32, 32)
            conv = torch.nn.Conv3d(3, 5, 3, stride=stride)
            conv.temporal_padding = 2
            expected = conv(torch.nn.functional.pad(x, (0, 0, 0, 0, 2, 0)))
            self.assertEqual(specialize_encoder(conv, torch.nn.Conv3d), 1)
            self.assertEqual(conv.temporal_padding, 0)
            self.assertEqual(conv.kernel_size, (1, 3, 3))
            torch.testing.assert_close(conv(x), expected)
            self.assertEqual(specialize_encoder(conv, torch.nn.Conv3d), 0)
        conv = torch.nn.Conv3d(3, 5, 3)
        conv.temporal_padding = 1
        with self.assertRaises(ValueError):
            specialize_encoder(conv, torch.nn.Conv3d)

    def test_embedding_cache(self):
        from stage_text import embedding_path, prompt_embeddings

        cfg = dict(text_repo="repo", text_revision="a", text_encoder_path=self.root, image_revision="b")
        vals = np.ones((1, 2, 5120), dtype=np.float32)
        args = SimpleNamespace(text_cache=self.root / "cache", threads=4, read_workers=2)
        record = {}
        with patch("stage_text.encode", return_value=vals) as encode:
            for status in ("miss", "hit"):
                value = prompt_embeddings(args, cfg, [3, 5], record)
                self.assertEqual(record["cache"], status)
                np.testing.assert_array_equal(value, vals)
            encode.assert_called_once()
            path = embedding_path(args.text_cache, cfg, [3, 5], 4)
            for config, tokens, threads in ((cfg, [5, 3], 4), (cfg, [3, 5], 2),
                                            (cfg | {"text_revision": "c"}, [3, 5], 4)):
                self.assertNotEqual(path, embedding_path(args.text_cache, config, tokens, threads))
            for bad in (vals[0], vals.astype(np.float16), np.full_like(vals, np.nan)):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    prompt_embeddings(args, cfg, [3, 5], {})
            with patch("stage_text.os.replace", side_effect=OSError("full")):
                with self.assertRaises(OSError):
                    prompt_embeddings(args, cfg, [1, 2], {})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_bad_image_and_derived_fields(self):
        src = self.root / "bad.png"
        items = self.items(img2img=True, first_step=4, strength=0.2, canvas_height=8192)
        configure_image(items, self.config, None, None)
        self.assertFalse(items[0]["img2img"])
        self.assertEqual(items[0]["first_step"], 0)
        self.assertNotIn("strength", items[0])
        self.assertEqual(items[0]["canvas_height"], 1024)
        with self.assertRaisesRegex(ValueError, "not found"):
            configure_image(items, self.config, src, .75)
        src.write_bytes(b"invalid image data")
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            configure_image(items, self.config, src, .75)

    def test_img2img_schedule_and_restart(self):
        outer_dir = self.root / "outer"
        outer_dir.mkdir()
        sigmas = np.array([1, .9675237, .8875485, .75, .5327739, .23200887, 0], np.float32)
        np.save(outer_dir / "sigmas.npy", sigmas)
        src = self.root / "source.png"
        Image.new("RGB", (16, 16)).save(src)
        items = self.items(width=768, height=1344)
        for strength, index in ((1, 0), (.97, 1), (.9, 2), (None, 3), (.53, 4), (.1, 5)):
            configure_image(items, self.config, src, strength)
            self.assertEqual(items[0]["first_step"], index)
            self.assertEqual(items[0]["start_sigma"], sigmas[index])
        for bad in (0, -1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                configure_image(items, self.config, src, bad)
        with self.assertRaises(ValueError):
            configure_image(items, self.config, None, .5)
        configure_image(items, self.config, None, None)
        item, = items
        np.savez(outer_dir / "modules.npz")
        np.save(outer_dir / "tembs.npy", np.zeros(6))
        np.savez(self.root / "geometry.npz")
        np.save(self.root / "refined.npy", np.zeros((1, 3, 1)))
        parts = SimpleNamespace(outer=outer_dir)
        noise = Outer(parts, self.root, item).vae_input()
        initial = torch.randn_like(noise)
        np.save(self.root / "initial.npy", initial.numpy())
        configure_image(items, self.config, src, .75)
        result = Outer(parts, self.root, item)
        self.assertTrue(torch.equal(result.vae_input(), initial * .25 + noise * .75))
        checkpoint = self.root / "checkpoint.npy"
        np.save(checkpoint, result.latents.numpy())
        (self.root / "initial.npy").unlink()
        self.assertTrue(torch.equal(Outer(parts, self.root, item, checkpoint).latents, result.latents))

    def test_shared_attention_normalization(self):
        # Small synthetic tensors. The ordinary 1K graph includes Q/K
        # normalization. Both shared graphs must receive normalized rows.
        geometry = {"tags": torch.tensor([1, 0, 0]), "cos": torch.ones(3, 48),
                    "sin": torch.zeros(3, 48)}
        qkv = torch.randn(3, 56, 3, 128)
        weights = {"attn.q_norm.weight": torch.full((128,), .75),
                   "attn.k_norm.weight": torch.full((128,), 1.25)}
        with patch("dit_layer.IMAGE_ROWS", 4), patch("dit_layer.LARGE_IMAGE_ROWS", 6):
            for large, shared in [(False, False), (False, True), (True, False)]:
                buffers = LayerBuffers(geometry, large, shared_attention=shared)
                session = Mock()
                session.run.side_effect = lambda _, feed: [feed["v"]]
                result = buffers.attention(session, qkv.reshape(3, -1), {}, weights)
                torch.testing.assert_close(result, qkv[:, :, 2].reshape(3, -1))
                self.assertEqual(session.run.call_count, 3)
                for feed, start, stop in zip(buffers.feeds, (0, 24, 48), (24, 48, 56)):
                    self.assertEqual(len(feed["cos_image"]), 6 if large else 4)
                    for index, name in enumerate(("q", "k")):
                        expected = qkv[:, start:stop, index]
                        if shared or large:
                            expected = torch.nn.functional.rms_norm(
                                expected, (128,), weights[f"attn.{name}_norm.weight"], 1e-5)
                        actual = feed[name].reshape(-1, 24, 128)
                        np.testing.assert_allclose(actual[:3, :stop-start, :96:2], expected[:, :, :48].numpy())
                        np.testing.assert_allclose(actual[:3, :stop-start, 1:96:2], expected[:, :, 48:96].numpy())
                        np.testing.assert_allclose(actual[:3, :stop-start, 96:], expected[:, :, 96:].numpy())
                        self.assertFalse(actual[3:].any())
                        self.assertFalse(actual[:, stop-start:].any())

    def test_fast_attention_matches_reference_across_blocks(self):
        # Leave one row in the last block. Two different inputs also
        # catch stale values in the reusable head and output buffers.
        n = 129
        geometry = {"tags": torch.arange(n) < 5, "cos": torch.ones(n, 48),
                    "sin": torch.zeros(n, 48)}
        gen = torch.Generator().manual_seed(5678)
        weights = {f"attn.{k}_norm.weight": torch.randn(128, generator=gen) for k in ("q", "k")}
        session = Mock()
        session.run.side_effect = lambda _, feed: [feed["v"]]
        with patch("dit_layer.IMAGE_ROWS", 128), patch("dit_layer.LARGE_IMAGE_ROWS", 160):
            for large, shared in [(False, False), (False, True), (True, True)]:
                ref = LayerBuffers(geometry, large, shared_attention=shared)
                fast = LayerBuffers(geometry, large, shared_attention=shared, fast=True)
                for _ in range(2):
                    qkv = torch.randn(n, 56 * 3 * 128, generator=gen)
                    expected = ref.attention(session, qkv, {}, weights)
                    actual = fast.attention(session, qkv, {}, weights)
                    self.assertTrue(torch.equal(actual, expected))
                    for left, right in zip(ref.feeds, fast.feeds):
                        for name in ("q", "k", "v"):
                            np.testing.assert_array_equal(left[name], right[name])

    def test_large_tensor_finiteness(self):
        data = torch.linspace(-1e30, 1e30, 65537)
        self.assertTrue(all_finite(data))
        for index in (0, 17, 32768, -1):
            for invalid in (float("inf"), float("-inf"), float("nan")):
                corrupt = data.clone()
                corrupt[index] = invalid
                self.assertFalse(all_finite(corrupt))

    def test_parallel_layer_waits_for_all_projections(self):
        # A session must never be created while another session runs.
        # Barriers also detect accidental serialization of either group.
        opened, closed = [], []
        barrier = Barrier(len(PROJECTIONS), timeout=5)

        class Projection:
            def __init__(self, npu, casts, path, name):
                self.name = name
                barrier.wait()
                opened.append(name)

            def close(self):
                barrier.wait()
                closed.append(self.name)

        parts = Mock()
        parts.small.return_value = self.root / "layer.npz"
        np.savez(parts.small.return_value, **{
            k: np.ones(1, np.float32) for k in ("norm1.weight", "norm2.weight",
                                                "attn.q_norm.weight", "attn.k_norm.weight")})
        with patch("dit_layer.Matrix", Projection), ThreadPoolExecutor(max_workers=4) as pool:
            layer = Layer(None, None, parts, 0, object(), load_pool=pool)
            self.assertCountEqual(opened, PROJECTIONS)
            self.assertEqual(tuple(layer.matrices), PROJECTIONS)
            self.assertFalse(closed)
            layer.close()
            self.assertCountEqual(closed, PROJECTIONS)

    def test_native_buffer_lifetime(self):
        # Exercise the adapter without loading ORT or a provider DLL.
        with patch.dict(sys.modules, {"npu_config": SimpleNamespace(Npu=object, PROVIDER="mock")}):
            from parallel_dit import Session
        api = Mock()
        session = Session(SimpleNamespace(api=api, env=None, memory=None), "test", None)
        data = np.zeros((1, 2, 3), np.uint16)
        outputs = {"b0_Y": data.copy(), "b1_Y": data.copy()}
        api.run.side_effect = RuntimeError("test failure")
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            session.run_into({"A": data}, outputs)
        self.assertEqual([call.args[5] for call in api.tensor.call_args_list], [16] * 3)
        self.assertEqual(api.release_tensor.call_count, 3)
        api.reset_mock()
        with self.assertRaisesRegex(ValueError, "contiguous"):
            session.run_into({"q": data.astype(np.float32)}, {"Y": data[:, :, ::2]})
        api.run.assert_not_called()
        self.assertEqual(api.tensor.call_args.args[5], 1)
        api.release_tensor.assert_called_once()

    def test_projection_options_and_load_offsets(self):
        with patch.dict(sys.modules, {"npu_config": SimpleNamespace(Npu=object, PROVIDER="mock")}):
            import parallel_dit as native
        backend = native.ParallelNpu()
        backend.prepared = {}
        backend.options = Mock(side_effect=lambda path, projection: path.parent.name)
        backend.model_path = lambda path: path
        parts = SimpleNamespace(dit_matrix=lambda i, name: self.root / str(i) / name)
        with patch.object(native, "DIT_LAYERS", 1):
            backend.prepare(parts)
        self.assertEqual(backend.options.call_count, 4)
        with (patch.object(native, "Session") as session,
              patch.object(native.time, "sleep") as sleep):
            for index, name in enumerate(PROJECTIONS):
                path = parts.dit_matrix(0, name) / "replaced.onnx"
                backend.session(path, "dit")
                if index == 0:
                    sleep.assert_not_called()
                else:
                    self.assertAlmostEqual(sleep.call_args.args[0], index * .003)
                session.assert_called_with(backend, path, name)
            self.assertEqual(sleep.call_count, 3)
            self.assertEqual(backend.options.call_count, 4)
        folder = parts.dit_matrix(0, "qkv")
        folder.mkdir(parents=True)
        (folder / "source_refs.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "packaged projection"):
            backend.prepare(parts)

    def test_worker_reuse_and_release(self):
        # Run the worker control flow without importing the platform EP.
        with patch.dict(sys.modules, {"npu_config": SimpleNamespace(Npu=Mock())}):
            import stage_dit_worker as worker
        save_json(self.root / "config.json", {"parts_path": ".", "min_available_gb": 4})
        item = self.root / "item.json"
        save_json(item, {"image_rows": 1024})
        args = ["worker", "--config", str(self.root / "config.json"), "--out", str(self.root),
                "--item", str(item), "--threads", "2", "--first-step", "2", "--end-step", "5",
                "--fast", "--shared-attention", "--resident-layers", "2"]
        outer = Mock()
        outer.begin.return_value = (0, [0, 1, 2])
        outer.latents = torch.zeros(1)
        for available, hits, parallel in [(8_000_000_000, 4, False), (5_000_000_000, 0, False),
                                          (8_000_000_000, 4, True), (5_000_000_000, 0, True)]:
            layers = []
            backend = Mock()
            backend.return_value.projection_start_gap_s = .003
            argv = args + (["--parallel-load"] if parallel else [])

            def make_layer(npu, casts, parts, index, attention, *, load_pool):
                if parallel:
                    self.assertIsInstance(load_pool, ThreadPoolExecutor)
                    backend.return_value.prepare.assert_called_once_with(parts)
                else:
                    self.assertIsNone(load_pool)
                self.assertIsNotNone(attention)
                layer = Mock()
                layer.run.return_value = (index, {})
                layer.weight_load = layer.session_create = {"wall_s": 1, "cpu_s": 1}
                layers.append(layer)
                return layer

            with (patch.object(sys, "argv", argv), patch.object(worker, "DIT_LAYERS", 3),
                  patch.dict(sys.modules, {"parallel_dit": SimpleNamespace(ParallelNpu=backend)}),
                  patch.object(worker, "Npu") as standard, patch.object(worker, "Outer", return_value=outer),
                  patch.object(worker, "LayerBuffers"), patch.object(worker, "wait_for"),
                  patch.object(worker, "finish_npu") as finish, patch.object(worker, "read_ahead", return_value=0) as read,
                  patch.object(worker, "Layer", side_effect=make_layer), patch.object(torch, "set_num_threads"),
                  patch.object(torch, "set_num_interop_threads"),
                  patch.object(worker.psutil, "virtual_memory", return_value=SimpleNamespace(available=available))):
                worker.main()
            finish.assert_called_once_with()
            self.assertEqual(standard.call_count, int(not parallel))
            self.assertEqual(backend.call_count, int(parallel))
            self.assertEqual(len(layers), 9 - hits)
            self.assertEqual(read.call_count, 8 - hits)
            for layer in layers:
                layer.close.assert_called_once_with()
            result = worker.read_json(self.root / "result.json")
            self.assertEqual(result["parallel_load"], parallel)
            self.assertEqual(result["projection_start_gap_s"], .003 if parallel else 0.0)
            rows = result["layers"]
            self.assertEqual([r["layer"] for r in rows], [0, 1, 2] * 3)
            self.assertEqual(sum(r["reused"] for r in rows), hits)
            self.assertEqual(sum(r["session_create"]["wall_s"] for r in rows), 9 - hits)
            self.assertFalse(any(r["retained"] for r in rows[-3:]))

    def test_fast_matrix_and_padding(self):
        # K split must keep fp32 precision, including the second addition.
        a = np.full((1, 256, 4), 0x3F80, np.uint16)
        b = np.full_like(a, 0x3B80)
        matrix = Matrix.__new__(Matrix)
        matrix.casts = None
        matrix.input_width, matrix.output_width = 3, 4
        matrix.input_bf = torch.zeros((1, 256, 5), dtype=torch.bfloat16)
        matrix.outputs = [(0, a, None), (0, b, None)]
        matrix.binding, matrix.session = Mock(), Mock()
        buf = LayerBuffers.__new__(LayerBuffers)
        buf.rows, buf.output = 257, {"out": torch.empty(257, 4)}
        times = {}
        output = buf.matrix("out", matrix, torch.ones(257, 3), times)
        self.assertEqual(len(times["out"]), 2)
        self.assertTrue((output == 1 + 1 / 256).all())
        self.assertTrue((matrix.input_bf[0, 1:] == 0).all())
        self.assertTrue((matrix.input_bf[0, :, 3:] == 0).all())
        matrix.outputs = [(0, a[:, :, :2], None), (2, b, None)]
        matrix.into_tensor(torch.ones(1, 3), output[:1])
        self.assertEqual(output[0].tolist(), [1, 1, 1 / 256, 1 / 256])

    def test_fast_split_distinct_rows_and_padded_channels(self):
        # Cross two 32-row blocks and finish with a single row. The NPU
        # produces more channels than the projection actually needs.
        gen = torch.Generator().manual_seed(19)
        parts = [torch.randn(1, 256, 8, generator=gen).bfloat16() for _ in range(2)]
        matrix = Matrix.__new__(Matrix)
        matrix.input_width, matrix.output_width = 3, 5
        matrix.input_bf = torch.zeros((1, 256, 5), dtype=torch.bfloat16)
        matrix.outputs = [(0, p.view(torch.uint16).numpy(), None) for p in parts]
        matrix.binding, matrix.session = Mock(), Mock()
        actual = torch.empty(65, 5)
        matrix.into_tensor(torch.ones(65, 3), actual)
        expected = parts[0][0, :65, :5].float() + parts[1][0, :65, :5].float()
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
