"""Host-side regression tests. No model downloads or NPU sessions required."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import save_json
from dit_layer import LayerBuffers, Matrix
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


if __name__ == "__main__":
    unittest.main()
