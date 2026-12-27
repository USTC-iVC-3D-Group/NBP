"""CPU integration checks using small networks and synthetic coordinates."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from nbp.codec import NBPCodec, build_model
from nbp.config import load_config
from nbp.entropy import pack_streams, unpack_streams
from nbp.geometry import quantize
from nbp.train import TrainingFrames, component_loss


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class CodecTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Four points in one cell exercise count overflow and per-voxel ranks.
        self.points = np.array([[0, 0, 1], [1, 0, 1], [2, 2, 1], [3, 0, 0], [100, 0, 0]])

    def make_codec(self, preset):
        config = load_config(CONFIGS / preset)
        for component, params in config["models"].items():
            params.update(channels=4, layers=1, kernel_size=3)
            model = build_model(config, component)
            path = self.root / config["weights"][component]
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
        return NBPCodec(config, self.root, "cpu")

    def test_dense(self):
        codec = self.make_codec("dense.yaml")
        frame, rates = codec.compress(self.points)
        np.testing.assert_array_equal(codec.decompress(frame), self.points)
        self.assertEqual(rates["payload_bpp"], rates["occupancy_bpp"])
        frame, _ = codec.compress(self.points, q_level=2, lossless_stage=4)
        self.assertGreater(len(codec.decompress(frame)), 0)
        with self.assertRaises(ValueError):
            codec.compress(self.points, refine=True)

    def test_cartesian_and_container(self):
        codec = self.make_codec("ford/cartesian.yaml")
        frame, rates = codec.compress(self.points)
        self.assertEqual(rates["file_bpp"], 8 * len(frame) / len(self.points))
        self.assertGreater(rates["file_bpp"], rates["payload_bpp"])
        decoded = codec.decompress(frame)
        np.testing.assert_array_equal(np.unique(decoded, axis=0), self.points)
        with self.assertRaisesRegex(ValueError, "truncated"):
            codec.decompress(frame[:-1])
        with self.assertRaisesRegex(ValueError, "different weights"):
            self.make_codec("ford/cartesian.yaml").decompress(frame)
        with self.assertRaisesRegex(ValueError, "requires"):
            self.make_codec("dense.yaml").decompress(frame)
        with self.assertRaises(ValueError):
            codec.compress(self.points, q_level=5, refine=True)

    def test_spherical_refinement(self):
        codec = self.make_codec("kitti/spherical.yaml")
        for remote in (True, False):
            frame, _ = codec.compress(self.points, q_level=1, refine=True, remote=remote)
            decoded = codec.decompress(frame)
            self.assertEqual(len(decoded), len(quantize(self.points, "spherical", 1)[0]))
            self.assertTrue(np.isfinite(decoded).all())

    def test_sparse_frame_and_empty_group(self):
        codec = self.make_codec("kitti/cartesian.yaml")
        frame, _ = codec.compress(self.points[:1])
        np.testing.assert_array_equal(codec.decompress(frame), self.points[:1])

    def test_stream_framing(self):
        parts = [b"a", b"", b"abc"]
        self.assertEqual(unpack_streams(pack_streams(parts)), parts)
        for damaged in (b"", b"ab", pack_streams(parts)[:-1], pack_streams(parts) + b"x"):
            with self.assertRaises(ValueError):
                unpack_streams(damaged)

    def test_training_gradients(self):
        config = load_config(CONFIGS / "ford/cartesian.yaml")
        coords, _ = quantize(self.points, "cartesian")
        for part, params in config["models"].items():
            with self.subTest(part=part):
                params.update(channels=4, layers=1, kernel_size=3)
                dataset = TrainingFrames([], config, part)
                inputs = dataset.collate([coords, coords])
                model = build_model(config, part)
                loss = component_loss(part, model(*inputs), len(inputs[0]))
                loss.backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
