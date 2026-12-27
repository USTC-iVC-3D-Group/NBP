"""Small CPU round trips for the shared occupancy model."""

import struct
import unittest

import torch

from nbp.entropy import pack_streams, unpack_streams
from nbp.models.ope import OccupancyPredictor


class OccupancyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = OccupancyPredictor(channels=4, kernel_size=3, layers=1).eval()
        # Uniform probabilities make the single-parent argmax predictable.
        for parameter in cls.model.parameters():
            parameter.requires_grad_(False).zero_()
        cls.coords = torch.tensor(
            [[0, 3, 3, 3], [0, 0, 0, 1], [0, 2, 2, 3], [0, 0, 0, 0]],
            dtype=torch.int32,
        )

    def test_lossless_default(self):
        streams = self.model.compress(self.coords, 2)
        decoded = self.model.decompress(streams)
        torch.testing.assert_close(decoded, self.coords[[3, 1, 2, 0]])

    def test_mixed_level(self):
        exact = self.model.compress(self.coords, 2)
        mixed = self.model.compress(self.coords, 2, q_level=1, lossless_stage=3)
        self.assertEqual(mixed[0], exact[0])
        octants = unpack_streams(mixed[1])
        self.assertEqual(octants[:3], unpack_streams(exact[1])[:3])
        self.assertEqual(struct.unpack("<5f", b"".join(octants[3:])), (0, 0, 0, 0, 1))
        decoded = self.model.decompress(mixed, q_level=1, lossless_stage=3)
        # Hard-coded octants 0 and 1 must survive regardless of the soft ranking.
        self.assertEqual(len(decoded), 4)
        xyz = decoded[:, 1:]
        octant = (xyz[:, 0] % 2) * 4 + (xyz[:, 1] % 2) * 2 + (xyz[:, 2] % 2)
        torch.testing.assert_close(decoded[octant < 3], self.coords[[3, 1, 2]])

    def test_all_stage_counts(self):
        exact = self.model.compress(self.coords, 2)
        predicted = self.model.compress(self.coords, 2, q_level=1)
        for stage in range(9):
            with self.subTest(stage=stage):
                streams = self.model.compress(self.coords, 2, q_level=1, lossless_stage=stage)
                self.assertEqual(streams[0], exact[0])
                self.assertEqual(
                    unpack_streams(streams[1]),
                    unpack_streams(exact[1])[:stage] + unpack_streams(predicted[1])[stage:],
                )
                decoded = self.model.decompress(streams, q_level=1, lossless_stage=stage)
                if stage == 8:
                    torch.testing.assert_close(decoded, self.coords[[3, 1, 2, 0]])
        self.assertEqual(self.model.compress(self.coords, 2, 2, 8), predicted)

    def test_two_lossy_levels(self):
        point = self.coords[3:]
        for stage in (0, 7):
            with self.subTest(stage=stage):
                streams = self.model.compress(point, 2, q_level=2, lossless_stage=stage)
                last = unpack_streams(streams[1])
                self.assertEqual(last, [struct.pack("<f", 1)] + [struct.pack("<f", 0)] * 7)
                decoded = self.model.decompress(streams, q_level=2, lossless_stage=stage)
                torch.testing.assert_close(decoded, point)

    def test_count_exceeds_decoded_parents(self):
        # A single parent can only contribute one child per octant.
        counts = [struct.pack("<f", 0)] * 7 + [struct.pack("<f", 2)]
        decoded = self.model.decompress([pack_streams(counts)], q_level=1)
        expected = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.int32)
        torch.testing.assert_close(decoded, expected)

    def test_invalid_controls(self):
        for q_level, stage in ((-1, 0), (3, 0), (0, 1), (1, -1), (1, 9)):
            with self.subTest(q_level=q_level, stage=stage):
                with self.assertRaises(ValueError):
                    self.model.compress(self.coords, 2, q_level, stage)
                with self.assertRaises(ValueError):
                    self.model.decompress([b"", b""], q_level, stage)
