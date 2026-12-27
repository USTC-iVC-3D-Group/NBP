"""CPU checks for LiDAR geometry and dense point cloud I/O."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from plyfile import PlyData

from nbp.geometry import dequantize, expand_voxels, quantize, split_voxels
from nbp.io import frame_paths, read_ply, read_voxels, write_ply


class GeometryTests(unittest.TestCase):
    def test_cartesian_grid(self):
        points = np.array([[3, 0, 0], [-131072, 1, 131071], [2, 0, 0], [2, 0, 0]])
        coords, bins = quantize(points, "cartesian")
        self.assertIsNone(bins)
        self.assertEqual(coords.dtype, np.int32)
        restored = dequantize(coords + 0.5, "cartesian", bins)
        assert_array_equal(restored, points[[1, 2, 0]])
        coarse, _ = quantize(points, "cartesian", q_level=1)
        assert_array_equal(coarse, [[0, 131072, 262142], [131074, 131072, 131072]])

    def test_spherical_grid(self):
        points = np.array([[0, 0, 0], [0, 0, 8], [8, 0, 0], [-8, 0, 0], [0, 0, -8]])
        coords, bins = quantize(points, "spherical")
        self.assertEqual(bins, 9)
        assert_array_equal(coords, [[0, 0, 0], [8, 0, 0], [8, 0, 4], [8, 0, 8], [8, 4, 4]])
        restored = dequantize(coords, "spherical", bins)
        assert_allclose(restored, points[[0, 1, 2, 4, 3]], atol=1e-12)

    def test_ranks_and_octants(self):
        # Two points in different voxels intervene between the first and
        # second points of the voxel at the origin in lexicographic order.
        coords = np.array([[0, 1, 0], [0, 4, 0], [1, 5, 2], [2, 0, 3], [3, 3, 3], [7, 0, 0]])
        origins, counts, positions, symbols = split_voxels(coords, 2)
        assert_array_equal(origins, [[0, 0, 0], [0, 4, 0], [4, 0, 0]])
        assert_array_equal(counts, [3, 2, 1])
        assert_array_equal(positions[:, :3], origins[[0, 1, 2, 0, 1, 0]])
        assert_array_equal(positions[:, 3], [1, 1, 1, 2, 2, 3])
        assert_array_equal(symbols, [[0, 2], [0, 0], [4, 4], [5, 1], [1, 6], [7, 7]])
        assert_array_equal(expand_voxels(origins, counts), positions)

    def test_round_trip(self):
        rng = np.random.default_rng(7)
        coords = np.unique(rng.integers(0, 256, size=(768, 3), dtype=np.int32), axis=0)
        for bits in (4, 5, 6):
            origins, counts, _, symbols = split_voxels(coords, bits)
            decoded = expand_voxels(origins, counts)[:, :3]
            for i, symbol in enumerate(symbols.T):
                decoded += ((symbol[:, None] >> [2, 1, 0]) & 1) << (bits - i - 1)
            assert_array_equal(np.unique(decoded, axis=0), coords)

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            quantize(np.empty((0, 3), dtype=int), "cartesian")
        with self.assertRaises(ValueError):
            quantize([[131072, 0, 0]], "cartesian")
        with self.assertRaises(ValueError):
            quantize([[1, 2, 3]], "spherical", q_level=-1)
        with self.assertRaises(ValueError):
            expand_voxels([[0, 0, 0]], [0])


class FrameTests(unittest.TestCase):
    def test_ford_ascii_and_reconstruction(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "frame.ply"
            path.write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\n"
                "property float32 x\nproperty float32 y\nproperty float32 z\n"
                "property uint16 reflectance\nend_header \n1 2 3 5\n4 -2 1 7\n",
                encoding="ascii",
            )
            points = read_ply(path)
            assert_array_equal(points, [[1, 2, 3], [4, -2, 1]])
            write_ply(path, points + 0.25)
            assert_array_equal(PlyData.read(path)["vertex"]["x"], [1.25, 4.25])
            with self.assertRaisesRegex(ValueError, "integer coordinates"):
                read_ply(path)
            write_ply(path, points)
            assert_array_equal(read_ply(path), points)

    def test_ascii_properties_and_range(self):
        header = (
            "ply\nformat ascii 1.0\ncomment exported frame\nelement vertex 1\n"
            "property float z\nproperty uchar red\nproperty float x\nproperty float y\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header \n"
        )
        with TemporaryDirectory() as root:
            path = Path(root) / "sample.ply"
            path.write_text(header + "3 17 1 2\n3 0 1 2\n", encoding="ascii")
            points = read_ply(path)
            self.assertEqual(points.dtype, np.int32)
            assert_array_equal(points, [[1, 2, 3]])
            for value in ("2147483648", "-2147483649", "nan", "inf", "1.5"):
                path.write_text(header + f"3 17 {value} 2\n", encoding="ascii")
                with self.subTest(value=value), self.assertRaises(ValueError):
                    read_ply(path)

    def test_dense_splits_and_voxels(self):
        import h5py

        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "train"
            folder.mkdir()
            for filename in ("0.ply", "2.ply", "1.ply", "train/3.ply", "train/b.h5", "z.h5"):
                (root / filename).touch()
            path = folder / "a.h5"
            with h5py.File(path, "w") as sample:
                sample["data"] = [[1.0, 2.0, 3.0, 0.5]]
            self.assertEqual(frame_paths(root, "dense", "train", 2), [path, root / "z.h5"])
            self.assertEqual(
                frame_paths(root, "dense", "test", 2), [root / "0.ply", root / "2.ply"]
            )
            points = read_voxels(path)
            self.assertEqual(points.dtype, np.int32)
            assert_array_equal(points, [[1, 2, 3]])
            with h5py.File(path, "r+") as sample:
                sample["data"][0, 2] = 2.5
            with self.assertRaisesRegex(ValueError, "integer coordinates"):
                read_voxels(path)

    def test_sequence_splits(self):
        with TemporaryDirectory() as root:
            for folder in ("Ford_02_q_1mm", "Ford_03_q_1mm", "10/velodyne", "11/velodyne"):
                directory = Path(root) / folder
                directory.mkdir(parents=True)
                for index in (2, 0, 1):
                    (directory / f"{index}.ply").touch()
            paths = frame_paths(root, "ford", "test", 2)
            self.assertEqual([p.name for p in paths], ["0.ply", "2.ply", "1.ply"])
            for split, sequence in (("train", "10"), ("test", "11")):
                paths = frame_paths(root, "kitti", split, 1)
                self.assertEqual({p.parent.parent.name for p in paths}, {sequence})
            with self.assertRaises(FileNotFoundError):
                frame_paths(root, "ford", "train", 1)


if __name__ == "__main__":
    unittest.main()
