"""Geometry-only frame I/O for dense point clouds and LiDAR scans."""

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def _integer_xyz(points, path):
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"Expected a nonempty XYZ point cloud in {path}")
    if points.dtype.kind not in "iuf" or not np.isfinite(points).all():
        raise ValueError(f"Expected finite coordinates in {path}")
    limits = np.iinfo(np.int32)
    if points.min().item() < limits.min or points.max().item() > limits.max:
        raise ValueError(f"Coordinates outside the int32 range in {path}")
    coords = points.astype(np.int32, copy=False)
    if points.dtype.kind == "f" and not np.array_equal(points, coords):
        raise ValueError(f"Expected integer coordinates in {path}. Quantize the input first.")
    return coords


def _ascii_vertices(stream):
    """Fast path for ASCII PLY with vertices first and scalar vertex properties."""
    if stream.readline().strip() != b"ply":
        return None
    if stream.readline().split() != [b"format", b"ascii", b"1.0"]:
        return None
    count = None
    properties = []
    in_vertices = False
    for line in stream:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == b"element":
            in_vertices = count is None
            if count is None:
                if len(fields) != 3 or fields[1] != b"vertex":
                    return None
                count = int(fields[2])
        elif fields[0] == b"property" and in_vertices:
            if len(fields) != 3:
                return None
            properties.append(fields[2])
        elif fields == [b"end_header"]:  # Ford files have a trailing space.
            break
    else:
        raise ValueError("Missing PLY header terminator")
    if count is None or count <= 0:
        raise ValueError("No vertices in PLY file")
    columns = [properties.index(axis) for axis in (b"x", b"y", b"z")]
    points = np.loadtxt(stream, usecols=columns, max_rows=count, ndmin=2)
    if len(points) != count:
        raise ValueError(f"Expected {count} vertices, found {len(points)}")
    return points


def read_ply(path):
    """Read integer XYZ, ignoring attributes such as reflectance and colour."""
    with Path(path).open("rb") as stream:
        points = _ascii_vertices(stream)
    if points is None:
        vertices = PlyData.read(path)["vertex"]
        points = np.column_stack([vertices[axis] for axis in "xyz"])
    return _integer_xyz(points, path)


def read_voxels(path):
    """Read the XYZ columns of a voxelized ShapeNet HDF5 sample."""
    import h5py

    with h5py.File(path, "r") as sample:
        points = sample["data"][:, :3]
    return _integer_xyz(points, path)


def write_ply(path, points):
    """Write XYZ only, retaining fractional reconstructed positions."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite coordinates of shape (N, 3)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(len(points), dtype=[(axis, "f4") for axis in "xyz"])
    for axis, values in zip("xyz", points.T):
        vertices[axis] = values
    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)


def frame_paths(root, dataset, split, step):
    """Select frames in sequence order, subsampling after joining sequences."""
    root = Path(root)
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split}")
    if not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step must be a positive integer")
    if dataset == "dense":
        frames = sorted(root.rglob("*.h5") if split == "train" else root.glob("*.ply"))
    elif dataset == "ford":
        sequences = (1,) if split == "train" else (2, 3)
        frames = sorted(p for seq in sequences for p in root.glob(f"Ford_{seq:02d}_q_1mm/*.ply"))
    elif dataset == "kitti":
        sequences = range(11) if split == "train" else range(11, 22)
        # The KITTI evaluation protocol uses the first 100 frames of each sequence.
        limit = 100 if split == "test" else None
        frames = [
            path
            for seq in sequences
            for path in sorted(root.glob(f"{seq:02d}/velodyne/*.ply"))[:limit]
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if not frames:
        raise FileNotFoundError(f"No {dataset} {split} frames under {root}")
    return frames[::step]
