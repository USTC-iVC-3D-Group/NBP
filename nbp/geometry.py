"""LiDAR quantization and the point ordering shared by the encoder and decoder."""

import numpy as np


BIT_DEPTH = 18
OFFSET = 1 << (BIT_DEPTH - 1)


def _xyz(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an array of shape (N, 3)")
    return points


def _spherical_steps(bins):
    if bins is None or bins < 2:
        raise ValueError("Spherical coordinates require at least two bins")
    return np.array([1.0, 2 * np.pi / (bins - 1), np.pi / (bins - 1)])


def quantize(points, coordinate, q_level=0):
    """Map integer millimetres to sorted, unique grid points and clear q_level bits."""
    points = _xyz(points)
    if not len(points) or not np.issubdtype(points.dtype, np.integer):
        raise ValueError("Expected a nonempty frame of integer millimetre coordinates")
    if not isinstance(q_level, (int, np.integer)) or not 0 <= q_level < BIT_DEPTH:
        raise ValueError(f"q_level must be an integer in [0, {BIT_DEPTH - 1}]")
    if points.min() < -OFFSET or points.max() >= OFFSET:
        raise ValueError("Input coordinates do not fit the signed 18-bit grid")

    points = points.astype(np.int64, copy=False)
    if coordinate == "cartesian":
        coords = points + OFFSET
        bins = None
    elif coordinate == "spherical":
        x, y, z = points.T
        radius = np.sqrt(x * x + y * y + z * z)
        bins = max(2, int(np.rint(radius.max())) + 1)
        # Match the original azimuth convention, including points on the y-axis.
        azimuth = np.arctan2(y, x + 1e-9)
        azimuth[azimuth < 0] += 2 * np.pi
        cosine = np.divide(z, radius, out=np.ones_like(radius), where=radius > 0)
        spherical = np.column_stack((radius, azimuth, np.arccos(cosine)))
        coords = np.floor(spherical / _spherical_steps(bins))
    else:
        raise ValueError(f"Unknown coordinate system: {coordinate}")

    coords = coords.astype(np.int32)
    return np.unique((coords >> q_level) << q_level, axis=0), bins


def dequantize(coords, coordinate, bins):
    """Convert reconstructed cell centres to Cartesian millimetres."""
    coords = _xyz(coords)
    if coordinate == "cartesian":
        return coords - OFFSET - 0.5
    if coordinate != "spherical":
        raise ValueError(f"Unknown coordinate system: {coordinate}")
    radius, azimuth, polar = (coords * _spherical_steps(bins)).T
    planar = radius * np.sin(polar)
    return np.column_stack(
        (planar * np.cos(azimuth), planar * np.sin(azimuth), radius * np.cos(polar))
    )


def _expand_with_order(origins, counts):
    # In voxel order, each consecutive run starts at the cumulative count
    # of its predecessors. Stable sorting by rank then preserves XYZ ties.
    starts = np.cumsum(counts) - counts
    ranks = np.arange(counts.sum()) - np.repeat(starts, counts) + 1
    order = np.argsort(ranks, kind="stable")
    positions = np.empty((len(order), 4), dtype=np.int32)
    positions[:, :3] = np.repeat(origins, counts, axis=0)
    positions[:, 3] = ranks
    return positions[order], order


def expand_voxels(origins, counts):
    """Expand lexicographic voxel origins into (x, y, z, rank), rank first."""
    origins = _xyz(origins)
    counts = np.asarray(counts)
    if (
        counts.shape != (len(origins),)
        or not np.isfinite(counts).all()
        or np.any(counts < 1)
        or np.any(counts != np.floor(counts))
    ):
        raise ValueError("Expected one positive integer count per occupied voxel")
    positions, _ = _expand_with_order(origins, counts.astype(np.int64, copy=False))
    return positions


def split_voxels(coords, residual_bits):
    """Split sorted, unique coordinates into origins, counts, positions and octants.

    The residual network processes the first point of every voxel, followed
    by the second point of every voxel that has one, and so on. Each octant
    symbol stores the corresponding XYZ bits as 4*x + 2*y + z, MSB first.
    """
    coords = _xyz(coords)
    if not isinstance(residual_bits, (int, np.integer)) or not 1 <= residual_bits <= BIT_DEPTH:
        raise ValueError(f"residual_bits must be an integer in [1, {BIT_DEPTH}]")
    grid = (coords >> residual_bits) << residual_bits
    origins, membership, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    positions, order = _expand_with_order(origins, counts)
    # Group by voxel without changing the point order inside a voxel.
    grouped = np.argsort(membership.ravel(), kind="stable")
    ordered = coords[grouped[order]]
    shifts = np.arange(residual_bits - 1, -1, -1, dtype=np.int32)
    x, y, z = ordered.T[:, :, None]
    symbols = ((x >> shifts) & 1) * 4 + ((y >> shifts) & 1) * 2 + ((z >> shifts) & 1)
    return origins, counts, positions, symbols.astype(np.int32, copy=False)
