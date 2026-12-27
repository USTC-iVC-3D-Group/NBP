"""Optional MPEG pc_error evaluation using normals estimated with 16 neighbours."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plyfile import PlyData, PlyElement


def _write_with_normals(path, points):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    fields = ("x", "y", "z", "nx", "ny", "nz")
    vertices = np.empty(len(points), dtype=[(name, "f4") for name in fields])
    for name, values in zip(fields, np.column_stack((points, cloud.normals)).T):
        vertices[name] = values
    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)


def measure_psnr(executable, original, decoded, resolution):
    """Return the symmetric D1 and D2 PSNR values reported by pc_error."""
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.ply"
        reconstruction = Path(directory) / "reconstruction.ply"
        _write_with_normals(source, original)
        _write_with_normals(reconstruction, decoded)
        result = subprocess.run(
            [
                str(Path(executable).resolve()),
                "-a",
                source,
                "-b",
                reconstruction,
                "-n",
                source,
                f"--resolution={resolution}",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
    metrics = {}
    for name, metric in (("d1_psnr", "p2point"), ("d2_psnr", "p2plane")):
        match = re.search(rf"mseF,PSNR\s*\({metric}\)\s*:\s*(\S+)", result.stdout)
        if not match:
            raise ValueError(f"Missing {name} in pc_error output")
        metrics[name] = float(match[1])
    return metrics
