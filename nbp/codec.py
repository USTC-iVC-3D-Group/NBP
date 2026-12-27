"""Single-frame geometry codec and the NBP research bitstream format."""

import hashlib
import json
import struct
from pathlib import Path
from zlib import crc32

import numpy as np
import torch

from .entropy import pack_streams, unpack_streams
from .geometry import dequantize, expand_voxels, quantize, split_voxels
from .models.dpe import DensityPredictor, ResidualPredictor
from .models.ope import OccupancyPredictor


def build_model(config, component):
    args = config["models"][component]
    if component == "occupancy":
        return OccupancyPredictor(**args)
    if component == "density":
        return DensityPredictor(**args)
    if component == "residual":
        return ResidualPredictor(input_channels=config["residual_bits"], **args)
    raise ValueError(f"Unknown component {component}")


def _frame_coords(array, device):
    coords = torch.as_tensor(array, device=device, dtype=torch.int32)
    return torch.nn.functional.pad(coords, (1, 0))  # Batch index zero.


def _pack_counts(counts):
    # DPE has three classes. A sparse table disambiguates counts above three.
    indices = np.flatnonzero(counts > 3)
    return np.column_stack((indices, counts[indices])).astype("<u4").tobytes()


def _restore_counts(counts, table, expected):
    entries = np.frombuffer(table, dtype="<u4").reshape(-1, 2)
    indices, values = entries.T
    if np.any(indices >= len(counts)) or np.any(counts[indices] != 3) or np.any(values <= 3):
        raise ValueError("Invalid overflow counts")
    counts[indices] = values
    if counts.sum() != expected:
        raise ValueError("Decoded point count differs from header. Check the model weights")
    return counts


def _frame_data(payload):
    if len(payload) < 8 or payload[:4] != b"NBP1":
        raise ValueError("Expected NBP1 bitstream")
    body = payload[8:]
    if crc32(body) != struct.unpack_from("<I", payload, 4)[0]:
        raise ValueError("Damaged or truncated NBP1 bitstream")
    header, overflow, *streams = unpack_streams(body)
    return json.loads(header), overflow, streams


def _assemble(point_count, metadata, overflow, occupancy, density=(), residual=()):
    header = json.dumps(metadata, separators=(",", ":")).encode()
    body = pack_streams([header, overflow, *occupancy, *density, *residual])
    payload = b"NBP1" + struct.pack("<I", crc32(body)) + body
    rates = {
        f"{name}_bpp": sum(map(len, streams)) * 8 / point_count
        for name, streams in (
            ("occupancy", occupancy),
            ("density", density),
            ("residual", residual),
        )
    }
    rates["payload_bpp"] = sum(rates.values())
    rates["file_bpp"] = len(payload) * 8 / point_count
    return payload, rates


class NBPCodec:
    """Encode and decode a dense or LiDAR point set with a matched preset."""

    def __init__(self, config, weights, device="cuda"):
        self.device = torch.device(device)
        self.coordinate = config["coordinate"]
        fingerprint = hashlib.sha256()

        def load(component):
            path = Path(weights) / config["weights"][component]
            state = torch.load(path, map_location="cpu", weights_only=True)
            # Hash tensor contents so that re-saving an identical state dict is safe.
            for name in sorted(state):
                fingerprint.update(name.encode())
                fingerprint.update(state[name].contiguous().numpy().data)
            model = build_model(config, component)
            model.load_state_dict(state, strict=True)
            return model.to(self.device).eval()

        self.occupancy = load("occupancy")
        self.dense = config["dataset"] == "dense"
        self.preset = "dense"
        if not self.dense:
            self.preset = "/".join(config[key] for key in ("dataset", "coordinate", "variant"))
            self.coarse_bits = config["coarse_bits"]
            self.residual_bits = config["residual_bits"]
            self.stride = 1 << self.residual_bits
            self.density = load("density")
            self.residual = load("residual")
        self.weight_id = fingerprint.hexdigest()[:16]

    def _check_mode(self, q_level, refine, remote):
        limit = self.residual_bits - int(refine)
        if not isinstance(q_level, int) or not 0 <= q_level <= limit:
            raise ValueError(f"q_level must be between 0 and {limit} for this mode")
        if remote and (not refine or self.coordinate != "spherical"):
            raise ValueError("Remote coding requires spherical coordinates and refinement")

    @torch.no_grad()
    def compress(self, points, q_level=0, refine=False, remote=False, lossless_stage=0):
        """Return a self-contained frame and rates in bits per input point."""
        if self.dense:
            if refine or remote:
                raise ValueError("Use q_level and lossless_stage for dense geometry")
            points = np.asarray(points)
            if points.ndim != 2 or points.shape[1] != 3 or not len(points):
                raise ValueError("Expected nonempty XYZ coordinates")
            if not np.issubdtype(points.dtype, np.integer) or points.min() < 0:
                raise ValueError("Dense input must use nonnegative integer voxel coordinates")
            depth = max(1, int(points.max()).bit_length())
            if depth > 24:
                raise ValueError("XYZ values exceed exact PLY float32 integer precision")
            streams = self.occupancy.compress(
                _frame_coords(points, self.device), depth, q_level, lossless_stage
            )
            metadata = {
                "preset": self.preset,
                "weights": self.weight_id,
                "q_level": q_level,
                "lossless_stage": lossless_stage,
            }
            return _assemble(len(points), metadata, b"", streams)
        if lossless_stage:
            raise ValueError("lossless_stage is only defined for dense clouds")
        self._check_mode(q_level, refine, remote)
        coords, bins = quantize(points, self.coordinate, q_level)
        if coords.max() >= 1 << (self.coarse_bits + self.residual_bits):
            raise ValueError("Frame exceeds the bit depth of the selected preset")
        origins, counts, positions, symbols = split_voxels(coords, self.residual_bits)
        coarse = _frame_coords(origins, self.device)
        occupancy = self.occupancy.compress(coarse // self.stride, self.coarse_bits)
        density = self.density.compress(
            coarse, torch.as_tensor(counts, device=self.device), self.stride, q_level
        )
        residual = self.residual.compress(
            _frame_coords(positions, self.device),
            torch.as_tensor(symbols, device=self.device),
            q_level,
            refine,
            bins / 2 if remote else None,
        )
        metadata = {
            "preset": self.preset,
            "weights": self.weight_id,
            "bins": bins,
            "points": len(coords),
            "q_level": q_level,
            "refine": refine,
            "remote": remote,
        }
        return _assemble(len(points), metadata, _pack_counts(counts), occupancy, density, residual)

    @torch.no_grad()
    def decompress(self, payload):
        """Reconstruct Cartesian XYZ coordinates without the source."""
        metadata, overflow, streams = _frame_data(payload)
        if metadata["preset"] != self.preset:
            raise ValueError(f"Bitstream requires {metadata['preset']}, got {self.preset}")
        if metadata["weights"] != self.weight_id:
            raise ValueError("Bitstream was encoded with different weights")
        q_level = metadata["q_level"]
        if self.dense:
            coords = self.occupancy.decompress(streams, q_level, metadata["lossless_stage"])
            return coords[:, 1:].cpu().numpy()
        refine, remote = metadata["refine"], metadata["remote"]
        self._check_mode(q_level, refine, remote)
        bins = metadata["bins"]
        start = self.coarse_bits
        end = start + self.density.stages
        coarse = self.occupancy.decompress(streams[:start]) * self.stride
        counts = self.density.decompress(coarse, streams[start:end], self.stride, q_level)
        counts = _restore_counts(counts.cpu().numpy(), overflow, metadata["points"])
        positions = expand_voxels(coarse[:, 1:].cpu().numpy(), counts)
        points = self.residual.decompress(
            _frame_coords(positions, self.device),
            streams[end:],
            q_level,
            refine,
            bins / 2 if remote else None,
        )
        return dequantize(points.cpu().numpy(), self.coordinate, bins)
