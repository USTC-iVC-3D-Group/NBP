"""Octree occupancy prediction for dense geometry and coarse LiDAR voxels."""

import struct
from numbers import Integral

import MinkowskiEngine as ME
import torch
from torch import nn

from ..entropy import decode_binary, encode_binary, pack_streams, unpack_streams
from .blocks import FeatureBlock, PredictionHead


def _coding_stages(bit_depth, q_level, lossless_stage):
    """Number of arithmetic-coded octants at each level, starting at the root."""
    if not isinstance(bit_depth, Integral) or not 1 <= bit_depth <= 30:
        raise ValueError("Expected 1 to 30 octree levels for int32 coordinates")
    if not isinstance(q_level, Integral) or not 0 <= q_level <= bit_depth:
        raise ValueError("q_level must be between zero and the bit depth")
    if not isinstance(lossless_stage, Integral) or not 0 <= lossless_stage <= 8:
        raise ValueError("lossless_stage must be between 0 and 8")
    if q_level == 0:
        if lossless_stage not in (0, 8):
            raise ValueError("Set q_level >= 1 for a partially coded OPE level")
        return [8] * bit_depth
    return [8] * (bit_depth - q_level) + [lossless_stage] + [0] * (q_level - 1)


def _select_children(context, streams, stages):
    """Select children using the per-octant counts of the lossy suffix."""
    # Give each parent at least one child. A decoded one already wins the argmax.
    context.scatter_(1, context.argmax(dim=1, keepdim=True), 1.0)
    for octant in range(stages, 8):
        if len(streams[octant]) != 4:
            raise ValueError("Expected a float32 occupancy count")
        (count,) = struct.unpack("<f", streams[octant])
        if not count.is_integer() or count < 0:
            raise ValueError("Expected a nonnegative integer occupancy count")
        # Earlier lossy levels can change the number of available parents.
        k = min(int(count), len(context))
        indices = context[:, octant].topk(k).indices
        context[indices, octant] = 1
    return context == 1


def _pyramid(coords, levels):
    """Yield parents, their stride and eight child occupancy bits, finest first."""
    if not 1 <= levels <= 30:
        raise ValueError("Expected 1 to 30 octree levels for int32 coordinates")
    for level in range(levels):
        stride = 2 << level
        parents = coords.clone()
        parents[:, 1:] = coords[:, 1:] // stride * stride
        parents, index = torch.unique(parents, dim=0, sorted=True, return_inverse=True)

        # Child order in the bitstream is 000, 001, ..., 111 (x, y, z).
        x, y, z = ((coords[:, 1:] >> level) & 1).unbind(dim=1)
        octant = 4 * x + 2 * y + z
        labels = torch.zeros((len(parents), 8), device=coords.device)
        labels[index, octant.long()] = 1
        yield parents, stride, labels
        coords = parents


def _expand(parents, occupancy, stride):
    parent, octant = occupancy.nonzero(as_tuple=True)
    if len(parent) < len(parents) or not occupancy.any(dim=1).all():
        raise ValueError("A decoded octree parent has no occupied children")
    offsets = torch.stack((octant >> 2, (octant >> 1) & 1, octant & 1), dim=1)
    children = parents[parent]
    children[:, 1:] += offsets.int() * (stride // 2)
    # Nodes are coded in lexicographic order at every level.
    return torch.unique(children, dim=0, sorted=True)


class OccupancyPredictor(nn.Module):
    """Predict the eight children of each parent in autoregressive order."""

    def __init__(self, channels=32, kernel_size=5, layers=3):
        super().__init__()

        def block(in_channels):
            # Keep the sequential index used by the released checkpoints.
            return nn.Sequential(
                FeatureBlock(in_channels, channels, kernel_size, layers, "inception", 3)
            )

        self.block_in = block(8)
        self.block_list = nn.ModuleList(block(channels) for _ in range(8))
        self.classifier = PredictionHead(channels, channels, 1, dimension=3)

    def _predict(self, parents, stride, context, octant):
        x = ME.SparseTensor(features=context, coordinates=parents, tensor_stride=stride)
        features = self.block_list[octant](self.block_in(x))
        return self.classifier(features).F[:, 0]

    def _logits(self, parents, stride, labels):
        for octant in range(8):
            # Each prediction needs its own context for the backward pass.
            context = labels.clone()
            context[:, octant:] = 0
            yield self._predict(parents, stride, context, octant)

    def forward(self, coords, levels):
        """Return lists of [parents, 8] logits and targets, finest level first."""
        predictions, targets = [], []
        for parents, stride, labels in _pyramid(coords, levels):
            logits = list(self._logits(parents, stride, labels))
            predictions.append(torch.stack(logits, dim=1))
            targets.append(labels)
        return predictions, targets

    @torch.no_grad()
    def compress(self, coords, bit_depth, q_level=0, lossless_stage=0):
        """Encode one [0, x, y, z] grid from root to leaves.

        q_level selects the finest levels. At the first of these, arithmetic-code
        lossless_stage groups (0 to 8). Predict every group at finer levels.
        """
        schedule = _coding_stages(bit_depth, q_level, lossless_stage)
        pyramid = list(_pyramid(coords, bit_depth))
        root = pyramid[-1][0]
        if len(root) != 1 or root.any():
            raise ValueError("Expected one nonempty frame within the specified bit depth")
        streams = []
        for stages, (parents, stride, labels) in zip(schedule, reversed(pyramid)):
            logits = self._logits(parents, stride, labels)
            children = [encode_binary(next(logits).sigmoid(), labels[:, i]) for i in range(stages)]
            if stages < 8:
                counts = labels[:, stages:].sum(dim=0).tolist()
                children.extend(struct.pack("<f", count) for count in counts)
            streams.append(pack_streams(children))
        return streams

    @torch.no_grad()
    def decompress(self, streams, q_level=0, lossless_stage=0):
        """Reconstruct sorted [0, x, y, z] int32 coordinates on the model device."""
        schedule = _coding_stages(len(streams), q_level, lossless_stage)
        device = next(self.parameters()).device
        coords = torch.zeros((1, 4), dtype=torch.int32, device=device)
        for level, stream in enumerate(streams):
            stride = 1 << (len(streams) - level)
            stages = schedule[level]
            children = unpack_streams(stream)
            if len(children) != 8:
                raise ValueError("Expected eight child streams per octree level")
            context = torch.zeros((len(coords), 8), device=device)
            for octant, child in enumerate(children):
                p = self._predict(coords, stride, context, octant).sigmoid()
                context[:, octant] = decode_binary(p, child) if octant < stages else p
            if stages < 8:
                context = _select_children(context, children, stages)
            coords = _expand(coords, context, stride)
        return coords
