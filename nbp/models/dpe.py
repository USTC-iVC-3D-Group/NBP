"""Disentangled probability estimation for voxel counts and XYZ residual bits."""

import random

import MinkowskiEngine as ME
import torch
from torch import nn
from torch.nn import functional as F

from ..entropy import (
    decode_binary,
    decode_categorical,
    encode_binary,
    encode_categorical,
    pack_streams,
    unpack_streams,
)
from .blocks import FeatureBlock, PredictionHead


def octant_bits(octants):
    """Split each Morton digit into the next bit of x, y and z."""
    shifts = octants.new_tensor([2, 1, 0], dtype=torch.long)
    return ((octants.long()[:, None] >> shifts) & 1).float()


def refinement_offsets(probabilities):
    """Map next-bit probabilities to subvoxel locations in the research model."""
    p = probabilities
    offsets = torch.full_like(p, 0.5)
    offsets[p < 0.25] = 0.25
    offsets[p > 0.75] = 0.75
    offsets[(p > 0) & (p < 0.125)] = 0.20
    offsets[(p < 1) & (p > 0.875)] = 0.80
    return offsets


class _StagePredictor(nn.Module):
    """Interleave rows by stage, exposing each decoded group to the next one."""

    def __init__(self, inputs, channels, kernel_size, layers, stages, dimension):
        super().__init__()
        kernel = (kernel_size,) * 3 + ((1,) if dimension == 4 else ())
        self.stages = stages

        def block(width):
            return FeatureBlock(width, channels, kernel, layers, "dilation", dimension)

        self.block_in = block(inputs)
        self.block_list = nn.ModuleList(block(channels + channels // 2) for _ in range(stages))
        self.embedding_list = nn.ModuleList(
            ME.MinkowskiConvolution(3, channels // 2, kernel, bias=True, dimension=dimension)
            for _ in range(stages)
        )
        self.classifier_list = nn.ModuleList(
            PredictionHead(channels, channels, 3, dimension) for _ in range(stages)
        )

    def _estimate(self, coords, features, stride, known=None, streams=None):
        """Use known symbols, decoded symbols, or soft context for refinement."""
        if streams is not None and len(streams) != self.stages:
            raise ValueError("Unexpected number of DPE stages")
        x = self.block_in(ME.SparseTensor(features, coordinates=coords, tensor_stride=stride))
        context = features.new_full((len(coords), 3), 0.5)
        logits = torch.empty_like(context)
        decoded = torch.empty_like(context)
        for stage in range(self.stages):
            sparse_context = ME.SparseTensor(
                context,
                coordinate_map_key=x.coordinate_map_key,
                coordinate_manager=x.coordinate_manager,
            )
            embedding = self.embedding_list[stage](sparse_context)
            x = self.block_list[stage](ME.cat(x, embedding))
            prediction = self.classifier_list[stage](x).F
            rows = slice(stage, None, self.stages)
            logits[rows] = prediction[rows]
            context = self._probabilities(prediction.detach())
            if streams is not None:
                decoded[rows] = self._decode_group(context[rows], streams[stage])
            elif known is not None:
                decoded[rows] = known[rows]
            else:
                decoded[rows] = context[rows]
                continue
            for previous in range(stage + 1):
                context[previous :: self.stages] = decoded[previous :: self.stages]
        return logits, decoded


class DensityPredictor(_StagePredictor):
    """Predict whether a coarse voxel holds one, two, or at least three points."""

    def __init__(self, channels=32, kernel_size=5, layers=2, stages=2):
        super().__init__(1, channels, kernel_size, layers, stages, dimension=3)

    @staticmethod
    def _probabilities(logits):
        return logits.softmax(dim=1)

    @staticmethod
    def _decode_group(probabilities, stream):
        return F.one_hot(decode_categorical(probabilities, stream), 3).float()

    @staticmethod
    def _features(coords, q_level):
        return torch.full((len(coords), 1), float(q_level + 1), device=coords.device)

    def forward(self, coords, counts, stride, q_level):
        labels = counts.long().clamp_max(3) - 1
        logits, _ = self._estimate(
            coords,
            self._features(coords, q_level),
            stride,
            known=F.one_hot(labels, 3).float(),
        )
        return logits, labels

    @torch.no_grad()
    def compress(self, coords, counts, stride, q_level):
        logits, labels = self(coords, counts, stride, q_level)
        probabilities = self._probabilities(logits)
        return [
            encode_categorical(probabilities[i :: self.stages], labels[i :: self.stages])
            for i in range(self.stages)
        ]

    @torch.no_grad()
    def decompress(self, coords, streams, stride, q_level):
        _, decoded = self._estimate(
            coords, self._features(coords, q_level), stride, streams=streams
        )
        return decoded.argmax(dim=1) + 1


class ResidualPredictor(_StagePredictor):
    """Predict XYZ bits conditioned on higher Morton digits and the point rank."""

    def __init__(
        self, input_channels, channels=32, kernel_size=9, layers=2, stages=2, lossy_ratio=0.0
    ):
        super().__init__(input_channels, channels, kernel_size, layers, stages, dimension=4)
        self.bits = input_channels
        self.lossy_ratio = lossy_ratio
        self.stride = (1 << self.bits,) * 3 + (1,)

    @staticmethod
    def _probabilities(logits):
        return logits.sigmoid()

    @staticmethod
    def _decode_group(probabilities, stream):
        return decode_binary(probabilities, stream)

    def forward(self, coords, symbols):
        level = random.randrange(self.bits)
        prefix = symbols.float().clone()
        prefix[:, level:] = 0
        labels = octant_bits(symbols[:, level])
        known = None if random.random() < self.lossy_ratio else labels
        logits, _ = self._estimate(coords, prefix, self.stride, known=known)
        return logits, labels

    @torch.no_grad()
    def compress(self, coords, symbols, q_level, refine, remote_threshold=None):
        prefix = torch.zeros_like(symbols, dtype=torch.float32)
        streams = []
        levels = self.bits - q_level - int(refine)
        for level in range(levels):
            labels = octant_bits(symbols[:, level])
            logits, _ = self._estimate(coords, prefix, self.stride, known=labels)
            probabilities = logits.sigmoid()
            streams.append(
                pack_streams(
                    [
                        encode_binary(probabilities[i :: self.stages], labels[i :: self.stages])
                        for i in range(self.stages)
                    ]
                )
            )
            prefix[:, level] = symbols[:, level]
        if remote_threshold is not None:
            _, probabilities = self._estimate(coords, prefix, self.stride)
            remote = coords[:, 1] > remote_threshold
            labels = octant_bits(symbols[:, levels])
            streams.append(encode_binary(probabilities[remote], labels[remote]))
        return streams

    @torch.no_grad()
    def decompress(self, coords, streams, q_level, refine, remote_threshold=None):
        levels = self.bits - q_level - int(refine)
        if len(streams) != levels + int(remote_threshold is not None):
            raise ValueError("Unexpected number of residual streams")
        prefix = torch.zeros((len(coords), self.bits), device=coords.device)
        points = coords[:, 1:4].float()
        for level in range(levels):
            groups = unpack_streams(streams[level])
            _, bits = self._estimate(coords, prefix, self.stride, streams=groups)
            prefix[:, level] = bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2]
            points += bits * (1 << (self.bits - 1 - level))
        if not refine:
            return points + (1 << q_level) / 2
        _, probabilities = self._estimate(coords, prefix, self.stride)
        if remote_threshold is not None:
            remote = coords[:, 1] > remote_threshold
            probabilities[remote] = decode_binary(probabilities[remote], streams[-1])
        return points + refinement_offsets(probabilities) * (2 << q_level)
