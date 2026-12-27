"""Sparse feature extraction and prediction layers shared by the NBP models."""

import MinkowskiEngine as ME
import MinkowskiEngine.MinkowskiFunctional as MF
from torch import nn


def _conv(in_channels, out_channels, kernel_size, dimension, dilation=1):
    return ME.MinkowskiConvolution(
        in_channels,
        out_channels,
        kernel_size,
        dilation=dilation,
        bias=True,
        dimension=dimension,
    )


def _mixing_kernel(dimension):
    # The fourth coordinate indexes points within the same coarse voxel.
    return (1, 1, 1, 3) if dimension == 4 else (1, 1, 1)


class _InceptionBlock(nn.Module):
    def __init__(self, channels, kernel_size, dimension):
        super().__init__()
        half = channels // 2
        mix = _mixing_kernel(dimension)
        self.conv0_0 = _conv(channels, half, kernel_size, dimension)
        self.conv0_1 = _conv(half, half, kernel_size, dimension)
        self.conv1_0 = _conv(channels, half, mix, dimension)
        self.conv1_1 = _conv(half, half, kernel_size, dimension)
        self.conv1_2 = _conv(half, half, mix, dimension)

    def forward(self, x):
        left = self.conv0_1(MF.relu(self.conv0_0(x)))
        right = MF.relu(self.conv1_0(x))
        right = self.conv1_2(MF.relu(self.conv1_1(right)))
        return ME.cat(left, right) + x


class _DilatedBlock(nn.Module):
    def __init__(self, channels, kernel_size, dimension):
        super().__init__()
        half = channels // 2
        mix = _mixing_kernel(dimension)
        self.conv0_list = nn.ModuleList(
            _conv(channels, half, kernel_size, dimension, rate) for rate in (1, 2)
        )
        self.linear0 = _conv(channels, half, mix, dimension)
        self.conv1_list = nn.ModuleList(
            _conv(half, half, kernel_size, dimension, rate) for rate in (1, 2)
        )
        self.linear1 = _conv(channels, channels, mix, dimension)

    def forward(self, x):
        features = ME.cat([conv(x) for conv in self.conv0_list])
        features = MF.relu(self.linear0(features))
        features = ME.cat([conv(features) for conv in self.conv1_list])
        return self.linear1(features) + x


class FeatureBlock(nn.Module):
    """Aggregate sparse features without changing the coordinate set."""

    def __init__(self, in_channels, channels, kernel_size, layers, block_type, dimension):
        super().__init__()
        if dimension not in (3, 4) or channels < 2 or channels % 2:
            raise ValueError("Expected 3D or 4D features with a positive even channel count")
        blocks = {"inception": _InceptionBlock, "dilation": _DilatedBlock}
        if block_type not in blocks:
            raise ValueError(f"Unsupported feature block: {block_type}")
        block = blocks[block_type]
        self.block_in = _conv(in_channels, channels, kernel_size, dimension)
        self.layers = nn.Sequential(
            *(block(channels, kernel_size, dimension) for _ in range(layers))
        )
        self.block_out = _conv(channels, channels, kernel_size, dimension)

    def forward(self, x):
        features = MF.relu(self.block_in(x))
        return self.block_out(self.layers(features) + features)


class PredictionHead(nn.Module):
    """Pointwise projection from sparse features to logits."""

    def __init__(self, in_channels, channels, out_channels, dimension):
        super().__init__()
        self.conv1 = _conv(in_channels, channels, 1, dimension)
        self.conv2 = _conv(channels, channels // 2, 1, dimension)
        self.conv3 = _conv(channels // 2, out_channels, 1, dimension)

    def forward(self, x, return_feat=False):
        features = MF.relu(self.conv2(MF.relu(self.conv1(x))))
        logits = self.conv3(features)
        return (logits, features.F) if return_feat else logits
