"""Arithmetic coding and length-prefixed streams shared by OPE and DPE."""

import struct

import torch


def pack_streams(streams: list[bytes]) -> bytes:
    """Store the stream count and byte lengths as little-endian uint32 values."""
    header = struct.pack(f"<I{len(streams)}I", len(streams), *map(len, streams))
    return header + b"".join(streams)


def unpack_streams(data: bytes) -> list[bytes]:
    if len(data) < 4:
        raise ValueError("Missing stream count")
    count = struct.unpack_from("<I", data)[0]
    offset = 4 + 4 * count
    if offset > len(data):
        raise ValueError("Truncated stream header")
    sizes = struct.unpack_from(f"<{count}I", data, 4)
    if offset + sum(sizes) != len(data):
        raise ValueError("Stream lengths do not match the payload")
    streams = []
    for size in sizes:
        streams.append(data[offset : offset + size])
        offset += size
    return streams


def _binary_cdf(probabilities):
    p = probabilities.detach().float().cpu()
    return torch.stack((torch.zeros_like(p), 1 - p, torch.ones_like(p)), dim=-1)


def _categorical_cdf(probabilities):
    p = probabilities.detach().float().cpu()
    return torch.nn.functional.pad(p.cumsum(dim=-1).clamp_max(1), (1, 0))


def _encode(cdf, labels):
    # Import lazily so training and checkpoint inspection do not require a C++ build.
    import torchac

    if not labels.numel():
        return b""
    return torchac.encode_float_cdf(
        cdf, labels.detach().to("cpu", torch.int16).contiguous(), check_input_bounds=True
    )


def _decode(cdf, stream, device):
    import torchac

    if not cdf.numel() and not stream:
        return torch.empty(cdf.shape[:-1], device=device)
    if not stream or not cdf.numel():
        raise ValueError("Unexpected number of symbols in arithmetic stream")
    return torchac.decode_float_cdf(cdf, stream).to(device, torch.float32)


def encode_binary(probabilities, labels):
    return _encode(_binary_cdf(probabilities), labels)


def decode_binary(probabilities, stream):
    return _decode(_binary_cdf(probabilities), stream, probabilities.device)


def encode_categorical(probabilities, labels):
    return _encode(_categorical_cdf(probabilities), labels)


def decode_categorical(probabilities, stream):
    return _decode(_categorical_cdf(probabilities), stream, probabilities.device).long()
