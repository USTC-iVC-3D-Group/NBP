"""Encode, decode or evaluate dense and LiDAR point clouds with NBP."""

import argparse
import csv
from importlib import import_module
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .codec import NBPCodec
from .config import load_config
from .io import frame_paths, read_ply, write_ply
from .metrics import measure_psnr


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    encode = commands.add_parser("encode", help="Compress one PLY file")
    decode = commands.add_parser("decode", help="Reconstruct one NBP file")
    evaluate = commands.add_parser("evaluate", help="Run a round trip on one frame or a test split")
    for command in (encode, decode, evaluate):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument(
            "--variant", help="LiDAR residual model, nbp (default), nbp-light or a YAML variant"
        )
        command.add_argument("--weights", type=Path, default=Path("weights"))
        command.add_argument("--device", default="cuda")
    for command in (encode, decode):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for command in (encode, evaluate):
        command.add_argument(
            "--q-level", type=int, default=0, help="Number of fine levels for lossy coding"
        )
        command.add_argument(
            "--lossless-stage",
            type=int,
            default=0,
            help="Dense only, code the first 0-7 octants at the boundary level",
        )
        command.add_argument("--refine", action="store_true", help="Predict the last retained bit")
        command.add_argument(
            "--remote", action="store_true", help="Code distant points during spherical refinement"
        )
    inputs = evaluate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Single PLY path")
    inputs.add_argument("--root", type=Path, help="Dataset root")
    evaluate.add_argument("--step", type=int, help="Take every Nth test frame")
    evaluate.add_argument("--limit", type=int, help="Maximum number of frames")
    evaluate.add_argument("--csv", type=Path, help="Output per-frame results")
    evaluate.add_argument("--pc-error", type=Path, help="Optional path to the pc_error executable")
    evaluate.add_argument(
        "--resolution",
        type=float,
        help="PSNR peak, defaults to the grid maximum for dense clouds or 30000 for LiDAR",
    )
    args = parser.parse_args()
    if args.action == "evaluate":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
    elif args.input.resolve() == args.output.resolve():
        parser.error("Input and output paths must differ")
    return args


def _options(args):
    return dict(
        q_level=args.q_level,
        refine=args.refine,
        remote=args.remote,
        lossless_stage=args.lossless_stage,
    )


def _timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _report(label, stats):
    print(label, " ".join(f"{key}={value:.6g}" for key, value in stats.items()), flush=True)


def evaluate(args, config, codec):
    if args.input:
        paths = [args.input]
    else:
        step = config["step"] if args.step is None else args.step
        paths = frame_paths(args.root, config["dataset"], "test", step)[: args.limit]
    # Keep torchac's first-use C++ build outside the frame timers.
    import_module("torchac")
    results = []
    for path in paths:
        points = read_ply(path)
        start = _timestamp(codec.device)
        payload, rates = codec.compress(points, **_options(args))
        middle = _timestamp(codec.device)
        decoded = codec.decompress(payload)
        end = _timestamp(codec.device)
        stats = {
            "input_points": len(points),
            "decoded_points": len(decoded),
            **rates,
            "encode_s": middle - start,
            "decode_s": end - middle,
        }
        if codec.coordinate == "cartesian" and args.q_level == 0 and not args.refine:
            if not np.array_equal(np.unique(points, axis=0), np.unique(decoded, axis=0)):
                raise RuntimeError(f"Lossless round trip failed for {path}")
        if args.pc_error:
            resolution = args.resolution
            if resolution is None:
                resolution = (
                    (1 << max(1, int(points.max()).bit_length())) - 1 if codec.dense else 30000
                )
            stats.update(measure_psnr(args.pc_error, points, decoded, resolution))
        _report(path, stats)
        results.append(
            {
                "frame": str(path),
                "preset": codec.preset,
                "weights": codec.weight_id,
                **_options(args),
                **stats,
            }
        )
    _report("mean", {key: np.mean([row[key] for row in results]) for key in stats})
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)


def main():
    args = _parse_args()
    target = args.csv if args.action == "evaluate" else args.output
    if target and target.exists():
        raise FileExistsError(f"Choose a new output path. {target} already exists")
    config = load_config(args.config, args.variant)
    codec = NBPCodec(config, args.weights, args.device)
    if args.action == "evaluate":
        evaluate(args, config, codec)
    elif args.action == "encode":
        payload, rates = codec.compress(read_ply(args.input), **_options(args))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        _report(args.output, rates)
    else:
        points = codec.decompress(args.input.read_bytes())
        write_ply(args.output, points)
        print(f"Wrote {len(points)} points to {args.output}")


if __name__ == "__main__":
    main()
