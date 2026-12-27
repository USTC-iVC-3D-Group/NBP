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
            "--q-level",
            "--q_level",
            type=int,
            help="Fine levels selected for dense OPE or low bits dropped for LiDAR (default 0)",
        )
        command.add_argument(
            "--lossless-stage",
            "--lossless_stage",
            type=int,
            help="Dense OPE only, code the first 0–8 stages at the selected level (default 0)",
        )
        command.add_argument(
            "--refine",
            action=argparse.BooleanOptionalAction,
            help="LiDAR only, use probability-based coordinate refinement (PCR, default off)",
        )
        command.add_argument(
            "--remote", action="store_true", help="Code distant points during spherical refinement"
        )
    inputs = evaluate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Single PLY path")
    inputs.add_argument("--root", type=Path, help="Dataset root")
    evaluate.add_argument(
        "--sweep",
        choices=("8ivfb", "owlii", "pcr"),
        help="Run the dense rate points or paired spherical LiDAR runs with and without PCR",
    )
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
        controls = (args.q_level, args.lossless_stage, args.refine)
        if args.sweep and (args.remote or any(value is not None for value in controls)):
            parser.error("--sweep sets all rate controls. Omit the individual rate options")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
    elif args.input.resolve() == args.output.resolve():
        parser.error("Input and output paths must differ")
    return args


def _options(args):
    return dict(
        q_level=args.q_level or 0,
        refine=bool(args.refine),
        remote=args.remote,
        lossless_stage=args.lossless_stage or 0,
    )


def _sweep(config, name):
    """Return the settings in the original evaluation scripts, highest rate first."""
    if name in ("8ivfb", "owlii"):
        if config["dataset"] != "dense":
            raise ValueError("Dense OPE sweeps require configs/dense.yaml")
        stages = [
            (0,),
            range(7, -1, -1),
            (4, 2, 1, 0) if name == "8ivfb" else (4, 2, 1),
            (2, 1) if name == "8ivfb" else (2, 1, 0),
        ]
        return [
            dict(q_level=q, lossless_stage=s, refine=False, remote=False)
            for q, group in enumerate(stages)
            for s in group
        ]
    if name != "pcr" or config["coordinate"] != "spherical":
        raise ValueError("The PCR comparison requires a spherical LiDAR preset")
    # PCR predicts one level that the plain decoder would need to receive.
    return [
        dict(q_level=q if refine else q + 1, lossless_stage=0, refine=refine, remote=False)
        for q in range(config["residual_bits"])
        for refine in (True, False)
    ]


def _timestamp(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _report(label, stats):
    print(label, " ".join(f"{key}={value:.6g}" for key, value in stats.items()), flush=True)


def _evaluate_rate(args, codec, paths, options):
    print(" ".join(f"{key}={value}" for key, value in options.items()), flush=True)
    results = []
    for path in paths:
        points = read_ply(path)
        start = _timestamp(codec.device)
        payload, rates = codec.compress(points, **options)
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
        lossless = options["q_level"] == 0 or (
            codec.dense and options["q_level"] == 1 and options["lossless_stage"] == 8
        )
        if codec.coordinate == "cartesian" and lossless and not options["refine"]:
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
                **options,
                **stats,
            }
        )
    _report("mean", {key: np.mean([row[key] for row in results]) for key in stats})
    return results


def evaluate(args, config, codec):
    settings = _sweep(config, args.sweep) if args.sweep else [_options(args)]
    if args.input:
        paths = [args.input]
    else:
        step = config["step"] if args.step is None else args.step
        paths = frame_paths(args.root, config["dataset"], "test", step)[: args.limit]
    # Keep torchac's first-use C++ build outside the frame timers.
    import_module("torchac")
    results = []
    for options in settings:
        results.extend(_evaluate_rate(args, codec, paths, options))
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
