"""Train an NBP predictor on voxelized shapes or LiDAR frames."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .codec import build_model
from .config import load_config
from .geometry import quantize, split_voxels
from .io import frame_paths, read_ply, read_voxels


class TrainingFrames(Dataset):
    def __init__(self, paths, config, component):
        self.paths = paths
        self.coordinate = config["coordinate"]
        self.dense = config["dataset"] == "dense"
        self.bits = config.get("residual_bits", 0)
        self.component = component
        self.levels = config["training"][component].get("levels")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.dense:
            points = read_voxels(self.paths[index])
            scale = 0.5 * (1 + random.random())
            return np.unique((points * scale).astype(np.int32), axis=0)
        return quantize(read_ply(self.paths[index]), self.coordinate)[0]

    def collate(self, frames):
        """Use the same quantization level for every density sample in a batch."""
        # For dense geometry, choose one adjacent pair of resolutions per batch.
        stride = 1 << (random.randrange(self.levels) if self.dense else self.bits)
        q_level = random.randrange(self.bits) if self.component == "density" else 0
        coordinates, targets = [], []
        for batch, frame in enumerate(frames):
            if self.component == "occupancy":
                coords = np.unique(frame // stride, axis=0)
            elif self.component == "density":
                frame = np.unique((frame >> q_level) << q_level, axis=0)
                coords, counts = np.unique(frame // stride * stride, axis=0, return_counts=True)
                targets.append(counts)
            else:
                _, _, coords, symbols = split_voxels(frame, self.bits)
                targets.append(symbols)
            coordinates.append(np.pad(coords, ((0, 0), (1, 0)), constant_values=batch))

        coords = torch.from_numpy(np.concatenate(coordinates))
        if self.component == "occupancy":
            return coords, 1 if self.dense else self.levels
        labels = torch.from_numpy(np.concatenate(targets))
        if self.component == "density":
            return coords, labels, stride, q_level
        return coords, labels


def component_loss(component, output, num_points, dense=False):
    """Measure occupancy bits per coarse point, or DPE bits per prediction."""
    logits, labels = output
    if dense:
        return F.binary_cross_entropy_with_logits(logits[0], labels[0]) / math.log(2)
    if component == "occupancy":
        total = sum(
            F.binary_cross_entropy_with_logits(pred, truth, reduction="sum")
            for pred, truth in zip(logits, labels)
        )
        return total / (num_points * math.log(2))
    if component == "density":
        return F.cross_entropy(logits, labels) / math.log(2)
    return F.binary_cross_entropy_with_logits(logits, labels) * 3 / math.log(2)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = load_config(args.config, args.variant)
    component = args.component
    if component not in config["models"]:
        raise ValueError("Dense training only supports --component occupancy")
    settings = config["training"][component]
    target = args.weights / config["weights"][component]
    if target.exists():
        raise FileExistsError(f"{target} exists. Choose a new directory with --weights")
    paths = frame_paths(args.root, config["dataset"], "train", args.step or config["step"])
    frames = TrainingFrames(paths, config, component)
    batch_size = args.batch_size or settings["batch_size"]
    loader = DataLoader(
        frames,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=frames.collate,
        drop_last=len(frames) >= batch_size,
        persistent_workers=args.workers > 0,
    )
    model = build_model(config, component).to(args.device).train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["lr"],
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=settings["milestones"], gamma=settings["gamma"]
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training {component} on {len(frames)} frames, saving to {target}", flush=True)
    steps = 0
    for epoch in range(1, (args.epochs or settings["epochs"]) + 1):
        losses = []
        for batch in loader:
            inputs = [x.to(args.device) if torch.is_tensor(x) else x for x in batch]
            optimizer.zero_grad(set_to_none=True)
            output = model(*inputs)
            loss = component_loss(component, output, len(inputs[0]), dense=frames.dense)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings["clip_max_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.item())
            steps += 1
            if steps == args.max_steps:
                break
        print(f"epoch={epoch} steps={steps} loss={np.mean(losses):.6f}", flush=True)
        scheduler.step()
        for group in optimizer.param_groups:
            group["lr"] = max(settings.get("min_lr", 0), group["lr"])
        pending = target.with_suffix(".tmp")
        torch.save(model.state_dict(), pending)
        pending.replace(target)
        if steps == args.max_steps:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--variant", help="LiDAR residual model, nbp (default), nbp-light or a YAML variant"
    )
    parser.add_argument("--component", required=True, choices=["occupancy", "density", "residual"])
    parser.add_argument("--root", required=True, type=Path, help="Dataset root")
    parser.add_argument("--weights", type=Path, required=True, help="Output weight directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--step", type=int, help="Take every Nth frame")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-steps", type=int, help="Stop after N optimizer updates")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for value in (args.step, args.epochs, args.batch_size, args.max_steps):
        if value is not None and value < 1:
            parser.error("Step, epochs, batch size and max steps must be positive")
    train(args)


if __name__ == "__main__":
    main()
