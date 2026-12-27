"""Load a point cloud preset and resolve model and checkpoint names."""

from pathlib import Path

import yaml


_TRAINING_DEFAULTS = {
    "batch_size": 2,
    "lr": 0.0008,
    "gamma": 0.5,
    "eps": 1e-10,
    "weight_decay": 0.0001,
    "clip_max_norm": 1.0,
}


def load_config(path: str | Path, variant: str | None = None) -> dict:
    """Dense clouds use one shared model. LiDAR presets select a residual variant."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    dataset = config["dataset"]
    coordinate = config["coordinate"]
    if dataset == "dense":
        if variant is not None:
            raise ValueError("Dense geometry uses a single model. Omit --variant")
        config["weights"] = {"occupancy": "dense/occupancy.pth"}
        config["training"]["occupancy"] = {**_TRAINING_DEFAULTS, **config["training"]["occupancy"]}
        return config
    if dataset not in ("ford", "kitti") or coordinate not in ("cartesian", "spherical"):
        raise ValueError(f"Unknown preset {dataset}/{coordinate}")

    variants = config.pop("variants")
    if variant in (None, "nbp"):
        variant = "k9_c64" if coordinate == "cartesian" else "k13"
    elif variant == "nbp-light":
        variant = "k5" if coordinate == "cartesian" else "k9"
    if variant not in variants or not variant.replace("_", "").isalnum():
        raise ValueError(f"Unknown variant {variant!r}. Choose from {', '.join(variants)}")

    config["variant"] = variant
    config["models"] = {
        "occupancy": {"channels": 32, "kernel_size": 5, "layers": 3},
        "density": {"channels": 32, "kernel_size": 5, "layers": 2, "stages": 2},
        "residual": {"layers": 2, "lossy_ratio": config.pop("lossy_ratio"), **variants[variant]},
    }
    config["training"] = {
        name: {**_TRAINING_DEFAULTS, **config["training"][name]} for name in config["models"]
    }
    folder = f"{dataset}/{coordinate}"
    config["weights"] = {
        "occupancy": f"{folder}/occupancy.pth",
        "density": f"{folder}/density.pth",
        "residual": f"{folder}/residual_{variant}.pth",
    }
    return config
