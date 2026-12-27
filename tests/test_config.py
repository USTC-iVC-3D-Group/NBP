import unittest
from pathlib import Path

from nbp.config import load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class ConfigTest(unittest.TestCase):
    def test_presets(self):
        for dataset, step, cartesian, spherical in (
            ("ford", 100, (13, 5), (11, 6)),
            ("kitti", 50, (14, 4), (12, 5)),
        ):
            for coordinate, bits in (("cartesian", cartesian), ("spherical", spherical)):
                with self.subTest(dataset=dataset, coordinate=coordinate):
                    config = load_config(CONFIGS / dataset / f"{coordinate}.yaml")
                    self.assertEqual(config["dataset"], dataset)
                    self.assertEqual(config["coordinate"], coordinate)
                    self.assertEqual(config["step"], step)
                    self.assertEqual((config["coarse_bits"], config["residual_bits"]), bits)
                    full, light = ("k9_c64", "k5") if coordinate == "cartesian" else ("k13", "k9")
                    self.assertEqual(config["variant"], full)
                    path = CONFIGS / dataset / f"{coordinate}.yaml"
                    self.assertEqual(config, load_config(path, "nbp"))
                    self.assertEqual(load_config(path, "nbp-light")["variant"], light)
                    for settings in config["training"].values():
                        self.assertLess(max(settings["milestones"]), settings["epochs"])

    def test_residual_variants(self):
        checkpoints = set()
        for dataset in ("ford", "kitti"):
            for coordinate, variant, kernel, channels, stages in (
                ("cartesian", "k5", 5, 32, 2),
                ("cartesian", "k9_c64", 9, 64, 2),
                ("spherical", "k9", 9, 32, 2),
                ("spherical", "k13", 13, 32, 4),
            ):
                with self.subTest(dataset=dataset, coordinate=coordinate, variant=variant):
                    config = load_config(CONFIGS / dataset / f"{coordinate}.yaml", variant)
                    residual = config["models"]["residual"]
                    self.assertEqual(residual["kernel_size"], kernel)
                    self.assertEqual(residual["channels"], channels)
                    self.assertEqual(residual["stages"], stages)
                    expected_ratio = 0.5 if coordinate == "spherical" else 0
                    self.assertEqual(residual["lossy_ratio"], expected_ratio)
                    folder = f"{dataset}/{coordinate}"
                    expected_path = f"{folder}/residual_{variant}.pth"
                    self.assertEqual(config["weights"]["residual"], expected_path)
                    checkpoints.update(config["weights"].values())
        self.assertEqual(len(checkpoints), 16)

    def test_manifest(self):
        expected = set()
        for path in CONFIGS.rglob("*.yaml"):
            for variant in [None] if path.stem == "dense" else ["nbp", "nbp-light"]:
                expected.update(load_config(path, variant)["weights"].values())
        lines = (CONFIGS.parent / "weights.sha256").read_text().splitlines()
        self.assertEqual(len(lines), 17)
        self.assertEqual(set(row.split()[1] for row in lines), {"weights/" + p for p in expected})

    def test_invalid_variant(self):
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            load_config(CONFIGS / "ford/cartesian.yaml", "k9")
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            load_config(CONFIGS / "ford/cartesian.yaml", "k13")
