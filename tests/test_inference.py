"""Check the rate controls used for dense OPE and LiDAR PCR comparisons."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from nbp.config import load_config
from nbp.inference import _options, _parse_args, _sweep


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class RateTests(unittest.TestCase):
    def parse(self, *flags):
        args = ["nbp_codec.py", "evaluate", "--config", "model.yaml", "--input", "frame.ply"]
        with patch("sys.argv", [*args, *flags]):
            return _parse_args()

    def test_cli(self):
        defaults = dict(q_level=0, lossless_stage=0, refine=False, remote=False)
        self.assertEqual(_options(self.parse()), defaults)
        self.assertTrue(_options(self.parse("--refine"))["refine"])
        self.assertEqual(_options(self.parse("--no-refine")), defaults)
        for q, stage in (("--q-level", "--lossless-stage"), ("--q_level", "--lossless_stage")):
            options = _options(self.parse(q, "1", stage, "5"))
            self.assertEqual(options, dict(defaults, q_level=1, lossless_stage=5))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.parse("--sweep", "8ivfb", "--q-level", "0")

    def test_dense_sweeps(self):
        config = load_config(CONFIGS / "dense.yaml")
        for name, extra in (("8ivfb", (2, 0)), ("owlii", (3, 0))):
            runs = _sweep(config, name)
            points = [(run["q_level"], run["lossless_stage"]) for run in runs]
            self.assertEqual(len(set(points)), 15)
            self.assertEqual(points[0], (0, 0))
            self.assertEqual(points[1:9], [(1, s) for s in reversed(range(8))])
            self.assertCountEqual(points[9:], [(2, 4), (2, 2), (2, 1), (3, 2), (3, 1), extra])
            self.assertFalse(any(run["refine"] or run["remote"] for run in runs))
        with self.assertRaises(ValueError):
            _sweep(config, "pcr")

    def test_pcr_pairs(self):
        for dataset, levels in (("ford", 6), ("kitti", 5)):
            config = load_config(CONFIGS / dataset / "spherical.yaml")
            runs = _sweep(config, "pcr")
            self.assertEqual(len(runs), 2 * levels)
            for q in range(levels):
                on, off = runs[2 * q : 2 * q + 2]
                self.assertEqual((on["q_level"], on["refine"]), (q, True))
                self.assertEqual((off["q_level"], off["refine"]), (q + 1, False))
                self.assertFalse(on["remote"] or off["remote"])
            with self.assertRaises(ValueError):
                _sweep(config, "8ivfb")
            with self.assertRaises(ValueError):
                _sweep(load_config(CONFIGS / dataset / "cartesian.yaml"), "pcr")
