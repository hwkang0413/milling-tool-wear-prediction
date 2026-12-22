import unittest
from pathlib import Path

from milling_experiment_framework.core.config import load_and_resolve_config

CONFIG = Path(__file__).parents[1] / "fixtures" / "exp001_cnn1d_smoke.yaml"


class SmokeConfigTest(unittest.TestCase):
    def test_smoke_config_is_timeseries_compatible(self):
        _, config, validation = load_and_resolve_config(CONFIG)
        self.assertTrue(validation["ok"])
        self.assertEqual(config["preprocessing"]["output_type"], "timeseries")
        self.assertEqual(config["model"]["input_type"], "timeseries-based")


if __name__ == "__main__":
    unittest.main()
