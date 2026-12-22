import unittest
from pathlib import Path

from milling_experiment_framework.core.config import load_and_resolve_config

CONFIG = Path(__file__).parents[1] / "fixtures" / "exp001_cnn1d_smoke.yaml"


class ConfigValidationTest(unittest.TestCase):
    def test_example_config_resolves(self):
        _, config, validation = load_and_resolve_config(CONFIG)
        self.assertTrue(validation["ok"])
        self.assertTrue(config["experiment"]["experiment_id"])
        self.assertTrue(config["config_hash"])


if __name__ == "__main__":
    unittest.main()
