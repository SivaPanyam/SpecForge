"""Validate repository initialization without fetching model weights."""

import importlib.metadata
from pathlib import Path
import tomllib
import unittest

import specforge


class InitializationTests(unittest.TestCase):
    def test_package_installed(self):
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with project.open("rb") as config:
            expected = tomllib.load(config)["project"]["version"]
        self.assertEqual(importlib.metadata.version("specforge"), expected)
        self.assertTrue(Path(specforge.__file__).is_file())

    def test_phase_zero_config(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "phase0.toml"
        with config_path.open("rb") as config_file:
            config = tomllib.load(config_file)
        self.assertNotEqual(config["models"]["target"], config["models"]["draft"])
        self.assertEqual(config["validation"]["batch_size"], 1)
        self.assertGreater(config["validation"]["max_context_tokens"], 0)
