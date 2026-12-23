"""Simulate provider metadata and runtime without loading model files."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services import preflight


class Versions(unittest.TestCase):
    def check(self, version="2.9.1+cu128", cuda="12.8", gpu=True, generator_only=False):
        torch = SimpleNamespace(__version__=version, version=SimpleNamespace(cuda=cuda),
                                cuda=SimpleNamespace(is_available=lambda: gpu))
        metadata = {"torch": "2.9.1", "transformers": "4.57.6"}
        with patch.dict(sys.modules, {"torch": torch}), patch("services.paths",return_value={}), \
                patch("importlib.metadata.version",side_effect=metadata.__getitem__):
            return preflight(generator_only)

    def test_provider_build(self):
        self.assertTrue(self.check()["ready"])
        self.assertTrue(self.check("2.9.1",generator_only=True)["ready"])

    def test_no_device(self):
        self.assertEqual(self.check(gpu=False)["problems"],["未检测到可用 CUDA 设备"])

    def test_incompatible(self):
        for v, cuda in [("2.9.1+cpu",None), ("2.9.1","12.6"), ("2.9.0+cu128","12.8")]:
            with self.subTest(version=v, cuda=cuda):
                self.assertFalse(self.check(v,cuda)["ready"])

    def test_missing(self):
        with patch.dict(sys.modules, {"torch":None}), patch("services.paths",return_value={}):
            self.assertFalse(preflight()["ready"])
