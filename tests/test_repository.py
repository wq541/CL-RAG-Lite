"""Check the self-contained release, using only Python's standard library."""
import tempfile
import unittest
from pathlib import Path

from app import ROOT, bundle, html
from restore_inputs import restore


class Repository(unittest.TestCase):
    def test_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "experiment"
            restore(target)
            with self.assertRaises(FileExistsError):
                restore(target)

    def test_export_matches_source(self):
        replay = (ROOT / "replay.html").read_text(encoding="utf-8")
        self.assertEqual(replay, html(bundle()).replace("\r\n", "\n"))
        self.assertIn("rankNumber(d.rerank_score)", replay)
        self.assertNotIn("fmt(d.rerank_score)", replay)
