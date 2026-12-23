"""Local acceptance checks for the 1.2 input workflow. Does not load base models."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
import zipfile

import app
import cloud_check
import validation
from services import EXAMPLES, VERSION, LiveService
from tests.test_release import Fake


class Entry(unittest.TestCase):
    def setUp(self):
        self.model=Fake(answers=["mock live output"]*10)
        self.events=[]
        self.service=LiveService(self.model,lambda op,x:self.events.append((op,x)))

    def ask(self,text,**opts):
        return self.service.request(dict(op="ask",lang="sw",sw=text,text=text,**opts))

    def test_examples_only_questions(self):
        data=app.bundle()
        self.assertEqual(data["version"],"v1.2.0")
        self.assertEqual(len(EXAMPLES),6)
        for pair,n in zip(EXAMPLES.values(),[55,12,2,23,44,34]):
            self.assertEqual(set(pair),{"zh","sw"})
            self.assertEqual(pair["sw"],data["cases"][n-1]["question_sw"])
            self.assertTrue(pair["zh"].endswith("？"))

    def test_each_uses_live_service(self):
        for key,pair in EXAMPLES.items():
            q=self.ask(pair["sw"],example_id=key)
            self.assertEqual((q["source"],q["example_id"],q["translations"]),("example",key,0))
            self.assertEqual(self.model.generation[-1][0],pair["sw"])
            self.assertEqual(q["groups"]["C"]["answer"],"mock live output")
        self.assertEqual(self.model.ranks,["C"]*6)
        self.assertEqual(self.model.scores,6)
        self.assertEqual(self.model.translations,[])

    def test_provenance_by_selected_input(self):
        text=EXAMPLES["birthplace"]["sw"]
        for key,source in [("education","example_edited"),(None,"direct"),("birthplace","example")]:
            q=self.ask(text,example_id=key)
            self.assertEqual(q["source"],source)
            self.assertEqual(q["question_sw"],text)
        self.assertEqual(len({d["id"] for op,d in self.events}),3)
        self.assertEqual(len(self.model.generation),3)

    def test_reject_invalid_source(self):
        for key in ["invalid","",{},False]:
            with self.assertRaises(ValueError):
                self.ask("Nani?",example_id=key)
        with self.assertRaises(ValueError):
            self.service.request(dict(op="ask",lang="zh",example_id="year",text="谁？",sw="Nani?"))
        self.assertEqual(self.model.ranks,[])

    def test_zh_manual_or_auto(self):
        for sw,expected in [("Ni nani?","zh_confirmed"),("Huyu ni nani?","zh_edited")]:
            mock=Fake(["Ni nani?"],["mock"])
            service=LiveService(mock,lambda *_:None)
            tr=service.request(dict(op="translate",text="是谁？"))
            q=service.request(dict(op="ask",text="是谁？",sw=sw,lang="zh",id=tr["id"]))
            self.assertEqual(q["source"],expected)
            self.assertEqual(q["translations"],1)

    def test_probe_separate_from_qa(self):
        mock=Fake(["This is English.","一段模拟中文。","2018年25人。","2018年24人。"])
        a,b=list(validation.translation_probe(mock))
        self.assertEqual([x["result"]["translation_calls"] for x in [a,b]],[2,2])
        self.assertEqual(b["result"]["text"],"2018年24人。")
        self.assertFalse(mock.ranks or mock.generation)

    def test_private_archive(self):
        q=self.ask("Nani?")
        self.service.request(dict(op="retry",threshold=.6,id=q["id"]))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"app"
            runs=root/"runs"
            folder=runs/"application_v1"
            folder.mkdir(parents=True)
            (folder/"events.jsonl").write_text("\n".join(json.dumps(dict(event=o,data=v,version=VERSION)) for o,v in self.events))
            (runs/"environment").mkdir()
            for f in ["live.log","environment/gpu-info.txt","environment/python-version.txt",
                      "environment/requirements-final.txt","environment/weights.sha256","heads.pt"]:
                (runs/f).write_text("test")
            (runs/"private_key.json").write_text("exclude")
            with patch.multiple(validation,ROOT=root,RUNS=runs,HEADS=runs/"heads.pt"),patch.object(cloud_check,"RUNS",runs):
                validation.archive()
            with zipfile.ZipFile(next(Path(td).glob("*.zip"))) as z:
                self.assertNotIn("runs/private_key.json",z.namelist())
                self.assertIn("actual_calls 1",z.read("runs/validation-report.txt").decode())
                self.assertEqual(json.loads(z.read("manifest.json"))["event_count"],2)
