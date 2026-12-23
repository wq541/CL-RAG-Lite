"""Offline regression suite. No model weights, CUDA, network or web server needed."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import bplus
from clrag.core import ABSTAIN, abstains, read
from replay_api import Replay
from services import LiveService, decide, preflight


class Stub:
    def __init__(self,answers):
        self.answers=iter(answers)
        self.chat=self
        self.count=0

    def translate(self,text,lang,repair=""):
        return "Nani huyu?" if lang=="sw" else "好的"

    def retrieve(self,sw,g):
        return [dict(text="test",id="1")],[]

    def answer(self,*args):
        self.count+=1
        return next(self.answers),1.5

    def score(self,sw,a,docs,key):
        return -1 if abstains(a) else .6


def ask(service):
    return service.request(dict(op="ask",text="test",lang="sw",sw="test"))


class Local(unittest.TestCase):
    def test_bundle(self):
        data=app.bundle()
        self.assertEqual(len(data["cases"]),60)
        group=[r for q in data["cases"] for r in q["groups"].values()]
        self.assertEqual(len(group),240)
        self.assertEqual(len({r["review_id"] for r in group if r["review_id"]}),74)
        self.assertEqual(len(data["decisions"]),60)
        self.assertTrue(all(v["answer_match"]=="True" for v in data["decisions"]))
        self.assertEqual([r["row"] for r in Replay().search("Jeff Koinange")],[34,55])

    def test_grid(self):
        db=Replay()
        for t in db.summary()["thresholds"]:
            triggered=[q for q in db.search() if db.simulate(q["qid"],t["threshold"])["would_retry"]]
            self.assertEqual(len(triggered),t["total_retry"])
            initial=[db.case(q["qid"])["groups"]["C"] for q in triggered]
            for f in ("correct","uncertain","wrong"):
                self.assertEqual(sum(r["initial_support"]>=0 and r["fact"]==f for r in initial),
                                 t["intercepted_"+f])
        self.assertEqual(decide("x",0,None,None,0),("x","accept"))

    def test_answers(self):
        engine=Stub(["ok","rewrite","A","B"])
        logs=[]
        s=LiveService(engine,lambda *x:logs.append(x))
        case=ask(s)
        payload=dict(id=case["id"],op="retry",threshold=.6)
        with self.assertRaises(ValueError):
            s.request(payload)
        a=s.request(dict(payload,threshold=.7))
        self.assertEqual(a["answer"],ABSTAIN)
        self.assertFalse(a["reused"])
        self.assertTrue(s.request(dict(payload,threshold=.8))["reused"])
        self.assertEqual(case["groups"]["C"]["answer"],"ok")
        for g in "AB":
            x=s.request(dict(id=case["id"],op="compare",group=g))
            self.assertEqual(x["answer"],g)
            self.assertEqual(len(x["docs"]),int(g=="B"))
            self.assertIsNone(x["initial_support"])
        self.assertEqual(engine.count,4)

    def test_refusal(self):
        for text,result in [(ABSTAIN,"rewrite_abstention"),("ok","rewrite")]:
            engine=Stub([ABSTAIN,text])
            s=LiveService(engine,lambda *a:None)
            case=ask(s)
            self.assertEqual(case["groups"]["C"]["action"],result)
            self.assertTrue(s.request(dict(op="retry",id=case["id"],threshold=.4))["reused"])
            self.assertEqual(engine.count,2)

    def test_translate(self):
        s=LiveService(Stub(["ok"]),lambda *a:None)
        tr=s.request(dict(op="translate",text="中文"))
        self.assertEqual(tr["text"],"Nani huyu?")
        case=s.request(dict(op="ask",text="中文",lang="zh",sw="Huyu ni nani?",id=tr["id"]))
        self.assertEqual(case["question_sw"],"Huyu ni nani?")
        x=s.request(dict(op="chinese",id=case["id"],group="C"))
        self.assertEqual(x["text"],"好的")
        self.assertEqual(case["groups"]["C"]["answer"],"ok")

    def test_missing(self):
        engine=Stub([])
        s=LiveService(engine,lambda *a:None)
        engine.retrieve=lambda *a:([],[])
        with self.assertRaisesRegex(ValueError,"未找到"):
            ask(s)
        with self.assertRaises(ValueError):
            s.request(dict(op="translate",text=" "))
        with patch.dict("os.environ",{"CLRAG_GENERATOR":"missing-dir"}):
            self.assertFalse(preflight()["ready"])
        self.assertEqual(engine.count,0)

    def test_bplus_isolated(self):
        db=Replay()
        jobs=bplus.queue(db)
        self.assertEqual(len(jobs),34)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            stub=Stub([ABSTAIN]*33+["synthetic"])
            bplus.generate(db,jobs,stub,root)
            bplus.generate(db,jobs,stub,root)
            self.assertEqual(stub.count,34)
            with self.assertRaises(ValueError):
                bplus.evaluate(db,jobs,root)
            key=next(iter(read(root/"private_key.json")))
            (root/"labels.csv").write_text("id,fact,support\n"+key+",wrong,insufficient\n",encoding="utf8")
            bplus.evaluate(db,jobs,root)
            v=read(root/"summary.json")
            self.assertEqual((v["logical_calls"],v["refusals"],v["wrong"]),(94,33,3))

    def test_export(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"example.html"
            app.export(p)
            src=p.read_text(encoding="utf8")
            self.assertIn('test-d635edfe204814919f43',src)
            self.assertNotIn('<script src=',src)
            self.assertNotIn('private_key',src)
            import subprocess
            subprocess.run([sys.executable,"-B","-c","import app,sys;app.bundle();assert 'torch' not in sys.modules"],cwd=app.ROOT,check=True)


if __name__=="__main__":
    unittest.main()
