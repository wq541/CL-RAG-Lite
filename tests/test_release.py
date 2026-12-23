"""Deterministic tests of the 1.1 release, without base model inference."""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from clrag.core import ABSTAIN, abstains
from replay_api import Replay
from services import LiveService
from translations import translate_checked, is_refusal, FIXED, problems, prompt


class Fake:
    def __init__(self, outputs=(), answers=()):
        self.outputs=iter(outputs)
        self.answers=iter(answers)
        self.chat=self
        self.ranks=[]
        self.generation=[]
        self.translations=[]
        self.scores=0

    def retrieve(self,sw,g):
        self.ranks.append(g)
        return [dict(id="source/sw/0",text="text")],[]

    def answer(self,sw,docs,prev=None):
        self.generation.append((sw,docs,prev))
        return next(self.answers),2.5

    def translate(self,text,target,repair=""):
        self.translations.append((text,target,repair))
        result=next(self.outputs)
        if isinstance(result,Exception):
            raise result
        return result

    def score(self,sw,a,docs,field):
        self.scores+=1
        return -1 if abstains(a) else .5


class Release(unittest.TestCase):
    def service(self,outputs=(),answers=()):
        self.events=[]
        self.model=Fake(outputs,answers)
        self.s=LiveService(self.model,lambda k,v:self.events.append((k,json.loads(json.dumps(v)))))
        return self.s

    def ask(self):
        return self.s.request(dict(op="ask",lang="sw",text="Ni nani?",sw="Ni nani?"))

    def test_archived_outcomes(self):
        db=Replay()
        cases=[db.case(x["qid"]) for x in db.search()]
        bp=[x["groups"]["B+"] for x in cases]
        self.assertEqual(Counter(x["fact"] for x in bp),{"correct":33,"wrong":6,"uncertain":6,None:15})
        self.assertEqual(sum(r["calls"] for r in bp),94)
        self.assertEqual(sum(r["reused_b"] for r in bp),26)
        self.assertEqual(sum(is_refusal(r["answer"]) for r in bp),17)
        for case,r in zip(cases,bp):
            b=case["groups"]["B"]
            self.assertEqual(r["docs"],b["docs"])
            self.assertEqual(r["initial"],b["answer"])
            self.assertEqual(r["calls"],1+int(b["abstained"]))
            self.assertEqual(r["answer"],r["rewrite"] if b["abstained"] else b["answer"])
            self.assertIsNone(r["initial_support"])
        self.assertEqual([q["row"] for q,r in zip(cases,bp) if r["answer"]==q["groups"]["C"]["answer"]
                          and r["fact"]!=q["groups"]["C"]["fact"]],[56,58])
        self.assertEqual(db.summary()["groups"]["B+"]["accuracy"],.55)
        self.assertEqual(db.summary()["groups"]["C"]["correct"],31)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            for f in ["replay.jsonl","summary.json","index.json","Bplus.jsonl"]:
                shutil.copy(Replay().root/f,p)
            with (p/"Bplus.jsonl").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError,"复核结果"):
                Replay(p)

    def test_independent_bplus(self):
        for seq in (["direct"],[ABSTAIN,"ok"],[ABSTAIN,ABSTAIN]):
            s=self.service(answers=["C"]+seq)
            q=self.ask()
            args=dict(id=q["id"],op="compare",group="B+")
            plus=s.request(args)
            self.assertEqual(plus["answer"],seq[-1])
            self.assertEqual(plus["generation_ms"],len(seq)*2.5)
            self.assertEqual(plus["calls"],len(seq))
            self.assertEqual(plus["abstained"],abstains(seq[-1]))
            self.assertEqual(self.model.ranks,["C","B"])
            self.assertEqual(self.model.scores,1)
            self.assertIsNone(plus["initial_support"])
            self.assertEqual(s.request(args),plus)
            self.assertEqual(len(self.model.generation),1+len(seq))
            if len(seq)==2:
                self.assertEqual(self.model.generation[-1][2],ABSTAIN)
                self.assertIs(self.model.generation[-1][1],self.model.generation[-2][1])

    def test_exact_refusal_mapping(self):
        self.service()
        for a in (ABSTAIN,"  JIBU： sina ushahidi wa kutosha！ ","Jibu: Sina ushahidi wa kutosha."):
            result=translate_checked(self.model,a,"zh")
            self.assertEqual((result["text"],result["method"],result["translation_calls"]),(FIXED,"fixed",0))
        self.assertFalse(is_refusal(ABSTAIN+" Jibu: mwaka 1992."))
        self.assertFalse(abstains("Jibu: "+ABSTAIN))
        self.assertFalse(is_refusal(""))
        self.assertFalse(self.model.translations)

    def test_guards(self):
        self.assertFalse(problems("共有 3,200 人","Watu ３２００ wangapi?","sw"))
        self.assertFalse(problems("2001年","二〇〇一年","zh"))
        self.assertTrue(problems("哪年独立？","Mwaka 1960 wa uhuru?","sw"))
        self.assertTrue(problems("Musa 有几个孩子？","Musa alikuwa na nani michezo?","sw"))
        self.assertTrue(problems("Ada 有几个孩子？","Amina ana watoto wangapi?","sw"))
        self.assertTrue(problems("哪一年？","Which year was it?","sw"))
        self.assertTrue(problems("Hi","中文","sw"))
        self.assertTrue(problems("Chuo","University of the city","zh"))
        self.assertNotEqual(prompt("sw"),prompt("zh"))
        self.assertIn("Retry",prompt("sw","x"))

    def test_empty_backend_result(self):
        self.service([ValueError("Empty answer or unfinished reasoning"),"Ni nani?"])
        x=translate_checked(self.model,"是谁？","sw")
        self.assertEqual((x["method"],x["translation_calls"]),("model",2))
        self.assertTrue(problems("Ilipata uhuru.","一千九百六十年独立。","zh"))

    def test_id_edit_and_retry(self):
        s=self.service(["","Musa ana watoto wangapi?","Wrong language.","他有两个孩子。"],["Ana watoto wawili."])
        text="Musa 有几个孩子？"
        t=s.request(dict(op="translate",text=text))
        self.assertEqual(t["translation_calls"],2)
        self.assertTrue(self.model.translations[1][2])
        req=dict(op="ask",lang="zh",id=t["id"],text=text,sw="Musa ana watoto wangapi sasa?")
        with self.assertRaises(ValueError): s.request(dict(req,text="另一个问题"))
        self.assertFalse(self.model.generation)
        q=s.request(req)
        self.assertTrue(q["edited"])
        self.assertEqual(q["translations"],2)
        self.assertEqual(q["id"],t["id"])
        with self.assertRaises(ValueError): s.request(req)
        c=s.request(dict(op="chinese",group="C",id=q["id"]))
        self.assertEqual((c["translation_calls"],c["text"]),(2,"他有两个孩子。"))
        self.assertTrue(all(e["id"]==q["id"] for _,e in self.events))

    def test_block_invalid_manual_correction(self):
        s=self.service(["Mwaka 1960 wa uhuru?","Mwaka 1961 wa uhuru?"],["ok"])
        text="哪年独立？"
        t=s.request(dict(op="translate",text=text))
        self.assertEqual(t["method"],"failed")
        self.assertEqual(t["text"],"")
        req=dict(op="ask",lang="zh",text=text,id=t["id"],sw="Mwaka 1960 wa uhuru?")
        with self.assertRaisesRegex(ValueError,"年份"): s.request(req)
        self.assertFalse(self.model.ranks)
        q=s.request(dict(req,sw="Ilipata uhuru mwaka gani?"))
        self.assertTrue(q["edited"])
        self.assertEqual(q["translations"],2)

    def test_failure_does_not_replace_answer(self):
        for values in (["English.","More English."],[RuntimeError("unavailable")]):
            s=self.service(values,["Aliishi hapa."])
            q=self.ask()
            req=dict(op="chinese",group="C",id=q["id"])
            t=s.request(req)
            self.assertEqual(t["text"],"")
            self.assertEqual(t["method"],"failed")
            self.assertEqual(s.request(req),t)
            self.assertEqual(len(self.model.translations),len(values))
            self.assertEqual(q["groups"]["C"]["answer"],"Aliishi hapa.")
