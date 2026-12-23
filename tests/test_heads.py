"""Optional CPU test, using synthetic vectors and actual archived trained layers only."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from inference import load_heads, rank, chunks, index_matrix
from clrag.lite_heads import Corpus
from clrag.lite_eval import choose
from services import decide
from replay_api import Replay


class HeadsTest(unittest.TestCase):
    def test_ranking(self):
        torch.manual_seed(7)
        c=Corpus.__new__(Corpus)
        c.docs=[dict(parent=str(i//2),lang=("sw","en")[i%2],id=str(i)) for i in range(34)]
        c.q=torch.randn(1,768)
        c.d=torch.randn(34,768)
        c.top_k=10
        h=load_heads()
        self.assertEqual(sum(p.numel() for p in h.parameters()),155938)
        for name, expected in [('B',c.rankings(lang='sw')),('C',c.rankings(h,rerank=True))]:
            out=rank(c.docs,c.d,c.q,h,name)
            self.assertEqual([int(x['id']) for x in out],expected[0])
            self.assertEqual(len(set(x['parent'] for x in out)),10)

    def test_legacy_threshold(self):
        for score in (-1,0,.3,.6,.9):
            for s2 in (-1,0,.2,.6,.8):
                for t in (0,.6,1):
                    row=dict(initial="Sina ushahidi wa kutosha." if score<0 else "x",
                             rewrite="Sina ushahidi wa kutosha." if s2<0 else "y",
                             support=score,rewrite_support=s2,initial_ms=1,rewrite_ms=1)
                    orig=choose(row,t)
                    self.assertEqual(decide(row['initial'],score,row['rewrite'],s2,t),
                                     (orig['answer'],orig['action']))

    def test_indices(self):
        db=Replay()
        for name,n in [('experiment_v5',357),('application_v1',978)]:
            parts=list(chunks(db.corpus(name)))
            self.assertEqual(len({p['parent'] for p in parts}),n)
            self.assertEqual(len({p['id'] for p in parts}),len(parts))
        class Stub:
            def matrix(self,texts):
                return np.ones((len(texts),768),dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            a=index_matrix(Stub(),parts[:2],Path(folder),"test")
            self.assertTrue(torch.equal(a,index_matrix(None,parts[:2],Path(folder),"test")))
            with self.assertRaises(ValueError):
                index_matrix(None,parts[:1],Path(folder),"test")

if __name__=="__main__":
    unittest.main()
