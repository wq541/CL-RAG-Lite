"""Single query interface to archived v5 heads, generator, and frozen E5."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from clrag.core import abstains, digest
from clrag.lite_backend import Chat, Vectors
from clrag.lite_heads import Heads, tensor, fact_features, features
from replay_api import Replay
from services import HEADS, ROOT, RUNS, INDEX, paths


class NoCache:
    """Match the original store interface without retaining questions or chat answers."""
    def __init__(self):
        self.db=self

    def get(self,k):
        return None

    def put(self,k,v):
        pass

    def commit(self):
        pass


class BatchCache(NoCache):
    def __init__(self):
        super().__init__()
        self.rows={}

    def get(self,k):
        return self.rows.get(k)

    def put(self,k,v):
        self.rows[k]=v


class LocalVectors(Vectors):
    def matrix(self, texts, query=False):
        self.store.rows.clear()
        return super().matrix(texts,query)


def chunks(docs):
    for d in docs:
        for lang in ("sw","en"):
            if not d[lang]:
                continue
            words=d[lang].split()
            for start in range(0,len(words),80):
                yield dict(id=f"{d['doc_id']}/{lang}/{start}",parent=d["doc_id"],title=d["title"],
                           lang=lang,text=" ".join(words[start:start+100]))
                if start+100>=len(words):
                    break


def load_heads():
    if hashlib.sha256(HEADS.read_bytes()).hexdigest()!=INDEX["heads_sha256"]:
        raise ValueError("heads.pt 校验失败")
    state=torch.load(HEADS,map_location="cpu",weights_only=True)
    if state["dim"]!=768 or INDEX["projection"]!=128:
        raise ValueError("需要 multilingual-E5-base 768 维输入和 128 维投影")
    model=Heads(768,dict(projection=128))
    model.load_state_dict(state["weights"],strict=True)
    return model.eval()


def index_matrix(vectors,docs,folder,key):
    """Keep application and experiment embeddings separate, publish only complete files."""
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/(key+".npy")
    if target.exists():
        values=np.load(target,allow_pickle=False)
    else:
        blocks=[]
        for start in range(0,len(docs),128):
            part=docs[start:start+128]
            blocks.append(vectors.matrix([d["text"] for d in part]))
            print("向量索引",start+len(part),"/",len(docs),flush=True)
        values=np.concatenate(blocks)
    if values.shape!=(len(docs),768) or values.dtype!=np.float32 or not np.isfinite(values).all():
        raise ValueError("索引维度、类型或数值不正确，请重新构建。")
    if not target.exists():
        temp=target.with_suffix(".partial")
        with temp.open("wb") as f:
            np.save(f,values,allow_pickle=False)
        temp.replace(target)
    return tensor(values)


@torch.inference_mode()
def rank(docs, D, query, heads, group):
    if group=="C":
        query, D=heads.encode(query),heads.encode(D)
    scores=(query.numpy() @ D.numpy().T)[0]
    used=set()
    indices=[]
    for j in np.argsort(-scores,kind="stable"):
        doc=docs[j]
        if (group=="B" and doc["lang"]!="sw") or doc["parent"] in used:
            continue
        indices.append(int(j))
        used.add(doc["parent"])
        if len(indices)==10:
            break
    if not indices:
        return []
    logits=heads.rank(features(query[0],D[indices])).flatten().numpy() if group=="C" else None
    order=np.argsort(-logits,kind="stable") if logits is not None else range(len(indices))
    return [dict(docs[indices[i]],before=int(i)+1,after=j+1,
                 retrieval_score=float(scores[indices[i]]),
                 rerank_score=float(logits[i]) if logits is not None else None)
            for j,i in enumerate(order)]


class Engine:
    def __init__(self, corpus="application_v1"):
        model=paths()
        self.chat=Chat(NoCache(),str(model["generator"]))
        self.vectors=LocalVectors(BatchCache(),str(model["encoder"]))
        self.heads=load_heads()
        self.corpus=corpus
        self.docs=list(chunks(Replay().corpus(corpus)))
        self.matrix=None

    def prepare(self):
        if self.matrix is None:
            enc=paths()["encoder"]
            key=digest([INDEX["files"][self.corpus+".jsonl"],"sw-en-100-80-v1",str(enc),
                        [(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in sorted(enc.iterdir()) if f.is_file()],
                        INDEX["encoder"],"passage: ",512])
            self.matrix=index_matrix(self.vectors,self.docs,RUNS/self.corpus/"index",key)

    def retrieve(self,q,g):
        self.prepare()
        query=tensor(self.vectors.matrix([q],True))
        if query.shape!=(1,768):
            raise ValueError("E5 查询维度不正确")
        ordered=rank(self.docs,self.matrix,query,self.heads,g)
        return self.chat.context(ordered[:3],768),[{k:v for k,v in d.items() if k!="text"} for d in ordered]

    @torch.inference_mode()
    def score(self,q,a,docs,field):
        if abstains(a):
            return -1.
        scores=self.heads.verify(fact_features(self.vectors,q,a,docs)).sigmoid().flatten().tolist()
        for d,s in zip(docs,scores):
            d[field]=s
        return max(scores)

    def translate(self,text,target,repair=""):
        from translations import prompt
        return self.chat.complete(prompt(target,repair),text,384)


if __name__=="__main__":
    import argparse
    from services import preflight
    parser=argparse.ArgumentParser()
    parser.add_argument("--index",choices=["application_v1","experiment_v5"],required=True)
    args=parser.parse_args()
    status=preflight()
    if not status["ready"]:
        raise SystemExit(status["message"])
    Engine(args.index).prepare()
