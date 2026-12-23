"""B+ is a separate, opt-in experiment. Default operation validates inputs only."""
import argparse
import csv
import hashlib
import json
import os
import random
import uuid
from pathlib import Path

from clrag.core import digest, abstains, write, read, rows
from replay_api import Replay
from services import ROOT, RUNS, INDEX, paths, preflight


def queue(db):
    jobs=db._load("bplus_pending.jsonl")
    if len(jobs)!=34 or len({j["qid"] for j in jobs})!=34:
        raise ValueError("B+ 请求数有误")
    for j in jobs:
        q=db.case(j["qid"])
        b=q["groups"]["B"]
        same=(j["q"]==q["question_sw"] and b["abstained"] and
              j["previous"]==b["answer"] and len(b["docs"])==len(j["docs"])==3 and
              all(all(d[k]==b["docs"][i][k] for k in ("text","id","parent","lang"))
                  for i,d in enumerate(j["docs"])))
        if not same:
            raise ValueError("B 证据或拒答记录不匹配 "+j["qid"])
    return jobs


def generate(db, jobs, chat, folder):
    raw=folder/"responses"
    raw.mkdir(parents=True,exist_ok=True)
    for i,j in enumerate(jobs,1):
        p=raw/(j["qid"]+".json")
        if p.exists():
            if read(p)["source"]!=digest(j):
                raise ValueError("已有输出与本次输入不一致")
            continue
        answer,ms=chat.answer(j["q"],j["docs"],j["previous"])
        write(p,dict(source=digest(j),answer=answer,ms=ms,id=uuid.uuid4().hex),True)
        print(i,"/ 34",flush=True)
    blind=[]
    keys={}
    for j in jobs:
        r=read(raw/(j["qid"]+".json"))
        if abstains(r["answer"]):
            continue
        key=r["id"]
        keys[key]=j["qid"]
        blind.append(dict(id=key,question=j["q"],answer=r["answer"],
                          references=[x["answer_sw"] for x in db.case(j["qid"])["references"]],
                          evidence=[d["text"] for d in j["docs"]]))
    random.Random(42).shuffle(blind)
    write(folder/"review.jsonl",blind)
    write(folder/"private_key.json",keys,True)
    labels=folder/"labels.csv"
    if not labels.exists():
        with labels.open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","fact","support"])
            w.writerows([x["id"],"",""] for x in blind)
    print("待复核实质回答",len(blind))


def evaluate(db,jobs,folder):
    with (folder/"labels.csv").open(encoding="utf-8-sig") as f:
        raw=list(csv.DictReader(f))
    keys=read(folder/"private_key.json")
    labels={x["id"]:x for x in raw}
    if len(raw)!=len(keys) or labels.keys()!=keys.keys():
        raise ValueError("盲审编号错误")
    for x in raw:
        if x["fact"] not in ("wrong","correct","uncertain") or x["support"] not in ("supported","contradiction","insufficient"):
            raise ValueError("请完成全部盲审标签")
    changed={j["qid"]:j for j in jobs}
    final=[]
    for q in db.search():
        k=q["qid"]
        b=db.case(k)["groups"]["B"]
        if k in changed:
            r=read(folder/"responses"/(k+".json"))
            if r["source"]!=digest(changed[k]):
                raise ValueError("请求不匹配")
            tag={} if abstains(r["answer"]) else labels[r["id"]]
            if tag and keys[r["id"]]!=k:
                raise ValueError("复核映射有误")
            answer,fact,support=r["answer"],tag.get("fact"),tag.get("support")
        else:
            answer,fact,support=b["answer"],b["fact"],b["evidence_label"]
        final.append(dict(qid=k,b=b["answer"],answer=answer,fact=fact,support=support,retried=k in changed))
    counts={name:sum(v["fact"]==name for v in final) for name in ("correct","wrong","uncertain")}
    n=sum(counts.values())
    result=dict(**counts,refusals=60-n,accuracy=counts["correct"]/60,coverage=n/60,
                wrong_among_answered=counts["wrong"]/n,new_calls=34,logical_calls=94,
                retrieval=db.summary()["retrieval"]["baseline"])
    write(folder/"Bplus.jsonl",final)
    write(folder/"summary.json",result,True)
    print(result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("step",nargs="?",default="check",choices=["check","generate","evaluate"])
    args=ap.parse_args()
    db=Replay()
    jobs=queue(db)
    print("已核对 34 条 B 组原始问题、拒答与证据。")
    folder=RUNS/"bplus-v1"
    if args.step=="generate":
        status=preflight(generator_only=True)
        if not status["ready"]:
            raise SystemExit(status["message"])
        from inference import Chat, NoCache
        gen=paths()["generator"]
        backend=hashlib.sha256((ROOT/"clrag/lite_backend.py").read_bytes()).hexdigest()
        if backend!=db._load("audit.json")["run_modules"]["lite_backend.py"]:
            raise ValueError("生成后端与 v5 不符")
        signature=dict(generator=str(gen),files=read(ROOT/"design/models.json")["generator"],
                       backend=backend,inputs=digest(jobs),temperature="greedy",max_new_tokens=96)
        meta=folder/"run.json"
        if meta.exists() and read(meta)!=signature:
            raise ValueError("运行配置已变更，停止续跑")
        write(meta,signature,True)
        generate(db,jobs,Chat(NoCache(),str(gen)),folder)
    elif args.step=="evaluate":
        evaluate(db,jobs,folder)
    else:
        print("仅检查，未调用模型。")
