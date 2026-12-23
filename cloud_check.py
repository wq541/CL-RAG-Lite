"""Local-only release checks, optional index reuse, and post-run log summary."""
import argparse
import json
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from app import ROOT, bundle
from services import RUNS, VERSION, preflight


def inspect():
    items=bundle()
    groups=items["summary"]["groups"]
    assert len(items["cases"])==60
    for g,n,k in zip(("A","B","B+","C"),(0,24,33,31),(60,60,94,96)):
        data=[q["groups"][g] for q in items["cases"]]
        if sum(r["fact"]=="correct" for r in data)!=groups[g]["correct"] or groups[g]["correct"]!=n:
            raise ValueError(g+" 正确数不符")
        if sum(r["calls"] for r in data)!=k:
            raise ValueError(g+" 逻辑调用次数不符")
    print(VERSION,"| 60 questions | A 0 | B 24 | B+ 33 | C 31 | OK")


def reuse_index():
    previous=[ROOT.parent/"CL-RAG-Lite-App-v1.1.0", ROOT.parent/"CL-RAG-Lite-App",
              ROOT.parent/"CL-RAG-Lite/CL-RAG-Lite-App"]
    old=next((p for p in previous if any((p/"runs/application_v1/index").glob("*.npy"))),previous[0])
    src=old/"runs/application_v1/index"
    corpus="data/application_v1.jsonl"
    if not src.is_dir() or not (old/corpus).exists():
        print("未找到旧索引，后续按需构建。")
        return
    if (old/corpus).read_bytes()!=(ROOT/corpus).read_bytes():
        raise ValueError("旧应用库与本版不同，不复用")
    dst=RUNS/"application_v1/index"
    dst.mkdir(exist_ok=True,parents=True)
    for source in src.glob("*.npy"):
        target=dst/source.name
        if not target.exists():
            tmp=target.with_suffix(".copying")
            shutil.copyfile(source,tmp)
            if hashlib.sha256(tmp.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():
                raise ValueError("索引复制校验失败")
            tmp.replace(target)
        print("候选索引",target.name)
    print("仅复制候选矩阵。推理端按语料和模型指纹匹配后使用。")


def report():
    file=RUNS/"application_v1/events.jsonl"
    if not file.exists():
        raise SystemExit("没有新版本问答日志。请先在实时模式提问。")
    rows=[json.loads(line) for line in file.read_text(encoding="utf8").splitlines() if line.strip()]
    seen=set()
    print("事件数",dict(Counter(r["event"] for r in rows)))
    for row in rows:
        d=row["data"]
        key=d["id"]
        op=row["event"]
        print(key[:10],op,end="  ")
        if op in ("translate","chinese"):
            if op=="translate":
                seen.add(key)
            print(d.get("input",d.get("group")),d["method"],d["translation_calls"],d["output"],d["issues"])
        elif op=="ask":
            if d["lang"]=="zh" and key not in seen:
                raise ValueError("缺少输入翻译记录 "+key)
            print(d.get("source","legacy"),d.get("example_id") or "-",d["question_sw"],"手动修改",d["edited"],"C",d["groups"]["C"]["action"])
        elif op=="temporary":
            r=d["result"]
            print("threshold",r["threshold"],"reused",r["reused"],"actual_calls",r["actual_calls"],
                  "action",r["action"],"score",r["score"],"ms",r["ms"])
        elif op=="compare":
            print(d["group"],d["result"]["action"],d["result"]["calls"])
        else:
            print(d.get("issues",d.get("error","")))
    print("请人工核对人名、关系、数量和译文。以上为功能记录，不计入测试集。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["history","prepare","report"],default="history",nargs="?")
    args=parser.parse_args()
    inspect()
    if args.mode=="prepare":
        status=preflight()
        if not status["ready"]:
            raise SystemExit(status["message"])
        print(status["message"])
        reuse_index()
    if args.mode=="report":
        report()
