"""Explicit post-run checks for the private course archive. No model import on export."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import cloud_check
from services import ROOT, RUNS, VERSION, HEADS, preflight
from translations import translate_checked


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def translation_probe(engine):
    # Prior output only. These fixtures are never loaded by the application.
    examples = {
        "phase4_long": (
            "Koinange alifanya kazi na KTN (Kenya Television Network) na alipata shahada ya "
            "Sanaa katika utangazaji na uandishi wa habari kutoka Chuo Kikuu cha New York. "
            "Hivyo, alikuwa na shahada ya Sanaa kutoka Chuo Kikuu cha New York."
        ),
        "numbers": "Mwaka 2018, wanafunzi 24 walitembelea maktaba.",
    }
    for name, text in examples.items():
        result=translate_checked(engine,text,"zh")
        yield dict(name=name,source=text,result=result)


def probe():
    status=preflight()
    if not status["ready"]:
        raise SystemExit(status["message"])
    from inference import Engine
    folder=RUNS/"translation_checks"
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".jsonl")
    with target.open("x",encoding="utf8") as f:
        for row in translation_probe(Engine()):
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
            print(row["name"],row["result"]["method"],row["result"]["text"],row["result"]["issues"])
            if any(a.get("error") for a in row["result"]["attempts"]):
                print("翻译记录含异常，停止后续样本。")
                break
    print(target,"请人工核实语义和数字。独立回译不计入问答统计。")


def snapshot():
    folder=RUNS/"environment"
    folder.mkdir(exist_ok=True,parents=True)
    commands={"gpu-info.txt":["nvidia-smi"],"requirements-final.txt":[sys.executable,"-m","pip","freeze"]}
    for name,cmd in commands.items():
        (folder/name).write_bytes(subprocess.check_output(cmd))
    import torch
    (folder/"python-version.txt").write_text(
        f"{sys.executable}\n{sys.version}\ntorch {torch.__version__} cuda {torch.version.cuda}\n",encoding="utf8")
    (folder/"weights.sha256").write_text(digest(HEADS.read_bytes())+"  weights/heads.pt\n",encoding="utf8")
    print(folder)


def archive():
    report=io.StringIO()
    with redirect_stdout(report):
        cloud_check.inspect()
        cloud_check.report()
    events=RUNS/"application_v1/events.jsonl"
    records=[json.loads(s) for s in events.read_text(encoding="utf8").splitlines() if s.strip()]
    if not records or any(e.get("version")!=VERSION for e in records):
        raise ValueError("缺少本版记录或日志混入其他版本。")
    (RUNS/"validation-report.txt").write_text(report.getvalue(),encoding="utf8")
    files=[events,RUNS/"live.log",RUNS/"validation-report.txt",HEADS]
    files.extend(RUNS/"environment"/k for k in ["gpu-info.txt","python-version.txt","requirements-final.txt","weights.sha256"])
    files.extend(sorted((RUNS/"translation_checks").glob("*.jsonl")))
    for pattern in ("*.py","requirements*.txt","ui/*.js","ui/*.css","ui/*.json","design/*.json",
                    "data/index.json","data/Bplus.jsonl","data/summary.json","clrag/*.py"):
        files.extend(sorted(ROOT.glob(pattern)))
    contents={p.relative_to(ROOT).as_posix():p.read_bytes() for p in files}
    manifest=dict(version=VERSION,event_count=len(records),event_types=Counter(e["event"] for e in records),
                  files={name:digest(raw) for name,raw in contents.items()})
    out=ROOT.parent/("CL-RAG-Phase9-Results-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".zip")
    with ZipFile(out,"x",ZIP_DEFLATED) as z:
        for name,raw in contents.items():
            z.writestr(name,raw)
        z.writestr("manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    with ZipFile(out) as z:
        if z.testzip() is not None or any(digest(z.read(k))!=v for k,v in manifest["files"].items()):
            raise ValueError("归档复读核对失败")
    checksum=digest(out.read_bytes())+"  "+out.name
    out.with_suffix(".zip.sha256").write_text(checksum+"\n",encoding="utf8")
    print(out,checksum,sep="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["snapshot","probe","archive"])
    args=parser.parse_args()
    {"snapshot":snapshot,"probe":probe,"archive":archive}[args.mode]()
