"""Application service. No model imports on the history path."""
import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from clrag.core import ABSTAIN, abstains, read
from translations import problems, translate_checked

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
VERSION = "v1.2.0"
EXAMPLES = read(ROOT / "ui/examples.json")
HEADS = ROOT / "weights/heads.pt"
SPEC = read(ROOT / "design/models.json")
INDEX = read(ROOT / "data/index.json")


def paths():
    return {
        "encoder": Path(os.getenv("CLRAG_ENCODER", "/workspace/CL-RAG/models/multilingual-e5-base")),
        "generator": Path(os.getenv("CLRAG_GENERATOR", "/model/ModelScope/Qwen/Qwen3-8B")),
    }


def preflight(generator_only=False):
    import importlib.metadata as md
    problems = []
    for role, folder in paths().items():
        if role == "encoder" and generator_only:
            continue
        if not folder.is_dir():
            problems.append(f"缺少 {role} 目录 {folder}")
            continue
        expected_config = folder / "config.json"
        if expected_config.is_file():
            try:
                cfg=read(expected_config)
                if role=="encoder" and cfg.get("hidden_size")!=768:
                    problems.append("编码器必须为 multilingual-E5-base，维度 768")
                if role=="generator" and (cfg.get("model_type")!="qwen3" or cfg.get("hidden_size")!=4096):
                    problems.append("生成器配置与 Qwen3-8B 不符")
            except (ValueError, OSError):
                problems.append(f"{role}/config.json 无法读取")
        for name, size in SPEC[role].items():
            if name in {"modules.json", "configuration.json", "sentence_bert_config.json"}:
                continue
            f = folder / name
            if not f.is_file() or f.stat().st_size != size:
                problems.append(f"{role}/{name} 缺失或大小与 v5 不符")
    if not generator_only:
        if not HEADS.exists() or hashlib.sha256(HEADS.read_bytes()).hexdigest() != INDEX["heads_sha256"]:
            problems.append("缺少或不匹配的 lite-v5 weights/heads.pt")
    try:
        ver = md.version("transformers")
    except md.PackageNotFoundError:
        ver = "未安装"
    if ver != "4.57.6":
        problems.append(f"transformers 需要 4.57.6，当前 {ver}")
    # Some CompShare images omit the CUDA suffix in the distribution metadata.
    # Check the imported build and the availability of a device independently.
    try:
        import torch
        runtime = str(torch.__version__)
        cuda = torch.version.cuda
        if runtime not in ("2.9.1", "2.9.1+cu128") or cuda != "12.8":
            problems.append(f"需要 PyTorch 2.9.1 和 CUDA 12.8 构建，当前 torch={runtime}，CUDA={cuda}")
        elif not torch.cuda.is_available():
            problems.append("未检测到可用 CUDA 设备")
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        problems.append(f"PyTorch 或 CUDA 检查失败，请确认当前解释器与动态库。{exc}")
    return dict(ready=not problems, problems=problems,
                message="；".join(problems) or "模型文件大小、依赖和 CUDA 检查通过，尚未验证实际生成。")


def nonempty(s):
    if not isinstance(s, str) or not s.strip() or len(s)>600:
        raise ValueError("请输入 1 至 600 个字符。")
    return s.strip()


def record(event, payload):
    folder = RUNS / "application_v1"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, version=VERSION, time=datetime.now(timezone.utc).isoformat(),
                             baseline="lite-v5", corpus="application_v1", cache=False,
                             generator=INDEX["generator"], encoder=INDEX["encoder"], data=payload),
                           ensure_ascii=False, allow_nan=False)+"\n")


def decide(initial, score, revised, score2, t):
    # Same strict comparison as v5. A refusal uses the negative sentinel.
    if score >= t:
        return initial, "accept"
    if score2 is None:
        raise ValueError("重答记录不完整")
    if score2 < t:
        return ABSTAIN, "rewrite_abstention" if abstains(revised) else "low_support"
    return revised, "rewrite"


def milliseconds(t):
    return round(1000*(time.perf_counter()-t),2)


class LiveService:
    def __init__(self, engine=None, log=record):
        self.engine = engine
        self.log = log
        self.lock = threading.Lock()
        self.sessions = OrderedDict()
        self.pending = OrderedDict()

    def request(self, body):
        if not self.lock.acquire(blocking=False):
            raise ValueError("GPU 正在处理其他请求，请稍后重试。")
        try:
            start = time.perf_counter()
            if self.engine is None:
                check = preflight()
                if not check["ready"]:
                    raise ValueError(check["message"])
                from inference import Engine
                self.engine = Engine()
            return self.execute(body, start)
        finally:
            self.lock.release()

    def execute(self, body, start):
        op = body["op"]
        if op=="translate":
            text = nonempty(body["text"])
            key=uuid.uuid4().hex
            result=translate_checked(self.engine,text,"sw")
            self.pending[key]=(text,result)
            if len(self.pending)>32:
                self.pending.popitem(last=False)
            self.log(op,dict(id=key,input=text,output=result["text"],ms=milliseconds(start),**result))
            return dict(id=key,**result)
        if op=="ask":
            text, sw = nonempty(body["text"]), nonempty(body["sw"])
            if body["lang"] not in ("sw","zh") or (body["lang"]=="sw" and sw!=text):
                raise ValueError("输入语言或译文不一致")
            key=uuid.uuid4().hex
            example=body.get("example_id")
            if example is not None and (body["lang"]!="sw" or not isinstance(example,str) or example not in EXAMPLES):
                raise ValueError("示例来源无效，请重新选择或直接输入。")
            source="direct"
            if example is not None:
                source="example" if sw==EXAMPLES[example]["sw"] else "example_edited"
            meta=None
            if body["lang"]=="zh":
                key=body.get("id")
                pending=self.pending.get(key)
                if not pending or pending[0]!=text:
                    raise ValueError("原问题已变化或翻译已过期，请重新翻译。")
                err=problems(text,sw,"sw")
                if err:
                    self.log("validation",dict(id=key,sw=sw,issues=err))
                    raise ValueError("、".join(err)+"。请修改译文，或切换为斯语直接提问。")
                meta=pending[1]
                source="zh_confirmed" if sw==meta["text"] else "zh_edited"
            try:
                result=self.answer("C",sw,start)
            except Exception as exc:
                self.log("ask_error",dict(id=key,error=type(exc).__name__))
                raise
            case = dict(id=key, source=source, example_id=example, text=text, lang=body["lang"], question_sw=sw,
                        translations=meta["translation_calls"] if meta else 0,
                        input_translation=meta["text"] if meta else None,
                        edited=bool(meta and meta["text"]!=sw),mode="live",corpus="application_v1",
                        groups={"C":result})
            self.pending.pop(key,None)
            self.log(op,case)
            self.sessions[case["id"]] = case
            if len(self.sessions)>32:
                self.sessions.popitem(last=False)
            return case
        q = self.sessions.get(body.get("id"))
        if not q:
            raise ValueError("请求已过期，请重新提问。")
        group = body.get("group")
        if op=="compare" and group in ("A","B","B+"):
            if group not in q["groups"]:
                r=self.answer(group,q["question_sw"],start)
                self.log(op,dict(id=q["id"],group=group,result=r))
                q["groups"][group]=r
            return q["groups"][group]
        if op=="chinese" and group in q["groups"]:
            r=q["groups"][group]
            if "translation" not in r:
                result=translate_checked(self.engine,r["answer"],"zh")
                self.log(op,dict(id=q["id"],group=group,output=result["text"],
                                 ms=milliseconds(start),**result))
                r.update(chinese=result["text"],translation=result)
            return r["translation"]
        if op=="retry":
            return self.retry(q,body["threshold"],start)
        raise ValueError("不支持的操作")

    def answer(self, group, sw, start):
        t=time.perf_counter()
        docs, ranks = self.engine.retrieve(sw, "B" if group=="B+" else group) if group!="A" else ([], [])
        if not docs and group!="A":
            raise ValueError("本次未找到可用证据，未生成回答。")
        retrieval=milliseconds(t)
        initial, ms = self.engine.chat.answer(sw,docs)
        revised = score = score2 = None
        verify=0
        final,action=initial,"single"
        if group=="B+" and abstains(initial):
            revised,ms2=self.engine.chat.answer(sw,docs,initial)
            ms+=ms2
            final=revised
            action="rewrite_abstention" if abstains(final) else "rewrite"
        if group=="C":
            t=time.perf_counter()
            score=self.engine.score(sw,initial,docs,"segment_support")
            verify=milliseconds(t)
            if score<0:
                revised,ms2=self.engine.chat.answer(sw,docs,initial)
                ms+=ms2
                t=time.perf_counter()
                score2=self.engine.score(sw,revised,docs,"rewrite_support")
                verify+=milliseconds(t)
            final,action=decide(initial,score,revised,score2,0)
        return dict(answer=final,action=action,docs=docs,ranking=ranks,initial=initial,
                    initial_support=score,rewrite=revised,rewrite_support=score2,
                    calls=1+int(revised is not None),generation_ms=round(ms,2),retrieval_ms=retrieval,
                    verify_ms=round(verify,2),total_ms=milliseconds(start),abstained=abstains(final),
                    gate=0 if group=="C" else None,cache=False)

    def retry(self,q,t,start):
        r=q["groups"]["C"]
        if type(t) not in (int,float) or not 0<=t<=1 or r["initial_support"]>=t or not r["docs"]:
            raise ValueError("当前条件不触发重答。")
        reused=True
        if r["rewrite"] is not None:
            text,score=r["rewrite"],r["rewrite_support"]
        else:
            if "temporary" not in q:
                reused=False
                text,ms=self.engine.chat.answer(q["question_sw"],r["docs"],r["initial"])
                docs=[d.copy() for d in r["docs"]]
                score=self.engine.score(q["question_sw"],text,docs,"rewrite_support")
                q["temporary"]=dict(text=text,score=score,docs=docs,generation_ms=ms)
            text,score=q["temporary"]["text"],q["temporary"]["score"]
        final,action=decide(r["initial"],r["initial_support"],text,score,t)
        val=dict(threshold=t,answer=final,action=action,reused=reused,score=score,
                 actual_calls=int(not reused),ms=milliseconds(start))
        self.log("temporary",dict(id=q["id"],result=val,generated=None if reused else q["temporary"]))
        return val
