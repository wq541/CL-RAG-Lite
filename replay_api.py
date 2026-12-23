"""Read-only local replay. No web service, network, GPU, or model initialization."""
import copy
import hashlib
import json
import math
from collections import Counter
from clrag.core import abstains
from pathlib import Path


class Replay:
    def __init__(self, folder=None):
        self.root = Path(folder) if folder else Path(__file__).resolve().parent / "data"
        self._index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        if self._index["schema_version"] != 1 or self._index["baseline"] != "lite-v5":
            raise ValueError("Unsupported data release")
        cases = self._load("replay.jsonl")
        self._cases = {v["qid"]: v for v in cases}
        if len(cases) != 60 or len(self._cases) != 60:
            raise ValueError("Incomplete v5 test set")
        self._summary = self._load("summary.json")
        self._attach_bplus()

    def _attach_bplus(self):
        """Join the reviewed supplement by qid without modifying the original v5 files."""
        path = self.root / "Bplus.jsonl"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "a091228c9f7ae20c71ddd156b4b3ea674239f7f2a302d0ac1ba8009f5880d513":
            raise ValueError("B+ 复核结果校验失败")
        rows = [json.loads(s) for s in raw.splitlines()]
        if len(rows)!=60 or {r["qid"] for r in rows}!=self._cases.keys():
            raise ValueError("B+ 题号不完整")
        changes = Counter()
        totals = Counter()
        for x in rows:
            g = self._cases[x["qid"]]["groups"]
            b = g["B"]
            retry, refusal = x["retried"], abstains(x["answer"])
            if x["b"]!=b["answer"] or retry!=b["abstained"] or refusal!=(x["fact"] is None):
                raise ValueError("B+ 初答或复核不一致")
            out = copy.deepcopy(b)
            if retry:
                changes[x["fact"]]+=1
                out.update(initial=b["answer"],rewrite=x["answer"],answer=x["answer"],
                           fact=x["fact"],evidence_label=x["support"],abstained=refusal,
                           calls=2,generation_ms=None,review_id=None,
                           action="rewrite_abstention" if refusal else "rewrite")
            elif (x["answer"],x["fact"],x["support"])!=(b["answer"],b["fact"],b["evidence_label"]):
                raise ValueError("B+ 复用记录与 B 不一致")
            totals[x["fact"]]+=1
            out["reused_b"]=not retry
            g["B+"]=out
        n=60-totals[None]
        calls=sum(changes.values())
        summary=self._summary
        plus=dict(correct=totals["correct"],wrong=totals["wrong"],uncertain=totals["uncertain"],
                  refusals=totals[None],answered=n,reviewed=n,total_calls=60+calls,
                  coverage=n/60,accuracy=totals["correct"]/60,hallucination=totals["wrong"]/n,
                  generation_ms=None,EM=None,F1=None,**summary["retrieval"]["baseline"])
        summary["groups"]["B+"]=plus
        summary["groups"]={k:summary["groups"][k] for k in ("A","B","B+","C")}
        summary["bplus"]=dict(status="reviewed",new_calls=calls,retained=60-calls,
                              new_correct=changes["correct"],new_wrong=changes["wrong"],
                              new_uncertain=changes["uncertain"],still_refused=changes[None])

    def _load(self, name):
        raw = (self.root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self._index["files"][name]:
            raise ValueError("Data changed: " + name)
        if name.endswith(".jsonl"):
            return [json.loads(s) for s in raw.splitlines() if s.strip()]
        return json.loads(raw)

    def search(self, text=""):
        """Only search the recorded set; an unknown question never triggers inference."""
        text = text.strip().casefold()
        return [{k: r[k] for k in ("qid", "row", "question_sw")} for r in self._cases.values()
                if text in r["question_sw"].casefold() or text in r["qid"] or text == str(r["row"])]

    def case(self, qid):
        return copy.deepcopy(self._cases[qid])

    def summary(self):
        return copy.deepcopy(self._summary)

    def charts(self):
        return {f: self._load(f+".json") for f in ["training", "dev_gate", "retrieval"]}

    def corpus(self, version):
        if version not in ("experiment_v5", "application_v1"):
            raise ValueError("Choose experiment_v5 or application_v1")
        return self._load(version+".jsonl")

    def simulate(self, qid, threshold):
        """Use full-precision initial score, never extrapolate the new generated text."""
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be a number between 0 and 1")
        c = self._cases[qid]["groups"]["C"]
        return dict(mode="simulation_only", qid=qid, initial_support=c["initial_support"],
                    official_gate=self._index["gate"], official_action=c["action"],
                    threshold=threshold, would_retry=c["initial_support"] < threshold,
                    generated=False)
