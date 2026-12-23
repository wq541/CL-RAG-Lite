import copy
import re
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .core import rows, write, norm
from .lite_data import views


def tensor(x):
    return torch.from_numpy(np.asarray(x, dtype="float32").copy())


class Heads(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        k = cfg["projection"]
        self.project = nn.Linear(dim, k, bias=False)

        def head(width):
            return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))

        self.rank = head(2 * k + 1)
        self.verify = head(2 * dim + 4)

    def encode(self, x):
        return F.normalize(self.project(x), dim=-1)


def features(a, b):
    product = a * b
    return torch.cat([product, (a - b).abs(), product.sum(-1, keepdim=True)], dim=-1)


def fact_features(vectors, q, a, docs):
    qa = tensor(vectors.matrix([f"Swali: {q} Jibu: {a}"], True))
    passages = tensor(vectors.matrix([d["text"] for d in docs]))
    nums = set(re.findall(r"\d+", a))
    years = set(re.findall(r"\b(?:1\d{3}|20\d{2})\b", a))
    flags = [
        [
            float(bool(nums)),
            float(bool(nums) and nums <= set(re.findall(r"\d+", d["text"]))),
            float(bool(years) and years <= set(re.findall(r"\d+", d["text"]))),
        ]
        for d in docs
    ]
    return torch.cat([features(qa, passages), tensor(flags)], dim=1)


class Corpus:
    def __init__(self, out, split, vectors, top_k):
        self.top_k = top_k
        self.docs = views(out, split)
        self.qa = rows(out / split / "questions.jsonl")
        self.d = tensor(vectors.matrix([r["text"] for r in self.docs]))
        self.q = tensor(vectors.matrix([r["question_sw"] for r in self.qa], True))
        self.lookup = {r["id"]: i for i, r in enumerate(self.docs)}
        self.en = {r["parent"] for r in self.docs if r["lang"] == "en"}

    @torch.no_grad()
    def rankings(self, heads=None, lang=None, rerank=False):
        q = self.q if heads is None else heads.encode(self.q)
        d = self.d if heads is None else heads.encode(self.d)
        scores = q.numpy() @ d.numpy().T
        ranks = []
        for i, values in enumerate(scores):
            used = set()
            hits = []
            for j in np.argsort(-values, kind="stable"):
                v = self.docs[j]
                if (lang and v["lang"] != lang) or v["parent"] in used:
                    continue
                hits.append(int(j))
                used.add(v["parent"])
                if len(hits) == self.top_k:
                    break
            if rerank and hits:
                z = heads.rank(features(q[i], d[hits])).flatten().numpy()
                hits = [hits[j] for j in np.argsort(-z, kind="stable")]
            ranks.append(hits)
        return ranks

    def metrics(self, ranks, english=False):
        scores = []
        for q, indices in zip(self.qa, ranks):
            gold = {r["doc_id"] for r in q["references"]}
            if english:
                gold &= self.en
            if not gold:
                continue
            ids = [self.docs[i]["parent"] for i in indices]
            scores.append(
                [len(gold & set(ids[:k])) / len(gold) for k in (3, 10)]
                + [next((1 / j for j, p in enumerate(ids, 1) if p in gold), 0.0)]
            )
        if not scores:
            raise ValueError("No covered queries in this language")
        return dict(
            zip(("R@3", "R@10", "MRR@10"), map(float, np.mean(scores, axis=0))),
            covered_questions=len(scores),
            total_questions=len(self.qa),
            missed_at_10=sum(v[1] == 0 for v in scores),
        )


def samples(out, corp):
    pos = defaultdict(lambda: defaultdict(list))
    question_map = {q["qid"]: q for q in corp.qa}
    for r in rows(out / "review/evidence.jsonl"):
        if r["support"] is not True:
            continue
        j = corp.lookup[r["view"]]
        doc = corp.docs[j]
        q = question_map[r["qid"]]
        if (
            doc["text"] != r["text"]
            or q["question_sw"] != r["q"]
            or doc["parent"] not in {v["doc_id"] for v in q["references"]}
        ):
            raise ValueError("Stale evidence review")
        pos[q["qid"]][doc["parent"]].append(j)
    return pos


def build_pairs(corp, pos, ranks, rng):
    result = []
    for i, q in enumerate(corp.qa):
        groups = pos[q["qid"]]
        if not groups:
            continue
        blocked = {r["doc_id"] for r in q["references"]}
        aliases = {norm(r["answer_sw"]) for r in q["references"]}
        neg = []
        pool = list(ranks[i]) + list(rng.permutation(len(corp.docs)))
        for j in pool:
            d = corp.docs[j]
            if d["parent"] in blocked or any(
                a and " " + a + " " in " " + norm(d["text"]) + " " for a in aliases
            ):
                continue
            neg.append(int(j))
            blocked.add(d["parent"])
            if len(neg) == 2:
                break
            # One hard and one random source.
            if j in ranks[i]:
                blocked.update(corp.docs[h]["parent"] for h in ranks[i])
        if neg:
            result.append((i, list(groups.values()), neg))
    if not result:
        raise ValueError("No usable retrieval supervision; check evidence reviews.")
    return result


def train_head(module, items, loss, validate, cfg):
    opt = torch.optim.AdamW(module.parameters(), lr=cfg["lr"])
    best = None
    best_score = float("-inf")
    history = []
    for epoch in range(cfg["epochs"]):
        total = 0.0
        for chunk in torch.randperm(len(items)).split(16):
            opt.zero_grad()
            value = torch.stack([loss(items[int(i)]) for i in chunk]).mean()
            value.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += value.item() * len(chunk)
        metric = validate() if validate else None
        history.append(dict(epoch=epoch + 1, loss=total / len(items), dev=metric))
        if metric is None or metric > best_score:
            best = copy.deepcopy(module.state_dict())
            if metric is not None:
                best_score = metric
    module.load_state_dict(best)
    return history


def train(out, cfg, vectors):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    tr = Corpus(out, "train", vectors, cfg["top_k"])
    dev = Corpus(out, "dev", vectors, cfg["top_k"])
    h = Heads(tr.q.shape[1], cfg)
    pos = samples(out, tr)
    if not any(
        any(tr.docs[j]["lang"] == "en" for j in group)
        for gs in pos.values()
        for group in gs.values()
    ):
        raise ValueError(
            "Confirm English positive blocks in review/evidence.jsonl before bilingual training."
        )
    facts = defaultdict(list)
    lookup = {q["qid"]: q for q in tr.qa}
    for r in rows(out / "review/facts.jsonl"):
        label = r["label"]
        if label is None:
            continue
        if (
            label not in ("support", "contradiction", "insufficient")
            or r["q"] != lookup[r["qid"]]["question_sw"]
        ):
            raise ValueError("Invalid fact review")
        doc = tr.docs[tr.lookup[r["view"]]]
        if r["doc"] != doc["text"]:
            raise ValueError("Stale fact evidence")
        facts[(r["qid"], r["view"])].append(
            (r["answer"], label, fact_features(vectors, r["q"], r["answer"], [doc])[0])
        )
    groups = list(facts.values())
    if not any(
        label == "support" and m == "contradiction" and norm(a) != norm(b)
        for g in groups
        for a, label, _ in g
        for b, m, _ in g
    ):
        raise ValueError("Review at least one same-question, same-view support/contradiction pair.")

    def enc_loss(row):
        i, groups, neg = row
        q = h.encode(tr.q[i])
        n = h.encode(tr.d[neg]) @ q / cfg["temperature"]
        return torch.stack(
            [
                F.softplus(n.logsumexp(0) - h.encode(tr.d[g]) @ q / cfg["temperature"]).mean()
                for g in groups
            ]
        ).mean()

    log = {}
    pairs = build_pairs(tr, pos, tr.rankings(), rng)
    log["encoder"] = train_head(
        h.project, pairs, enc_loss, lambda: dev.metrics(dev.rankings(h, "en"), True)["R@10"], cfg
    )
    pairs = build_pairs(tr, pos, tr.rankings(h), rng)
    with torch.no_grad():
        q, d = h.encode(tr.q), h.encode(tr.d)

    def rank_loss(row):
        i, groups, neg = row
        n = h.rank(features(q[i], d[neg])).flatten()
        return torch.stack(
            [F.softplus(n[None, :] - h.rank(features(q[i], d[g]))).mean() for g in groups]
        ).mean()

    log["reranker"] = train_head(
        h.rank, pairs, rank_loss, lambda: dev.metrics(dev.rankings(h, rerank=True))["MRR@10"], cfg
    )

    def verify_loss(g):
        z = h.verify(torch.stack([v[2] for v in g])).flatten()
        y = tensor([label == "support" for _, label, _ in g])
        ce = F.binary_cross_entropy_with_logits(z, y)
        margins = [
            F.softplus(z[j] - z[i])
            for i, (a, label, _) in enumerate(g)
            if label == "support"
            for j, (b, m, _) in enumerate(g)
            if m == "contradiction" and norm(a) != norm(b)
        ]
        return ce + cfg["lambda_pair"] * torch.stack(margins).mean() if margins else ce

    log["verifier"] = train_head(h.verify, groups, verify_loss, None, cfg)
    log["supervision"] = dict(
        retrieval_questions=len(pairs),
        verified_groups=len(groups),
        bilingual_questions=sum(
            any(tr.docs[j]["lang"] == "en" for g in gs.values() for j in g) for gs in pos.values()
        ),
        multisource_questions=sum(len(gs) > 1 for gs in pos.values()),
        english_sources=len(tr.en),
        all_sources=len({d["parent"] for d in tr.docs}),
        reviewed_facts=sum(map(len, groups)),
        dim=tr.q.shape[1],
    )
    print("Supervision:", log["supervision"], flush=True)
    temp = out / "heads.partial"
    torch.save(dict(dim=tr.q.shape[1], weights=h.state_dict()), temp)
    temp.replace(out / "heads.pt")
    write(out / "history.json", log, True)
