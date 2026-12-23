import hashlib
import random
from collections import defaultdict

import torch
from .core import ABSTAIN, abstains, read, rows, write, digest
from .metrics import score, paired, plot
from .lite_heads import Corpus, Heads, fact_features


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confidence(h, vectors, q, answer, docs):
    if abstains(answer):
        return -1.0
    with torch.no_grad():
        return float(h.verify(fact_features(vectors, q, answer, docs)).sigmoid().max())


def choose(r, t):
    low = r["support"] < t
    answer = r["initial"]
    action = "initial_abstention" if abstains(answer) else "accept"
    if low:
        answer = r["rewrite"] if r["rewrite_support"] >= t else ABSTAIN
        action = "rewrite"
        if abstains(answer):
            action = "rewrite_abstention" if abstains(r["rewrite"]) else "low_support"
    return dict(
        r,
        answer=answer,
        action=action,
        calls=1 + int(low),
        generation_ms=r["initial_ms"] + (r.get("rewrite_ms", 0) if low else 0),
    )


def run_split(out, cfg, split, vectors, chat, version):
    weights = torch.load(out / "heads.pt", weights_only=True, map_location="cpu")
    h = Heads(weights["dim"], cfg)
    h.load_state_dict(weights["weights"])
    h.eval()
    calibration = out / "threshold.json"
    signature = digest(
        [version, fingerprint(out / "heads.pt"), fingerprint(out / "dev/translations.jsonl")]
    )
    if split == "test":
        gate = read(calibration)
        if gate["signature"] != signature:
            raise ValueError("Model or development corpus changed; recalibrate on dev first.")
    bank = Corpus(out, split, vectors, cfg["top_k"])
    baseline = bank.rankings(lang="sw")
    initial_rank = bank.rankings(h)
    reranked = bank.rankings(h, rerank=True)
    diagnostic = {
        "english_before": bank.metrics(bank.rankings(lang="en"), True),
        "english_after": bank.metrics(bank.rankings(h, "en"), True),
        "before_reranking": bank.metrics(initial_rank),
        "after_reranking": bank.metrics(reranked),
        "english_sources": len(bank.en),
        "all_sources": len({d["parent"] for d in bank.docs}),
    }
    gold = {q["qid"]: [r["answer_sw"] for r in q["references"]] for q in bank.qa}
    outputs = {g: [] for g in "ABC"}
    ranks = []
    thresholds = cfg["thresholds"] if split == "dev" else [gate["threshold"]]
    for i, q in enumerate(bank.qa):
        text = q["question_sw"]
        meta = dict(qid=q["qid"], q=text)
        ranks.append(
            dict(
                qid=q["qid"],
                baseline=[bank.docs[j]["id"] for j in baseline[i]],
                before=[bank.docs[j]["id"] for j in initial_rank[i]],
                after=[bank.docs[j]["id"] for j in reranked[i]],
            )
        )
        for group, idx in [("A", []), ("B", baseline[i]), ("C", reranked[i])]:
            docs = chat.context(
                [bank.docs[j] for j in idx[: cfg["evidence"]]], cfg["evidence_tokens"]
            )
            answer, ms = chat.answer(text, docs)
            row = dict(meta, docs=docs, answer=answer, calls=1, generation_ms=ms)
            if group == "C":
                support = confidence(h, vectors, text, answer, docs)
                row.update(initial=answer, support=support, initial_ms=ms)
                if support < max(thresholds):
                    revised, ms2 = chat.answer(text, docs, answer)
                    row.update(
                        rewrite=revised,
                        rewrite_ms=ms2,
                        rewrite_support=confidence(h, vectors, text, revised, docs),
                    )
            outputs[group].append(row)
        if i % 10 == 0:
            print(split, "QA", i + 1, "/", len(bank.qa), flush=True)
    if split == "dev":
        base = score(outputs["C"], gold)[0]
        grid = []
        for t in thresholds:
            metrics = score([choose(r, t) for r in outputs["C"]], gold)[0]
            grid.append(dict(threshold=t, **metrics))
        valid = [x for x in grid if x["coverage"] >= base["coverage"] - cfg["coverage_drop"]]
        best = max(valid, key=lambda r: (r["EM"], r["F1"], -r["calls"])) if valid else None
        gate = dict(
            signature=signature,
            threshold=best["threshold"] if best else -1.0,
            selection_metric="EM, then F1, then fewer calls (automatic proxies)",
            grid=grid,
            baseline=base,
            status="selected" if best else "no_feasible_threshold",
        )
        write(calibration, gate, True)
    outputs["C"] = [choose(r, gate["threshold"]) for r in outputs["C"]]
    for g, items in outputs.items():
        write(out / split / (g + ".answers.jsonl"), items)
    write(out / split / "rankings.jsonl", ranks)
    diagnostic.update(
        baseline=bank.metrics(baseline),
        threshold=gate["threshold"],
        gate_status=gate["status"],
        english_coverage=diagnostic["english_sources"] / diagnostic["all_sources"],
    )
    write(out / split / "diagnostics.json", diagnostic, True)
    summarize(out, split, cfg)


def summarize(out, split, cfg):
    folder = out / split
    qa = rows(folder / "questions.jsonl")
    gold = {q["qid"]: [r["answer_sw"] for r in q["references"]] for q in qa}
    diag = read(folder / "diagnostics.json")
    report, details, ballots, key = {}, {}, [], {}

    def ballot(row, text, g):
        if abstains(text):
            return
        uid = digest([g, row["qid"], text, row["docs"]])[:24]
        ballots.append(
            dict(
                id=uid,
                qid=row["qid"],
                question=row["q"],
                references=gold[row["qid"]],
                answer=text,
                evidence=[d["text"] for d in row["docs"]],
                fact=None,
                support=None,
            )
        )
        key[uid] = [g, row["qid"]]

    for g in "ABC":
        items = rows(folder / (g + ".answers.jsonl"))
        report[g], details[g] = score(items, gold)
        if g != "A":
            report[g].update(diag["baseline" if g == "B" else "after_reranking"])
        for r in items:
            ballot(r, r["answer"], g)
        if g == "C":
            initial = [dict(r, answer=r["initial"]) for r in items]
            first = score(initial, gold)[1]
            diag["initial_final_EM"] = paired(details[g], first)
            diag["additional_abstentions"] = sum(
                not abstains(r["initial"]) and abstains(r["answer"]) for r in items
            )
            for r in items:
                if r["initial"] != r["answer"]:
                    ballot(r, r["initial"], "initial")
    random.Random(cfg["seed"]).shuffle(ballots)
    write(folder / "blind.jsonl", ballots)
    write(folder / "review_key.json", key, True)
    reviewed = {}
    file = folder / "adjudicated.jsonl"
    if file.exists():
        original = {r["id"]: r for r in ballots}
        seen = set()
        for v in rows(file):
            if v["id"] in seen:
                raise ValueError("Duplicate ballot")
            seen.add(v["id"])
            if v["id"] not in key or any(
                v.get(k) != value
                for k, value in original[v["id"]].items()
                if k not in ("fact", "support")
            ):
                raise ValueError("Unknown review ID or edited ballot")
            if v["fact"] is None:
                continue
            if v["fact"] not in ("correct", "wrong", "uncertain"):
                raise ValueError("Unknown or unfinished adjudication")
            g, qid = key[v["id"]]
            if g != "A" and v["support"] not in ("supported", "contradiction", "insufficient"):
                raise ValueError("Incomplete support review")
            reviewed[g, qid] = v
    for g in "ABC":
        votes = [v for (grp, _), v in reviewed.items() if grp == g]
        n = sum(grp == g for grp, qid in key.values())
        wrong = sum(v["fact"] == "wrong" for v in votes)
        correct = sum(v["fact"] == "correct" for v in votes)
        report[g].update(
            reviewed=len(votes),
            answered=n,
            correct=correct,
            wrong=wrong,
            uncertain=sum(v["fact"] == "uncertain" for v in votes),
            hallucination=wrong / n if n and len(votes) == n else None,
            accuracy=correct / len(qa) if len(votes) == n else None,
        )
        if g != "A" and votes:
            report[g]["unsupported"] = sum(v["support"] != "supported" for v in votes) / len(votes)
    changes = defaultdict(int)
    for r in rows(folder / "C.answers.jsonl"):
        if r["initial"] == r["answer"]:
            continue
        qid = r["qid"]

        def verdict(group, text):
            return (
                "abstain"
                if abstains(text)
                else reviewed.get((group, qid), {}).get("fact", "pending")
            )

        transition = verdict("initial", r["initial"]) + "->" + verdict("C", r["answer"])
        kind = "numeric" if any(c.isdigit() for c in " ".join(gold[qid])) else "other"
        changes[kind + " " + transition] += 1
    diag["reviewed_transitions"] = dict(changes)
    write(
        folder / "metrics.json",
        dict(
            split=split,
            questions=len(qa),
            groups=report,
            trial=cfg.get("pilot", False),
            pending_reviews=len(key) - len(reviewed),
            paired_EM={
                g + "-" + b: paired(details[g], details[b]) for b, g in [("A", "B"), ("B", "C")]
            },
            diagnostics=diag,
        ),
        True,
    )
    plot(report, folder / "metrics.png")
    print(
        "Results:",
        folder / "metrics.json",
        "pending reviews:",
        len(key) - len(reviewed),
        flush=True,
    )
