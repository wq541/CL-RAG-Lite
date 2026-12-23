import random
import re
from collections import defaultdict
from .core import DATA, read, rows, write, digest, norm


def select(cfg, out, data=DATA):
    hashes = {}
    for split, n in cfg["questions"].items():
        qa = sorted(rows(data / f"{split}_qa.jsonl"), key=lambda r: r["qid"])
        docs = sorted(rows(data / f"{split}_docs.jsonl"), key=lambda r: r["doc_id"])
        rng = random.Random(cfg["seed"])
        sample = sorted(rng.sample(qa, n), key=lambda r: r["qid"])
        if split == "train" or cfg.get("pilot"):
            gold = {x["doc_id"] for q in sample for x in q["references"]}
            distractors = [d for d in docs if d["doc_id"] not in gold]
            gold.update(
                d["doc_id"]
                for d in rng.sample(distractors, min(len(distractors), cfg["train_distractors"]))
            )
            docs = [d for d in docs if d["doc_id"] in gold]
        hashes[split] = dict(
            questions=digest(sample),
            corpus=digest(docs),
            qids=[q["qid"] for q in sample],
            sources=[d["doc_id"] for d in docs],
        )
        for file, items in [("questions", sample), ("docs", docs)]:
            dest = out / split / (file + ".jsonl")
            if dest.exists() and rows(dest) != items:
                raise ValueError("Split changed. Use a new LITE_RUN.")
            write(dest, items)
    write(out / "selection.json", hashes, True)
    validate_selection(out, cfg)


def validate_selection(out, cfg):
    snapshot = read(out / "selection.json")
    seen = set()
    for split, n in cfg["questions"].items():
        qa = rows(out / split / "questions.jsonl")
        docs = rows(out / split / "docs.jsonl")
        ids = {d["doc_id"] for d in docs}
        refs = {r["doc_id"] for q in qa for r in q["references"]}
        if (
            digest(qa) != snapshot[split]["questions"]
            or digest(docs) != snapshot[split]["corpus"]
            or len(qa) != n
            or len({q["qid"] for q in qa}) != n
            or len(ids) != len(docs)
            or not refs <= ids
            or seen & ids
        ):
            raise ValueError(f"Invalid or changed selection: {split}")
        seen.update(ids)


def translate_split(out, split, chat, legacy):
    def nums(text):
        return sorted(re.findall(r"\d+", text))

    docs = rows(out / split / "docs.jsonl")
    old = {}
    oldfile = legacy / split / "translations.jsonl"
    if oldfile.exists():
        old = {
            r["parent"]: r["text"]
            for r in rows(oldfile)
            if r.get("numeric_check") and r["text"].strip()
        }
    path = out / split / "translations.jsonl"
    prev = {r["parent"]: r for r in rows(path)} if path.exists() else {}
    result = []
    for i, d in enumerate(docs):
        p = d["doc_id"]
        if i % 10 == 0:
            print(split, "translations", i + 1, "/", len(docs), flush=True)
        if p in prev:
            result.append(prev[p])
            continue
        text = old.get(p) or chat.translate(d["text"])
        result.append(
            dict(
                parent=p,
                text=text,
                include=nums(text) == nums(d["text"]) and text.strip() != d["text"].strip(),
                origin="legacy" if p in old else "generator",
            )
        )
    write(path, result)
    print(
        split,
        "eligible English:",
        sum(x["include"] for x in result),
        "/",
        len(result),
        "previously saved:",
        len(prev),
        "legacy:",
        sum(x["origin"] == "legacy" for x in result),
        flush=True,
    )


def views(out, split):
    docs = rows(out / split / "docs.jsonl")
    translations = rows(out / split / "translations.jsonl")
    byid = {r["parent"]: r for r in translations}
    if set(byid) != {d["doc_id"] for d in docs} or len(byid) != len(translations):
        raise ValueError("Missing or duplicate translation rows")
    result = []
    for d in docs:
        p = d["doc_id"]
        t = byid[p]
        if type(t["include"]) is not bool:
            raise ValueError("include must be boolean")
        variants = [("sw", d["text"])]
        if t["include"] and t["text"].strip():
            variants.append(("en", t["text"]))
        for lang, text in variants:
            words = text.split()
            for start in range(0, len(words), 80):
                result.append(
                    dict(
                        id=f"{p}/{lang}/{start}",
                        parent=p,
                        lang=lang,
                        text=" ".join(words[start : start + 100]),
                    )
                )
                if start + 100 >= len(words):
                    break
    return result


def review_samples(out, pilot=False):
    """Produce editable train-only labels; reviews are separate from generated proposals."""
    qs = rows(out / "train/questions.jsonl")
    bank = defaultdict(list)
    for d in views(out, "train"):
        bank[d["parent"]].append(d)
    rng = random.Random(42)
    evidence, facts = [], []
    for q in sorted(qs, key=lambda q: -len({r["doc_id"] for r in q["references"]})):
        qid = q["qid"]
        refs = defaultdict(list)
        for r in q["references"]:
            refs[r["doc_id"]].append(r["answer_sw"])
        # Use a topically related non-reference as a candidate for insufficient evidence.
        terms = set(norm(q["question_sw"]).split())
        candidates = [v[0] for parent, v in bank.items() if parent not in refs]
        if candidates:
            related = max(
                candidates, key=lambda v: len(terms.intersection(norm(v["text"]).split()))
            )
            facts.append(
                dict(
                    qid=qid,
                    view=related["id"],
                    q=q["question_sw"],
                    doc=related["text"],
                    answer=q["references"][0]["answer_sw"],
                    proposed="insufficient",
                    label=None,
                )
            )
        for p, answers in refs.items():
            proposed_languages = set()
            for d in bank[p]:
                found = [a for a in answers if " " + norm(a) + " " in " " + norm(d["text"]) + " "]
                label = True if len(refs) == 1 and d["lang"] == "sw" and found else None
                evidence.append(
                    dict(
                        qid=qid,
                        view=d["id"],
                        q=q["question_sw"],
                        text=d["text"],
                        answers=answers,
                        support=label,
                    )
                )
                # Scope the screening effort to one view per source and language.
                if d["lang"] in proposed_languages or (not found and d["lang"] == "sw"):
                    continue
                proposed_languages.add(d["lang"])
                a = (found or answers)[0]
                numeric = re.search(r"\d+", a)
                wrong = (
                    (a[: numeric.start()] + str(int(numeric.group()) + 1) + a[numeric.end() :])
                    if numeric
                    else None
                )
                if not wrong:
                    pool = [
                        r["answer_sw"]
                        for other in rng.sample(qs, len(qs))
                        if other["qid"] != qid
                        for r in other["references"]
                        if len(r["answer_sw"].split()) == len(a.split())
                        and norm(r["answer_sw"]) not in norm(d["text"])
                    ]
                    wrong = pool[0] if pool else None

                def add(v, ans, proposal):
                    facts.append(
                        dict(
                            qid=qid,
                            view=v["id"],
                            q=q["question_sw"],
                            doc=v["text"],
                            answer=ans,
                            proposed=proposal,
                            label=None,
                        )
                    )

                add(d, a, "support")
                if wrong and all(norm(wrong) != norm(x) for x in answers):
                    add(d, wrong, "contradiction")
    if pilot:
        for r in evidence:
            r["support"] = r["support"] or r["view"].endswith("/en/0")
        for r in facts:
            r["label"] = r["proposed"]
    for name, items in [("evidence", evidence), ("facts", facts)]:
        path = out / "review" / (name + ".jsonl")
        if not path.exists():
            write(path, items)
        elif name == "evidence" and [(x["qid"], x["view"], x["text"]) for x in rows(path)] != [
            (x["qid"], x["view"], x["text"]) for x in items
        ]:
            raise ValueError("Evidence has changed; preserve existing reviews and start a new run.")
    print("Trial only: synthetic labels" if pilot else "Review training labels:", out / "review")
