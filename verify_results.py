"""Recompute the paper's archived comparisons using only the standard library."""
import csv
import hashlib
import math
from collections import Counter

from app import ROOT, bundle
from bplus import queue
from clrag.core import read
from replay_api import Replay


def check(condition, label):
    if not condition:
        raise ValueError(f"Verification failed: {label}")


def rank(case, stage):
    gold = {item["doc_id"] for item in case["references"]}
    ids = [x.split("/")[0] for x in case["rankings"][stage]]
    check(len(set(ids)) == len(ids) == 10, case["qid"])
    return next((i for i, key in enumerate(ids, 1) if key in gold), math.inf)


def compare(cases, policy=None):
    """Use a common fact label only where identical answers received different labels."""
    scores = Counter()
    for case in cases:
        left, right = (case["groups"][g] for g in ("B+", "C"))
        if policy and left["answer"] == right["answer"] and left["fact"] != right["fact"]:
            left = right = case["groups"][policy]
        scores[left["fact"] == "correct", right["fact"] == "correct"] += 1
    a, b = scores[True, False], scores[False, True]
    return a + scores[True, True], b + scores[True, True], a, b


def verify():
    db = Replay()
    data = bundle()
    cases = data["cases"]
    check(len(cases) == 60 and len(queue(db)) == 34, "replay and B+ queue")
    check({q["row"] for q in cases} == set(range(1, 61)), "row numbers")
    for name, n in (("application_v1", 978), ("experiment_v5", 357)):
        check(len({x["doc_id"] for x in db.corpus(name)}) == n, name)
    audit = read(ROOT / "data/audit.json")
    for file, digest in audit["run_modules"].items():
        check(hashlib.sha256((ROOT / "clrag" / file).read_bytes()).hexdigest() == digest, file)
    check(hashlib.sha256((ROOT / "weights/heads.pt").read_bytes()).hexdigest()
          == read(ROOT / "data/index.json")["heads_sha256"], "heads.pt")

    print("Table 4   correct  wrong  uncertain  refusal  calls")
    expected = {"A": (0, 2, 0, 58, 60), "B": (24, 2, 0, 34, 60),
                "B+": (33, 6, 6, 15, 94), "C": (31, 11, 4, 14, 96)}
    for group, reference in expected.items():
        rows = [q["groups"][group] for q in cases]
        counts = Counter(x["fact"] for x in rows)
        actual = tuple(counts[key] for key in ("correct", "wrong", "uncertain", None))
        actual += (sum(x["calls"] for x in rows),)
        check(actual == reference, group)
        print(f"{group:6}", *actual)

    print("Table 5   R@3   R@10   MRR@10")
    for stage, label in (("baseline", "baseline"), ("before", "before_reranking"),
                         ("after", "after_reranking")):
        ranks = [rank(q, stage) for q in cases]
        metrics = (sum(r <= 3 for r in ranks) / 60, sum(r <= 10 for r in ranks) / 60,
                   sum(1 / r for r in ranks) / 60)
        for key, value in zip(("R@3", "R@10", "MRR@10"), metrics):
            check(math.isclose(value, data["charts"]["retrieval"][label][key]), label)
        print(stage, *(f"{x:.4f}" for x in metrics))

    c = [q["groups"]["C"] for q in cases]
    initial = [x for x in c if x["initial_support"] >= 0]
    check(len(initial) == 24 and all(x["initial"] == x["answer"] and x["calls"] == 1
                                     for x in initial), "initial labels")
    check(all(x["calls"] == 2 for x in c if x["initial_support"] < 0), "retry count")
    for key, positive, negatives in (("fact", "correct", {"wrong"}),
                                     ("evidence_label", "supported", {"contradiction", "insufficient"})):
        good = [x["initial_support"] for x in initial if x[key] == positive]
        bad = [x["initial_support"] for x in initial if x[key] in negatives]
        pairs = len(good) * len(bad)
        wins = sum((a > b) + 0.5 * (a == b) for a in good for b in bad)
        check(math.isclose(wins / pairs, data["summary"]["p1"][key]["roc_auc"]), key)
        print("Table 6", key, f"{wins:g}/{pairs} = {wins/pairs:.3f}")

    with (ROOT / "data/p1_grid.csv").open(encoding="utf-8-sig", newline="") as stream:
        grid = list(csv.DictReader(stream))
    check([float(row["threshold"]) for row in grid] == [0, 0.4, 0.5, 0.6, 0.7, 0.8], "grid")
    for row in grid:
        t = float(row["threshold"])
        low = Counter(x["fact"] for x in initial if x["initial_support"] < t)
        counts = (low["wrong"], 5 - low["wrong"], low["correct"], low["uncertain"],
                  sum(x["initial_support"] < t for x in c))
        keys = ("intercepted_wrong", "missed_wrong", "intercepted_correct",
                "intercepted_uncertain", "total_retry")
        check(counts == tuple(int(row[k]) for k in keys), f"threshold {t}")
        print("Table 7", t, *counts)

    both = [q for q in cases if rank(q, "baseline") <= 3 and rank(q, "after") <= 3]
    check(len(both) == 43, "common top 3")
    for key, expected_rows in (("fact", {56, 58}), ("evidence_label", {31})):
        diff = set()
        for q in cases:
            a, b = q["groups"]["B+"], q["groups"]["C"]
            if a["answer"] == b["answer"] and a[key] != b[key]:
                diff.add(q["row"])
        check(diff == expected_rows, key + " disagreements")
    print("Table 9   B+/C (43)   B+/C (60)   difference (60)")
    for policy, expected_row in ((None, (29, 31, 33, 31)), ("C", (31, 31, 35, 31)),
                                 ("B+", (29, 29, 33, 29))):
        sub = compare(both, policy)
        full = compare(cases, policy)
        check(sub[:2] + full[:2] == expected_row, "sensitivity")
        if policy:
            check(sub[2:] == (3, 3), "unique correct in common subset")
        label = {None: "original", "C": "first batch", "B+": "supplement"}[policy]
        print(label, *expected_row, full[0] - full[1])
    print("OK | lite-v5 | 60 questions | 240 outputs | no model calls")


if __name__ == "__main__":
    verify()
