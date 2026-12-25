"""Validate the frozen split, reproduce dev calibration and tabulate one run."""
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent
METHODS = ("lex", "vector", "hybrid")
GROUPS = ("paraphrase", "speech", "near", "missing", "unrelated")


def read(path):
    with open(path, encoding="utf8") as source:
        return list(csv.reader(source, delimiter="\t"))


def fixtures(root):
    docs = {}
    for split, doc, question, *answer in read(root / "cards.tsv"):
        assert doc not in docs and question and split in ("dev", "test")
        if answer:
            assert len(answer) == 1 and answer[0].strip()
            docs[doc] = split
        else:
            assert doc == "blank"
    expected = {}
    for split, count in (("dev", 44), ("test", 120)):
        anchors = set()
        for doc, group, en, ru in read(root / (split + ".tsv")):
            assert group in GROUPS
            if group == "unrelated":
                assert doc == "-"
            else:
                assert docs[doc] == split and (doc, group) not in anchors
                anchors.add((doc, group))
            gold = "-" if group in ("missing", "unrelated") else doc + "/q"
            for lang, query in (("en", en), ("ru", ru)):
                assert query.strip() and query not in expected
                expected[query] = (split, lang, group, gold)
        assert len(anchors) == 4 * list(docs.values()).count(split)
        assert sum(v[0] == split for v in expected.values()) == count
    return expected


def calibration(rows, methods, cuts):
    neg = [r for r in rows if r["gold"] == "-"]
    budget = sum(bool(r["shown"]) for r in neg if r["method"] == "lex")
    for method in methods:
        scores = [float(r["scores"].split(",")[0]) for r in neg if r["method"] == method]
        cut = next(i / 100 for i in range(112)
                   if sum(s >= i / 100 for s in scores) <= budget)
        print(method, "dev FP budget", budget, "cut", cut, file=sys.stderr)
        assert cut == cuts[method], "calibration drift"


def percentile(rows, field, p):
    values = sorted(int(r[field]) for r in rows if r[field] != "-")
    return values[math.ceil(p * len(values)) - 1] if values else "-"


def summarize(rows, stage):
    counts = [0] * 7
    for row in rows:
        gold = row["gold"]
        ids = row[stage].split(",") if row[stage] else []
        first = ids[:1] == [gold]
        pos = gold != "-"
        flags = (pos, not pos, first, gold in ids, pos and bool(ids) and not first,
                 not pos and bool(ids), not ids)
        counts = [c + int(f) for c, f in zip(counts, flags)]
    return counts


def report(split, path):
    second = split.startswith("m2b-")
    methods = METHODS + ("centered",) if second else METHODS
    cuts = dict(lex=36, vector=0.80, hybrid=0.80, centered=0.09)
    expected = fixtures(ROOT / "m2b" if second else ROOT)
    split = split.removeprefix("m2b-")
    assert split in ("dev", "test")
    header, *data = read(path)
    rows = [dict(zip(header, row)) for row in data]
    keys = {(q, m) for q, v in expected.items() if v[0] == split for m in methods}
    ids = {v[3] for v in expected.values()} - {"-"}
    for r in rows:
        raw = r["raw"].split(",") if r["raw"] else []
        shown = r["shown"].split(",") if r["shown"] else []
        scores = [float(s) for s in r["scores"].split(",") if s]
        assert len(set(raw)) == len(raw) == len(scores) <= 3 and set(raw) <= ids
        assert scores == sorted(scores, reverse=True)
        if r["method"] != "lex":
            assert len(raw) == 3
        # No exact stopword-only titles occur in the frozen corpus.
        cut = cuts[r["method"]]
        assert shown == [i for i, score in zip(raw, scores) if score >= cut]
        assert bool(shown) == (r["answer_us"] != "-")
        keys.remove((r["query"], r["method"]))
        assert expected[r["query"]] == (split, r["lang"], r["group"], r["gold"])
    assert not keys
    if second:
        vectors = {r["query"]: r for r in rows if r["method"] == "vector"}
        for r in rows:
            if r["method"] == "centered":
                base = vectors[r["query"]]
                assert base["raw"] == r["raw"]
                offsets = [float(a) - float(b) for a, b in
                           zip(base["scores"].split(","), r["scores"].split(","))]
                assert max(offsets) - min(offsets) < 1e-12
    if split == "dev":
        calibration(rows, ("centered",) if second else METHODS[1:], cuts)
    print("method stage lang group pos neg top1 top3 wrong fp empty".replace(" ", "\t"))
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        print(method, "search/answer p50,p95 us",
              *(percentile(subset, f, p) for f in ("search_us", "answer_us")
                for p in (0.50, 0.95)), file=sys.stderr)
        for stage in ("raw", "shown"):
            for lang in ("all", "en", "ru"):
                for group in ("all", *GROUPS):
                    part = [r for r in subset if lang in ("all", r["lang"])
                            and group in ("all", r["group"])]
                    print(method, stage, lang, group, *summarize(part, stage), sep="\t")


if __name__ == "__main__":
    report(*sys.argv[1:])
