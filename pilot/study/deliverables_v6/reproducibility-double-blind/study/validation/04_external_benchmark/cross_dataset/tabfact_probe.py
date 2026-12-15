"""Prepare public TabFact items, score on localhost, or replay saved one-token logits."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
STUDY = next(p for p in HERE.parents if (p / "postfreeze_verifiers/bespoke.py").exists())
sys.path[:0] = [str(STUDY / "postfreeze_verifiers"), str(STUDY / "study3b")]
import bespoke
import local_inference as local

REV = "2ab782ba42b5808076ac91fec846473aa5315a79"
BASE = "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/" + REV + "/"
ITEMS = HERE / "tabfact_items.json"
SCORES = HERE / "tabfact_logits.jsonl"


def fetch(rel):
    with urlopen(BASE + rel, timeout=120) as response:
        return response.read()


def prepare():
    paths = ["data/test_id.json", "collected_data/r1_training_all.json", "collected_data/r2_training_all.json"]
    with ThreadPoolExecutor(3) as pool:
        sources = dict(zip(paths, pool.map(fetch, paths)))
    ids, *rounds = [json.loads(sources[p]) for p in paths]
    tables = sorted(set(ids), key=lambda t: bespoke.sha("tabfact-20261201/" + t))[:48]

    def get_item(table):
        if not re.fullmatch(r"[\w.-]+\.csv", table):
            raise ValueError(table)
        choices = []
        for rnd, group in enumerate(rounds, 1):
            if table in group:
                claims, labels, caption = group[table]
                for index, (claim, label) in enumerate(zip(claims, labels, strict=True)):
                    choices.append((bespoke.sha(claim), rnd, index, claim, label, caption))
        _, rnd, index, claim, label, caption = min(choices)
        raw = fetch("data/all_csv/" + table)
        document = caption + "\n" + raw.decode("utf8").strip().replace("#", " | ")
        return dict(table=table, channel=rnd, index=index, claim=claim, label=label, document=document,
                    csv_sha256=hashlib.sha256(raw).hexdigest(), prompt_sha256=bespoke.sha(bespoke.prompt(document,claim)))
    with ThreadPoolExecutor(5) as pool:
        items = list(pool.map(get_item, tables))
    recorded = dict(revision=REV, upstream_files={p:hashlib.sha256(s).hexdigest() for p,s in sources.items()},
                    license="CC BY 4.0", authors="Chen et al., TabFact (ICLR 2020)", test_tables=len(set(ids)), items=items)
    bespoke.dump(ITEMS, recorded)


def run(model_root):
    model = model_root / "models/Bespoke-MiniCheck-7B-Q4_K_M.gguf"
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != bespoke.DIGEST:
            raise ValueError("Model digest mismatch")
    items = bespoke.read(ITEMS)["items"]
    with local.server(model_root/"llama_bin/llama-server.exe",model,"bespoke-tabfact") as (base, token, alias):
        def ask(route, payload=None):
            return local.read_url(base+route, token, payload)
        bespoke.ask = ask
        if ask("/props")["build_info"] != bespoke.BUILD:
            raise ValueError("Backend version mismatch")
        bespoke.RECEIPTS = SCORES
        with SCORES.open("a", encoding="utf8", newline="\n") as sink:
            cache = bespoke.cache()
            pos,neg = [bespoke.infer(bespoke.prompt("The car was blue.",s),cache,sink)
                       for s in ("The car was blue.","The car was red.")]
            if not pos > 0.5 > neg:
                raise RuntimeError("Control failed")
            lengths = {}
            for row in items:
                prompt = bespoke.prompt(row["document"],row["claim"])
                n = len(ask("/tokenize",{"content":prompt, "add_special":True,"parse_special":True})["tokens"])
                lengths[row["prompt_sha256"]] = n
                if n+1 <= 2048:
                    bespoke.infer(prompt,cache,sink)
            bespoke.dump(HERE/"token_lengths.json",lengths)


def replay():
    from scipy.stats import binomtest
    bespoke.RECEIPTS = SCORES
    cache = bespoke.cache()
    lengths = bespoke.read(HERE/"token_lengths.json")
    records = bespoke.read(ITEMS)["items"]
    if len(records)!=48 or len({r["table"] for r in records})!=48:
        raise ValueError("Unexpected table sample")
    output = []
    for threshold in (0.631,0.5):
        n_ok = fp = fn = covered = 0
        for row in records:
            key = bespoke.sha(bespoke.prompt(row["document"],row["claim"]))
            if key != row["prompt_sha256"]:
                raise ValueError("Input changed")
            if lengths[key]+1 > 2048:
                continue
            pred = cache[key] >= threshold
            covered += 1
            n_ok += pred == row["label"]
            fp += bool(pred and not row["label"])
            fn += bool(not pred and row["label"])
        ci=binomtest(n_ok,len(records)).proportion_ci(method="wilson")
        output.append(dict(threshold=threshold, total=len(records), covered=covered, correct=n_ok,
                           false_accept_scored=fp,false_reject_scored=fn,accuracy_wilson95=list(ci)))
    bespoke.dump(HERE/"tabfact_results.json",dict(positive=sum(r["label"] for r in records),methods=output))
    print(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run","replay"])
    parser.add_argument("--model-root",type=Path)
    args=parser.parse_args()
    if args.action=="prepare":
        prepare()
    elif args.action=="run":
        run(args.model_root.resolve())
    else:
        replay()
