"""Prepare 200 distinct public TabFact test tables, score with Bespoke-MiniCheck-7B and MiniCheck-DeBERTa-v3-Large, and replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path[:0] = [str(STUDY), str(STUDY / "postfreeze_verifiers"), str(STUDY / "study3b")]

import bespoke  # noqa: E402
import local_inference as local  # noqa: E402

REV = "2ab782ba42b5808076ac91fec846473aa5315a79"
BASE = "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/" + REV + "/"
N_TABLES = 200
ITEMS = HERE / "tabfact200_items.json"
BESPOKE_SCORES = HERE / "tabfact200_bespoke_logits.jsonl"
BESPOKE_LENGTHS = HERE / "tabfact200_bespoke_lengths.json"
DEBERTA_SCORES = HERE / "tabfact200_deberta_scores.json"
RESULTS = HERE / "tabfact200_results.json"


def fetch(rel: str) -> bytes:
    with urlopen(BASE + rel, timeout=120) as response:
        return response.read()


def prepare() -> None:
    paths = ["data/test_id.json", "collected_data/r1_training_all.json", "collected_data/r2_training_all.json"]
    with ThreadPoolExecutor(3) as pool:
        sources = dict(zip(paths, pool.map(fetch, paths)))
    ids, *rounds = [json.loads(sources[p]) for p in paths]
    tables = sorted(set(ids), key=lambda t: bespoke.sha("tabfact-20261201/" + t))[:N_TABLES]

    def get_item(table: str) -> dict:
        if not re.fullmatch(r"[\w.-]+\.csv", table):
            raise ValueError(table)
        choices = []
        for rnd, group in enumerate(rounds, 1):
            if table in group:
                claims, labels, caption = group[table]
                for index, (claim, label) in enumerate(zip(claims, labels, strict=True)):
                    choices.append((bespoke.sha(claim), rnd, index, claim, int(label), caption))
        _, rnd, index, claim, label, caption = min(choices)
        raw = fetch("data/all_csv/" + table)
        document = caption + "\n" + raw.decode("utf8").strip().replace("#", " | ")
        return {
            "table": table,
            "channel": rnd,
            "index": index,
            "claim": claim,
            "label": label,
            "document": document,
            "csv_sha256": hashlib.sha256(raw).hexdigest(),
            "prompt_sha256": bespoke.sha(bespoke.prompt(document, claim)),
        }

    with ThreadPoolExecutor(8) as pool:
        items = list(pool.map(get_item, tables))
    if len(items) != N_TABLES or len({r["table"] for r in items}) != N_TABLES:
        raise ValueError("Unexpected table count")
    recorded = {
        "revision": REV,
        "upstream_files": {p: hashlib.sha256(s).hexdigest() for p, s in sources.items()},
        "license": "CC BY 4.0",
        "authors": "Chen et al., TabFact (ICLR 2020)",
        "test_tables_total": len(set(ids)),
        "sampled_tables": len(items),
        "positive_count": sum(r["label"] for r in items),
        "negative_count": sum(1 - r["label"] for r in items),
        "items": items,
    }
    bespoke.dump(ITEMS, recorded)
    print(f"Prepared {len(items)} distinct TabFact tables (pos={recorded['positive_count']}, neg={recorded['negative_count']})")


def run_bespoke(model_root: Path) -> None:
    model = model_root / "models/Bespoke-MiniCheck-7B-Q4_K_M.gguf"
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != bespoke.DIGEST:
            raise ValueError("Bespoke-MiniCheck-7B digest mismatch")
    items = bespoke.read(ITEMS)["items"]
    with local.server(model_root / "llama_bin/llama-server.exe", model, "bespoke-tabfact200") as (base, token, alias):
        def ask(route, payload=None):
            return local.read_url(base + route, token, payload)

        bespoke.ask = ask
        if ask("/props")["build_info"] != bespoke.BUILD:
            raise ValueError("Backend version mismatch")
        bespoke.RECEIPTS = BESPOKE_SCORES
        with BESPOKE_SCORES.open("a", encoding="utf8", newline="\n") as sink:
            cache = bespoke.cache()
            pos, neg = [
                bespoke.infer(bespoke.prompt("The car was blue.", s), cache, sink)
                for s in ("The car was blue.", "The car was red.")
            ]
            if not (pos > 0.5 > neg):
                raise RuntimeError(f"Bespoke control failed: pos={pos}, neg={neg}")
            lengths = {}
            for idx, row in enumerate(items, 1):
                prompt = bespoke.prompt(row["document"], row["claim"])
                n = len(ask("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"])
                lengths[row["prompt_sha256"]] = n
                if n + 1 <= 2048:
                    bespoke.infer(prompt, cache, sink)
                if idx % 25 == 0 or idx == len(items):
                    print(f"[tabfact200/bespoke] {idx}/{len(items)}", flush=True)
            bespoke.dump(BESPOKE_LENGTHS, lengths)


def run_deberta(batch_size: int = 8) -> None:
    import minicheck_worker as mc  # noqa: E402

    data = bespoke.read(ITEMS)
    items = data["items"]
    hf_cache = HERE / ".hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    scorer = mc.MiniCheckScorer(cache_dir=str(hf_cache), batch_size=batch_size, max_model_len=1024, device_override="cpu")
    ctrl = scorer.score_pairs(
        [
            {"id": "pos_ctrl", "document": "The car was blue.", "passage": "The car was blue."},
            {"id": "neg_ctrl", "document": "The car was blue.", "passage": "The car was red."},
        ]
    )
    pos_p, neg_p = ctrl[0]["min_sentence_support_prob"], ctrl[1]["min_sentence_support_prob"]
    if not (pos_p > 0.5 > neg_p):
        raise RuntimeError(f"DeBERTa MiniCheck control failed: pos={pos_p}, neg={neg_p}")

    payload = [
        {"id": r["table"], "document": r["document"], "passage": r["claim"], "sentences": [r["claim"]]}
        for r in items
    ]
    out_rows = []
    chunk = 20
    for start in range(0, len(payload), chunk):
        batch = payload[start : start + chunk]
        out_rows.extend(scorer.score_pairs(batch))
        print(f"[tabfact200/deberta] {min(start + chunk, len(payload))}/{len(payload)}", flush=True)

    by_table = {r["id"]: r for r in out_rows}
    records = []
    for item in items:
        res = by_table[item["table"]]
        records.append(
            {
                "table": item["table"],
                "prompt_sha256": item["prompt_sha256"],
                "support_prob": res["min_sentence_support_prob"],
                "premise_deberta_tokens": res["premise_deberta_tokens"],
            }
        )
    bespoke.dump(
        DEBERTA_SCORES,
        {
            "checkpoint": mc.CKPT,
            "revision": mc.REVISION,
            "max_model_len": 1024,
            "controls": {"positive": pos_p, "negative": neg_p},
            "items_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
            "records": records,
        },
    )


def auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def wilson(k: int, n: int) -> list[float]:
    from scipy.stats import binomtest

    if n == 0:
        return [0.0, 1.0]
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


def eval_threshold(records: list[dict], probs: dict[str, float | None], threshold: float, total: int) -> dict:
    covered = correct = tp = tn = fp = fn = 0
    pos_cov = neg_cov = 0
    for row in records:
        p = probs.get(row["table"])
        if p is None:
            continue
        covered += 1
        y = int(row["label"])
        pred = int(p >= threshold)
        if y == 1:
            pos_cov += 1
            if pred == 1:
                tp += 1
                correct += 1
            else:
                fn += 1
        else:
            neg_cov += 1
            if pred == 0:
                tn += 1
                correct += 1
            else:
                fp += 1
    far = fp / neg_cov if neg_cov else 0.0
    frr = fn / pos_cov if pos_cov else 0.0
    return {
        "threshold": threshold,
        "total": total,
        "covered": covered,
        "correct": correct,
        "accuracy_overall": correct / total,
        "accuracy_overall_wilson95": wilson(correct, total),
        "accuracy_covered": correct / covered if covered else 0.0,
        "accuracy_covered_wilson95": wilson(correct, covered),
        "tp": tp,
        "tn": tn,
        "false_accept_scored": fp,
        "false_reject_scored": fn,
        "far_covered": far,
        "far_covered_wilson95": wilson(fp, neg_cov),
        "frr_covered": frr,
        "frr_covered_wilson95": wilson(fn, pos_cov),
        "balanced_accuracy_covered": 0.5 * ((1.0 - far) + (1.0 - frr)),
        "youden_j_covered": 1.0 - far - frr,
    }


def replay() -> None:
    data = bespoke.read(ITEMS)
    records = data["items"]
    if len(records) != N_TABLES or len({r["table"] for r in records}) != N_TABLES:
        raise ValueError("Unexpected TabFact-200 sample")
    for row in records:
        if bespoke.sha(bespoke.prompt(row["document"], row["claim"])) != row["prompt_sha256"]:
            raise ValueError(f"Input mismatch for {row['table']}")

    summary: dict = {
        "dataset": "TabFact (Chen et al., ICLR 2020, CC BY 4.0)",
        "revision": REV,
        "total_tables": len(records),
        "positive_count": sum(r["label"] for r in records),
        "negative_count": sum(1 - r["label"] for r in records),
        "items_sha256": hashlib.sha256(ITEMS.read_bytes()).hexdigest(),
        "verifiers": {},
    }

    if BESPOKE_SCORES.exists() and BESPOKE_LENGTHS.exists():
        bespoke.RECEIPTS = BESPOKE_SCORES
        cache = bespoke.cache()
        lengths = bespoke.read(BESPOKE_LENGTHS)
        probs_b: dict[str, float | None] = {}
        y_b, s_b = [], []
        for row in records:
            k = row["prompt_sha256"]
            if lengths[k] + 1 <= 2048:
                probs_b[row["table"]] = cache[k]
                y_b.append(int(row["label"]))
                s_b.append(cache[k])
            else:
                probs_b[row["table"]] = None
        summary["verifiers"]["Bespoke-MiniCheck-7B"] = {
            "gguf_sha256": bespoke.DIGEST,
            "backend": bespoke.BUILD,
            "auroc_covered": auroc(y_b, s_b),
            "truncated_excluded": sum(v is None for v in probs_b.values()),
            "thresholds": [
                eval_threshold(records, probs_b, 0.631, len(records)),
                eval_threshold(records, probs_b, 0.50, len(records)),
            ],
        }

    if DEBERTA_SCORES.exists():
        deb = bespoke.read(DEBERTA_SCORES)
        if deb["items_sha256"] != summary["items_sha256"]:
            raise ValueError("DeBERTa scores do not match current items file")
        probs_d = {r["table"]: float(r["support_prob"]) for r in deb["records"]}
        y_d = [int(row["label"]) for row in records]
        s_d = [probs_d[row["table"]] for row in records]
        truncated_d = sum(r["premise_deberta_tokens"] > 1024 for r in deb["records"])
        summary["verifiers"]["MiniCheck-DeBERTa-v3-Large"] = {
            "checkpoint": deb["checkpoint"],
            "revision": deb["revision"],
            "controls": deb["controls"],
            "auroc_covered": auroc(y_d, s_d),
            "premises_over_1024_tokens": truncated_d,
            "thresholds": [
                eval_threshold(records, probs_d, 0.234, len(records)),
                eval_threshold(records, probs_d, 0.50, len(records)),
            ],
        }

    bespoke.dump(RESULTS, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run-bespoke", "run-deberta", "replay"])
    p.add_argument("--model-root", type=Path, default=STUDY.parents[1] / "local_llm")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run-bespoke":
        run_bespoke(args.model_root.resolve())
    elif args.action == "run-deberta":
        run_deberta(args.batch_size)
    else:
        replay()
