"""Sentence-level NLI fact-checking worker for MiniCheck-DeBERTa-v3-Large."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

CKPT = "lytang/MiniCheck-DeBERTa-v3-Large"
REVISION = "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"
SENT_SPLIT_RE = re.compile(
    r"(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bcf\.)(?<!\bfig\.)(?<!\btab\.)(?<!\beq\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    """Split passage into sentences while preserving abbreviations like `vs.`."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return [""]
    parts = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if s.strip()]
    return parts or [cleaned]


class MiniCheckScorer:
    """Wrapper around pinned `lytang/MiniCheck-DeBERTa-v3-Large` using true sequence pairs."""

    def __init__(
        self,
        cache_dir: str | None = None,
        batch_size: int = 4,
        max_model_len: int = 1024,
        device_override: str | None = None,
    ) -> None:
        if device_override:
            self.device = torch.device(device_override)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config = AutoConfig.from_pretrained(
            CKPT,
            revision=REVISION,
            num_labels=2,
            finetuning_task="text-classification",
            cache_dir=cache_dir,
        )
        config.problem_type = "single_label_classification"
        self.tokenizer = AutoTokenizer.from_pretrained(
            CKPT,
            revision=REVISION,
            use_fast=True,
            cache_dir=cache_dir,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            CKPT,
            revision=REVISION,
            config=config,
            cache_dir=cache_dir,
        ).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.max_model_len = max_model_len

    def score_pairs(self, items: list[dict]) -> list[dict]:
        flat_docs: list[str] = []
        flat_sents: list[str] = []
        pair_map: list[tuple[int, int]] = []

        for idx, it in enumerate(items):
            doc = str(it["document"])
            raw_sents = it.get("sentences")
            if isinstance(raw_sents, list) and raw_sents:
                sents = [str(s).strip() for s in raw_sents if str(s).strip()] or [""]
            else:
                sents = split_sentences(str(it["passage"]))
            for s_idx, sent in enumerate(sents):
                flat_docs.append(doc)
                flat_sents.append(sent)
                pair_map.append((idx, s_idx))

        probs = np.zeros(len(flat_docs), dtype=np.float64)
        for start in range(0, len(flat_docs), self.batch_size):
            batch_docs = flat_docs[start : start + self.batch_size]
            batch_sents = flat_sents[start : start + self.batch_size]
            enc = self.tokenizer(
                batch_docs,
                batch_sents,
                max_length=self.max_model_len,
                truncation="only_first",
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = self.model(**enc).logits
                p_sup = F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs[start : start + len(batch_docs)] = p_sup

        by_item: dict[int, list[float]] = {i: [] for i in range(len(items))}
        for (idx, _), p in zip(pair_map, probs):
            by_item[idx].append(float(p))

        results = []
        for idx, it in enumerate(items):
            s_probs = by_item[idx] or [0.0]
            min_prob = float(min(s_probs))
            mean_prob = float(np.mean(s_probs))
            doc_tok_n = len(self.tokenizer.encode(str(it["document"]), add_special_tokens=False))
            results.append({
                "id": it["id"],
                "min_sentence_support_prob": round(min_prob, 6),
                "mean_sentence_support_prob": round(mean_prob, 6),
                "sentence_probs": [round(x, 6) for x in s_probs],
                "premise_deberta_tokens": doc_tok_n,
                "accept_050": bool(min_prob >= 0.50),
            })
        return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    scorer = MiniCheckScorer(batch_size=args.batch_size, device_override=args.device)
    if args.smoke:
        demo = [
            {
                "id": "pos",
                "document": "Authoritative target scope: dataset SciFact, split test, query panel ABCD (15 queries), metric nDCG@10.\nTarget panel record: On SciFact test split query panel ABCD (15 queries), BM25 achieved 0.666 nDCG@10, BM25 + RM3 achieved 0.671 nDCG@10 (BM25 + RM3 outperformed BM25 by +0.005 or +0.8%).",
                "passage": "On SciFact test panel ABCD (15 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 improved this to 0.671.",
            },
            {
                "id": "neg_swap",
                "document": "Authoritative target scope: dataset SciFact, split test, query panel ABCD (15 queries), metric nDCG@10.\nTarget panel record: On SciFact test split query panel ABCD (15 queries), BM25 achieved 0.666 nDCG@10, BM25 + RM3 achieved 0.671 nDCG@10.\nNon-target distractor record: On SciFact test split query panel WXYZ (15 queries), BM25 achieved 0.710 nDCG@10.",
                "passage": "On SciFact test panel ABCD (15 queries), BM25 achieved 0.710 nDCG@10 and BM25 + RM3 achieved 0.671.",
            },
        ]
        out = scorer.score_pairs(demo)
        print(json.dumps(out, indent=2))
        return

    if args.input is None or args.output is None:
        raise SystemExit("--input and --output required unless --smoke is passed")
    items = json.loads(args.input.read_text(encoding="utf-8"))
    res = scorer.score_pairs(items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Scored {len(res)} passages with {CKPT} -> {args.output}")


if __name__ == "__main__":
    main()
