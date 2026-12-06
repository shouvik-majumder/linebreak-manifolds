"""Stage dataset: wrap the corpus at every line width and label every token. CPU only.

Writes, under the data directory:
    k<width>.npz            flat token table of the main documents at one width (data.flatten)
    behavior_k<width>.npz   flat token table of the behaviour set (specification, M1)
    splits.json             {document index: [data seed, "fit" | "eval"]}
    audit.json              corpus size, remaining "@" characters, newline tokenisation audit
"""
from __future__ import annotations

import argparse

import numpy as np

import _common as K
from lbm import config as C
from lbm import data as D


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    p.add_argument("--corpus", default="fineweb:10000",
                   help='"fineweb:<n_docs>" (local shard if present, else the Hub), "wikitext" (cached fallback), or a text file')
    p.add_argument("--docs-per-set", type=int, default=C.DOCS_PER_SET)
    p.add_argument("--n-sets", type=int, default=C.N_SETS)
    p.add_argument("--behavior-docs", type=int, default=C.BEHAVIOR_DOCS)
    p.add_argument("--behavior-widths", type=int, nargs="+", default=C.BEHAVIOR_WIDTHS)
    p.add_argument("--min-lines", type=int, default=C.MIN_LINES)
    p.add_argument("--max-seq-len", type=int, default=C.MAX_SEQ_LEN)
    p.add_argument("--tokenizer", default=None, help="tokenizer repo id (default: --model)")


def main(args) -> None:
    import transformers

    K.resolve(args)
    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer or args.model, local_files_only=True)
    docs = D.load_corpus(args.corpus)
    docs = D.filter_documents(docs, max(args.widths), args.min_lines)
    n_main = min(len(docs), args.docs_per_set * args.n_sets)
    if n_main < args.docs_per_set * args.n_sets:
        print(f"only {len(docs)} documents pass the filter. Using {n_main} with a proportional split.")
        splits = D.assign_splits(len(docs), n_main - n_main % 2, 1, args.seed)
    else:
        splits = D.assign_splits(len(docs), args.docs_per_set, args.n_sets, args.seed)
    main_ids = sorted(splits)
    rest = [i for i in range(len(docs)) if i not in splits]
    beh_ids = rest[:args.behavior_docs] if rest else main_ids[:args.behavior_docs]

    args.data_dir.mkdir(parents=True, exist_ok=True)
    audit = {"n_docs_after_filter": len(docs), "n_main": len(main_ids), "n_behavior": len(beh_ids),
             "at_characters": D.count_at_markers([docs[i] for i in main_ids]), "widths": {}}
    for prefix, ids, widths in (("k", main_ids, args.widths), ("behavior_k", beh_ids, args.behavior_widths)):
        for k in widths:
            toks, kept = [], []
            for i in ids:
                w = D.wrap(docs[i], k)
                if w is None:
                    continue
                toks.append(D.label_document(w, k, tok, args.max_seq_len))
                kept.append(i)
            np.savez_compressed(args.data_dir / f"{prefix}{k}.npz", **D.flatten(toks, kept))
            audit["widths"][f"{prefix}{k}"] = {"n_docs": len(kept), **D.newline_audit(toks)}
            print(prefix, k, len(kept), "documents")
    K.save_json({str(i): list(v) for i, v in splits.items()}, args.data_dir / "splits.json")
    K.save_json(audit, args.data_dir / "audit.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
