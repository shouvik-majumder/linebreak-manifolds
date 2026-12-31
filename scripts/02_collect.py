"""Stage collect: forward passes over every width, with running sums and token subsamples. GPU.

Writes results/<model>/k<width>/ (see lbm.collect.collect_width) for the main documents and
results/<model>/behavior_k<width>/ for the behaviour set. The count statistics exclude the
first token of each document (`lbm.collect.count_mask`).
"""
from __future__ import annotations

import argparse

import _common as K
from lbm import config as C


def add_args(p: argparse.ArgumentParser) -> None:
    K.add_common(p)
    # Layers 1 and 2 are the layers of the paper's probe and PCA, 5 is the best layer of the
    # replication for Qwen3-8B, and 25 lies at about 90% of the depth, where the paper analyses
    # the break decision.
    p.add_argument("--store-layers", type=int, nargs="+", default=[1, 2, 5, 25])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--sweep-per-doc", type=int, default=C.SWEEP_TOKENS_PER_DOC)
    p.add_argument("--store-per-doc", type=int, default=C.STORE_TOKENS_PER_DOC)
    p.add_argument("--behavior-widths", type=int, nargs="+", default=C.BEHAVIOR_WIDTHS)
    p.add_argument("--dtype", default="bfloat16")


def main(args) -> None:
    from lbm.collect import collect_width
    from lbm.model import load

    K.resolve(args)
    model, tok = load(args.model, dtype=args.dtype)
    splits = K.load_splits(args.data_dir)
    for k in args.widths:
        collect_width(model, tok, K.load_table(args.data_dir, k), splits, args.out_dir / f"k{k}",
                      args.store_layers, args.batch_size, args.sweep_per_doc, args.store_per_doc,
                      C.MAX_COUNT, args.seed)
        print("collected", k)
    for k in args.behavior_widths:
        collect_width(model, tok, K.load_table(args.data_dir, k, "behavior_k"), {},
                      args.out_dir / f"behavior_k{k}", [], args.batch_size, 0, 0, C.MAX_COUNT, args.seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_args(ap)
    main(ap.parse_args())
