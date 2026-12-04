"""Default parameters of the reproduction, taken from the specification (section c).

The values here are the argparse defaults of `run.py` and the stage scripts.
"""
from __future__ import annotations

# Main model and the models of the scale check and of the anchor to the replication.
MAIN_MODEL = "Qwen/Qwen2.5-1.5B"
MODELS = {
    "Qwen/Qwen2.5-1.5B": dict(n_layers=28, n_heads=12, n_kv_heads=2, d_model=1536),
    "Qwen/Qwen2.5-7B": dict(n_layers=28, n_heads=28, n_kv_heads=4, d_model=3584),
    # Not cached. The shape is unverified until its config.json is read.
    "Qwen/Qwen3-1.7B-Base": dict(n_layers=28, n_heads=16, n_kv_heads=8, d_model=2048),
}

# Line widths k = 20, 30, ..., 150 (14 widths). The paper uses k = 15, 20, ..., 150; the exact set
# of the paper is unverified (specification, open question 6).
WIDTHS = list(range(20, 151, 10))
BEHAVIOR_WIDTHS = list(range(20, 141, 20))
MAX_COUNT = 150

DOCS_PER_SET = 2000          # 1,000 fit and 1,000 evaluation documents per data seed
N_SETS = 1                   # data seeds. The specification asks for 3, at three times the cost
BEHAVIOR_DOCS = 200
MIN_LINES = 10               # at the widest width
MAX_SEQ_LEN = 1024

# Token subsamples stored per document. 28,000 wrapped documents (14 widths x 2,000) with 8 tokens
# each give about 2 x 10^5 tokens, the size of the disk estimate in the specification.
STORE_TOKENS_PER_DOC = 8
SWEEP_TOKENS_PER_DOC = 1

N_PCS = 6
RIDGE_ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
N_FOLDS = 5
N_NULL = 50
SEED = 1
