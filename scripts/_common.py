"""Arguments and paths shared by the stage scripts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lbm import config as C  # noqa: E402


def slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower()


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=C.MAIN_MODEL, help="Hugging Face repo id, read from the local cache")
    p.add_argument("--widths", type=int, nargs="+", default=C.WIDTHS)
    p.add_argument("--data-dir", type=Path, default=None,
                   help="wrapped and labelled documents (default data/<model>)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="activations and results (default results/<model>)")
    p.add_argument("--seed", type=int, default=C.SEED)


def resolve(args) -> None:
    """Fill the default directories, which depend on the model."""
    if args.data_dir is None:
        args.data_dir = ROOT / "data" / slug(args.model)
    if args.out_dir is None:
        args.out_dir = ROOT / "results" / slug(args.model)


def load_table(data_dir: Path, width: int, prefix: str = "k") -> dict:
    z = np.load(data_dir / f"{prefix}{width}.npz")
    return {k: z[k] for k in z.files}


def load_splits(data_dir: Path) -> dict[int, tuple[int, str]]:
    raw = json.loads((data_dir / "splits.json").read_text())
    return {int(k): (v[0], v[1]) for k, v in raw.items()}


def save_json(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=conv))
