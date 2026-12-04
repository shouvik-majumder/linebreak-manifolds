"""Single entry point for the stages of the reproduction.

    python run.py --stage dataset --model Qwen/Qwen2.5-1.5B
    python run.py --stage all

Stages: dataset (CPU), collect (GPU), manifold (CPU), intervene (GPU), heads (GPU), figures (CPU).
Arguments after --stage and --model are passed to the stage script. With --stage all, only the
shared arguments are accepted and every stage runs with its defaults.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

STAGES = {"dataset": "01_dataset", "collect": "02_collect", "manifold": "03_manifold",
          "intervene": "04_interventions", "heads": "05_heads", "figures": "06_figures"}


def load_stage(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{STAGES[name]}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> None:
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--stage", choices=list(STAGES) + ["all"], required=True)
    top.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    args, rest = top.parse_known_args(argv)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for s in stages:
        mod = load_stage(s)
        p = argparse.ArgumentParser(prog=f"run.py --stage {s}")
        mod.add_args(p)
        mod.main(p.parse_args(["--model", args.model] + rest))


if __name__ == "__main__":
    main()
