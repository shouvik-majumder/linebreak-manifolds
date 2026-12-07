"""End-to-end run of the collect, manifold, intervene, and heads stages on a tiny random-init Qwen3
model with the cached GPT-2 tokenizer, on the CPU. The test checks that each stage runs and that
its outputs have the properties stated in the stage docstrings."""
import json

import numpy as np
import pytest
import torch

from lbm import data as D

WIDTHS = [20, 30]
WORDS = ("the of and to in a is that for on with as was by at an be this from or which are "
         "river stone garden window letter market winter summer morning evening silver").split()


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 tokenizer not in the local cache")
    root = tmp_path_factory.mktemp("run")
    data_dir, out_dir = root / "data", root / "results"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    docs = [" ".join(rng.choice(WORDS, size=90)) for _ in range(8)]
    splits = D.assign_splits(len(docs), 8, 1, 0)
    for k in WIDTHS:
        toks = [D.label_document(D.wrap(d, k), k, tok, 256) for d in docs]
        np.savez_compressed(data_dir / f"k{k}.npz", **D.flatten(toks, list(range(len(docs)))))
    (data_dir / "splits.json").write_text(json.dumps({str(i): list(v) for i, v in splits.items()}))

    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, max_position_embeddings=512)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).float().eval()
    return tok, model, data_dir, out_dir


def stage(name, argv):
    import run
    mod = run.load_stage(name)
    import argparse
    p = argparse.ArgumentParser()
    mod.add_args(p)
    return mod, p.parse_args(argv)


@pytest.fixture(scope="module")
def collected(setup):
    from lbm.collect import collect_width

    tok, model, data_dir, out_dir = setup
    stage("collect", [])                                  # run.load_stage puts scripts/ on sys.path
    import _common as K
    sp = K.load_splits(data_dir)
    for k in WIDTHS:
        collect_width(model, tok, K.load_table(data_dir, k), sp, out_dir / f"k{k}", [1],
                      batch_size=4, sweep_per_doc=8, store_per_doc=8, seed=0)
    return setup


def common(data_dir, out_dir):
    return ["--model", "tiny", "--widths", *map(str, WIDTHS), "--data-dir", str(data_dir),
            "--out-dir", str(out_dir)]


def test_collect_excludes_first_token(collected):
    import _common as K
    tok, model, data_dir, out_dir = collected
    for k in WIDTHS:
        tab = K.load_table(data_dir, k)
        for kind in ("sweep", "store"):
            idx = np.load(out_dir / f"k{k}" / f"{kind}_index.npy")
            assert (tab["pos"][idx] > 0).all()
        z = np.load(out_dir / f"k{k}" / "sums.npz")
        n_docs = len(tab["doc_ids"])
        ok = (tab["count"] >= 0) & (tab["pos"] > 0)
        assert z["nums"].sum() == ok.sum()
        assert z["head_nums"].sum() == ok.sum()
        assert ok.sum() == (tab["count"] >= 0).sum() - n_docs


def test_manifold_stage(collected, monkeypatch):
    tok, model, data_dir, out_dir = collected
    mod, args = stage("manifold", common(data_dir, out_dir) + ["--n-null", "5", "--angle-widths", "20", "30"])
    import lbm.config as C
    monkeypatch.setattr(C, "N_FOLDS", 2)
    mod.main(args)
    man = json.loads((out_dir / "manifold" / "manifold.json").read_text())
    row = man[f"L{man['best_layer']}"]
    n = row["ring_max_offset"]
    assert n < 30 - 1                                     # offsets with few pairs are excluded
    assert "p_rise" in row["null_gaussian"] and "rise_above" in row["null_monotone"]


def test_intervene_stage(collected, monkeypatch):
    tok, model, data_dir, out_dir = collected
    import lbm.model as Mm
    monkeypatch.setattr(Mm, "load", lambda *a, **k: (model, tok))
    (out_dir / "manifold").mkdir(exist_ok=True)
    sweep = [{"layer": l, "ridge_r2": float(l == 1)} for l in range(4)]
    (out_dir / "manifold" / "sweep.json").write_text(json.dumps(sweep))
    mod, args = stage("intervene", common(data_dir, out_dir) + [
        "--ks", "2", "--n-null", "3", "--eval-docs", "2", "--batch-size", "2", "--n-prompts", "4",
        "--shift-max", "28", "--shift-step", "4", "--patch-batch", "5", "--rotation"])
    mod.main(args)
    abl = json.loads((out_dir / "interventions" / "ablation.json").read_text())
    assert len(abl["k2"]["random"]) == 3 and np.isfinite(abl["k2"]["count_pcs"]).all()
    pat = json.loads((out_dir / "interventions" / "patching.json").read_text())
    shifts = np.array(pat["shifts"])
    for row in pat["prompts"]:
        p = np.array(row["rank6"]["p"], dtype=float)
        # target counts above 30 have no tokens at widths 20 and 30, so those shifts are skipped
        assert np.isnan(p[row["count"] + shifts > 30]).all()
        assert np.isfinite(p[shifts == 0]).all() and row["rank6"]["n_shifts"] >= 3
        # the control is matched in norm to the rank-6 patch
        assert np.isclose(row["control"]["displacement"], row["rank6"]["displacement"], rtol=1e-3)
    assert set(pat["summary"]) == {"rank6", "full", "control", "rotation"}


def test_heads_stage(collected, monkeypatch):
    tok, model, data_dir, out_dir = collected
    import lbm.model as Mm
    monkeypatch.setattr(Mm, "load", lambda *a, **k: (model, tok))
    mod, args = stage("heads", common(data_dir, out_dir) + [
        "--attn-docs", "2", "--ablate-docs", "2", "--n-null", "3", "--batch-size", "2",
        "--max-layers", "2", "--min-frac-positive", "0", "--min-spearman", "-1",
        "--min-gap-fraction", "-10"])
    mod.main(args)
    tw = json.loads((out_dir / "heads" / "qk_twist.json").read_text())
    assert tw["head_norm_gains"] is True
    abl = json.loads((out_dir / "heads" / "head_ablation.json").read_text())
    assert len(abl["ablated_layers"]) == 2
    for l in abl["ablated_layers"]:
        r = abl["candidates"][f"L{l}"]
        assert len(r["null"]) == 3 and np.isfinite(r["drop_break"])


def test_figures_stage(collected):
    tok, model, data_dir, out_dir = collected
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    (fig_dir / "qk_L99_H99.png").write_bytes(b"")         # figure of a head from an earlier run
    sweep = [{"layer": l, "ridge_r2": 0.5, "ols_in_sample_r2": 0.6} for l in range(4)]
    (out_dir / "manifold" / "sweep.json").write_text(json.dumps(sweep))
    mod, args = stage("figures", common(data_dir, out_dir) + ["--behavior-widths", "20"])
    mod.main(args)
    tw = json.loads((out_dir / "heads" / "qk_twist.json").read_text())
    top = sorted([k for k in tw if k.endswith("_rope")], key=lambda k: -tw[k]["max"])[:6]
    expected = {f"qk_{k[:-len('_rope')]}.png" for k in top}
    assert {p.name for p in fig_dir.glob("qk_L*_H*.png")} == expected
