"""Wrapping, per-token labels, and token-to-character alignment with the cached GPT-2 tokenizer."""
import numpy as np
import pytest

from lbm import data as D

TEXT = ("The committee met on Tuesday to review the budget for the coming year, and the members "
        "agreed that the aluminum plant would need a new roof before the winter storms arrived "
        "in the valley. Several speakers asked whether the repairs could wait until spring.")


@pytest.fixture(scope="module")
def gpt2():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 tokenizer not in the local cache")


@pytest.mark.parametrize("k", [20, 30, 45, 80])
def test_wrap_respects_width(k):
    w = D.wrap(TEXT, k)
    lines = w.split("\n")
    assert all(len(l) <= k for l in lines)
    assert " ".join(lines) == TEXT
    # each line is maximal: the next word would not fit
    for a, b in zip(lines[:-1], lines[1:]):
        assert len(a) + 1 + len(b.split(" ")[0]) > k


def test_wrap_drops_long_words():
    assert D.wrap("a b " + "x" * 25 + " c", 20) is None


def test_char_counts_reset_at_newlines():
    text = "ab cd\nefg h\nij"
    ends = list(range(1, len(text) + 1))           # one character per token
    c = D.char_counts(text, ends)
    assert c.tolist() == [1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2]


@pytest.mark.parametrize("k", [20, 40, 70])
def test_labels_gpt2(gpt2, k):
    text = D.wrap(TEXT, k)
    tdoc = D.label_document(text, k, gpt2, max_len=1024)
    lab, ids = tdoc.labels, tdoc.input_ids
    pieces = [gpt2.decode([int(i)]) for i in ids]
    assert "".join(pieces) == text                  # tokens tile the text
    # count from decoded pieces: characters since the last newline, including the token
    run, expect = 0, []
    for p in pieces:
        run = len(p) - p.rfind("\n") - 1 if "\n" in p else run + len(p)
        expect.append(run)
    assert lab["count"].tolist() == expect
    assert lab["count"].max() <= k
    assert (lab["remaining"] == k - lab["count"]).all()
    # the count is 0 exactly at newline tokens, and the line index increases after them
    is_nl = np.array([p == "\n" for p in pieces])
    assert (lab["count"][is_nl] == 0).all()
    assert lab["line"][-1] == text.count("\n")
    # break points: the next token is exactly a newline
    assert (np.flatnonzero(lab["next_kind"] == 1) + 1).tolist() == np.flatnonzero(is_nl).tolist()
    # at a break point the count plus the next word and a space exceeds the width
    for t in np.flatnonzero(lab["next_kind"] == 1):
        nxt_word = text[len("".join(pieces[:t + 2])):].split()[0]
        assert lab["count"][t] + 1 + len(nxt_word) > k


def test_flatten_roundtrip(gpt2):
    docs = [D.label_document(D.wrap(TEXT, k), k, gpt2, 1024) for k in (30, 50)]
    flat = D.flatten(docs, [7, 9])
    ids, lab = D.unflatten(flat, 1)
    assert (ids == docs[1].input_ids).all()
    assert (lab["count"] == docs[1].labels["count"]).all()
    assert set(flat["doc"].tolist()) == {7, 9}


def test_assign_splits_disjoint():
    s = D.assign_splits(100, 20, 3, seed=0)
    assert len(s) == 60
    for set_id in range(3):
        fit = [d for d, v in s.items() if v == (set_id, "fit")]
        ev = [d for d, v in s.items() if v == (set_id, "eval")]
        assert len(fit) == len(ev) == 10


def test_detokenize_wikitext_markers():
    raw = "The 1 @,@ 000 @-@ year old bridge is 3 @.@ 5 km long , and it ( mostly ) stands ."
    out = D.detokenize_wikitext(raw)
    assert "@" not in out
    assert out == "The 1,000-year old bridge is 3.5 km long, and it (mostly) stands."


def test_load_wikitext_cache():
    if not list(D.WIKITEXT_DIR.glob("snapshots/*/wikitext-2-raw-v1/test-*.parquet")):
        pytest.skip("wikitext not in the local cache")
    arts = D.load_wikitext()
    assert len(arts) > 10
    assert all("\n" not in a for a in arts)
    assert D.count_at_markers(arts) < 0.001 * sum(len(a) for a in arts)
