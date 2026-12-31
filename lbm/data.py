"""Corpus loading, fixed-width line wrapping, and per-token labels.

A document is a string without newlines. It is wrapped at line width k with
`textwrap.TextWrapper(width=k, break_long_words=False, break_on_hyphens=False)`, which places each
newline at the last word boundary at or before k characters (paper section 1.1). A document that
contains a word longer than k is dropped for that k.

Every token of a wrapped document receives the labels below. The character count i of a token is
the number of characters between the last newline that ends at or before the end of the token and
the end of the token, so that it includes the characters of the token itself (paper section 1.1,
replication function `make_forward_inputs_with_chars_since_nl`). A token that contains a newline
receives the count of the characters after its last newline, which is 0 for a token that ends in
a newline.

    count       character count i, -1 for special tokens
    width       line width k
    remaining   characters remaining k - i
    line        number of newlines before the end of the token
    next_kind   0 if the next token contains no newline, 1 if the next token is exactly "\\n",
                2 if the next token contains a newline together with other characters, -1 at the
                last token
    next_len    character length of the next token that is not exactly "\\n", -1 if none

A break point is a token with next_kind == 1. Tokens with next_kind == 2 are excluded from the
break-point metrics and counted separately.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Default location of the dataset in the Hugging Face hub cache.
WIKITEXT_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Salesforce--wikitext"

LABEL_KEYS = ("count", "width", "remaining", "line", "next_kind", "next_len")

# --------------------------------------------------------------------------- corpus

# The wikitext tokenisation separates hyphens, thousands separators, and decimal points of numbers
# with "@" markers (" @-@ ", " @,@ ", " @.@ "). Paper section 6 reports that "@@" and similar code
# delimiters lower the newline probability, so the markers are replaced by the plain character.
_AT_MARKERS = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")]
# Spaces that the wikitext tokenisation inserts before punctuation, after opening brackets, and
# inside quotes.
_DETOK = [(r" ([.,;:!?%)\]])", r"\1"), (r"([(\[]) ", r"\1"), (r" (n't|'s)\b", r"\1"),
          (r'" (.*?) "', r'"\1"')]


def detokenize_wikitext(text: str) -> str:
    """Undo the wikitext tokenisation: "@" markers, spaces before punctuation, and double spaces.

    The replacement list covers the common patterns and is not exhaustive. `count_at_markers`
    reports how many "@" characters remain.
    """
    for a, b in _AT_MARKERS:
        text = text.replace(a, b)
    for a, b in _DETOK:
        text = re.sub(a, b, text)
    return re.sub(r"\s+", " ", text).strip()


def count_at_markers(docs: list[str]) -> int:
    """Number of "@" characters left in a list of documents."""
    return sum(d.count("@") for d in docs)


def load_wikitext(split: str = "test", config: str = "wikitext-2-raw-v1",
                  root: Path = WIKITEXT_DIR, detokenize: bool = True) -> list[str]:
    """Articles of the cached `Salesforce/wikitext` parquet file, one string per article.

    Lines of the form " = Title = " start an article and are removed. Section headings
    (" = = Section = = ") are removed. The paragraphs of an article are joined with a single
    space, so that the document contains no newline. Only the files present in the local cache
    are read. Nothing is downloaded.
    """
    import pyarrow.parquet as pq

    files = sorted(root.glob(f"snapshots/*/{config}/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no cached wikitext file for {config}/{split} under {root}")
    lines = [s for f in files for s in pq.read_table(f).column("text").to_pylist()]
    articles, cur = [], []
    for s in lines:
        st = s.strip()
        if re.fullmatch(r"= [^=].*[^=] =", st):          # article title
            if cur:
                articles.append(" ".join(cur))
            cur = []
        elif st.startswith("="):                          # section heading
            continue
        elif st:
            cur.append(st)
    if cur:
        articles.append(" ".join(cur))
    return [detokenize_wikitext(a) if detokenize else a for a in articles]


def load_text_file(path: str | Path) -> list[str]:
    """Documents of a local UTF-8 text file. Documents are separated by one or more blank lines.

    Newlines inside a document are replaced by spaces, and runs of whitespace are collapsed.
    """
    raw = Path(path).read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", raw)
    return [re.sub(r"\s+", " ", b).strip() for b in blocks if b.strip()]


def load_fineweb(n_docs: int, min_chars: int, name: str = "sample-10BT"):
    """Stream documents of `HuggingFaceFW/fineweb` that contain no newline.

    Requires network access and the `datasets` package. Not exercised by the tests. The filter
    follows the replication: no newline and more than `min_chars` characters.
    """
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb", name=name, split="train", streaming=True)
    out = []
    for ex in ds:
        t = ex["text"]
        if "\n" not in t and len(t) > min_chars:
            out.append(t)
            if len(out) >= n_docs:
                break
    return out


LOCAL_FINEWEB = Path(__file__).resolve().parents[1] / "data" / "fineweb" / "sample" / "10BT" / "000_00000.parquet"


def load_fineweb_parquet(path: Path, n_docs: int, min_chars: int) -> list[str]:
    """Documents of a local FineWeb parquet shard with the filter of `load_fineweb`, in file order."""
    import pyarrow.parquet as pq

    out = []
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=4096):
        for t in batch.column(0).to_pylist():
            if "\n" not in t and len(t) > min_chars:
                out.append(t)
                if len(out) >= n_docs:
                    return out
    return out


def load_corpus(source: str) -> list[str]:
    """Documents from `source`: "wikitext", "fineweb:<n_docs>", or the path of a text file.
    FineWeb is read from the local shard data/fineweb/sample/10BT/000_00000.parquet when it
    exists, and streamed from the Hugging Face Hub otherwise."""
    if source == "wikitext":
        return load_wikitext()
    if source.startswith("fineweb"):
        n = int(source.split(":")[1]) if ":" in source else 10_000
        if LOCAL_FINEWEB.exists():
            return load_fineweb_parquet(LOCAL_FINEWEB, n, min_chars=1500)
        return load_fineweb(n, min_chars=1500)
    return load_text_file(source)


# --------------------------------------------------------------------------- wrapping

def wrap(doc: str, width: int) -> str | None:
    """Wrap a document at `width`, or return None if it contains a word longer than `width`."""
    if any(len(w) > width for w in doc.split()):
        return None
    w = textwrap.TextWrapper(width=width, break_long_words=False, break_on_hyphens=False)
    return "\n".join(w.wrap(doc))


def filter_documents(docs: list[str], max_width: int, min_lines: int) -> list[str]:
    """Documents that wrap to at least `min_lines` lines at `max_width`."""
    out = []
    for d in docs:
        w = wrap(d, max_width)
        if w is not None and w.count("\n") + 1 >= min_lines:
            out.append(d)
    return out


# --------------------------------------------------------------------------- labels

def char_counts(text: str, ends: list[int]) -> np.ndarray:
    """Character count i for tokens that end at the given character offsets.

    i = end - (position of the last newline before `end`) - 1. Computing the count from the end
    offset alone keeps it independent of how a tokenizer trims leading spaces from its offsets.
    """
    return np.array([e - (text.rfind("\n", 0, e) + 1) for e in ends], dtype=np.int32)


@dataclass
class Tokenized:
    """One wrapped document after tokenisation, with one label array per key of `LABEL_KEYS`."""

    text: str
    input_ids: np.ndarray
    labels: dict[str, np.ndarray] = field(default_factory=dict)


def label_document(text: str, width: int, tokenizer, max_len: int) -> Tokenized:
    """Tokenise a wrapped document and compute the per-token labels (see the module docstring).

    The tokenizer must be a fast Hugging Face tokenizer, because the labels use its offset
    mapping. Special tokens added by the tokenizer get count -1.
    """
    enc = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_len,
                    return_offsets_mapping=True, return_special_tokens_mask=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    offs = enc["offset_mapping"]
    special = np.asarray(enc["special_tokens_mask"], dtype=bool)
    T = len(ids)
    # Spans come from consecutive end offsets: the text of token t is text[end_{t-1}:end_t], which
    # includes the leading space that some tokenizers trim from the reported start offset.
    ends = [e for (_, e) in offs]
    starts, prev = [], 0
    for t in range(T):
        starts.append(prev if not special[t] else ends[t])
        if not special[t]:
            prev = ends[t]
    pieces = [text[s:e] for s, e in zip(starts, ends)]

    count = char_counts(text, ends)
    count[special] = -1
    line = np.array([text.count("\n", 0, e) for e in ends], dtype=np.int32)
    kind = np.full(T, -1, dtype=np.int8)
    nlen = np.full(T, -1, dtype=np.int32)
    for t in range(T - 1):
        p = pieces[t + 1]
        kind[t] = 0 if "\n" not in p else (1 if p == "\n" else 2)
        for u in range(t + 1, T):
            if pieces[u] != "\n" and not special[u]:
                nlen[t] = len(pieces[u])
                break
    labels = dict(count=count, width=np.full(T, width, dtype=np.int32),
                  remaining=(width - count).astype(np.int32), line=line, next_kind=kind,
                  next_len=nlen)
    return Tokenized(text=text, input_ids=ids, labels=labels)


def newline_audit(tok_docs: list[Tokenized]) -> dict:
    """Number of newline positions where "\\n" is a token on its own and where it is merged."""
    pure = sum(int((d.labels["next_kind"] == 1).sum()) for d in tok_docs)
    merged = sum(int((d.labels["next_kind"] == 2).sum()) for d in tok_docs)
    return {"pure": pure, "merged": merged,
            "fraction_pure": pure / max(pure + merged, 1)}


# --------------------------------------------------------------------------- splits

def assign_splits(n_docs: int, docs_per_set: int, n_sets: int, seed: int) -> dict[int, tuple[int, str]]:
    """Assign document indices to disjoint data seeds, each split in half into fit and eval.

    Returns {doc_index: (set_id, "fit" | "eval")}. Documents beyond n_sets * docs_per_set are
    unused. The same document keeps its assignment at every width, so that cross-validation can
    group by document across widths.
    """
    need = docs_per_set * n_sets
    if n_docs < need:
        raise ValueError(f"{n_docs} documents available, {need} needed")
    order = np.random.default_rng(seed).permutation(n_docs)[:need]
    out = {}
    for s in range(n_sets):
        block = order[s * docs_per_set:(s + 1) * docs_per_set]
        half = docs_per_set // 2
        for j, d in enumerate(block):
            out[int(d)] = (s, "fit" if j < half else "eval")
    return out


def flatten(tok_docs: list[Tokenized], doc_ids: list[int]) -> dict[str, np.ndarray]:
    """Concatenate tokenised documents into flat per-token arrays plus document offsets."""
    out = {k: np.concatenate([d.labels[k] for d in tok_docs]) for k in LABEL_KEYS}
    out["input_ids"] = np.concatenate([d.input_ids for d in tok_docs])
    out["doc"] = np.concatenate([np.full(len(d.input_ids), i, dtype=np.int32)
                                 for d, i in zip(tok_docs, doc_ids)])
    out["pos"] = np.concatenate([np.arange(len(d.input_ids), dtype=np.int32) for d in tok_docs])
    out["doc_offsets"] = np.cumsum([0] + [len(d.input_ids) for d in tok_docs]).astype(np.int64)
    out["doc_ids"] = np.asarray(doc_ids, dtype=np.int32)
    return out


def unflatten(arrs: dict[str, np.ndarray], j: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Input ids and labels of the j-th document of a flat table written by `flatten`."""
    a, b = arrs["doc_offsets"][j], arrs["doc_offsets"][j + 1]
    return arrs["input_ids"][a:b], {k: arrs[k][a:b] for k in LABEL_KEYS}
