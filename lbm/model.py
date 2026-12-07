"""Model loading and forward hooks on Hugging Face decoder models.

Two hook points are used.

    block l     output of decoder block l, which equals `hidden_states[l + 1]` of the Hugging Face
                output and the replication's activation for layer l
    heads l     input of the output projection `o_proj` of the attention of block l, shape
                [batch, seq, n_heads * head_dim]. Slice h * head_dim : (h + 1) * head_dim is the
                output of head h before the output projection

Edits are functions of the hooked tensor that return a tensor of the same shape. A context manager
installs a dictionary {layer: fn} of edits and removes it on exit.

Two functions shorten repeated forward passes that differ only by an edit.

    run_suffix      runs blocks start ... L - 1, the final norm, and the unembedding on a given
                    input of block `start`, so that an edit at block l >= start is evaluated
                    without recomputing blocks 0 ... start - 1. The loop follows the decoder loop
                    of `Qwen2Model.forward` and `Qwen3Model.forward` in Hugging Face transformers
                    5.x (rotary embeddings from `rotary_emb`, masks from `create_causal_mask`)
    prefix_cache    the key-value cache of a prompt without its last tokens, repeated over a
                    batch, so that edits of the last tokens are evaluated by a forward pass over
                    those tokens only

Plain forward hooks are used instead of TransformerLens because the specification lists Qwen3 and
Qwen3.5 models, whose support in the installed TransformerLens version was not checked, and
because the same hooks then apply to every model.
"""
from __future__ import annotations

import contextlib
from typing import Callable

import torch

Edit = Callable[[torch.Tensor], torch.Tensor]


def load(model_id: str, device: str = "cuda", dtype: str = "bfloat16", attn: str = "sdpa"):
    """Load a causal language model and its tokenizer from the local Hugging Face cache.

    `attn="eager"` is required when attention weights are read (heads.attention_to_newline),
    because SDPA and FlashAttention do not return them.
    """
    import transformers

    td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    tok = transformers.AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, dtype=td, attn_implementation=attn, local_files_only=True).to(device).eval()
    return model, tok


def decoder_layers(model) -> list:
    """The list of decoder blocks: `model.model.layers` (Llama, Qwen, Gemma) or `model.transformer.h` (GPT-2)."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return list(inner.layers)
    return list(model.transformer.h)


class Hooks:
    """Capture and edit block outputs and per-head outputs of a decoder model.

    `capture_blocks` and `capture_heads` name the layers whose tensors are stored in `self.blocks`
    and `self.heads` after each forward pass. Edits installed with `edit_blocks` or `edit_heads`
    are applied before capture.
    """

    def __init__(self, model, capture_blocks=(), capture_heads=()):
        self.layers = decoder_layers(model)
        self.capture_blocks, self.capture_heads = set(capture_blocks), set(capture_heads)
        self.blocks: dict[int, torch.Tensor] = {}
        self.heads: dict[int, torch.Tensor] = {}
        self._block_fn: dict[int, Edit] = {}
        self._head_fn: dict[int, Edit] = {}
        self._handles = []
        for i, blk in enumerate(self.layers):
            self._handles.append(blk.register_forward_hook(self._block_hook(i)))
            o_proj = getattr(getattr(blk, "self_attn", None), "o_proj", None)
            if o_proj is not None:
                self._handles.append(o_proj.register_forward_pre_hook(self._head_hook(i)))

    def _block_hook(self, i):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            fn = self._block_fn.get(i)
            if fn is not None:
                h = fn(h)
            if i in self.capture_blocks:
                self.blocks[i] = h.detach()
            if fn is None:
                return None
            return h if torch.is_tensor(output) else (h,) + tuple(output[1:])
        return hook

    def _head_hook(self, i):
        def hook(module, args):
            z = args[0]
            fn = self._head_fn.get(i)
            if fn is not None:
                z = fn(z)
            if i in self.capture_heads:
                self.heads[i] = z.detach()
            return None if fn is None else (z,) + tuple(args[1:])
        return hook

    @contextlib.contextmanager
    def edit_blocks(self, fns: dict[int, Edit]):
        """Apply {layer: fn} to block outputs inside the context."""
        old = dict(self._block_fn)
        self._block_fn.update(fns)
        try:
            yield
        finally:
            self._block_fn = old

    @contextlib.contextmanager
    def edit_heads(self, fns: dict[int, Edit]):
        """Apply {layer: fn} to the concatenated head outputs (input of o_proj) inside the context."""
        old = dict(self._head_fn)
        self._head_fn.update(fns)
        try:
            yield
        finally:
            self._head_fn = old

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def _layer_types(inner) -> list[str]:
    n = len(inner.layers)
    types = getattr(inner.config, "layer_types", None)
    return list(types) if types is not None else ["full_attention"] * n


@torch.no_grad()
def run_suffix(model, h: torch.Tensor, start: int, unembed: bool = True) -> torch.Tensor:
    """Logits of the model when the input of block `start` is h [batch, seq, d].

    With `unembed` False, returns the output of the final norm instead of the logits, so that the
    caller can unembed one sequence at a time and keep memory at one [seq, vocab] matrix.

    `start` = 0 with h the token embeddings reproduces the full forward pass. Sequences in the
    batch must have the same length without padding. Hooks of `Hooks` on blocks start ... L - 1
    fire as in a full forward pass. Supported for Qwen2, Qwen3, and Llama models of transformers
    5.x, which share the decoder loop.
    """
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    inner = model.model
    pos = torch.arange(h.shape[1], device=h.device)[None]
    mk = dict(config=inner.config, inputs_embeds=h, attention_mask=None, past_key_values=None,
              position_ids=pos)
    types = _layer_types(inner)
    masks = {"full_attention": create_causal_mask(**mk)}
    if "sliding_attention" in types:
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mk)
    pe = inner.rotary_emb(h, pos)
    for i in range(start, len(inner.layers)):
        out = inner.layers[i](h, attention_mask=masks[types[i]], position_embeddings=pe,
                              position_ids=pos, use_cache=False)
        h = out if torch.is_tensor(out) else out[0]
    h = inner.norm(h)
    return model.lm_head(h) if unembed else h


@torch.no_grad()
def token_nll(model, hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of ids[1:] from final-norm outputs hidden [seq, d], in float32."""
    lg = model.lm_head(hidden[:-1]).float()
    return torch.logsumexp(lg, -1) - lg.gather(1, ids[1:, None])[:, 0]


@torch.no_grad()
def prefix_cache(model, prefix_ids: torch.Tensor, batch: int):
    """Key-value cache of `prefix_ids` [1, T0], repeated `batch` times along the batch dimension.

    A forward pass with `past_key_values` set to the returned cache and `input_ids` [batch, m]
    computes positions T0 ... T0 + m - 1 and appends to the cache, so that every call needs a
    fresh copy (`copy.deepcopy`).
    """
    out = model(input_ids=prefix_ids, use_cache=True)
    cache = out.past_key_values
    cache.batch_repeat_interleave(batch)
    return cache


def newline_token_ids(tokenizer) -> tuple[int, list[int]]:
    """The id of the token that decodes to exactly "\\n", and the ids of every token containing "\\n".

    The second list follows `get_newline_mask` of the replication, which counts the probability
    mass of all tokens whose decoded string contains a newline.
    """
    pure = tokenizer.encode("\n", add_special_tokens=False)
    if len(pure) != 1:
        raise ValueError("the tokenizer has no single newline token")
    N = len(tokenizer)
    dec = tokenizer.batch_decode([[i] for i in range(N)], skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
    return pure[0], [i for i, s in enumerate(dec) if "\n" in s]
