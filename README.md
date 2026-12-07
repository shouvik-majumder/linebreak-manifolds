# linebreak-manifolds

This repository is a reproduction, on small open-weight models, of the line-breaking analysis in

> W. Gurnee, E. Ameisen, I. Kauvar, J. Tarng, A. Pearce, C. Olah, and J. Batson. *When Models
> Manipulate Manifolds: The Geometry of a Counting Task.* Transformer Circuits Thread, 2025.
> arXiv:2601.04480. https://transformer-circuits.pub/2025/linebreaks/index.html

The original analysis used Claude 3.5 Haiku, whose weights are not public. The baseline for open models is the replication

> V. Sinii and N. Balagansky. *Chasing the Counting Manifold in Open LLMs.* Hugging Face Space
> t-tech/manifolds, 19 February 2026. Code: https://github.com/corl-team/counting_manifolds
> (Apache-2.0).

The code of this repository is a reimplementation. The label definition and the newline lookup
follow the replication's functions `make_forward_inputs_with_chars_since_nl` and
`get_newline_mask`, and the docstrings that use them name them. Geometry, null, and rotation
utilities are adapted from the author's repository `circular-features` (MIT).
Each adapted function names its source.

No stage of the current pipeline has been run. The outputs in `results/qwen3-1.7b-base/` come from
a run of an earlier version (commit c2d7210) and are superseded (section "Results").

## Terms

| Term | Definition |
|---|---|
| line width k | The wrap parameter of a document: a newline is inserted at the last word boundary at or before k characters. |
| character count i | For a token, the number of characters since the last newline, including the characters of the token itself. |
| characters remaining | k − i for a token in a line of width k. |
| break point | A token whose next token in the wrapped document is exactly "\n". |
| count manifold | The curve traced by the per-count mean residual vectors μ_i, i = 1 … 150, at one layer. |
| ringing | Oscillation of cos(μ_i, μ_j) as a function of the offset i − j, so that the similarity falls below zero and rises again away from the diagonal. |
| offset profile | The mean of the cosine matrix of the centred means along each diagonal offset d, restricted to the offsets whose diagonal holds at least max(10, ⌈n/5⌉) pairs for n counts (offsets 0 … 120 at n = 150). |
| ringing index | The minimum of the offset profile, and the largest rise of the profile at offsets after that minimum. A profile rings when its minimum is negative and the rise is at least 0.1. |
| attention sink | A token that receives a large share of the attention of later tokens regardless of its content. In Qwen models the first token of a sequence is an attention sink, and its block output has a norm far above that of other tokens. |
| gap fraction | For a head with maximum QK cosine c_qk at a layer whose residual-stream maximum cosine between count means and width means is c_res, the quantity (c_qk − c_res) / (1 − c_res). |
| boundary head | An attention head whose query at the current token reads the count manifold and whose key at a previous newline reads the line-width manifold. |
| QK twist | The offset between count and width at which the cosine similarity of count probes and width probes peaks after the map W_Q W_Kᵀ of a head. |
| mean patching | Replacing an activation a by a − μ_i + μ_c, in the full space or within a subspace. |

## Claims tested

A claim that meets some of its criteria is reported as partly reproduced, with the failing
measurement named.

The criteria of C1 and C3 refine the criteria of the specification in three places. Rows of the
QK cosine matrix with i < 20 satisfy k > i for every width and rows with i = 150 for none, so the
row criterion of C3 is evaluated on the rows 20 ≤ i < 150. A head whose argmax stays at one wide
width passes the row criterion alone, so C3 also requires the Spearman correlation between count
and argmax width. The specification asks for a maximum QK cosine of at least twice the
residual-stream maximum, which cannot be met when the residual-stream maximum exceeds 0.5. The
gap fraction of 1/3 equals that ratio at the residual-stream value of the paper, 0.25, and is
used instead. The ratio is reported for every head. The ringing criterion of C1 compares the rise
of the offset profile with each null, because the minimum of a smooth monotone curve is close to
−1 by construction.

| Claim | Statement | Paper value | Reproduced if |
|---|---|---|---|
| C1 | At an early-to-middle layer, the per-count means form a curved low-dimensional manifold with ringing, and the manifold keeps its shape across line widths. | probe R² 0.985 after layer 1 (§2) · top 6 PCs 95% (§2.2) · ringing (Fig. 10) | held-out ridge R² ≥ 0.90 at the best layer · top 6 PCs ≥ 90% · the offset profile rings, and its rise lies above the 97.5th percentile of the rise under the covariance-matched Gaussian null and under the smooth monotone null (200 draws each) · median of the first 6 principal angles between the count subspaces at k = 40, 80, 120 below 30° |
| C2 | Ablating the count subspace raises the loss only at break points, and mean patching a count into the rank-6 count subspace moves P("\n") in the direction that the patched count predicts. | figure only (Figs. 7, 8) | break-point ΔNLL above the 95th percentile of 50 random 6-dimensional subspaces, with ΔNLL at other tokens inside that range · Spearman ρ(c, P("\n")) ≥ 0.8 averaged over prompts, with c < i lowering and c > i raising P("\n") on ≥ 70% of prompts |
| C3 | A small set of attention heads compares the count at the current token with the width carried by previous newline tokens. | residual-stream maximum cosine ≈ 0.25, after the QK map ≈ 1 (Figs. 14, 15) | for at least one head, on the rows with 20 ≤ i < 150 of the QK cosine matrix with rotation: the row argmax lies at k > i on ≥ 70% of rows, the Spearman correlation between count and argmax width is ≥ 0.8, and the gap fraction is ≥ 1/3 · mean-ablating the candidate heads lowers P("\n") at break points by more than the 95th percentile of ablating the same number of random heads of the same layer |

## Differences from the paper and the replication

| Item | Paper | Replication | This repository |
|---|---|---|---|
| Model | Claude 3.5 Haiku | GPT-2, Pythia, Gemma-2, Gemma-3, Qwen3, Llama-3.1 | Qwen2.5-1.5B (main), Qwen2.5-7B (scale check), Qwen3-1.7B-Base (anchor to the replication) |
| Features | crosscoder of 10 million features | public SAEs | no dictionary features. Probes, PCA, and means only |
| Line widths | k = 15, 20, …, 150 (set unverified) | 150 only | k = 20, 30, …, 150 (14 widths) |
| Wrapping | last word boundary at or before k | `textwrap` defaults (long words broken, breaks at hyphens) | `textwrap` without breaking long words or hyphens. Documents with a word longer than k are dropped at that k |
| Corpus | not named | FineWeb, first 1,000 documents without newlines | FineWeb by default, read from the local shard `data/fineweb/sample/10BT/000_00000.parquet` when it exists (first 10,000 documents of at least 1,500 characters before filtering by line count). The cached wikitext-2 test split, with its "@" markers replaced, and local text files are alternatives |
| Probe score | R² (fit and test sets not stated) | in-sample OLS R² | held-out ridge R², grouped 5-fold cross-validation by document, and in-sample OLS R² on the same tokens |
| Position encoding | not described | not analysed | rotary. QK maps are computed without rotation and with the rotation at the median break-to-newline distance |
| Query and key normalisation | not described | not analysed | the QK map applies the gain of the input normalisation, W_Q and W_K, and, for Qwen3, the gains of the per-head RMSNorm of queries and keys (`q_norm`, `k_norm`). Qwen2.5 has no per-head normalisation |
| First token of a document | not described | included in the count means with its character count, and counts below 20 omitted from the PCA (`pca_n_omit: 20`) | excluded from the count means, the head means, the token subsamples of the probes, and every edit of the interventions (section "Count statistics") |
| Causal tests | ablation and patching | none | subspace ablation, mean patching, rotation along the manifold, head ablation |

## Count statistics

The count means μ_i, the width means at newline tokens, the per-head output means used for head
ablation, and the token subsamples of the probes and the layer sweep are computed on the tokens
with a character count ≥ 0 (newline tokens have count 0) at positions ≥ 1 of each document
(`lbm.collect.count_mask`). The first token of a document is excluded because it is an attention
sink. In Qwen3-1.7B-Base its block output at layers 2 to 25 has a norm of about 14,700, against
medians of 30 at layer 2 and 2,700 at layer 25 for all other tokens, so that a mean over a count
that includes first tokens is dominated by them. With a prepended BOS token, the BOS token is
position 0 and carries count −1. The behaviour measurements (M1) cover all tokens.

The interventions edit positions 1 … T − 1 only. Subspace ablation (I1) and head ablation (I4)
leave the first token unchanged, and the prompts of mean patching (I2) contain at least three
tokens, so that the two patched tokens follow the first.

## Mean patching

Mean patching (I2) adds μ_(i+s) − μ_i to the block outputs of the last two tokens of a prompt that
ends at a break point, at the best layer of the sweep and the two layers around it, for shifts
s = −30, −28, …, 30. A shift is evaluated only when the target count i + s of both tokens lies in
1 … 150 and has tokens in the fit set. Other shifts are recorded as missing, and the Spearman
correlation of a prompt is computed on its evaluated shifts. The control adds the projection of
μ_r − μ_i on PCs 7 to 12, for a random count r that differs from the counts of both tokens and is
drawn once per prompt and shift. At every layer and token the control is rescaled to the norm of
the rank-6 displacement of the same shift, so that the control and the rank-6 patch displace the
activation by the same amount.

## Installation

```
pip install -r requirements.txt
```

On the development machine, the code runs in the conda environment `lbm`.
The environment is a clone of the environment `esr`,
with pytest added. Its versions are numpy 2.5.3, scipy 1.18.1, torch 2.11.0 (CUDA 12.8),
transformers 5.17.0, pyarrow 25.0.1, matplotlib 3.11.2, datasets 5.0.1, and pytest 9.2.0.

```
conda activate lbm
```

The model weights are read from the local Hugging Face cache with `local_files_only=True`.
Qwen2.5-1.5B, Qwen2.5-7B, and Qwen3-1.7B-Base are cached on the development machine.

## Entry point

```
python run.py --stage {dataset,collect,manifold,intervene,heads,figures,all} --model Qwen/Qwen2.5-1.5B [stage arguments]
```

Arguments after `--stage` and `--model` are passed to the stage script in `scripts/`. Each script
also runs on its own (`python scripts/03_manifold.py --help`). Data go to `data/<model>/`, and
activations and results to `results/<model>/`.

| Stage | Script | Device | Measurements |
|---|---|---|---|
| dataset | `01_dataset.py` | CPU | wrapping, per-token labels, splits, newline tokenisation audit |
| collect | `02_collect.py` | GPU | M1 behaviour arrays, running sums by (count, width), token subsamples |
| manifold | `03_manifold.py` | CPU | M2 layer sweep, M3 count manifold, M4 width manifold, C1 |
| intervene | `04_interventions.py` | GPU | I1 subspace ablation, I2 mean patching, I3 rotation (`--rotation`), C2 |
| heads | `05_heads.py` | GPU | M5 QK twist and attention to the previous newline, I4 head ablation, C3 |
| figures | `06_figures.py` | CPU | figures of every result that exists |

Characters-remaining probes and patching (M6, I5) and the decision geometry (M7) are defined as
stubs with their planned inputs and outputs.

## GPU queue

The GPU stages evaluate repeated edits without recomputing the parts of a forward pass that an
edit does not change. Subspace ablation (I1) computes the block output of layer L once per
document and evaluates the ablated copies, 8 per pass, on blocks L + 1 … 27
(`lbm.model.run_suffix`). Head ablation (I4) computes the input of each ablated layer l once per
document and evaluates the head sets, 8 per pass, on blocks l … 27. Mean patching (I2 and I3)
computes the key-value cache of the prompt without its last two tokens once per prompt, and
evaluates up to 32 conditions per pass on the last two tokens only (`lbm.model.prefix_cache`).
Edited copies of one document share its length, so the batches carry no padding.

| Stage | Option | Default | Work at the default |
|---|---|---|---|
| intervene | `--eval-docs` | 6 evaluation documents per width | I1 on 84 documents, 4 subspace sizes × 52 subspaces (count PCs, PCs 7 to 6 + k, 50 random) |
| intervene | `--n-prompts` | 200 | I2 on 200 prompts drawn from the break points of the same 84 documents, 31 shifts × 3 conditions |
| intervene | `--batch-size`, `--patch-batch` | 8, 32 | edited copies per forward pass in I1 and I2 |
| heads | `--attn-docs` | 20 documents per width | attention to the previous newline on 280 documents |
| heads | `--ablate-docs` | 4 evaluation documents per width | I4 on 56 documents |
| heads | `--max-layers` | 8 | I4 on the 8 candidate layers whose best candidate head has the largest gap fraction, 51 head sets per layer (candidates and 50 random sets) |
| heads | `--batch-size` | 8 | head sets per forward pass |

The durations below are estimates for one RTX 3090 in bfloat16. They scale the throughput of a
full forward pass measured on Qwen3-1.7B-Base with the code of commit c2d7210, about 6,500 tokens
per second at documents of about 620 tokens, by the number of tokens that each stage processes.
A pass over blocks l … 27 is counted as 0.82 (28 − l) / 28 + 0.18 of a full pass, where 0.18 is
the share of the unembedding in the floating-point operations of a token. Qwen2.5-1.5B is
counted at 0.9 and Qwen2.5-7B at 4.1 times the cost per token of Qwen3-1.7B-Base, from the
numbers of parameters of the blocks and of the unembedding. The collect stage is unchanged in
cost, and its duration for Qwen3-1.7B-Base is the measured wall-clock time of the earlier run.

| Order | Stage | Qwen3-1.7B-Base (GPU-hours) | Qwen2.5-1.5B (GPU-hours, estimate) | Qwen2.5-7B (GPU-hours, estimate) |
|---|---|---|---|---|
| 1 | collect, 14 widths × 2,000 documents and 7 behaviour widths × 200 documents | 1.6 (measured) | 1.45 | 6.5 |
| 2 | manifold (CPU) | 0.75 (CPU, measured) | 0.75 (CPU) | 1.0 (CPU) |
| 3 | intervene: I1 at layer 4, I2 with 200 prompts | 0.45 (estimate) | 0.4 | 1.8 |
| 4 | heads: QK maps and attention (0.05), I4 on 8 layers (at most 0.57) | at most 0.6 (estimate) | at most 0.55 | at most 2.5 |
| | total of the GPU stages | about 2.7 | about 2.4 | about 11 |

The estimate of I1 depends on the best layer L, through the number of blocks after it (0.40
GPU-hours at L = 4 and 0.31 at L = 10 for Qwen3-1.7B-Base). The estimate of I4 is 4.3 minutes
for an ablated layer at l = 1 and 1.8 minutes at l = 20 for Qwen3-1.7B-Base, and it is lower
when fewer than 8 layers have candidate heads. I2 takes less than one second per prompt, about
0.05 GPU-hours in total.

Disk for the stored layers at 2 × 10⁵ tokens in float16: about 2.5 GB for the 1.5B model and
5.7 GB for the 7B model (estimate). The sweep subsample adds about 2.5 GB for the 1.5B model
(estimate).

## Repository layout

```
run.py                     entry point
lbm/
  config.py                defaults from the specification
  data.py                  corpus loaders, wrapping, per-token labels, splits
  model.py                 model loading, forward hooks on blocks and on head outputs
  collect.py               chunked collection, running sums by (count, width)
  probes.py                ridge with grouped cross-validation, in-sample OLS, one-vs-rest probes
  geometry.py              PCA, cosine matrices, ringing index, Fourier fit, helix phase fit, angles
  nulls.py                 covariance-matched Gaussian, smooth monotone curve, random subspaces and heads
  intervene.py             subspace ablation, mean patching, rotation, head ablation, displacement
  heads.py                 QK cosine with and without rotary rotation, twist, attention to newline
  behavior.py              newline accuracy and probability at break points
  stats.py                 Wilson intervals, bootstrap over documents
scripts/                   one script per stage
tests/                     CPU tests (synthetic data and the cached GPT-2 tokenizer)
```

## Tests

```
CUDA_VISIBLE_DEVICES=-1 python -m pytest
```

`CUDA_VISIBLE_DEVICES=-1` hides the GPU (an empty value does not hide it on Windows), and
`tests/conftest.py` sets the same value. The tests run on the CPU without network access. They
check the wrapping and the labels against the cached GPT-2 tokenizer, the probe, PCA, ringing,
null, and phase-fit utilities on synthetic helices, the exclusion of the first token from the
count statistics, the twist criterion on constructed cosine matrices, the intervention arithmetic
and its batched forms on random tensors, the hooks on a toy module with the layout of a Hugging
Face decoder, and the rotary relative-position identity. On tiny random-initialised Qwen2 and
Qwen3 models, they check that `run_suffix` and `prefix_cache` reproduce the logits of a full
forward pass, that the QK map with the per-head gains is parallel to the model's queries and
keys, and that the collect, manifold, intervene, and heads stages run end to end with the
properties stated in their docstrings.

## Results

No stage of the current pipeline has been run on any model.

The outputs in `results/qwen3-1.7b-base/` and the results section of commit c2d7210 come from a
run of an earlier version of the pipeline on Qwen3-1.7B-Base. They are superseded and are to be
replaced by a rerun of the stages collect, manifold, intervene, heads, and figures with the
current code. The dataset stage and its outputs in `data/qwen3-1.7b-base/` are current.
