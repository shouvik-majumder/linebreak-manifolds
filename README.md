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

The pipeline has been run on Qwen3-1.7B-Base (section "Results").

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
and argmax width. The lift criterion of C3 is the ratio of the specification, a maximum QK cosine of at least
twice the residual-stream maximum (`--criterion ratio`, the default). The ratio cannot be met when
the residual-stream maximum exceeds 0.5. The gap fraction, the share of the distance from the
residual-stream maximum to 1 that the QK map closes, equals 1/3 at the ratio of 2 and the
residual-stream value of the paper, 0.25. It is reported for every head and is available as an
alternative (`--criterion gap`). The ringing criterion of C1 compares the minimum of the offset
profile with the covariance-matched Gaussian null and the rise after the minimum with the smooth
monotone null. The Gaussian draws are unordered, so their offset profile is flat in expectation,
and the rise after its minimum measures the sampling noise of the profile (97.5th percentile of
0.41 to 0.48 at the five stored layers of Qwen3-1.7B-Base). The minimum of a smooth monotone curve
is close to −1 by construction, so the minimum is not compared with that null.

| Claim | Statement | Paper value | Reproduced if |
|---|---|---|---|
| C1 | At an early-to-middle layer, the per-count means form a curved low-dimensional manifold with ringing, and the manifold keeps its shape across line widths. | probe R² 0.985 after layer 1 (§2) · top 6 PCs 95% (§2.2) · ringing (Fig. 10) | held-out ridge R² ≥ 0.90 at the best layer · top 6 PCs ≥ 90% · the offset profile rings (minimum below 0 and rise ≥ 0.1), its minimum lies below the 2.5th percentile of the minimum under the covariance-matched Gaussian null, and its rise lies above the 97.5th percentile of the rise under the smooth monotone null (200 draws each) · median of the first 6 principal angles between the count subspaces at k = 40, 80, 120 below 30° |
| C2 | Ablating the count subspace raises the loss only at break points, and mean patching a count into the rank-6 count subspace moves P("\n") in the direction that the patched count predicts. | figure only (Figs. 7, 8) | break-point ΔNLL above the 95th percentile of 50 random 6-dimensional subspaces, with ΔNLL at other tokens inside that range · Spearman ρ(c, P("\n")) ≥ 0.8 averaged over prompts, with c < i lowering and c > i raising P("\n") on ≥ 70% of prompts |
| C3 | A small set of attention heads compares the count at the current token with the width carried by previous newline tokens. | residual-stream maximum cosine ≈ 0.25, after the QK map ≈ 1 (Figs. 14, 15) | for at least one head, on the rows with 20 ≤ i < 150 of the QK cosine matrix with rotation: the row argmax lies at k > i on ≥ 70% of rows, the Spearman correlation between count and argmax width is ≥ 0.8, and the maximum QK cosine is at least twice the residual-stream maximum · mean-ablating the candidate heads lowers P("\n") at break points by more than the 95th percentile of ablating the same number of random heads of the same layer |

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
numbers of parameters of the blocks and of the unembedding. The column of Qwen3-1.7B-Base gives
the measured wall-clock times of the run in section "Results", in which I4 ablated no layer.

| Order | Stage | Qwen3-1.7B-Base (GPU-hours) | Qwen2.5-1.5B (GPU-hours, estimate) | Qwen2.5-7B (GPU-hours, estimate) |
|---|---|---|---|---|
| 1 | collect, 14 widths × 2,000 documents and 7 behaviour widths × 200 documents | 1.62 (measured) | 1.45 | 6.5 |
| 2 | manifold (CPU) | 0.73 (CPU, measured) | 0.75 (CPU) | 1.0 (CPU) |
| 3 | intervene: I1 at layer 4, I2 with 200 prompts | 0.28 (measured) | 0.4 | 1.8 |
| 4 | heads: QK maps and attention (0.05), I4 on 8 layers (at most 0.57) | 0.04 (measured, no layer ablated) | at most 0.55 | at most 2.5 |
| | total of the GPU stages | 1.94 (measured) | about 2.4 | about 11 |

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
keys, and that the collect, manifold, intervene, heads, and figures stages run end to end with
the properties stated in their docstrings.

## Results

The pipeline has been run on Qwen2.5-1.5B and Qwen3-1.7B-Base, one data seed each, on the same
documents. No stage has been run on Qwen2.5-7B. The table counts the criteria met at the best
layer of the sweep of each model.

| Claim | Qwen2.5-1.5B, best layer 6 | Qwen3-1.7B-Base, best layer 4 |
|---|---|---|
| C1 | 3 of 4 (held-out R² 0.836 below 0.90) | 2 of 4 (held-out R² 0.878, ringing rise 0.074) |
| C2 | 1 of 4 (ablation at break points) | 1 of 4 (ablation at break points) |
| C3 | 1 of 2 (two candidate heads, no ablation effect above the null) | 2 of 2 (L8 H15) |

### Results, Qwen2.5-1.5B

The pipeline was run once on `Qwen/Qwen2.5-1.5B` (28 layers, 12 query heads, 2 key-value heads,
model dimension 1,536) in bfloat16, with data seed 1 and the default arguments of every stage. The
dataset and collection stages ran with the code of commit 0613dd9 and the later stages at commit
f116c63.
Outputs are in `results/qwen2.5-1.5b/`, and the logs are `logs/qwen25-1.5b_*.log` and
`logs/v2_qwen25_*.log`. The corpus, the widths, and the documents per width are those of the run
on Qwen3-1.7B-Base, whose tokenizer splits the text into the same tokens.

| Stage | Device | Wall-clock time |
|---|---|---|
| dataset | CPU | 3 min 33 s |
| collect | GPU | 1 h 49 min |
| manifold | CPU | 44 min |
| intervene | GPU | 12 min 49 s |
| heads | GPU | 4 min 23 s |
| figures | CPU | 10 s |

#### Behaviour (M1)

| Width k | Break points | Excluded merged break points | Newline accuracy (Wilson 95%) | Mean P("\n") at break points | Accuracy, first line | Accuracy, line 11 and later |
|---|---|---|---|---|---|---|
| 20 | 17,035 | 1,995 | 84.6% (84.1 to 85.2) | 0.666 | 2.4% | 86.6% |
| 40 | 11,215 | 1,405 | 83.6% (82.9 to 84.3) | 0.660 | 1.8% | 87.0% |
| 60 | 7,893 | 982 | 82.9% (82.1 to 83.8) | 0.646 | 1.2% | 87.6% |
| 80 | 6,131 | 797 | 83.7% (82.7 to 84.6) | 0.647 | 2.3% | 88.1% |
| 100 | 4,987 | 591 | 75.5% (74.2 to 76.6) | 0.547 | 0.6% | 82.8% |
| 120 | 4,121 | 495 | 71.5% (70.1 to 72.8) | 0.499 | 1.1% | 79.6% |
| 140 | 3,510 | 458 | 69.1% (67.5 to 70.6) | 0.460 | 0.0% | 81.1% |

#### Layer sweep (M2)

| Layer | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 9 | 11 | 12 | 15 | 19 | 23 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Held-out ridge R² | 0.566 | 0.768 | 0.710 | 0.634 | 0.662 | 0.836 | 0.796 | 0.757 | 0.766 | 0.664 | 0.415 | 0.232 | 0.174 | 0.140 |
| Held-out RMSE (characters) | 22.0 | 16.0 | 18.0 | 20.2 | 19.4 | 13.5 | 15.0 | 16.4 | 16.1 | 19.3 | 25.5 | 29.2 | 30.3 | 30.9 |
| In-sample OLS R² | 0.625 | 0.807 | 0.757 | 0.688 | 0.713 | 0.863 | 0.827 | 0.792 | 0.803 | 0.721 | 0.498 | 0.343 | 0.299 | 0.273 |

The best layer is 6. The ridge penalty selected is 1,000 at every layer except 0, 1, and 12 (100).

#### Count manifold (C1)

Statistics as in the run on Qwen3-1.7B-Base. Null ranges are the 2.5 and 97.5 percentiles of 200
draws.

| Layer | PC1 (%) | Top 6 PCs (%) | Top 6 PCs, Gaussian null (%) | Ringing min · rise | Gaussian null, minimum | Monotone null, rise | Median of the first 6 principal angles, k = 40 and 80, 40 and 120, 80 and 120 (°) |
|---|---|---|---|---|---|---|---|
| 1 | 59.5 | 96.9 | 96.6 to 97.5 | −0.663 · 0.030 | −0.248 to −0.117 | 0 to 0.0022 | 12.3, 18.2, 7.1 |
| 2 | 58.4 | 97.3 | 97.0 to 97.7 | −0.632 · 0.029 | −0.251 to −0.118 | 0 to 0.0025 | 10.0, 13.8, 5.9 |
| 5 | 55.0 | 96.7 | 96.4 to 97.3 | −0.643 · 0.064 | −0.241 to −0.114 | 0 to 0.0024 | 10.9, 15.5, 6.8 |
| 6 | 54.8 | 97.7 | 97.4 to 98.1 | −0.843 · 0.137 | −0.256 to −0.122 | 0 to 0.0024 | 16.7, 23.8, 8.7 |
| 25 | 60.4 | 97.5 | 97.2 to 97.9 | −0.772 · 0.070 | −0.275 to −0.134 | 0 to 0.0029 | 6.6, 12.1, 9.7 |

| Layer | Rotation per count step in the PC1–PC2 plane (°) | Fitted period (counts) | Phase-fit R² | Variance of the count × width means: count · width · interaction (%) | Residual-stream maximum cosine between count means and width means |
|---|---|---|---|---|---|
| 1 | 1.24 | 289 | 0.66 | 91.9 · 4.9 · 6.4 | 0.266 |
| 2 | −1.19 | 303 | 0.65 | 88.1 · 3.1 · 10.1 | 0.247 |
| 5 | 1.12 | 321 | 0.55 | 85.0 · 8.1 · 9.0 | 0.307 |
| 6 | 1.76 | 205 | 0.92 | 77.6 · 11.7 · 10.0 | 0.449 |
| 25 | 1.46 | 247 | 0.76 | 38.5 · 6.8 · 44.6 | 0.318 |

| C1 criterion, best layer 6 | Threshold | Measured | Met |
|---|---|---|---|
| Held-out ridge R² | ≥ 0.90 | 0.836 | no |
| Variance in the top 6 PCs | ≥ 90% | 97.7% (PC1 54.8%) | yes |
| Offset profile rings, with the minimum below the Gaussian null and the rise above the monotone null | minimum < 0 and < −0.256, rise ≥ 0.1 and > 0.0024 | minimum −0.843, rise 0.137 | yes |
| Median principal angle between the count subspaces at k = 40, 80, 120 | < 30° | 16.7°, 23.8°, 8.7° | yes |

C1 is partly reproduced on this run, with three of four criteria met. The held-out R² is not met.
Layer 6 is the only stored layer whose offset profile rings. Its profile falls to −0.843 at offset
95 and rises by 0.137 to offset 120 (`figures/manifold_L6.png`). The variance in the top 6 PCs of
the data lies inside the range of the Gaussian null (97.4% to 98.1%).

#### Count subspace interventions (C2)

Subspace ablation (I1) was run at layer 6, as zero-ablation at positions 1 … T − 1, on the 84
evaluation documents (2,886 break points and 43,640 other tokens). The NLL without ablation is
0.886 at break points and 2.529 at other tokens. The random null has 50 subspaces per size.

| Subspace size | Count PCs, ΔNLL at break points · other tokens | PCs 7 to 6 + size, ΔNLL at break points · other tokens | Random subspaces, 95th percentile at break points · other tokens | Random subspaces, 95% range at other tokens |
|---|---|---|---|---|
| 2 | 1.089 · 0.110 | 0.121 · 0.019 | 0.0099 · 0.0013 | −0.0011 to 0.0014 |
| 4 | 1.181 · 0.183 | 0.349 · 0.022 | 0.0187 · 0.0018 | −0.0009 to 0.0021 |
| 6 | 0.668 · 0.244 | 0.498 · 0.099 | 0.0153 · 0.0030 | −0.0008 to 0.0035 |
| 10 | 1.076 · 0.271 | 0.519 · 0.128 | 0.0341 · 0.0040 | −0.0005 to 0.0042 |

Mean patching (I2) was applied at layers 5, 6, and 7, at the last two tokens of 200 prompts whose
final counts range from 8 to 149 (median 40). The mean P("\n") without patching is 0.650.

| Condition | Mean Spearman ρ(s, P("\n")) | Median ρ | Lowered (%) | Raised (%) | Lowered and raised (%) | Mean P("\n") at s = −30 · −10 · 0 · +10 · +30 | Mean displacement |
|---|---|---|---|---|---|---|---|
| rank-6 count subspace | 0.575 | 0.630 | 99.0 | 56.3 | 56.3 | 0.056 · 0.298 · 0.650 · 0.781 · 0.545 | 2.17 |
| full space | 0.568 | 0.634 | 99.0 | 53.8 | 53.8 | 0.054 · 0.291 · 0.650 · 0.778 · 0.531 | 2.32 |
| control, PCs 7 to 12 | 0.108 | 0.123 | 66.0 | 44.7 | 13.6 | 0.572 · 0.668 · 0.650 · 0.678 · 0.666 | 2.17 |

The shift of −30 is evaluated on 117 prompts, −10 on 187, +10 on 196, and +30 on 185.

| C2 criterion | Threshold | Measured | Met |
|---|---|---|---|
| ΔNLL at break points, rank 6 | above the random 95th percentile (0.0153) | 0.668 | yes |
| ΔNLL at other tokens, rank 6 | inside the random range (−0.0008 to 0.0035) | 0.244 | no |
| Mean Spearman ρ, rank 6 | ≥ 0.8 | 0.575 | no |
| Prompts lowered for s < 0 and raised for s > 0, rank 6 | ≥ 70% | 56.3% | no |

C2 is partly reproduced on this run, with one of four criteria met. The pattern of the run on
Qwen3-1.7B-Base recurs. Patching toward lower counts lowers P("\n") on 99.0% of prompts, and
patching toward higher counts raises the mean P("\n") up to s = +10 (0.781) and lowers it at
s = +30 (0.545). The ΔNLL at break points after ablation of the top 6 count PCs (0.668) is lower
than after ablation of the top 4 (1.181) and the top 10 (1.076).

#### Boundary heads (C3)

QK cosine matrices as in the run on Qwen3-1.7B-Base, without per-head query and key
normalisation, which Qwen2.5 does not have. The rotation uses the median break-to-newline distance
of 10 tokens.

| Criteria met, 324 heads with rotation | Heads |
|---|---|
| row argmax at k > i on ≥ 70% of rows | 77 |
| Spearman ρ(count, argmax width) ≥ 0.8 | 47 |
| ratio c_qk / c_res ≥ 2 | 52 |
| gap fraction ≥ 1/3 (reported) | 9 |
| row criterion and Spearman criterion | 21 |
| row criterion and ratio | 17 |
| Spearman criterion and ratio | 6 |
| all three (candidate heads) | 2 (L17 H6, L19 H7) |

| Head | Rows with argmax at k > i (%), no rotation · rotation | Spearman ρ, rotation | Median offset k − i, rotation | Maximum cosine, rotation | Residual-stream maximum c_res | Gap fraction | Ratio c_qk / c_res | Attention to the previous newline at k − i = 0, 5, 10, 20, 40 |
|---|---|---|---|---|---|---|---|---|
| L17 H6 | 57 · 74 | 0.91 | 9.0 | 0.41 | 0.196 | 0.27 | 2.12 | 0.002, 0.001, 0.001, 0.001, 0.001 |
| L19 H7 | 51 · 82 | 0.86 | 19.5 | 0.33 | 0.111 | 0.24 | 2.93 | 0.002, 0.003, 0.004, 0.005, 0.004 |

Head ablation (I4) on 56 evaluation documents (2,010 break points and 31,717 other tokens). The
null draws 50 single heads at random from the other 11 heads of the same layer.

| Layer | Candidate head | Mean P("\n") at break points, ablated (without ablation 0.656) | Reduction | Null, 95th percentile of the reduction | Mean P("\n") at other tokens, ablated (without ablation 0.0152) |
|---|---|---|---|---|---|
| 17 | H6 | 0.6562 | 0.0001 | 0.0194 | 0.0153 |
| 19 | H7 | 0.6557 | 0.0007 | 0.0033 | 0.0152 |

| C3 criterion | Threshold | Measured | Met |
|---|---|---|---|
| Row argmax, Spearman ρ, and ratio, for at least one head | ≥ 70% of rows, ρ ≥ 0.8, c_qk ≥ 2 c_res | L17 H6 (74%, 0.91, 2.12) and L19 H7 (82%, 0.86, 2.93) | yes |
| Reduction of P("\n") at break points after ablation of the candidate heads of a layer | above the 95th percentile of random heads of the same layer | layer 17: 0.0001 against 0.0194. Layer 19: 0.0007 against 0.0033 | no |

C3 is partly reproduced on this run. Two heads meet the QK criteria, and the attention of both to
the previous newline stays below 0.006 at all distances. Ablating either head changes P("\n") at
break points by less than the 95th percentile of random heads of its layer.


### Results, Qwen3-1.7B-Base

The pipeline was run once on `Qwen/Qwen3-1.7B-Base` (28 layers, 16 query heads, 8 key-value
heads, model dimension 2,048) in bfloat16, with data seed 1 and the default arguments of every
stage, at commit 0613dd9. All numbers below come from this single run on one data seed. Outputs
are in `results/qwen3-1.7b-base/`, and the logs are `logs/qwen3-rerun_*.log`. The figures were
redrawn after the run with the layout and file handling of the current `scripts/06_figures.py`.

| Stage | Device | Wall-clock time |
|---|---|---|
| collect | GPU | 1 h 37 min |
| manifold | CPU | 44 min |
| intervene | GPU | 17 min |
| heads | GPU | 2 min 10 s |
| figures | CPU | 8 s |

| Quantity | Value |
|---|---|
| Corpus | local FineWeb shard, 2,000 main documents (1,000 fit, 1,000 evaluation) and 200 behaviour documents |
| Line widths, main set | 14, k = 20, 30, …, 150 |
| Main documents per width after filtering | 1,377 at k = 20 to 2,000 at k = 150, 26,516 in total |
| Fit-set tokens in the count means (count ≥ 1, position ≥ 1, all widths) | 8,060,621 |
| Fit-set newline tokens in the width means (count 0) | 571,421 |
| Tokens of the layer sweep (1 per document and width) | 26,516 |
| Tokens of the stored layers 1, 2, 5, and 25 (8 per document and width) | 212,128 |
| Line widths, behaviour set | 7, k = 20, 40, …, 140, with 139 to 200 documents per width |
| Documents for subspace ablation (I1) | 84 evaluation documents (6 per width) |
| Prompts for mean patching (I2) | 200, each ending at a break point of the same 84 documents |
| Heads in the QK search | 432 (layers 1 to 27, 16 heads each) |
| Documents for head ablation (I4) | 56 evaluation documents (4 per width) |

#### First token in the count means

The count means exclude the first token of each document (section "Count statistics"). The table
gives the L2 norms of the pooled means μ_i, without centring, at the stored layers and at the best
layer of the sweep.

| Layer | ‖μ_1‖ to ‖μ_4‖ | ‖μ_5‖ to ‖μ_7‖ | Median ‖μ_i‖, i = 13 … 150 | Range of ‖μ_i‖, i = 1 … 150 |
|---|---|---|---|---|
| 1 | 17.4, 15.3, 15.2, 14.2 | 14.1 to 14.2 | 14.5 | 14.1 to 17.4 |
| 2 | 21.7, 19.3, 18.9, 17.8 | 17.5 | 17.8 | 17.5 to 21.7 |
| 4 | 35.4, 32.2, 31.7, 30.2 | 29.8 to 30.2 | 30.5 | 29.8 to 35.4 |
| 5 | 38.9, 35.5, 34.5, 32.6 | 32.1 to 33.0 | 33.9 | 32.1 to 38.9 |
| 25 | 1,903, 1,973, 1,965, 2,023 | 2,016 to 2,090 | 2,111 | 1,903 to 2,163 |

The norms of μ_1 to μ_4 lie between 0.90 and 1.20 times the median of the other means at every
layer. In the run of commit c2d7210, which included the first token, they were 246 to 594 against
medians of 18 to 34 at layers 2, 4, and 5. After centring, the means of counts 1 to 4 still lie
farthest from the centre of the manifold (at layer 4, a norm of 18.1 for μ_1 against a median of
2.5), and they carry 34% of the variance of the centred means at layer 4 and 67% at layers 1 and 2.

#### Behaviour (M1)

Newline accuracy is the fraction of break points at which "\n" is the top-1 prediction. Break
points whose next token merges the newline with other characters are excluded. The Wilson
intervals treat break points as independent, although they are grouped in documents. The
behaviour measurements cover all tokens and are identical to those of the run of commit c2d7210.

| Width k | Documents | Break points | Excluded merged break points | Newline accuracy (Wilson 95%) | Mean P("\n") at break points | Accuracy, first line | Accuracy, line 11 and later |
|---|---|---|---|---|---|---|---|
| 20 | 139 | 17,035 | 1,995 | 87.2% (86.7 to 87.7) | 0.700 | 2.4% | 89.4% |
| 40 | 179 | 11,215 | 1,405 | 84.5% (83.8 to 85.2) | 0.669 | 4.9% | 88.1% |
| 60 | 189 | 7,893 | 982 | 84.5% (83.7 to 85.3) | 0.660 | 5.5% | 89.3% |
| 80 | 197 | 6,131 | 797 | 85.2% (84.2 to 86.0) | 0.673 | 3.4% | 89.9% |
| 100 | 199 | 4,987 | 591 | 77.3% (76.1 to 78.4) | 0.559 | 2.8% | 84.7% |
| 120 | 199 | 4,121 | 495 | 74.4% (73.0 to 75.7) | 0.523 | 2.2% | 83.8% |
| 140 | 200 | 3,510 | 458 | 71.9% (70.4 to 73.4) | 0.490 | 0.6% | 84.1% |

The replication reports a newline accuracy of 60.7% to 67.8% for Qwen3 models from 1.7B to 14B
parameters, at k = 150 only and with break points whose next token contains a newline counted as
well. The two accuracies are computed on different sets of break points.

#### Layer sweep (M2)

Held-out ridge R² uses grouped 5-fold cross-validation by document on the 26,516 sweep tokens.
The ridge penalty is chosen from 0.01 to 1,000, and the largest value, 1,000, is selected at
every layer from 4 to 27.

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 | 14 | 17 | 21 | 25 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Held-out ridge R² | 0.556 | 0.770 | 0.739 | 0.730 | 0.878 | 0.845 | 0.828 | 0.610 | 0.460 | 0.359 | 0.477 | 0.365 | 0.211 | 0.181 |
| Held-out RMSE (characters) | 22.2 | 16.0 | 17.0 | 17.3 | 11.6 | 13.1 | 13.8 | 20.8 | 24.5 | 26.7 | 24.1 | 26.6 | 29.6 | 30.2 |
| In-sample OLS R² | 0.637 | 0.816 | 0.792 | 0.785 | 0.903 | 0.876 | 0.861 | 0.685 | 0.564 | 0.487 | 0.580 | 0.491 | 0.368 | 0.350 |

The best layer is 4. The paper reports a probe R² of 0.985 after layer 1 of Claude 3.5 Haiku. The
replication reports an in-sample R² of 0.852 at layer 5 of Qwen3-8B and gives no probe value for
Qwen3-1.7B.

#### Count manifold (C1)

The statistics below describe the count means μ_1 … μ_150, pooled over the 14 widths. The
ringing index is computed on offsets 0 to 120. Null ranges are the 2.5 and 97.5 percentiles of 200
draws. Principal angles compare the count subspaces (top 6 PCs) fitted at single widths.

| Layer | PC1 (%) | Top 6 PCs (%) | Top 6 PCs, Gaussian null (%) | Ringing min · rise | Gaussian null, min · rise | Monotone null, min · rise | Median of the first 6 principal angles, k = 40 and 80, 40 and 120, 80 and 120 (°) |
|---|---|---|---|---|---|---|---|
| 1 | 59.4 | 96.2 | 95.7 to 96.8 | −0.535 · 0.052 | −0.246 to −0.122 · 0 to 0.451 | −0.9996 to −0.9963 · 0 to 0.002 | 5.2, 7.0, 5.5 |
| 2 | 59.4 | 96.3 | 95.9 to 97.0 | −0.549 · 0.047 | −0.248 to −0.122 · 0 to 0.454 | −0.9996 to −0.9963 · 0 to 0.002 | 7.1, 9.7, 6.2 |
| 4 | 55.1 | 97.3 | 97.0 to 97.8 | −0.694 · 0.074 | −0.249 to −0.120 · 0 to 0.449 | −0.9996 to −0.9962 · 0 to 0.002 | 11.8, 17.3, 8.7 |
| 5 | 47.5 | 96.9 | 96.6 to 97.5 | −0.736 · 0.030 | −0.232 to −0.112 · 0 to 0.408 | −0.9994 to −0.9962 · 0 to 0.002 | 11.9, 18.0, 10.5 |
| 25 | 55.7 | 97.1 | 96.8 to 97.6 | −0.759 · 0.101 | −0.267 to −0.129 · 0 to 0.475 | −0.9997 to −0.9963 · 0 to 0.003 | 5.2, 9.1, 8.1 |

At every layer the minimum of the offset profile lies below the Gaussian null range and above the
monotone null range, and the rise lies above the monotone null range and inside the Gaussian null
range. Only layer 25 meets the ringing threshold of a negative minimum and a rise of at least 0.1,
and with the minimum compared with the Gaussian null and the rise with the monotone null (section
"Claims tested"), layer 25 meets the ringing criterion of C1.

| Layer | Rotation per count step in the PC1–PC2 plane (°) | Fitted period (counts) | Phase-fit R² | Variance of the count × width means: count · width · interaction (%) | Residual-stream maximum cosine between count means and width means | 150-way probe RMSE (characters) |
|---|---|---|---|---|---|---|
| 1 | 0.97 | 372 | 0.51 | 94.6 · 4.1 · 3.7 | 0.152 | 38.9 |
| 2 | 1.04 | 347 | 0.56 | 94.3 · 4.2 · 3.6 | 0.086 | 34.9 |
| 4 | 1.65 | 218 | 0.84 | 83.8 · 16.3 · 3.9 | 0.270 | not computed (layer not stored) |
| 5 | 2.00 | 180 | 0.84 | 82.8 · 12.3 · 7.8 | 0.666 | 12.1 |
| 25 | 1.46 | 246 | 0.77 | 43.1 · 5.5 · 43.5 | 0.310 | 44.8 |

The count and width fractions are fitted separately on cells of unequal size, so the three
fractions of a row need not sum to 100%. The replication reports, for Qwen3-8B at layer 5 and
counts 20 to 150, a rotation of +1.90° per count step, a period of 154.2 counts, and a phase-fit
R² of 0.977.

The same statistics on counts 20 to 150 only, the range of the replication, were recomputed from
the stored means in `manifold/bases.npz`, on offsets 0 to 104 and without null distributions.

| Layer | PC1 (%) | Top 6 PCs (%) | Ringing min · rise |
|---|---|---|---|
| 1 | 58.8 | 87.8 | −0.715 · 0.119 |
| 2 | 60.5 | 87.8 | −0.718 · 0.110 |
| 4 | 77.6 | 98.5 | −0.861 · 0.090 |
| 5 | 48.7 | 99.3 | −0.607 · 0 |
| 25 | 89.1 | 97.7 | −0.912 · 0 |

| C1 criterion, best layer 4 | Threshold | Measured | Met |
|---|---|---|---|
| Held-out ridge R² | ≥ 0.90 | 0.878 | no |
| Variance in the top 6 PCs | ≥ 90% | 97.3% (PC1 55.1%) | yes |
| Offset profile rings, with the minimum below the Gaussian null and the rise above the monotone null | minimum < 0 and < −0.249 (Gaussian, 2.5th percentile), rise ≥ 0.1 and > 0.002 (monotone, 97.5th percentile) | minimum −0.694, rise 0.074 | no |
| Median principal angle between the count subspaces at k = 40, 80, 120 | < 30° | 11.8°, 17.3°, 8.7° | yes |

C1 is partly reproduced on this run. The held-out R² and the ringing criterion are not met. The
rise of 0.074 lies above the monotone null and below the threshold of 0.1. The
variance criterion is met with PC1 at 55.1%, and the variance in the top 6 PCs of the data lies
inside the range of the Gaussian null (97.0% to 97.8%).

#### Count subspace interventions (C2)

Subspace ablation (I1) was run at layer 4, as zero-ablation at positions 1 … T − 1, on the 84
evaluation documents (2,886 break points and 43,640 other tokens). ΔNLL is the change in mean
negative log-likelihood of the actual next token, in nats. The NLL without ablation is 0.835 at
break points and 2.587 at other tokens. The random null has 50 subspaces per size.

| Subspace size | Count PCs, ΔNLL at break points · other tokens | PCs 7 to 6 + size, ΔNLL at break points · other tokens | Random subspaces, 95th percentile at break points · other tokens | Random subspaces, 95% range at other tokens |
|---|---|---|---|---|
| 2 | 0.858 · 0.033 | 0.145 · 0.051 | 0.0065 · 0.0021 | −0.0001 to 0.0023 |
| 4 | 0.926 · 0.146 | 0.334 · 0.069 | 0.0080 · 0.0023 | −0.0006 to 0.0027 |
| 6 | 0.983 · 0.190 | 0.429 · 0.099 | 0.0121 · 0.0033 | −0.0001 to 0.0042 |
| 10 | 0.903 · 0.323 | 0.689 · 0.115 | 0.0144 · 0.0044 | −0.0004 to 0.0047 |

Mean patching (I2) was applied at layers 3, 4, and 5, at the last two tokens of 200 prompts whose
final counts range from 10 to 150 (median 40.5). The mean P("\n") without patching is 0.654.
Shifts whose target count lies outside 1 … 150 are not evaluated, so the shift of −30 is
evaluated on 117 prompts and the shift of +30 on 181. The fraction raised is computed on the 195
prompts with at least one evaluated positive shift. Displacement is the mean L2 norm of the change
of the activation.

| Condition | Mean Spearman ρ(s, P("\n")) | Median ρ | Lowered (%) | Raised (%) | Lowered and raised (%) | Mean P("\n") at s = −30 · −10 · 0 · +10 · +30 | Mean displacement |
|---|---|---|---|---|---|---|---|
| rank-6 count subspace | 0.587 | 0.647 | 99.5 | 52.3 | 52.3 | 0.103 · 0.316 · 0.654 · 0.742 · 0.623 | 2.53 |
| full space | 0.584 | 0.632 | 99.5 | 50.3 | 50.3 | 0.099 · 0.307 · 0.654 · 0.737 · 0.615 | 2.67 |
| control, PCs 7 to 12 | 0.103 | 0.107 | 75.5 | 33.8 | 12.8 | 0.582 · 0.660 · 0.654 · 0.664 · 0.659 | 2.53 |

| C2 criterion | Threshold | Measured | Met |
|---|---|---|---|
| ΔNLL at break points, rank 6 | above the random 95th percentile (0.0121) | 0.983 | yes |
| ΔNLL at other tokens, rank 6 | inside the random range (−0.0001 to 0.0042) | 0.190 | no |
| Mean Spearman ρ, rank 6 | ≥ 0.8 | 0.587 | no |
| Prompts lowered for s < 0 and raised for s > 0, rank 6 | ≥ 70% | 52.3% | no |

C2 is partly reproduced on this run, with one of four criteria met. Ablation of the top 6 count
PCs raises the NLL at break points by 0.983 nats and at other tokens by 0.190 nats, which is 45
times the upper end of the random range. Patching toward lower counts lowers P("\n") on 99.5% of
prompts. Patching toward higher counts raises the mean P("\n") up to s = +10 (0.742) and lowers
it again at larger shifts (0.623 at s = +30). The control is matched to the rank-6 patch in
displacement (2.53), and its mean P("\n") differs from the value without patching by at most 0.072
at the reported shifts.

#### Boundary heads (C3)

QK cosine matrices were computed between the centred count means (query side) and the centred
width means at newline tokens (key side), both taken from the block output of the previous layer,
with the gains of `q_norm` and `k_norm`. The rotary rotation uses the median distance of 10
tokens between a break point and its previous newline. The criteria are evaluated on the 130 rows
with 20 ≤ i < 150 of the matrix with rotation.

The heads stage was rerun at commit f116c63 with the ratio criterion of the specification
(c_qk ≥ 2 c_res). The QK maps and the attention are identical to the run of commit 0613dd9, whose
output is kept in `heads_gap_run1/`.

| Criteria met, 432 heads with rotation | Heads |
|---|---|
| row argmax at k > i on ≥ 70% of rows | 113 |
| Spearman ρ(count, argmax width) ≥ 0.8 | 39 |
| ratio c_qk / c_res ≥ 2 | 21 |
| gap fraction ≥ 1/3 (reported) | 6 |
| row criterion and Spearman criterion | 14 |
| row criterion and ratio | 4 |
| Spearman criterion and ratio | 6 |
| all three (candidate heads) | 2 (L1 H5, L8 H15) |

Head ablation (I4) replaced the output of each candidate head by its fit-set mean at every
position except the first, on 56 evaluation documents (2,010 break points and 31,717 other
tokens). The null draws 50 single heads at random from the other 15 heads of the same layer.

| Layer | Candidate head | Mean P("\n") at break points, ablated (without ablation 0.678) | Reduction | Null, 95th percentile of the reduction | Null draws with a larger reduction | Mean P("\n") at other tokens, ablated (without ablation 0.0147) |
|---|---|---|---|---|---|---|
| 1 | H5 | 0.6775 | 0.0002 | 0.0348 | 37 of 50 | 0.0145 |
| 8 | H15 | 0.6760 | 0.0017 | 0.0007 | 0 of 50 | 0.0148 |

The table lists the six heads drawn in the figures and the two heads with the largest gap
fraction among the 14 heads that meet the row and Spearman criteria. Attention is the mean
attention weight from a token to its previous newline token, on the first 20 documents per width.

| Head | Rows with argmax at k > i (%), no rotation · rotation | Spearman ρ, rotation | Median offset k − i, rotation | Maximum cosine, rotation | Residual-stream maximum c_res | Gap fraction | Ratio c_qk / c_res | Attention to the previous newline at k − i = 0, 5, 10, 20, 40 |
|---|---|---|---|---|---|---|---|---|
| L1 H5 | 95 · 96 | 0.88 | 33.5 | 0.27 | 0.121 | 0.16 | 2.19 | 0.033, 0.031, 0.031, 0.030, 0.032 |
| L6 H2 | 66 · 76 | 0.36 | 15.0 | 0.61 | 0.666 | −0.16 | 0.92 | 0.002, 0.004, 0.007, 0.009, 0.007 |
| L7 H14 | 94 · 95 | 0.84 | 14.5 | 0.85 | 0.823 | 0.16 | 1.04 | 0.015, 0.052, 0.080, 0.063, 0.008 |
| L7 H15 | 98 · 98 | 1.00 | 7.0 | 0.84 | 0.823 | 0.10 | 1.02 | 0.052, 0.086, 0.075, 0.026, 0.005 |
| L8 H15 | 96 · 98 | 0.97 | 35.0 | 0.40 | 0.125 | 0.31 | 3.16 | 0.003, 0.004, 0.004, 0.005, 0.006 |
| L18 H0 | 18 · 18 | 0.76 | −18.0 | 0.69 | 0.191 | 0.61 | 3.59 | 0.051, 0.082, 0.052, 0.012, 0.007 |
| L18 H1 | 12 · 12 | 0.82 | −22.5 | 0.68 | 0.191 | 0.60 | 3.54 | 0.088, 0.047, 0.015, 0.004, 0.003 |
| L22 H3 | 9 · 9 | 0.75 | −29.0 | 0.67 | 0.236 | 0.56 | 2.82 | 0.161, 0.141, 0.093, 0.029, 0.015 |

| C3 criterion | Threshold | Measured | Met |
|---|---|---|---|
| Row argmax, Spearman ρ, and ratio, for at least one head | ≥ 70% of rows, ρ ≥ 0.8, c_qk ≥ 2 c_res | L1 H5 (96%, 0.88, 2.19) and L8 H15 (98%, 0.97, 3.16) | yes |
| Reduction of P("\n") at break points after ablation of the candidate heads of a layer | above the 95th percentile of random heads of the same layer | layer 8: 0.0017 against 0.0007. Layer 1: 0.0002 against 0.0348 | yes, at layer 8 |

C3 is reproduced on this run under the criteria of the specification, through one head, L8 H15.
Its ablation lowers the mean P("\n") at break points by 0.0017, more than any of the 50 random
heads of layer 8, and leaves the mean at other tokens unchanged to within 0.0001. The reduction is
0.25% of the mean P("\n") without ablation. The attention of L8 H15 to the previous newline stays
between 0.003 and 0.006 at all distances, and its maximum QK cosine is 0.40. Neither head meets the
gap criterion of 1/3. L7 H14 and L7 H15 have an argmax that follows the count, and their attention
to the previous newline peaks at 0.080 at k − i = 10 and at 0.086 at k − i = 5 characters. The
residual-stream maximum at the input of layer 7 is 0.823, so their ratios are 1.04 and 1.02.
The paper reports a residual-stream maximum cosine of about 0.25 and a maximum of about 1 after
the QK map. Here the residual-stream maximum ranges from 0.086 to 0.823 over layers.

#### Figures

All figures are in `results/qwen3-1.7b-base/figures/`.

| Figure | Content |
|---|---|
| `behavior.png` | Mean P("\n") at break points rises from below 0.02 on the first line to between 0.60 and 0.73 on line 11 and later, at all 7 widths. |
| `sweep.png` | Held-out ridge R² peaks at layer 4 (0.878), has a second maximum at layer 17 (0.477), and falls to 0.181 at layer 27, and in-sample OLS R² lies 0.03 to 0.17 above it. |
| `manifold_L1.png`, `manifold_L2.png` | The offset profile falls in steps of 10 counts to about −0.55 at offset 115, and the cosine matrix shows a grid with a period of 10 counts. |
| `manifold_L4.png` | The cosine matrix has one positive band along the diagonal and two negative blocks, and the offset profile falls smoothly to −0.69 at offset 96 and rises to −0.62 at offset 120. |
| `manifold_L5.png` | The cosine matrix has negative bands parallel to the diagonal at offsets of about 50 and 110, and the offset profile stays near −0.27 between offsets 45 and 80 before it falls to −0.74. |
| `manifold_L25.png` | The offset profile oscillates with a period of 10 counts on top of a fall to −0.76 at offset 114. |
| `qk_L6_H2.png`, `qk_L7_H14.png`, `qk_L7_H15.png` | The QK cosine matrices show diagonal bands in which the width of maximum cosine increases with the count, with and without rotation. |
| `qk_L18_H0.png`, `qk_L18_H1.png`, `qk_L22_H3.png` | The QK cosine matrices have two blocks of opposite sign, with counts below about 80 aligned with widths below about 80 and counts above about 85 aligned with widths above about 85. |

The figures `qk_*.png` show the six heads with the largest maximum cosine after rotation. None of
them meets the row criterion and the gap fraction together. In L18 H0, L18 H1, and L22 H3 the row
argmax lies at k ≤ i on 82% to 91% of the evaluated rows, because most counts of 90 and above
have their argmax at k = 90 to 110 and most counts from 20 to 79 at k = 20 to 40. The grid with a period
of 10 counts in the cosine matrices at layers 1, 2, and 25 matches the spacing of the widths. A
count i occurs only on lines of width k ≥ i, so the mixture of widths in the pooled mean μ_i
changes at every multiple of 10.
