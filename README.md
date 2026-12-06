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

No stage that uses a GPU has been run. The repository contains no results.

## Terms

| Term | Definition |
|---|---|
| line width k | The wrap parameter of a document: a newline is inserted at the last word boundary at or before k characters. |
| character count i | For a token, the number of characters since the last newline, including the characters of the token itself. |
| characters remaining | k − i for a token in a line of width k. |
| break point | A token whose next token in the wrapped document is exactly "\n". |
| count manifold | The curve traced by the per-count mean residual vectors μ_i, i = 1 … 150, at one layer. |
| ringing | Oscillation of cos(μ_i, μ_j) as a function of the offset i − j, so that the similarity falls below zero and rises again away from the diagonal. |
| ringing index | The minimum of the mean cosine along each diagonal offset of the cosine matrix of centred means, and the rise of that mean cosine after its minimum. |
| boundary head | An attention head whose query at the current token reads the count manifold and whose key at a previous newline reads the line-width manifold. |
| QK twist | The offset between count and width at which the cosine similarity of count probes and width probes peaks after the map W_Q W_Kᵀ of a head. |
| mean patching | Replacing an activation a by a − μ_i + μ_c, in the full space or within a subspace. |

## Claims tested

The thresholds were fixed before any run. A claim that meets some of its criteria is reported as
partly reproduced, with the failing measurement named.

| Claim | Statement | Paper value | Reproduced if |
|---|---|---|---|
| C1 | At an early-to-middle layer, the per-count means form a curved low-dimensional manifold with ringing, and the manifold keeps its shape across line widths. | probe R² 0.985 after layer 1 (§2) · top 6 PCs 95% (§2.2) · ringing (Fig. 10) | held-out ridge R² ≥ 0.90 at the best layer · top 6 PCs ≥ 90% · ringing index outside the 95% range of the covariance-matched Gaussian null and the smooth monotone null · median of the first 6 principal angles between the count subspaces at k = 40, 80, 120 below 30° |
| C2 | Ablating the count subspace raises the loss only at break points, and mean patching a count into the rank-6 count subspace moves P("\n") in the direction that the patched count predicts. | figure only (Figs. 7, 8) | break-point ΔNLL above the 95th percentile of 50 random 6-dimensional subspaces, with ΔNLL at other tokens inside that range · Spearman ρ(c, P("\n")) ≥ 0.8 averaged over prompts, with c < i lowering and c > i raising P("\n") on ≥ 70% of prompts |
| C3 | A small set of attention heads compares the count at the current token with the width carried by previous newline tokens. | residual-stream maximum cosine ≈ 0.25, after the QK map ≈ 1 (Figs. 14, 15) | for at least one head, the row argmax lies at k > i on ≥ 70% of rows and the maximum cosine is at least twice the residual-stream maximum · mean-ablating the candidate heads lowers P("\n") at break points by more than the 95th percentile of ablating the same number of random heads of the same layer |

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
| Causal tests | ablation and patching | none | subspace ablation, mean patching, rotation along the manifold, head ablation |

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

All durations are estimates from the specification, for one RTX 3090. None of these stages has
been run.

| Order | Stage | Qwen2.5-1.5B (GPU-hours, estimate) | Qwen2.5-7B (GPU-hours, estimate) | Qwen3-1.7B-Base (GPU-hours, estimate) |
|---|---|---|---|---|
| 1 | collect (behaviour and layer sweep, 14 widths × 2,000 documents × 1,024 tokens) | 1.0 | 4.0 | 0.5 (k = 150 only) |
| 2 | manifold (CPU, after collect) | 0.5 (CPU) | 1.0 (CPU) | 0.2 (CPU) |
| 3 | heads (QK maps, attention patterns, head ablation) | 1.0 | 3.0 | not planned |
| 4 | intervene (I1 to I3, and I4, I5 from the heads stage) | 1.5 | 3.0 | not planned |
| | total | about 4 | about 11 | about 1 |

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
CUDA_VISIBLE_DEVICES= python -m pytest
```

The tests run on the CPU without network access. They check the wrapping and the labels against
the cached GPT-2 tokenizer, the probe, PCA, ringing, and phase-fit utilities on synthetic helices,
the intervention arithmetic on random tensors, the hooks on a toy module with the layout of a
Hugging Face decoder, and the rotary relative-position identity.

## Results

No results exist. The tables below are filled after the GPU stages.

### Behaviour (M1)

| Model | Width k | Break points | Newline accuracy (Wilson 95%) | P("\n") at break points |
|---|---|---|---|---|
| Qwen2.5-1.5B | | | | |

### Count manifold (C1)

| Model | Best layer | Held-out ridge R² | In-sample OLS R² | Top 6 PCs (%) | Ringing min · rise | Gaussian null range | Monotone null range | Median angle k = 40, 80, 120 (°) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | | | | | | | | |

### Count subspace interventions (C2)

| Model | Layer | k | ΔNLL break points | ΔNLL other tokens | Random null 95th percentile | PCs 7 to 12 | Mean Spearman ρ | Prompts in the predicted direction (%) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | | 6 | | | | | | |

### Boundary heads (C3)

| Model | Layer | Head | Rows with argmax at k > i (%), no rotation · rotation | Maximum cosine | Residual-stream maximum | ΔP("\n") after ablation | Random-head null 95th percentile |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | | | | | | | |
