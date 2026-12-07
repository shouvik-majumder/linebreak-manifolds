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

The full pipeline has been run on Qwen3-1.7B-Base. Its results are in the section
"Results, Qwen3-1.7B-Base". No stage has been run on Qwen2.5-1.5B or Qwen2.5-7B.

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

The durations in the table below are estimates from the specification, for one RTX 3090. Measured
durations for Qwen3-1.7B-Base follow the table.

| Order | Stage | Qwen2.5-1.5B (GPU-hours, estimate) | Qwen2.5-7B (GPU-hours, estimate) | Qwen3-1.7B-Base (GPU-hours, estimate) |
|---|---|---|---|---|
| 1 | collect (behaviour and layer sweep, 14 widths × 2,000 documents × 1,024 tokens) | 1.0 | 4.0 | 0.5 (k = 150 only) |
| 2 | manifold (CPU, after collect) | 0.5 (CPU) | 1.0 (CPU) | 0.2 (CPU) |
| 3 | heads (QK maps, attention patterns, head ablation) | 1.0 | 3.0 | not planned |
| 4 | intervene (I1 to I3, and I4, I5 from the heads stage) | 1.5 | 3.0 | not planned |
| | total | about 4 | about 11 | about 1 |

Measured wall-clock durations on Qwen3-1.7B-Base, all 14 widths, on the development machine. The
logs carry no timestamps, so each duration is the interval between the modification times of
the first and last output files of the stage (6 and 7 December 2026). The default arguments of
each stage were used.

| Stage | Part | Wall clock (h:min) | Interval |
|---|---|---|---|
| collect | 14 widths of the main set, including model loading | 1:31 | 00:30 to 02:02 |
| collect | 7 widths of the behaviour set | 0:04 | 02:02 to 02:06 |
| manifold (CPU) | layer sweep, 28 layers | 0:17 | 02:06 to 02:24 |
| manifold (CPU) | count manifold at 5 layers, 200 null draws each | 0:28 | 02:24 to 02:51 |
| intervene | I1, 4 subspace sizes × 52 subspaces × 1,400 documents | 7:40 | 02:51 to 10:31 |
| intervene | I2, 200 prompts × 3 conditions × 31 shifts | 0:27 | 10:31 to 10:59 |
| heads | QK cosine matrices and attention to the previous newline | 0:03 | 10:59 to 11:02 |
| heads | I4, 16 layers × 51 head sets × 700 documents | 13:40 | 11:02 to 00:41 |
| | total, all stages | 24:11 | 00:30 to 00:41 |
| | total, GPU stages (collect, intervene, heads) | 23:26 | |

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

No stage has been run on Qwen2.5-1.5B or Qwen2.5-7B.

### Results, Qwen3-1.7B-Base

The pipeline was run once on `Qwen/Qwen3-1.7B-Base` (28 layers, 16 query heads, 8 key-value
heads, model dimension 2,048) in bfloat16, with data seed 1 and the default arguments of every
stage. All numbers below come from this single run. Outputs are in `results/qwen3-1.7b-base/`.

| Quantity | Value |
|---|---|
| Corpus | local FineWeb shard, 2,000 main documents (1,000 fit, 1,000 evaluation) and 200 behaviour documents |
| Line widths, main set | 14, k = 20, 30, …, 150 |
| Main documents per width after filtering | 1,377 at k = 20 to 2,000 at k = 150 |
| Fit-set tokens in the count means (count ≥ 1, all widths) | 8,073,851 |
| Tokens of the layer sweep (1 per document and width) | 26,516 |
| Tokens of the stored layers 1, 2, 5, and 25 (8 per document and width) | 212,128 |
| Line widths, behaviour set | 7, k = 20, 40, …, 140, with 139 to 200 documents per width |
| Documents for subspace ablation (I1) | 1,400 evaluation documents (100 per width) |
| Prompts for mean patching (I2) | 200, each ending at a break point, shifts s = −30, −28, …, 30 |
| Heads in the QK search | 432 (layers 1 to 27, 16 heads each) |
| Documents for head ablation (I4) | 700 evaluation documents (50 per width), 50 random head sets per layer |

#### First token in the count means

The count means μ_i include the first token of every document. In this model the block output of
the first token has a norm of about 14,700 at layers 2 to 25 (median of the 33 first tokens in the
stored sample at k = 150), against medians of 30 at layer 2, 55 at layer 5, and 2,700 at layer 25
for all other tokens. First tokens have counts 1 to 48, most of them below 8. At layers 2, 4, and 5
the means μ_1 to μ_4 therefore have norms of 246 to 594 and μ_5 to μ_7 norms of 78 to 125,
against medians of 18 to 34 for the means of counts 13 to 150, and PC1 of the count means carries 99.4% to 99.97% of their variance. The PCA, the ringing
index, the principal angles, the subspace ablation, the mean patching, and the QK cosine matrices
all use these means. The held-out probe uses single tokens. Refitting the layer-4 ridge probe
without the 42 first tokens of the sweep gives R² = 0.878, against 0.876 with them.

#### Behaviour (M1)

Newline accuracy is the fraction of break points at which "\n" is the top-1 prediction. Break
points whose next token merges the newline with other characters are excluded. The Wilson
intervals treat break points as independent, although they are grouped in documents.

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

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 | 14 | 17 | 21 | 25 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Held-out ridge R² | 0.551 | 0.749 | 0.724 | 0.721 | 0.876 | 0.847 | 0.829 | 0.608 | 0.456 | 0.361 | 0.475 | 0.363 | 0.219 | 0.186 |
| Held-out RMSE (characters) | 22.4 | 16.7 | 17.5 | 17.6 | 11.8 | 13.1 | 13.8 | 20.9 | 24.6 | 26.7 | 24.2 | 26.7 | 29.5 | 30.1 |
| In-sample OLS R² | 0.635 | 0.812 | 0.788 | 0.780 | 0.901 | 0.877 | 0.863 | 0.684 | 0.564 | 0.490 | 0.581 | 0.491 | 0.375 | 0.353 |

The best layer is 4. The paper reports a probe R² of 0.985 after layer 1 of Claude 3.5 Haiku. The
replication reports an in-sample R² of 0.852 at layer 5 of Qwen3-8B and gives no probe value for
Qwen3-1.7B.

#### Count manifold (C1)

The statistics below describe the count means μ_1 … μ_150, pooled over the 14 widths. Null ranges
are the 2.5 and 97.5 percentiles of 200 draws. Principal angles compare the count subspaces (top 6
PCs) fitted at single widths.

| Layer | PC1 (%) | Top 6 PCs (%) | Top 6 PCs, Gaussian null (%) | Ringing min · rise | Gaussian null, min · rise | Monotone null, min · rise | Median of the first 6 principal angles, k = 40 and 80, 40 and 120, 80 and 120 (°) |
|---|---|---|---|---|---|---|---|
| 1 | 66.0 | 96.8 | 96.4 to 97.4 | −0.510 · 0.081 | −0.911 to −0.211 · 0 to 1.445 | −0.9998 to −0.9974 · 0 to 0.004 | 10.5, 16.7, 8.9 |
| 2 | 99.97 | 99.997 | 99.996 to 99.998 | −0.995 · 0.005 | −0.9999 to −0.401 · 0 to 1.999 | −1.0000 to −1.0000 · 0 to 0.00001 | 8.2, 12.8, 7.6 |
| 4 | 99.78 | 99.99 | 99.99 to 99.99 | −0.970 · 0.016 | −0.9996 to −0.363 · 0 to 1.995 | −1.0000 to −1.0000 · 0 to 0.00004 | 12.0, 18.5, 9.5 |
| 5 | 99.43 | 99.98 | 99.97 to 99.98 | −0.918 · 0.021 | −0.9989 to −0.361 · 0 to 1.988 | −1.0000 to −0.9999 · 0 to 0.0001 | 11.2, 17.5, 11.3 |
| 25 | 56.5 | 96.8 | 96.4 to 97.3 | −0.763 · 0.542 | −0.906 to −0.201 · 0 to 1.459 | −0.9998 to −0.9967 · 0 to 0.005 | 6.2, 16.0, 11.7 |

| Layer | Rotation per count step in the PC1–PC2 plane (°) | Fitted period (counts) | Phase-fit R² | Variance of the count × width means: count · width · interaction (%) | Residual-stream maximum cosine between count means and width means |
|---|---|---|---|---|---|
| 1 | 0.93 | 387 | 0.53 | 89.8 · 2.7 · 8.2 | 0.145 |
| 2 | 0.46 | 781 | 0.21 | 81.8 · 0.003 · 15.6 | 0.047 |
| 4 | 0.62 | 580 | 0.38 | 81.8 · 0.03 · 15.6 | 0.147 |
| 5 | 0.72 | 501 | 0.48 | 81.8 · 0.03 · 15.6 | 0.259 |
| 25 | 1.46 | 247 | 0.80 | 45.3 · 4.7 · 42.1 | 0.332 |

The replication reports, for Qwen3-8B at layer 5 and counts 20 to 150, a rotation of +1.90° per
count step, a period of 154.2 counts, and a phase-fit R² of 0.977.

The same statistics on counts 20 to 150 only, the range of the replication, were recomputed from
the stored means in `manifold/bases.npz`. This range excludes most first tokens. The null
distributions were not recomputed for this range.

| Layer | PC1 (%) | Top 6 PCs (%) | Ringing min · rise |
|---|---|---|---|
| 1 | 58.8 | 87.8 | −0.715 · 0.582 |
| 2 | 55.2 | 88.4 | −0.703 · 0.579 |
| 4 | 77.2 | 98.4 | −0.855 · 0.429 |
| 5 | 48.6 | 99.2 | −0.769 · 0.165 |
| 25 | 89.1 | 97.7 | −0.912 · 0.468 |

The Gaussian null of the ringing index draws points without an order along count. At large
offsets its offset profile averages few pairs (one pair at offset 149), so the upper end of the
95% range of the rise lies between 1.4 and 2.0 at every layer. No measured rise in this run lies
above that range.

| C1 criterion, best layer 4 | Threshold | Measured | Met |
|---|---|---|---|
| Held-out ridge R² | ≥ 0.90 | 0.876 | no |
| Variance in the top 6 PCs | ≥ 90% | 99.99%, of which PC1 99.78% | yes |
| Ringing index outside the 95% ranges of both nulls | | min −0.970 and rise 0.016, both inside the Gaussian null range | no |
| Median principal angle between the count subspaces at k = 40, 80, 120 | < 30° | 12.0°, 18.5°, 9.5° | yes |

C1 is partly reproduced on this run. The held-out R² and the ringing index fail their criteria.
The variance criterion is met through PC1, which at layer 4 is the direction of the first-token
activation.

#### Count subspace interventions (C2)

Subspace ablation (I1) was run at layer 4, as zero-ablation at all positions, on the 1,400
evaluation documents. ΔNLL is the change in mean negative log-likelihood of the actual next token,
in nats. The NLL without ablation is 0.856 at break points and 2.773 at other tokens. The random
null has 50 subspaces per size.

| Subspace size | Count PCs, ΔNLL at break points · other tokens | PCs 7 to 6 + size, ΔNLL at break points · other tokens | Random subspaces, 95th percentile at break points · other tokens | Random subspaces, 95% range at other tokens |
|---|---|---|---|---|
| 2 | 0.467 · 1.446 | 0.399 · 0.043 | 0.023 · 0.019 | 0.001 to 0.022 |
| 4 | 0.808 · 1.487 | 0.566 · 0.082 | 0.016 · 0.036 | 0.003 to 0.043 |
| 6 | 1.012 · 1.741 | 0.600 · 0.119 | 0.019 · 0.031 | 0.005 to 0.034 |
| 10 | 1.100 · 2.569 | 0.742 · 0.164 | 0.026 · 0.051 | 0.012 to 0.052 |

Mean patching (I2) was applied at layers 3, 4, and 5, at the last two tokens of 200 prompts whose
final counts range from 11 to 149 (median 43). The mean P("\n") without patching is 0.606. A
prompt is counted as lowered when its mean P("\n") over the shifts s < 0 lies below its value
without patching, and as raised when its mean over the shifts s > 0 lies above that value. Target
counts below 1 are clipped to 1, so for prompts with counts below about 40 the shift of −30
reaches the means that the first token dominates. Displacement is the mean L2 norm of the change
of the activation.

| Condition | Mean Spearman ρ(s, P("\n")) | Median ρ | Lowered (%) | Raised (%) | Lowered and raised (%) | Mean P("\n") at s = −30 · 0 · +30 | Mean displacement |
|---|---|---|---|---|---|---|---|
| rank-6 count subspace | 0.580 | 0.663 | 94.5 | 51.5 | 47.0 | 0.195 · 0.606 · 0.569 | 60.6 |
| full space | 0.568 | 0.646 | 94.5 | 50.5 | 46.0 | 0.192 · 0.606 · 0.559 | 60.7 |
| control, PCs 7 to 12 | 0.005 | −0.004 | 54.5 | 46.5 | 5.5 | 0.605 · 0.606 · 0.604 | 0.6 |

| C2 criterion | Threshold | Measured | Met |
|---|---|---|---|
| ΔNLL at break points, rank 6 | above the random 95th percentile (0.019) | 1.012 | yes |
| ΔNLL at other tokens, rank 6 | inside the random range (0.005 to 0.034) | 1.741 | no |
| Mean Spearman ρ, rank 6 | ≥ 0.8 | 0.580 | no |
| Prompts lowered for s < 0 and raised for s > 0, rank 6 | ≥ 70% | 47.0% | no |

C2 is partly reproduced on this run, with one of four criteria met. Ablation of the count PCs
raises the NLL at other tokens more than at break points. Patching lowers P("\n") for negative
shifts on 94.5% of prompts and raises it for positive shifts on 51.5%. The control displaces the
activation by 0.6 against 60.6 for the rank-6 patch, so the two conditions are not matched in
size.

#### Boundary heads (C3)

QK cosine matrices were computed between the centred count means (query side) and the centred
width means at newline tokens (key side), both taken from the block output of the previous layer.
The rotary rotation uses the median distance of 10 tokens between a break point and its previous
newline. Of 432 heads, 77 without rotation and 137 with rotation have the row argmax at k > i on
at least 70% of rows. Of these, 22 and 52 heads also reach twice the residual-stream maximum
cosine of their layer. The 52 heads with rotation lie in 16 layers and are the candidates of the
head ablation.

The table lists the six heads drawn in the figures and the two candidate heads of layer 20.
Spearman ρ is computed between the count and the argmax width of each row. Attention is the mean
attention weight from a token to its previous newline token, on the first 20 documents per width.

| Head | Rows with argmax at k > i (%), no rotation · rotation | Maximum cosine, no rotation · rotation | Residual-stream maximum at the input of the layer | Spearman ρ(count, argmax width), rotation | Attention to the previous newline at k − i = 0, 5, 10, 20, 40 | Candidate |
|---|---|---|---|---|---|---|
| L3 H7 | 53 · 73 | 0.47 · 0.52 | 0.047 | −0.07 | 0.005, 0.008, 0.012, 0.015, 0.015 | yes |
| L6 H2 | 98 · 77 | 0.75 · 0.79 | 0.259 | 0.56 | 0.002, 0.004, 0.007, 0.009, 0.007 | yes |
| L6 H3 | 58 · 98 | 0.49 · 0.56 | 0.259 | 0.96 | 0.002, 0.002, 0.003, 0.003, 0.003 | yes |
| L7 H14 | 97 · 97 | 0.68 · 0.68 | 0.405 | 0.93 | 0.015, 0.052, 0.080, 0.063, 0.008 | no |
| L7 H15 | 99 · 99 | 0.74 · 0.74 | 0.405 | 0.98 | 0.052, 0.086, 0.075, 0.026, 0.005 | no |
| L18 H0 | 30 · 45 | 0.58 · 0.59 | 0.152 | 0.88 | 0.051, 0.082, 0.052, 0.012, 0.007 | no |
| L20 H0 | 57 · 93 | 0.33 · 0.47 | 0.215 | 0.88 | 0.000, 0.001, 0.004, 0.005, 0.005 | yes |
| L20 H1 | 56 · 89 | 0.29 · 0.46 | 0.215 | 0.72 | 0.001, 0.001, 0.003, 0.004, 0.004 | yes |

The row criterion counts every row with count i < 20 as a row with argmax at k > i, because the
smallest width is 20. A head whose argmax stays at one width k₀ for all counts passes the row
criterion whenever k₀ ≥ 110. L3 H7 has its argmax at k = 110 in 125 of 150 rows and passes. L3 H5,
L8 H12, and L9 H8 have their argmax at k = 150 in 133 to 137 rows and pass. L7 H14 and L7 H15 have
an argmax that follows the count (ρ = 0.93 and 0.98, median offset k − i of 14 and 8 characters on
counts 20 to 130), and their attention to the previous newline peaks at k − i of 5 to 15
characters. They fail the cosine criterion because the residual-stream maximum at the input of
layer 7 is 0.405.

In the head ablation (I4), the outputs of the candidate heads of one layer are replaced by their
fit-set mean at the same width. The mean P("\n") without ablation is 0.646 at break points and
0.0162 at other tokens. The null is the reduction of P("\n") at break points after ablation of
the same number of random heads of the same layer, in 50 draws.

| Layer | Candidate heads | ΔP("\n") at break points | 95th percentile of the null reduction | Median null ΔP | ΔP("\n") at other tokens | Met |
|---|---|---|---|---|---|---|
| 2 | 9 | −0.0009 | 0.0069 | −0.0019 | −0.00002 | no |
| 3 | 4, 5, 6, 7, 8 | +0.0028 | 0.0063 | +0.0022 | +0.00040 | no |
| 4 | 2, 7, 9, 10, 14 | −0.0565 | 0.2226 | −0.0436 | −0.00224 | no |
| 5 | 2, 3 | +0.0012 | 0.0793 | +0.0005 | +0.00001 | no |
| 6 | 2, 3 | −0.0546 | 0.0027 | +0.0001 | +0.00229 | yes |
| 8 | 0, 7, 12, 13, 14, 15 | −0.0009 | 0.0014 | +0.0004 | −0.00003 | no |
| 9 | 6, 7, 8, 10, 11 | −0.0190 | 0.0233 | −0.0009 | −0.00040 | no |
| 10 | 0 | +0.0015 | 0.0009 | −0.0001 | +0.00009 | no |
| 12 | 4 | −0.0005 | 0.0009 | −0.0000 | −0.00007 | no |
| 13 | 1, 10 | −0.0022 | 0.0038 | −0.0004 | +0.00003 | no |
| 14 | 0, 1, 4, 5, 8, 9 | +0.0009 | 0.0028 | −0.0010 | −0.00005 | no |
| 15 | 7, 12, 14, 15 | +0.0002 | 0.0490 | −0.0006 | +0.00003 | no |
| 17 | 0, 2, 3, 4, 5, 10, 14 | −0.0015 | 0.0281 | −0.0260 | +0.00011 | no |
| 18 | 3, 6 | +0.0021 | 0.0309 | −0.0004 | +0.00001 | no |
| 20 | 0, 1 | −0.0107 | 0.0021 | −0.0002 | +0.00097 | yes |
| 22 | 11 | −0.0007 | 0.0298 | −0.0003 | −0.00005 | no |

| C3 criterion | Threshold | Measured | Met |
|---|---|---|---|
| Row argmax at k > i and maximum cosine, for at least one head | ≥ 70% of rows and ≥ 2 × residual-stream maximum | 52 heads, for example L6 H3 with 98% and 0.56 against 2 × 0.259 | yes |
| Reduction of P("\n") at break points after ablation of the candidate heads of a layer | above the 95th percentile of random heads | layer 6: 0.0546 against 0.0027 · layer 20: 0.0107 against 0.0021 · 14 other layers below | yes |

C3 meets both criteria on this run, at heads 2 and 3 of layer 6 and heads 0 and 1 of layer 20.
The paper reports a residual-stream maximum cosine of about 0.25 and a maximum of about 1 after
the QK map. Here the residual-stream maximum ranges from 0.04 to 0.41 over layers, and the largest
maximum after the QK map among the candidates is 0.79 (L6 H2). The four heads that meet the
ablation criterion attend to their previous newline with weights of at most 0.009. The QK map in
`lbm/heads.py` applies the gain of the input normalisation and the weights W_Q and W_K. Qwen3 also
normalises each query and key head with a learned gain (`q_norm`, `k_norm`) before the rotary
rotation, and this gain is not included in the cosine matrices above.

#### Figures

All figures are in `results/qwen3-1.7b-base/figures/`.

| Figure | Content |
|---|---|
| `behavior.png` | Mean P("\n") at break points rises from below 0.02 on the first line to between 0.60 and 0.73 on line 11 and later, at all 7 widths. |
| `sweep.png` | Held-out ridge R² peaks at layer 4 (0.876), has a second maximum at layer 17 (0.475), and falls to 0.186 at layer 27, and in-sample OLS R² lies 0.03 to 0.17 above it. |
| `manifold_L1.png` | The offset profile of the centred count means falls to −0.51 at offset 125 without a rise above 0.1, and the cosine matrix shows a grid with a period of 10 counts. |
| `manifold_L2.png`, `manifold_L4.png`, `manifold_L5.png` | PC1 carries more than 99% of the variance, and the cosine matrix separates the counts below 10 from all other counts. |
| `manifold_L25.png` | The offset profile oscillates with a period of 10 counts on top of a fall to −0.76 at offset 114 and a rise of 0.54 at the largest offsets. |
| `qk_L6_H2.png`, `qk_L6_H3.png`, `qk_L7_H14.png`, `qk_L7_H15.png` | The QK cosine matrices show diagonal bands in which the width of maximum cosine increases with the count, with and without rotation. |
| `qk_L3_H7.png` | The QK cosine matrix varies with width and is nearly constant across counts above 10. |
| `qk_L18_H0.png` | The QK cosine matrix has a block structure, with changes of sign near k = 80 and near count 85. |

The figures `qk_*.png` show the six heads with the largest maximum cosine after rotation, which
are not the same set as the candidate heads. The grid with a period of 10 counts in the cosine
matrices at layers 1 and 25 matches the spacing of the widths. A count i occurs only on lines of
width k ≥ i, so the mixture of widths in the pooled mean μ_i changes at every multiple of 10.
